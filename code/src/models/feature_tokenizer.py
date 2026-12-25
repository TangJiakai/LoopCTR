"""Feature tokenizer for Transformer-based CTR models.

Converts raw features into token-level embeddings:
  - Global features (sparse, dense, multihot) → one token per field
  - Sequence features → one token per position, returned as independent streams

This is a pure tokenization layer — no stream combination (MaskNet etc.)
is done here. Downstream models decide how to combine sequence streams.

Used by LoopCTR and other Transformer-based models.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn

from src.data.feature_config import DatasetFeatureConfig
from src.models.embedding import FeatureEmbedding


@dataclass
class TokenizerOutput:
    """Output of FeatureTokenizer.

    Attributes:
        global_emb: (B, F_global, d) — one token per global field
        global_names: list of str, name of each global feature token
        seq_streams: list of (B, T_i, d) tensors, one per sequence feature
        seq_masks: list of (B, T_i) bool tensors, True = valid
        seq_names: list of str, name of each sequence feature
    """
    global_emb: torch.Tensor
    global_names: List[str]
    seq_streams: List[torch.Tensor]
    seq_masks: List[torch.Tensor]
    seq_names: List[str]

    def merge_by_group(
        self, feature_config: DatasetFeatureConfig,
    ) -> "TokenizerOutput":
        """Merge seq streams that belong to the same semantic group.

        Features with the same ``group`` on SeqFeatureInfo are summed
        position-wise into a single stream.  Features without a ``group``
        each remain as their own stream.  The returned ``seq_names`` contain
        the group name (or original feature name for singletons).

        This does NOT modify self — a new TokenizerOutput is returned.
        """
        # Build name -> group mapping
        name_to_group: Dict[str, str] = {}
        unnamed_counter = 0
        for sf in feature_config.seq_features:
            if sf.group is not None:
                name_to_group[sf.name] = sf.group
            else:
                name_to_group[sf.name] = f"_unnamed_{unnamed_counter}"
                unnamed_counter += 1
        # seq_dense features don't have a group field — keep as singletons
        for sdf in feature_config.seq_dense_features:
            if sdf.name not in name_to_group:
                name_to_group[sdf.name] = f"_sd_{sdf.name}"

        # Group streams
        groups: Dict[str, List[Tuple[torch.Tensor, torch.Tensor]]] = OrderedDict()
        for stream, mask, name in zip(self.seq_streams, self.seq_masks, self.seq_names):
            group_name = name_to_group.get(name, name)
            if group_name not in groups:
                groups[group_name] = []
            groups[group_name].append((stream, mask))

        # Merge within each group
        merged_streams: List[torch.Tensor] = []
        merged_masks: List[torch.Tensor] = []
        merged_names: List[str] = []

        for group_name, items in groups.items():
            if len(items) == 1:
                merged_streams.append(items[0][0])
                merged_masks.append(items[0][1])
            else:
                T_max = max(s.size(1) for s, _ in items)
                B = items[0][0].size(0)
                d = items[0][0].size(2)
                device = items[0][0].device

                summed = torch.zeros(B, T_max, d, device=device)
                unified_mask = torch.zeros(B, T_max, dtype=torch.bool, device=device)

                for s_emb, s_mask in items:
                    T_cur = s_emb.size(1)
                    if T_cur < T_max:
                        s_emb = torch.cat([s_emb, s_emb.new_zeros(B, T_max - T_cur, d)], dim=1)
                        s_mask = torch.cat([s_mask, s_mask.new_zeros(B, T_max - T_cur)], dim=1)
                    summed = summed + s_emb
                    unified_mask = unified_mask | s_mask

                merged_streams.append(summed)
                merged_masks.append(unified_mask)
            merged_names.append(group_name)

        return TokenizerOutput(
            global_emb=self.global_emb,
            global_names=self.global_names,
            seq_streams=merged_streams,
            seq_masks=merged_masks,
            seq_names=merged_names,
        )


class FeatureTokenizer(nn.Module):
    """Tokenizes raw features into embeddings.

    Global features (sparse, dense, multihot) are each embedded into a single
    token. Sequence features are embedded at token level (one token per
    position) and returned as independent streams — the caller decides how
    to combine them.
    """

    def __init__(self, feature_config: DatasetFeatureConfig, embed_dim: int):
        super().__init__()
        self.fc = feature_config
        self.embed_dim = embed_dim

        # Reuse all embedding tables from FeatureEmbedding
        self.feat_emb = FeatureEmbedding(feature_config, embed_dim)

        # Count global fields (sparse + dense + multihot)
        self.num_global_fields = (
            feature_config.num_sparse
            + feature_config.num_dense
            + feature_config.num_multihot
        )

        # Count sequence streams (each seq feature = one stream)
        self.num_seq_streams = feature_config.num_seq + feature_config.num_seq_dense

    def forward(self, batch: Dict[str, torch.Tensor]) -> TokenizerOutput:
        """Tokenize all features.

        Returns:
            TokenizerOutput with global_emb and independent seq streams.
        """
        global_embeddings: List[torch.Tensor] = []
        global_names: List[str] = []
        seq_streams: List[torch.Tensor] = []
        seq_masks: List[torch.Tensor] = []
        seq_names: List[str] = []

        fe = self.feat_emb

        # ------------------------------------------------------------------
        # Global features
        # ------------------------------------------------------------------

        # Sparse features
        if self.fc.sparse_features and "sparse" in batch:
            sparse_ids = batch["sparse"]  # (B, num_sparse)
            for i, feat in enumerate(self.fc.sparse_features):
                emb_table = fe._get_embedding_table(feat.name)
                emb = emb_table(sparse_ids[:, i])  # (B, dim)
                emb = fe._project_if_needed(feat.name, emb)
                global_embeddings.append(emb.unsqueeze(1))  # (B, 1, d)
                global_names.append(feat.name)

        # Dense features
        if self.fc.dense_features and "dense" in batch:
            dense_vals = batch["dense"]
            for i, feat_name in enumerate(self.fc.dense_features):
                proj = fe.dense_projections[feat_name]
                emb = proj(dense_vals[:, i : i + 1])  # (B, d)
                global_embeddings.append(emb.unsqueeze(1))
                global_names.append(feat_name)

        # Multi-hot features (average pool over tags → one token)
        if self.fc.multihot_features and "multihot_values" in batch:
            mh_vals = batch["multihot_values"]
            mh_lens = batch["multihot_lengths"]
            for i, mh_feat in enumerate(self.fc.multihot_features):
                emb_table = fe.multihot_embeddings[mh_feat.name]
                ids = mh_vals[:, i, :]
                emb = emb_table(ids)  # (B, max_tags, d)
                tag_mask = torch.arange(emb.size(1), device=emb.device).unsqueeze(0).lt(
                    mh_lens[:, i].unsqueeze(1)
                )
                emb = emb * tag_mask.unsqueeze(2).float()
                denom = mh_lens[:, i].float().clamp(min=1.0).unsqueeze(1)
                pooled = emb.sum(dim=1) / denom
                empty = (mh_lens[:, i] == 0)
                if empty.any():
                    pooled = pooled.clone()
                    pooled[empty] = fe.multihot_default_emb[mh_feat.name]
                global_embeddings.append(pooled.unsqueeze(1))
                global_names.append(mh_feat.name)

        # ------------------------------------------------------------------
        # Sequence features — each returned as an independent stream
        # ------------------------------------------------------------------

        # Seq sparse features (by group)
        for g, (_, feat_indices) in enumerate(fe._seq_sparse_groups):
            vk = f"seq_values_{g}"
            lk = f"seq_lengths_{g}"
            if vk not in batch:
                continue
            seq_values = batch[vk]
            seq_lengths = batch[lk]

            for out_i, feat_i in enumerate(feat_indices):
                seq_feat = self.fc.seq_features[feat_i]
                if seq_feat.shared_with is not None:
                    emb_table = fe._get_embedding_table(seq_feat.shared_with)
                    proj_name = seq_feat.shared_with
                else:
                    emb_table = fe.seq_embeddings[seq_feat.name]
                    proj_name = None

                ids = seq_values[:, out_i, :]
                emb = emb_table(ids)
                if proj_name is not None:
                    emb = fe._project_if_needed(proj_name, emb)

                lengths = seq_lengths[:, out_i]
                mask = torch.arange(emb.size(1), device=emb.device).unsqueeze(0).lt(
                    lengths.unsqueeze(1)
                )
                seq_streams.append(emb)
                seq_masks.append(mask)
                seq_names.append(seq_feat.name)

        # Seq multi-hot features
        seq_mh_feats = fe._seq_mh_feats
        if seq_mh_feats and "seq_mh_values" in batch:
            smv = batch["seq_mh_values"]
            smt = batch["seq_mh_tag_lens"]
            sml = batch["seq_mh_lengths"]

            for i, seq_feat in enumerate(seq_mh_feats):
                if seq_feat.shared_with is not None:
                    emb_table = fe._get_embedding_table(seq_feat.shared_with)
                    proj_name = seq_feat.shared_with
                else:
                    emb_table = fe.seq_embeddings[seq_feat.name]
                    proj_name = None

                _, _, L, T = smv.shape
                ids = smv[:, i, :, :]
                tag_lens = smt[:, i, :]
                seq_len = sml[:, i]

                emb = emb_table(ids)
                if proj_name is not None:
                    emb = fe._project_if_needed(proj_name, emb)

                tag_mask = torch.arange(T, device=emb.device).view(1, 1, T).lt(
                    tag_lens.unsqueeze(2)
                )
                emb = emb * tag_mask.unsqueeze(3).float()
                tag_denom = tag_lens.float().clamp(min=1.0).unsqueeze(2)
                pos_emb = emb.sum(dim=2) / tag_denom

                mask = torch.arange(L, device=pos_emb.device).unsqueeze(0).lt(
                    seq_len.unsqueeze(1)
                )
                seq_streams.append(pos_emb)
                seq_masks.append(mask)
                seq_names.append(seq_feat.name)

        # Seq dense features
        if self.fc.seq_dense_features and "seq_dense_values" in batch:
            sdv = batch["seq_dense_values"]
            sdl = batch["seq_dense_lengths"]

            for i, sd_feat in enumerate(self.fc.seq_dense_features):
                proj = fe.dense_projections[sd_feat.shared_with]
                vals = sdv[:, i, :]
                lengths = sdl[:, i]
                emb = proj(vals.unsqueeze(2))

                mask = torch.arange(emb.size(1), device=emb.device).unsqueeze(0).lt(
                    lengths.unsqueeze(1)
                )
                seq_streams.append(emb)
                seq_masks.append(mask)
                seq_names.append(sd_feat.name)

        # ------------------------------------------------------------------
        # Assemble global embedding
        # ------------------------------------------------------------------
        if global_embeddings:
            global_emb = torch.cat(global_embeddings, dim=1)  # (B, F_global, d)
        else:
            B = next(iter(batch.values())).size(0)
            device = next(iter(batch.values())).device
            global_emb = torch.zeros(B, 0, self.embed_dim, device=device)

        return TokenizerOutput(
            global_emb=global_emb,
            global_names=global_names,
            seq_streams=seq_streams,
            seq_masks=seq_masks,
            seq_names=seq_names,
        )
