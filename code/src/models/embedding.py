from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn

from src.data.feature_config import DatasetFeatureConfig


class FeatureEmbedding(nn.Module):
    """Unified feature embedding layer.

    Supported feature types and their output:
      Sparse:       Embedding lookup → (B, embed_dim)
      Dense:        Linear(1, embed_dim) → (B, embed_dim)
      Multi-hot:    Embedding lookup + mean pool over tags → (B, embed_dim)
      Seq sparse:   Embedding lookup + masked mean pool over seq → (B, embed_dim)
      Seq multi-hot: Embedding + mean pool per pos + masked mean pool over seq → (B, embed_dim)
      Seq dense:    Linear per pos + masked mean pool over seq → (B, embed_dim)

    Sharing: seq features can share embedding/projection with their item-level
    counterpart (e.g., opt_seq_item_id shares with item_id_d).

    Output shape: (B, num_fields, embed_dim)
    """

    def __init__(self, feature_config: DatasetFeatureConfig, embed_dim: int):
        super().__init__()
        self.fc = feature_config
        self.embed_dim = embed_dim

        # Sparse embedding tables
        self.sparse_embeddings = nn.ModuleDict()
        for feat in feature_config.sparse_features:
            if (
                feature_config.pretrained_embeddings is not None
                and feat.name in feature_config.pretrained_embeddings
            ):
                pretrained = feature_config.pretrained_embeddings[feat.name]
                pretrained_dim = pretrained.shape[1]
                emb = nn.Embedding(feat.vocab_size, pretrained_dim, padding_idx=0)
                emb.weight.data.copy_(torch.from_numpy(pretrained).float())
                emb.weight.requires_grad = False  # freeze pretrained
                self.sparse_embeddings[feat.name] = emb
                # Always add a trainable projection for pretrained embeddings.
                if not hasattr(self, "_pretrained_projections"):
                    self._pretrained_projections = nn.ModuleDict()
                self._pretrained_projections[feat.name] = nn.Linear(
                    pretrained_dim, embed_dim, bias=False
                )
            else:
                emb = nn.Embedding(feat.vocab_size, embed_dim, padding_idx=0)
                nn.init.xavier_uniform_(emb.weight.data[1:])  # skip padding
                self.sparse_embeddings[feat.name] = emb

        # Dense feature projections
        if feature_config.dense_features:
            self.dense_projections = nn.ModuleDict()
            for feat_name in feature_config.dense_features:
                self.dense_projections[feat_name] = nn.Linear(1, embed_dim)

        # Multi-hot embedding tables
        if feature_config.multihot_features:
            self.multihot_embeddings = nn.ModuleDict()
            for mh_feat in feature_config.multihot_features:
                emb = nn.Embedding(mh_feat.vocab_size, embed_dim, padding_idx=0)
                nn.init.xavier_uniform_(emb.weight.data[1:])
                self.multihot_embeddings[mh_feat.name] = emb

        # Sequence feature embeddings: share with sparse/multihot or own table
        # Seq sparse groups (matching dataset.seq_groups ordering)
        self._seq_sparse_groups = feature_config.seq_sparse_groups()
        self._seq_mh_feats = [sf for sf in feature_config.seq_features if sf.is_multihot]

        self.seq_embeddings = nn.ModuleDict()
        for seq_feat in feature_config.seq_features:
            if seq_feat.shared_with is not None:
                pass  # will use sparse_embeddings or multihot_embeddings at forward time
            else:
                emb = nn.Embedding(seq_feat.vocab_size, embed_dim, padding_idx=0)
                nn.init.xavier_uniform_(emb.weight.data[1:])    # skip padding
                self.seq_embeddings[seq_feat.name] = emb

        # Learnable default embeddings for empty sequences
        all_seq_names = ([sf.name for sf in feature_config.seq_features]
                         + [sd.name for sd in feature_config.seq_dense_features])
        if all_seq_names:
            self.seq_default_emb = nn.ParameterDict()
            for name in all_seq_names:
                self.seq_default_emb[name] = nn.Parameter(
                    torch.empty(embed_dim).normal_(std=0.01)
                )

        # Learnable default for empty multi-hot
        if feature_config.multihot_features:
            self.multihot_default_emb = nn.ParameterDict()
            for mh_feat in feature_config.multihot_features:
                self.multihot_default_emb[mh_feat.name] = nn.Parameter(
                    torch.empty(embed_dim).normal_(std=0.01)
                )

    def _get_embedding_table(self, name: str) -> nn.Embedding:
        """Get embedding table by name, checking sparse then multihot."""
        if name in self.sparse_embeddings:
            return self.sparse_embeddings[name]
        if hasattr(self, "multihot_embeddings") and name in self.multihot_embeddings:
            return self.multihot_embeddings[name]
        raise KeyError(f"No embedding table for feature '{name}'")

    def _project_if_needed(self, name: str, emb: torch.Tensor) -> torch.Tensor:
        """Project pretrained embeddings to embed_dim if needed."""
        if hasattr(self, "_pretrained_projections") and name in self._pretrained_projections:
            return self._pretrained_projections[name](emb)
        return emb

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Embed all features and concatenate along the field dimension.

        Returns:
            (B, num_fields, embed_dim) tensor
        """
        field_embeddings = []

        # --- Sparse features ---
        if self.fc.sparse_features and "sparse" in batch:
            sparse_ids = batch["sparse"]  # (B, num_sparse)
            for i, feat in enumerate(self.fc.sparse_features):
                emb_table = self._get_embedding_table(feat.name)
                emb = emb_table(sparse_ids[:, i])  # (B, dim)
                emb = self._project_if_needed(feat.name, emb)
                field_embeddings.append(emb.unsqueeze(1))  # (B, 1, embed_dim)

        # --- Dense features ---
        if self.fc.dense_features and "dense" in batch:
            dense_vals = batch["dense"]  # (B, num_dense)
            for i, feat_name in enumerate(self.fc.dense_features):
                proj = self.dense_projections[feat_name]
                emb = proj(dense_vals[:, i : i + 1])  # (B, embed_dim)
                field_embeddings.append(emb.unsqueeze(1))

        # --- Multi-hot features (average pool over tags) ---
        if self.fc.multihot_features and "multihot_values" in batch:
            mh_vals = batch["multihot_values"]    # (B, num_mh, max_tags)
            mh_lens = batch["multihot_lengths"]   # (B, num_mh)
            for i, mh_feat in enumerate(self.fc.multihot_features):
                emb_table = self.multihot_embeddings[mh_feat.name]
                ids = mh_vals[:, i, :]  # (B, max_tags)
                emb = emb_table(ids)    # (B, max_tags, embed_dim)
                # Masked average pool over tags
                tag_mask = torch.arange(emb.size(1), device=emb.device).unsqueeze(0).lt(
                    mh_lens[:, i].unsqueeze(1)
                )  # (B, max_tags)
                emb = emb * tag_mask.unsqueeze(2).float()
                denom = mh_lens[:, i].float().clamp(min=1.0).unsqueeze(1)  # (B, 1)
                pooled = emb.sum(dim=1) / denom  # (B, embed_dim)
                # Default for empty
                empty = (mh_lens[:, i] == 0)
                if empty.any():
                    pooled = pooled.clone()
                    pooled[empty] = self.multihot_default_emb[mh_feat.name]
                field_embeddings.append(pooled.unsqueeze(1))

        # --- Seq sparse features (masked mean pool) — per group ---
        for g, (_, feat_indices) in enumerate(self._seq_sparse_groups):
            vk = f"seq_values_{g}"
            lk = f"seq_lengths_{g}"
            if vk not in batch:
                continue
            seq_values = batch[vk]    # (B, num_feats_in_group, max_len)
            seq_lengths = batch[lk]   # (B, num_feats_in_group)

            for out_i, feat_i in enumerate(feat_indices):
                seq_feat = self.fc.seq_features[feat_i]
                if seq_feat.shared_with is not None:
                    emb_table = self._get_embedding_table(seq_feat.shared_with)
                    proj_name = seq_feat.shared_with
                else:
                    emb_table = self.seq_embeddings[seq_feat.name]
                    proj_name = None

                ids = seq_values[:, out_i, :]  # (B, max_len)
                emb = emb_table(ids)           # (B, max_len, dim)
                if proj_name is not None:
                    emb = self._project_if_needed(proj_name, emb)

                lengths = seq_lengths[:, out_i]  # (B,)
                seq_mask = torch.arange(emb.size(1), device=emb.device).unsqueeze(0).lt(
                    lengths.unsqueeze(1)
                )  # (B, max_len)
                denom = lengths.float().clamp(min=1.0).unsqueeze(1)  # (B, 1)
                pooled = (emb * seq_mask.unsqueeze(2).float()).sum(dim=1) / denom

                empty = (lengths == 0)
                if empty.any():
                    pooled = pooled.clone()
                    pooled[empty] = self.seq_default_emb[seq_feat.name]

                field_embeddings.append(pooled.unsqueeze(1))

        # --- Seq multi-hot features (mean pool per position, then masked mean pool) ---
        if self._seq_mh_feats and "seq_mh_values" in batch:
            smv = batch["seq_mh_values"]     # (B, num_seq_mh, max_len, max_tags)
            smt = batch["seq_mh_tag_lens"]   # (B, num_seq_mh, max_len)
            sml = batch["seq_mh_lengths"]    # (B, num_seq_mh)

            for i, seq_feat in enumerate(self._seq_mh_feats):
                if seq_feat.shared_with is not None:
                    emb_table = self._get_embedding_table(seq_feat.shared_with)
                    proj_name = seq_feat.shared_with
                else:
                    emb_table = self.seq_embeddings[seq_feat.name]
                    proj_name = None

                B, _, L, T = smv.shape
                ids = smv[:, i, :, :]        # (B, max_len, max_tags)
                tag_lens = smt[:, i, :]      # (B, max_len)
                seq_len = sml[:, i]          # (B,)

                # Embed all tags: (B, max_len, max_tags, embed_dim)
                emb = emb_table(ids)
                # Project pretrained embeddings if needed
                if proj_name is not None:
                    emb = self._project_if_needed(proj_name, emb)

                # Mask invalid tags
                tag_mask = torch.arange(T, device=emb.device).view(1, 1, T).lt(
                    tag_lens.unsqueeze(2)
                )  # (B, max_len, max_tags)
                emb = emb * tag_mask.unsqueeze(3).float()
                # Mean pool over tags per position: (B, max_len, embed_dim)
                tag_denom = tag_lens.float().clamp(min=1.0).unsqueeze(2)  # (B, max_len, 1)
                pos_emb = emb.sum(dim=2) / tag_denom

                # Masked mean pool over sequence positions
                seq_mask = torch.arange(L, device=pos_emb.device).unsqueeze(0).lt(
                    seq_len.unsqueeze(1)
                )  # (B, max_len)
                seq_denom = seq_len.float().clamp(min=1.0).unsqueeze(1)  # (B, 1)
                pooled = (pos_emb * seq_mask.unsqueeze(2).float()).sum(dim=1) / seq_denom

                empty = (seq_len == 0)
                if empty.any():
                    pooled = pooled.clone()
                    pooled[empty] = self.seq_default_emb[seq_feat.name]

                field_embeddings.append(pooled.unsqueeze(1))

        # --- Seq dense features (project per position, then masked mean pool) ---
        # Shares Linear projection with the corresponding item-level dense feature
        if self.fc.seq_dense_features and "seq_dense_values" in batch:
            sdv = batch["seq_dense_values"]    # (B, num_seq_dense, max_len)
            sdl = batch["seq_dense_lengths"]   # (B, num_seq_dense)

            for i, sd_feat in enumerate(self.fc.seq_dense_features):
                # Shared projection with the item-level dense feature
                proj = self.dense_projections[sd_feat.shared_with]

                vals = sdv[:, i, :]   # (B, max_len)
                lengths = sdl[:, i]   # (B,)

                # Project each position: (B, max_len) -> (B, max_len, embed_dim)
                emb = proj(vals.unsqueeze(2))  # (B, max_len, embed_dim)

                # Masked mean pool
                seq_mask = torch.arange(emb.size(1), device=emb.device).unsqueeze(0).lt(
                    lengths.unsqueeze(1)
                )
                denom = lengths.float().clamp(min=1.0).unsqueeze(1)
                pooled = (emb * seq_mask.unsqueeze(2).float()).sum(dim=1) / denom

                empty = (lengths == 0)
                if empty.any():
                    pooled = pooled.clone()
                    pooled[empty] = self.seq_default_emb[sd_feat.name]

                field_embeddings.append(pooled.unsqueeze(1))

        # Concatenate all fields: (B, num_fields, embed_dim)
        output = torch.cat(field_embeddings, dim=1)
        return output
