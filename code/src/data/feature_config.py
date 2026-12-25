from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class FeatureInfo:
    name: str
    vocab_size: int
    input_field: Optional[str] = None  # read data from this field instead of name (copy_from)


@dataclass
class MultihotFeatureInfo:
    """Multi-valued sparse feature (e.g. item tags). Sum-pooled into one field."""
    name: str
    vocab_size: int
    max_tags: int  # max tag count per sample, for padding


@dataclass
class SeqFeatureInfo:
    name: str
    shared_with: Optional[str]  # name of sparse/multihot feature to share embedding, or None
    max_len: int
    vocab_size: Optional[int] = None  # required if shared_with is None
    input_field: Optional[str] = None  # read data from this field instead of name (copy_from)
    is_multihot: bool = False  # True if each seq position is a multi-hot tag list
    max_tags: int = 0  # max tags per position (only used if is_multihot=True)
    group: Optional[str] = None  # semantic group: features with the same group are from the same sequence


@dataclass
class SeqDenseFeatureInfo:
    """Per-position dense feature in a sequence. Shares Linear projection with a dense feature."""
    name: str
    shared_with: str  # name of dense feature to share projection
    max_len: int


@dataclass
class DatasetFeatureConfig:
    """Unified feature configuration that normalizes different dataset schemas."""

    dataset_name: str
    sparse_features: List[FeatureInfo] = field(default_factory=list)
    seq_features: List[SeqFeatureInfo] = field(default_factory=list)
    dense_features: List[str] = field(default_factory=list)
    multihot_features: List[MultihotFeatureInfo] = field(default_factory=list)
    seq_dense_features: List[SeqDenseFeatureInfo] = field(default_factory=list)
    target_feature_names: List[str] = field(default_factory=list)  # global features belonging to the target item
    user_id_field: str = "user_id"
    label_field: str = "label"
    pretrained_embeddings: Optional[Dict[str, np.ndarray]] = field(default=None)

    @property
    def num_sparse(self) -> int:
        return len(self.sparse_features)

    @property
    def num_seq(self) -> int:
        return len(self.seq_features)

    @property
    def num_dense(self) -> int:
        return len(self.dense_features)

    @property
    def num_multihot(self) -> int:
        return len(self.multihot_features)

    @property
    def num_seq_dense(self) -> int:
        return len(self.seq_dense_features)

    @property
    def num_fields(self) -> int:
        return (self.num_sparse + self.num_seq + self.num_dense
                + self.num_multihot + self.num_seq_dense)

    def seq_sparse_groups(self) -> List[Tuple[int, List[int]]]:
        """Group non-multihot seq features by max_len.

        Returns list of (max_len, [indices into self.seq_features]).
        Each group shares one storage array sized to its max_len.
        """
        from collections import OrderedDict
        groups: Dict[int, List[int]] = OrderedDict()
        for i, sf in enumerate(self.seq_features):
            if not sf.is_multihot:
                groups.setdefault(sf.max_len, []).append(i)
        return [(ml, idxs) for ml, idxs in groups.items()]

    def seq_semantic_groups(self) -> List[Tuple[str, int, List[int]]]:
        """Group seq features by semantic group (same underlying sequence).

        Uses the ``group`` field on SeqFeatureInfo. Features with the same
        ``group`` value belong to the same logical sequence and should be
        merged position-wise (e.g. summed). Features without a ``group``
        each form their own singleton group.

        Returns list of (group_name, max_len, [indices into self.seq_features]).
        """
        from collections import OrderedDict
        groups: Dict[str, List[int]] = OrderedDict()
        unnamed_counter = 0
        for i, sf in enumerate(self.seq_features):
            if sf.group is not None:
                key = sf.group
            else:
                key = f"_unnamed_{unnamed_counter}"
                unnamed_counter += 1
            groups.setdefault(key, []).append(i)

        result = []
        for group_name, indices in groups.items():
            max_len = max(self.seq_features[i].max_len for i in indices)
            result.append((group_name, max_len, indices))
        return result

    @classmethod
    def from_dataset(cls, name: str, vocab: Dict[str, Any]) -> DatasetFeatureConfig:
        """Factory method that builds config from dataset name and loaded vocab."""
        if name == "amazon":
            return cls._build_amazon(vocab)
        elif name == "taobaoads":
            return cls._build_taobaoads(vocab)
        elif name == "kuaivideo":
            return cls._build_kuaivideo(vocab)
        else:
            raise ValueError(f"Unknown dataset: {name}")

    @classmethod
    def _build_amazon(cls, vocab: Dict[str, Any]) -> DatasetFeatureConfig:
        sparse_features = [
            FeatureInfo("user_id", vocab["user_count"]),
            FeatureInfo("target_item_id", vocab["item_count"]),
            FeatureInfo("target_item_category", vocab["cate_count"]),
        ]
        seq_features = [
            SeqFeatureInfo("hist_item_ids", "target_item_id", max_len=100, group="hist"),
            SeqFeatureInfo("hist_categories", "target_item_category", max_len=100, group="hist"),
        ]
        return cls(
            dataset_name="amazon",
            sparse_features=sparse_features,
            seq_features=seq_features,
            target_feature_names=["target_item_id", "target_item_category"],
            user_id_field="user_id",
        )

    @classmethod
    def _build_taobaoads(cls, vocab: Dict[str, Any]) -> DatasetFeatureConfig:
        non_seq_cols = vocab["non_seq_cols"]  # 17 features
        seq_cols = vocab["seq_cols"]  # ['btag_his', 'cate_his', 'brand_his']
        dense_cols = vocab.get("dense_cols", [])  # ['price']

        sparse_features = []
        for col in non_seq_cols:
            if col in dense_cols:
                continue
            count_key = f"{col}_count"
            vocab_size = vocab[count_key]
            sparse_features.append(FeatureInfo(col, vocab_size))

        # Sequence features have their own vocab sizes (different from non-seq counterparts)
        seq_features = []
        for col in seq_cols:
            count_key = f"{col}_count"
            seq_vocab_size = vocab[count_key]
            max_len = vocab.get("max_seq_len", 50)
            seq_features.append(SeqFeatureInfo(col, shared_with=None, max_len=max_len, vocab_size=seq_vocab_size, group="behavior"))

        return cls(
            dataset_name="taobaoads",
            sparse_features=sparse_features,
            seq_features=seq_features,
            dense_features=dense_cols,
            target_feature_names=["adgroup_id", "cate_id", "campaign_id", "brand", "customer_id", "price"],
            user_id_field="userid",
        )

    @classmethod
    def _build_kuaivideo(cls, vocab: Dict[str, Any]) -> DatasetFeatureConfig:
        # Following BARS/FuxiCTR benchmark: dual-embedding for items
        # item_id: learnable embedding
        # item_emb: pretrained visual embedding (frozen + projection)
        sparse_features = [
            FeatureInfo("user_id", vocab["user_count"]),
            FeatureInfo("item_id", vocab["item_count"]),
            FeatureInfo("item_emb", vocab["item_count"], input_field="item_id"),
        ]
        seq_features = [
            SeqFeatureInfo("pos_items", "item_id", max_len=100, group="pos"),
            SeqFeatureInfo("neg_items", "item_id", max_len=100, group="neg"),
            SeqFeatureInfo("pos_items_emb", "item_emb", max_len=100, input_field="pos_items", group="pos"),
            SeqFeatureInfo("neg_items_emb", "item_emb", max_len=100, input_field="neg_items", group="neg"),
        ]
        pretrained = {"item_emb": vocab["item_emb_matrix"]}
        return cls(
            dataset_name="kuaivideo",
            sparse_features=sparse_features,
            seq_features=seq_features,
            target_feature_names=["item_id", "item_emb"],
            user_id_field="user_id",
            pretrained_embeddings=pretrained,
        )

