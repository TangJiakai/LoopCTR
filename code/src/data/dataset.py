from __future__ import annotations

import logging
from dataclasses import replace
import pickle
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Union

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.feature_config import DatasetFeatureConfig

logger = logging.getLogger(__name__)

# Seq groups whose dense in-memory array would exceed this use disk-backed
# np.memmap during the initial build, keeping resident memory bounded.
_MEMMAP_THRESHOLD = 4 * 1024**3  # 4 GB


def _iter_batched_pkl(path):
    """Iterate over batches in a (possibly multi-dump) pickle file."""
    with open(path, "rb") as f:
        while True:
            try:
                batch = pickle.load(f)
                if isinstance(batch, list):
                    yield batch
                else:
                    yield [batch]
            except EOFError:
                break


def _count_samples(path) -> int:
    n = 0
    for batch in _iter_batched_pkl(path):
        n += len(batch)
    return n


class CTRDataset(Dataset):
    """A generic CTR dataset backed by columnar numpy arrays.

    Sequence features are grouped by maximum length. Large groups use a
    temporary memory map during construction. Each split has its own cache.
    """

    def __init__(self, data: List[Dict[str, Any]], feature_config: DatasetFeatureConfig):
        self._init_arrays(feature_config, len(data))
        self._fill_rows(data, 0, feature_config)

    @classmethod
    def from_file(
        cls,
        path: Union[str, Path],
        feature_config: DatasetFeatureConfig,
        n: int = 0,
    ) -> CTRDataset:
        """Load dataset from a batched pickle, with numpy caching.

        First call: streams pickle → builds arrays → saves ``.cache/``.
        Subsequent calls: loads ``.cache/`` directly (seconds).
        """
        import time as _time

        path = Path(path)
        cache_dir = path.parent / (path.stem + ".cache")

        # The field order matters even when two schemas have identical shapes.
        marker = cache_dir / "schema.txt"
        schema = repr(replace(feature_config, pretrained_embeddings=None))
        if marker.exists() and marker.stat().st_mtime_ns >= path.stat().st_mtime_ns:
            if marker.read_text() == schema:
                try:
                    obj = cls._load_cache(cache_dir, feature_config)
                    if n > 0 and len(obj) != n:
                        raise ValueError(f"{path}: expected {n} records, found {len(obj)} in cache")
                    return obj
                except (OSError, ValueError, EOFError) as e:
                    logger.warning("Rebuilding incomplete cache %s: %s", cache_dir, e)

        # --- Build from pickle ---
        if n <= 0:
            n = _count_samples(path)

        if n == 0:
            raise ValueError(f"Empty dataset: {path}")
        obj = object.__new__(cls)
        obj._init_arrays(feature_config, n)

        offset = 0
        t0 = _time.time()
        for batch in _iter_batched_pkl(path):
            if offset + len(batch) > n:
                raise ValueError(f"{path}: more than {n} records, check vocab.pkl")
            obj._fill_rows(batch, offset, feature_config)
            offset += len(batch)
            if offset % 500_000 < len(batch):
                elapsed = _time.time() - t0
                logger.info(f"  ... processed {offset:,}/{n:,} samples "
                            f"({offset / n * 100:.0f}%, {elapsed:.0f}s)")

        if offset != n:
            raise ValueError(f"{path}: expected {n} records, found {offset}")
        logger.info(f"Pickle processed in {_time.time() - t0:.1f}s")

        # Save cache for next time
        try:
            marker.unlink(missing_ok=True)
            obj._save_cache(cache_dir)
            marker.write_text(schema)
            logger.info(f"Numpy cache saved to {cache_dir}")
        except Exception as e:
            logger.warning(f"Failed to save cache: {e}")

        return obj

    # ------------------------------------------------------------------
    # Cache save / load
    # ------------------------------------------------------------------

    def _save_cache(self, cache_dir: Path) -> None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(cache_dir / "labels.npy", self.labels)
        np.save(cache_dir / "user_ids.npy", self.user_ids)
        if self.sparse is not None:
            np.save(cache_dir / "sparse.npy", self.sparse)
        if self.dense is not None:
            np.save(cache_dir / "dense.npy", self.dense)
        if self.multihot_values is not None:
            np.save(cache_dir / "multihot_values.npy", self.multihot_values)
            np.save(cache_dir / "multihot_lengths.npy", self.multihot_lengths)
        if self.seq_mh_values is not None:
            np.save(cache_dir / "seq_mh_values.npy", self.seq_mh_values)
            np.save(cache_dir / "seq_mh_tag_lens.npy", self.seq_mh_tag_lens)
            np.save(cache_dir / "seq_mh_lengths.npy", self.seq_mh_lengths)
        if self.seq_dense_values is not None:
            np.save(cache_dir / "seq_dense_values.npy", self.seq_dense_values)
            np.save(cache_dir / "seq_dense_lengths.npy", self.seq_dense_lengths)

        # Seq sparse groups
        for g in range(len(self.seq_groups)):
            np.save(cache_dir / f"seq_g{g}_lengths.npy", self.seq_group_lengths[g])
            np.save(cache_dir / f"seq_g{g}_values.npy", self.seq_group_values[g])

    @classmethod
    def _load_cache(cls, cache_dir: Path, fc: DatasetFeatureConfig) -> CTRDataset:
        obj = object.__new__(cls)
        obj.fc = fc
        obj._seq_memmap_files = []

        obj.labels = np.load(cache_dir / "labels.npy")
        obj.user_ids = np.load(cache_dir / "user_ids.npy")

        p = cache_dir / "sparse.npy"
        obj.sparse = np.load(p) if fc.sparse_features else None

        p = cache_dir / "dense.npy"
        obj.dense = np.load(p) if fc.dense_features else None

        p = cache_dir / "multihot_values.npy"
        if fc.multihot_features:
            obj.multihot_values = np.load(p)
            obj.multihot_lengths = np.load(cache_dir / "multihot_lengths.npy")
            obj._mh_max_tags = obj.multihot_values.shape[-1]
        else:
            obj.multihot_values = None
            obj.multihot_lengths = None
            obj._mh_max_tags = 0

        obj._seq_mh_idx = [i for i, sf in enumerate(fc.seq_features) if sf.is_multihot]

        p = cache_dir / "seq_mh_values.npy"
        if obj._seq_mh_idx:
            obj.seq_mh_values = np.load(p)
            obj.seq_mh_tag_lens = np.load(cache_dir / "seq_mh_tag_lens.npy")
            obj.seq_mh_lengths = np.load(cache_dir / "seq_mh_lengths.npy")
            obj._smh_max_len = obj.seq_mh_values.shape[2]
            obj._smh_max_tags = obj.seq_mh_values.shape[3]
        else:
            obj.seq_mh_values = None
            obj.seq_mh_tag_lens = None
            obj.seq_mh_lengths = None
            obj._smh_max_len = 0
            obj._smh_max_tags = 0

        p = cache_dir / "seq_dense_values.npy"
        if fc.seq_dense_features:
            obj.seq_dense_values = np.load(p)
            obj.seq_dense_lengths = np.load(cache_dir / "seq_dense_lengths.npy")
            obj._sd_max_len = obj.seq_dense_values.shape[2]
        else:
            obj.seq_dense_values = None
            obj.seq_dense_lengths = None
            obj._sd_max_len = 0

        # Seq sparse groups
        groups_info = fc.seq_sparse_groups()
        obj.seq_groups = []
        obj.seq_group_values = []
        obj.seq_group_lengths = []

        for g, (max_len, feat_indices) in enumerate(groups_info):
            obj.seq_groups.append((max_len, feat_indices))
            obj.seq_group_lengths.append(
                np.load(cache_dir / f"seq_g{g}_lengths.npy")
            )

            p = cache_dir / f"seq_g{g}_values.npy"
            obj.seq_group_values.append(np.load(p, mmap_mode="r"))

        return obj

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _init_arrays(self, fc: DatasetFeatureConfig, n: int) -> None:
        """Pre-allocate all numpy arrays for n samples."""
        self.fc = fc

        self.labels = np.zeros(n, dtype=np.float32)
        self.user_ids = np.zeros(n, dtype=np.int64)

        # Sparse
        if fc.sparse_features:
            self.sparse = np.zeros((n, fc.num_sparse), dtype=np.int64)
        else:
            self.sparse = None

        # Dense
        if fc.dense_features:
            self.dense = np.zeros((n, fc.num_dense), dtype=np.float32)
        else:
            self.dense = None

        # Multi-hot
        if fc.multihot_features:
            max_tags = max(f.max_tags for f in fc.multihot_features)
            self._mh_max_tags = max_tags
            self.multihot_values = np.zeros((n, fc.num_multihot, max_tags), dtype=np.int64)
            self.multihot_lengths = np.zeros((n, fc.num_multihot), dtype=np.int64)
        else:
            self._mh_max_tags = 0
            self.multihot_values = None
            self.multihot_lengths = None

        # Seq mh indices
        self._seq_mh_idx = [i for i, sf in enumerate(fc.seq_features) if sf.is_multihot]

        # Seq sparse — grouped by max_len.
        # Groups whose dense array would exceed _MEMMAP_THRESHOLD use a
        # disk-backed np.memmap so that OS paging keeps RSS bounded.
        self.seq_groups = []
        self.seq_group_values = []
        self.seq_group_lengths = []
        self._seq_memmap_files = []  # keep tempfile refs alive

        for max_len, feat_indices in fc.seq_sparse_groups():
            nf = len(feat_indices)
            estimated_mem = n * nf * max_len * 4  # int32 bytes
            self.seq_groups.append((max_len, feat_indices))
            if estimated_mem > _MEMMAP_THRESHOLD:
                tf = tempfile.NamedTemporaryFile(suffix=".mmap", delete=True)
                self._seq_memmap_files.append(tf)
                arr = np.memmap(tf.name, dtype=np.int32, mode="w+",
                                shape=(n, nf, max_len))
                self.seq_group_values.append(arr)
            else:
                self.seq_group_values.append(np.zeros((n, nf, max_len), dtype=np.int32))
            self.seq_group_lengths.append(np.zeros((n, nf), dtype=np.int32))

        # Seq multihot
        if self._seq_mh_idx:
            max_len_mh = max(fc.seq_features[i].max_len for i in self._seq_mh_idx)
            max_tags_mh = max(fc.seq_features[i].max_tags for i in self._seq_mh_idx)
            ns_mh = len(self._seq_mh_idx)
            self._smh_max_len = max_len_mh
            self._smh_max_tags = max_tags_mh
            self.seq_mh_values = np.zeros((n, ns_mh, max_len_mh, max_tags_mh), dtype=np.int64)
            self.seq_mh_tag_lens = np.zeros((n, ns_mh, max_len_mh), dtype=np.int64)
            self.seq_mh_lengths = np.zeros((n, ns_mh), dtype=np.int64)
        else:
            self._smh_max_len = 0
            self._smh_max_tags = 0
            self.seq_mh_values = None
            self.seq_mh_tag_lens = None
            self.seq_mh_lengths = None

        # Seq dense
        if fc.seq_dense_features:
            max_len_sd = max(f.max_len for f in fc.seq_dense_features)
            nsd = fc.num_seq_dense
            self._sd_max_len = max_len_sd
            self.seq_dense_values = np.zeros((n, nsd, max_len_sd), dtype=np.float32)
            self.seq_dense_lengths = np.zeros((n, nsd), dtype=np.int64)
        else:
            self._sd_max_len = 0
            self.seq_dense_values = None
            self.seq_dense_lengths = None

    def _fill_rows(
        self,
        data: List[Dict[str, Any]],
        offset: int,
        fc: DatasetFeatureConfig,
    ) -> None:
        """Fill pre-allocated arrays from data[0..len-1] into offset..offset+len-1."""
        m = len(data)
        s = slice(offset, offset + m)

        self.labels[s] = [d[fc.label_field] for d in data]
        self.user_ids[s] = [d[fc.user_id_field] for d in data]

        if fc.sparse_features:
            for i, feat in enumerate(fc.sparse_features):
                field = feat.input_field or feat.name
                self.sparse[s, i] = [d[field] for d in data]

        if fc.dense_features:
            for i, feat_name in enumerate(fc.dense_features):
                self.dense[s, i] = [float(d[feat_name]) for d in data]

        if fc.multihot_features:
            mt = self._mh_max_tags
            for i, mh_feat in enumerate(fc.multihot_features):
                for j, d in enumerate(data):
                    tags = d.get(mh_feat.name, [])
                    if isinstance(tags, (list, np.ndarray)) and len(tags) > 0:
                        length = min(len(tags), mt)
                        self.multihot_values[offset + j, i, :length] = tags[:length]
                        self.multihot_lengths[offset + j, i] = length

        for g, (max_len, feat_indices) in enumerate(self.seq_groups):
            vals = self.seq_group_values[g]
            lens = self.seq_group_lengths[g]
            for out_i, feat_i in enumerate(feat_indices):
                seq_feat = fc.seq_features[feat_i]
                field_name = seq_feat.input_field or seq_feat.name
                for j, d in enumerate(data):
                    seq_val = d.get(field_name, [])
                    if isinstance(seq_val, (list, np.ndarray)) and len(seq_val) > 0:
                        length = min(len(seq_val), max_len)
                        vals[offset + j, out_i, :length] = seq_val[:length]
                        lens[offset + j, out_i] = length

        if self._seq_mh_idx:
            ml = self._smh_max_len
            mt = self._smh_max_tags
            for out_i, feat_i in enumerate(self._seq_mh_idx):
                seq_feat = fc.seq_features[feat_i]
                field_name = seq_feat.input_field or seq_feat.name
                for j, d in enumerate(data):
                    seq_val = d.get(field_name, [])
                    if isinstance(seq_val, (list, np.ndarray)) and len(seq_val) > 0:
                        seq_len = min(len(seq_val), ml)
                        self.seq_mh_lengths[offset + j, out_i] = seq_len
                        for pos in range(seq_len):
                            tags = seq_val[pos]
                            if isinstance(tags, (list, np.ndarray)) and len(tags) > 0:
                                tlen = min(len(tags), mt)
                                self.seq_mh_values[offset + j, out_i, pos, :tlen] = tags[:tlen]
                                self.seq_mh_tag_lens[offset + j, out_i, pos] = tlen

        if fc.seq_dense_features:
            ml = self._sd_max_len
            for i, sd_feat in enumerate(fc.seq_dense_features):
                for j, d in enumerate(data):
                    seq_val = d.get(sd_feat.name, [])
                    if isinstance(seq_val, (list, np.ndarray)) and len(seq_val) > 0:
                        length = min(len(seq_val), ml)
                        self.seq_dense_values[offset + j, i, :length] = seq_val[:length]
                        self.seq_dense_lengths[offset + j, i] = length

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item: Dict[str, Any] = {
            "labels": self.labels[idx],
            "user_ids": self.user_ids[idx],
        }
        if self.sparse is not None:
            item["sparse"] = self.sparse[idx]
        if self.dense is not None:
            item["dense"] = self.dense[idx]
        if self.multihot_values is not None:
            item["multihot_values"] = self.multihot_values[idx]
            item["multihot_lengths"] = self.multihot_lengths[idx]
        for g in range(len(self.seq_groups)):
            item[f"seq_values_{g}"] = self.seq_group_values[g][idx]
            item[f"seq_lengths_{g}"] = self.seq_group_lengths[g][idx]
        if self.seq_mh_values is not None:
            item["seq_mh_values"] = self.seq_mh_values[idx]
            item["seq_mh_tag_lens"] = self.seq_mh_tag_lens[idx]
            item["seq_mh_lengths"] = self.seq_mh_lengths[idx]
        if self.seq_dense_values is not None:
            item["seq_dense_values"] = self.seq_dense_values[idx]
            item["seq_dense_lengths"] = self.seq_dense_lengths[idx]
        return item


class CTRCollator:
    """Collates a batch of samples (from CTRDataset) into batched tensors."""

    def __init__(self, feature_config: DatasetFeatureConfig):
        self.fc = feature_config
        self._num_seq_groups = len(feature_config.seq_sparse_groups())

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        result: Dict[str, torch.Tensor] = {}
        B = len(batch)

        result["labels"] = torch.as_tensor(
            np.stack([s["labels"] for s in batch]), dtype=torch.float32
        )
        result["user_ids"] = torch.as_tensor(
            np.stack([s["user_ids"] for s in batch]), dtype=torch.long
        )

        if "sparse" in batch[0]:
            result["sparse"] = torch.as_tensor(
                np.stack([s["sparse"] for s in batch]), dtype=torch.long
            )
        if "dense" in batch[0]:
            result["dense"] = torch.as_tensor(
                np.stack([s["dense"] for s in batch]), dtype=torch.float32
            )
        if "multihot_values" in batch[0]:
            result["multihot_values"] = torch.as_tensor(
                np.stack([s["multihot_values"] for s in batch]), dtype=torch.long
            )
            result["multihot_lengths"] = torch.as_tensor(
                np.stack([s["multihot_lengths"] for s in batch]), dtype=torch.long
            )

        for g in range(self._num_seq_groups):
            lk = f"seq_lengths_{g}"
            vk = f"seq_values_{g}"
            seq_lens = np.stack([s[lk] for s in batch])
            batch_max_len = max(int(seq_lens.max()), 1)

            seq_vals = np.stack([s[vk] for s in batch])
            result[vk] = torch.as_tensor(
                seq_vals[:, :, :batch_max_len], dtype=torch.long
            )
            result[lk] = torch.as_tensor(seq_lens, dtype=torch.long)

        if "seq_mh_values" in batch[0]:
            smv = np.stack([s["seq_mh_values"] for s in batch])
            smt = np.stack([s["seq_mh_tag_lens"] for s in batch])
            sml = np.stack([s["seq_mh_lengths"] for s in batch])
            batch_max_len = max(int(sml.max()), 1)
            result["seq_mh_values"] = torch.as_tensor(smv[:, :, :batch_max_len, :], dtype=torch.long)
            result["seq_mh_tag_lens"] = torch.as_tensor(smt[:, :, :batch_max_len], dtype=torch.long)
            result["seq_mh_lengths"] = torch.as_tensor(sml, dtype=torch.long)

        if "seq_dense_values" in batch[0]:
            sdv = np.stack([s["seq_dense_values"] for s in batch])
            sdl = np.stack([s["seq_dense_lengths"] for s in batch])
            batch_max_len = max(int(sdl.max()), 1)
            result["seq_dense_values"] = torch.as_tensor(sdv[:, :, :batch_max_len], dtype=torch.float32)
            result["seq_dense_lengths"] = torch.as_tensor(sdl, dtype=torch.long)

        return result
