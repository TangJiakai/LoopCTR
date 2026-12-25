#!/usr/bin/env python3
"""Training entry point for LoopCTR framework."""
from __future__ import annotations

import argparse
import logging as _logging
import os
import pickle
import sys
import time
from datetime import datetime
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from src.data.dataset import CTRCollator, CTRDataset
from src.data.feature_config import DatasetFeatureConfig
from src.engine.trainer import Trainer
from src.models.loopctr import LoopCTR
from src.utils.config import Config, load_config
from src.utils.logging import setup_logger
from src.utils.reproducibility import set_seed

logger = setup_logger("train")

MODEL_REGISTRY = {
    "loopctr": LoopCTR,
}


def build_model(
    model_name: str,
    feature_config: DatasetFeatureConfig,
    model_config,
) -> torch.nn.Module:
    """Build a model by name from the registry."""
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(MODEL_REGISTRY.keys())}")

    if model_name == 'loopctr':
        return LoopCTR(
            feature_config=feature_config,
            embed_dim=model_config.embed_dim,
            n_heads=model_config.n_heads,
            d_ff=model_config.d_ff,
            d_attn=model_config.d_attn,
            num_experts=model_config.num_experts,
            top_k=model_config.top_k,
            loop_count=model_config.loop_count,
            n_streams=model_config.n_streams,
            dropout=model_config.dropout,
            long_seq_threshold=model_config.long_seq_threshold,
            qformer_num_queries=model_config.qformer_num_queries,
            qformer_n_heads=model_config.qformer_n_heads,
            qformer_num_layers=model_config.qformer_num_layers,
            head_hidden_dims=model_config.head_hidden_dims,
        )
    raise ValueError(f"No builder for model: {model_name}")


def main():
    # --- DDP setup ---
    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    is_ddp = local_rank >= 0

    if is_ddp:
        dist.init_process_group(backend="cpu:gloo,cuda:nccl")
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        world_size = dist.get_world_size()
        rank = dist.get_rank()
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        world_size = 1
        rank = 0

    # Only rank 0 does verbose logging
    if rank != 0:
        _logging.disable(_logging.INFO)

    parser = argparse.ArgumentParser(description="Train a CTR model")
    parser.add_argument(
        "--config",
        nargs="+",
        required=True,
        help="Config YAML files to merge (e.g., base.yaml dataset.yaml model.yaml)",
    )
    args = parser.parse_args()

    # Separate config files from dot-notation overrides (key=value)
    config_files = []
    overrides = []
    for item in args.config:
        if "=" in item:
            overrides.append(item)
        else:
            config_files.append(item)

    # Load config
    raw_config = load_config(config_files, overrides)
    config = Config.from_dict(raw_config)

    # Create run directory with timestamp (rank 0 only)
    if rank == 0:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        run_name = f"{config.model.name}_{config.dataset.name}_{timestamp}"
        run_dir = Path(config.checkpoint_dir) / run_name
        run_dir.mkdir(parents=True, exist_ok=False)

        # Add file handler so logs are also saved to run_dir/train.log
        file_handler = _logging.FileHandler(run_dir / "train.log")
        file_handler.setLevel(_logging.INFO)
        file_handler.setFormatter(_logging.Formatter(
            "[%(asctime)s] %(levelname)s %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        ))
        _logging.getLogger("train").addHandler(file_handler)
        _logging.getLogger("src.engine.trainer").addHandler(file_handler)

        logger.info(f"Run: {run_name}")
        logger.info(f"Run dir: {run_dir}")
        if is_ddp:
            logger.info(f"DDP: world_size={world_size}")

        # Full configuration dump for reproducibility
        def _flatten_dict(d, prefix=""):
            items = []
            for k, v in d.items():
                key = f"{prefix}.{k}" if prefix else k
                if isinstance(v, dict):
                    items.extend(_flatten_dict(v, key))
                else:
                    items.append((key, v))
            return items

        logger.info("=" * 50)
        logger.info("Full Configuration:")
        for key, val in _flatten_dict(config.to_dict()):
            logger.info(f"  {key}: {val}")
        logger.info("=" * 50)
    else:
        run_dir = None

    # Reproducibility
    set_seed(config.seed, config.deterministic)

    # Load data
    data_dir = Path(config.dataset.data_dir)
    if rank == 0:
        logger.info(f"Loading data from {data_dir}...")
    t0 = time.time()

    with open(data_dir / "vocab.pkl", "rb") as f:
        vocab = pickle.load(f)

    # Build feature config (needed before streaming dataset construction)
    feature_config = DatasetFeatureConfig.from_dataset(config.dataset.name, vocab)
    if rank == 0:
        logger.info(f"Features: {feature_config.num_sparse} sparse, "
                    f"{feature_config.num_seq} seq, {feature_config.num_dense} dense, "
                    f"total {feature_config.num_fields} fields")
        # Log sparse feature details
        sparse_names = [f.name for f in feature_config.sparse_features]
        logger.info(f"  Sparse: {sparse_names}")
        # Log seq feature details
        if feature_config.seq_features:
            seq_info = []
            for sf in feature_config.seq_features:
                if sf.shared_with:
                    seq_info.append(f"('{sf.name}', 'shared={sf.shared_with}', 'max_len={sf.max_len}')")
                else:
                    seq_info.append(f"('{sf.name}', 'vocab={sf.vocab_size}', 'max_len={sf.max_len}')")
            logger.info(f"  Seq:    [{', '.join(seq_info)}]")
        # Log dense feature details
        if feature_config.dense_features:
            logger.info(f"  Dense:  {feature_config.dense_features}")
        # Log pretrained embedding details
        if feature_config.pretrained_embeddings:
            for name, matrix in feature_config.pretrained_embeddings.items():
                logger.info(f"  Pretrained: {name} (shape={matrix.shape}, frozen + projection)")
        # Log dataset statistics (subtract 1 for padding index 0)
        dataset_stats = []
        for key in sorted(vocab.keys()):
            if key.endswith("_count") and key not in ("train_count", "test_count"):
                dataset_stats.append(f"{key}={vocab[key] - 1:,}")
        if dataset_stats:
            logger.info(f"  Dataset stats: {', '.join(dataset_stats)}")

    # Create datasets and dataloaders
    # batch_size is global (total across all GPUs), divide by world_size for per-GPU batch
    if config.training.batch_size <= 0 or config.training.batch_size % world_size:
        raise ValueError("training.batch_size must be positive and divisible by world size")
    per_gpu_bs = config.training.batch_size // world_size
    collator = CTRCollator(feature_config)

    # Stream data directly into numpy arrays — never hold all dicts in memory.
    # Pass sample counts from vocab (saved by process_data.py) to skip the
    # counting pass and cut load time in half.
    train_n = vocab.get("train_count", 0)
    test_n = vocab.get("test_count", 0)
    if rank == 0:
        if train_n > 0:
            logger.info(f"Building train dataset (streaming, n={train_n:,}) ...")
        else:
            logger.info("Building train dataset (streaming, counting...) ...")
    # Let rank zero finish writing both caches before other local ranks open them.
    if is_ddp and rank != 0:
        dist.barrier(device_ids=[local_rank])
    train_dataset = CTRDataset.from_file(data_dir / "train.pkl", feature_config, n=train_n)
    if rank == 0:
        if test_n > 0:
            logger.info(f"Building test dataset (streaming, n={test_n:,}) ...")
        else:
            logger.info("Building test dataset (streaming, counting...) ...")
    test_dataset = CTRDataset.from_file(data_dir / "test.pkl", feature_config, n=test_n)

    if is_ddp and rank == 0:
        dist.barrier(device_ids=[local_rank])
    num_workers = config.training.num_workers

    if rank == 0:
        logger.info(f"Data loaded in {time.time() - t0:.1f}s: "
                    f"train={len(train_dataset)}, test={len(test_dataset)}, "
                    f"total={len(train_dataset) + len(test_dataset)}")
        if is_ddp:
            logger.info(f"Batch size: {config.training.batch_size} global, "
                        f"{per_gpu_bs} per GPU ({world_size} GPUs)")

    if is_ddp:
        train_sampler = DistributedSampler(train_dataset, shuffle=True)
        train_loader = DataLoader(
            train_dataset,
            batch_size=per_gpu_bs,
            sampler=train_sampler,
            num_workers=num_workers,
            collate_fn=collator,
            pin_memory=device.type == "cuda",
            drop_last=True,
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=config.training.batch_size,
            shuffle=True,
            num_workers=num_workers,
            collate_fn=collator,
            pin_memory=device.type == "cuda",
            drop_last=True,
        )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config.training.test_batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collator,
        pin_memory=device.type == "cuda",
    )

    # Build model
    model = build_model(config.model.name, feature_config, config.model)
    model = model.to(device)

    # Log model architecture (rank 0 only)
    if rank == 0:
        logger.info(f"Model Architecture ({config.model.name}):")
        logger.info(str(model))

    if is_ddp:
        dist.barrier(device_ids=[local_rank])

    if is_ddp:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)

    # Train
    trainer = Trainer(model, train_loader, test_loader, config, device,
                      rank=rank, is_ddp=is_ddp, run_dir=run_dir)
    best_metrics = trainer.train()

    if rank == 0:
        logger.info("Training complete.")

    if is_ddp:
        dist.destroy_process_group()

    return best_metrics


if __name__ == "__main__":
    main()
