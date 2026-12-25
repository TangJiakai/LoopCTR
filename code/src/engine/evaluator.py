from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.amp import autocast
from torch.utils.data import DataLoader

from src.utils.metrics import compute_auc, compute_gauc, compute_logloss, compute_ne

logger = logging.getLogger("src.engine.trainer.evaluator")


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    use_amp: bool = False,
) -> Dict[str, float]:
    """Evaluate model on a dataloader. Returns dict with auc, gauc, ne, logloss."""
    model.eval()
    all_preds = []
    all_labels = []
    all_user_ids = []

    for batch in dataloader:
        batch_dev = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        with autocast(device.type, enabled=use_amp):
            logits = model(batch_dev)
        preds = torch.sigmoid(logits).cpu().numpy()
        labels = batch["labels"].numpy()
        user_ids = batch["user_ids"].numpy()

        all_preds.append(preds)
        all_labels.append(labels)
        all_user_ids.append(user_ids)

    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    all_user_ids = np.concatenate(all_user_ids)

    metrics = {
        "auc": compute_auc(all_labels, all_preds),
        "gauc": compute_gauc(all_labels, all_preds, all_user_ids),
        "logloss": compute_logloss(all_labels, all_preds),
        "ne": compute_ne(all_labels, all_preds),
    }
    return metrics


@torch.no_grad()
def evaluate_oracle(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    use_amp: bool = False,
) -> Dict[str, object]:
    """Oracle analysis: find per-sample optimal loop depth.

    Runs predict_all_loops (step 0..T), computes per-sample logloss at each depth,
    picks the depth with lowest logloss per sample, and reports:
      - per_step_auc/ne: global metrics at each step
      - oracle_metrics: metrics using per-sample best step predictions
      - optimal_depth_dist: histogram of optimal depths across samples
    """
    model.eval()
    if not hasattr(model, "predict_all_loops"):
        raise AttributeError("Model does not support predict_all_loops")

    # Collect all predictions per step
    all_preds_per_step: Optional[List[list]] = None
    all_labels: List[np.ndarray] = []
    all_user_ids: List[np.ndarray] = []

    for batch in dataloader:
        batch_dev = {
            k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }
        with autocast(device.type, enabled=use_amp):
            logits_list = model.predict_all_loops(batch_dev)

        if all_preds_per_step is None:
            all_preds_per_step = [[] for _ in range(len(logits_list))]

        for t, logits in enumerate(logits_list):
            all_preds_per_step[t].append(torch.sigmoid(logits).cpu().numpy())

        all_labels.append(batch["labels"].numpy())
        all_user_ids.append(batch["user_ids"].numpy())

    labels = np.concatenate(all_labels)
    user_ids = np.concatenate(all_user_ids)
    num_steps = len(all_preds_per_step)
    preds_per_step = [np.concatenate(p) for p in all_preds_per_step]
    N = len(labels)

    # --- Per-step global metrics ---
    per_step_auc = []
    per_step_gauc = []
    per_step_ne = []
    for t in range(num_steps):
        per_step_auc.append(compute_auc(labels, preds_per_step[t]))
        per_step_gauc.append(compute_gauc(labels, preds_per_step[t], user_ids))
        per_step_ne.append(compute_ne(labels, preds_per_step[t]))

    # --- Per-sample optimal depth ---
    eps = 1e-7
    # Stack preds: (N, T)
    all_preds = np.stack(preds_per_step, axis=1)
    p_clip = np.clip(all_preds, eps, 1 - eps)
    ll_per_sample = -(
        labels[:, None] * np.log(p_clip)
        + (1 - labels[:, None]) * np.log(1 - p_clip)
    )  # (N, T)
    best_steps = ll_per_sample.argmin(axis=1)  # (N,)

    # Oracle predictions: pick each sample's best-step prediction
    oracle_preds = all_preds[np.arange(N), best_steps]

    oracle_metrics = {
        "auc": compute_auc(labels, oracle_preds),
        "gauc": compute_gauc(labels, oracle_preds, user_ids),
        "ne": compute_ne(labels, oracle_preds),
        "logloss": compute_logloss(labels, oracle_preds),
    }

    # Depth distribution
    optimal_depth_counts = {}
    for t in range(num_steps):
        optimal_depth_counts[t] = int((best_steps == t).sum())

    # Log summary
    logger.info("=== Oracle Loop Depth Analysis ===")
    for t in range(num_steps):
        logger.info(f"  Step {t}: AUC={per_step_auc[t]:.4f}  GAUC={per_step_gauc[t]:.4f}  NE={per_step_ne[t]:.4f}")
    logger.info(
        f"  Oracle (per-sample best): "
        f"AUC={oracle_metrics['auc']:.4f}  GAUC={oracle_metrics['gauc']:.4f}  "
        f"NE={oracle_metrics['ne']:.4f}  LogLoss={oracle_metrics['logloss']:.4f}"
    )
    logger.info(f"  Optimal depth distribution ({N:,} samples):")
    for t in range(num_steps):
        count = optimal_depth_counts.get(t, 0)
        pct = count / N * 100
        logger.info(f"    Step {t}: {count:,} samples ({pct:.1f}%)")

    return {
        "per_step_auc": per_step_auc,
        "per_step_gauc": per_step_gauc,
        "per_step_ne": per_step_ne,
        "oracle_metrics": oracle_metrics,
        "optimal_depth_dist": optimal_depth_counts,
    }
