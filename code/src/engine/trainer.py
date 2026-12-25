from __future__ import annotations

import math
import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from src.engine.evaluator import evaluate, evaluate_oracle
from src.utils.config import Config
from src.utils.logging import setup_logger

logger = setup_logger(__name__)


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    tc,  # TrainingConfig
    total_steps: int,
):
    """Build a LR scheduler from PyTorch builtins.

    Supported: 'cosine', 'linear', 'step', 'reduce_on_plateau', 'none'.
    All step-based options support linear warmup via SequentialLR.

    Returns:
        (scheduler, is_epoch_level): is_epoch_level is True for step/reduce_on_plateau
            (should call .step() per epoch), False for cosine/linear (per step).
    """
    name = tc.lr_scheduler
    warmup_steps = tc.warmup_steps

    if name is None or name == "none":
        return None, False

    post_warmup_steps = max(total_steps - warmup_steps, 1)

    # reduce_on_plateau is special: epoch-level, no SequentialLR support
    if name == "reduce_on_plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max" if tc.early_stopping_metric in ("auc", "gauc") else "min",
            factor=tc.rop_factor,
            patience=tc.rop_patience,
            min_lr=tc.rop_min_lr,
        )
        return scheduler, True

    # Step-level schedulers
    if name == "cosine":
        main = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=post_warmup_steps, eta_min=tc.eta_min,
        )
    elif name == "linear":
        main = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=tc.linear_start_factor,
            end_factor=tc.linear_end_factor,
            total_iters=post_warmup_steps,
        )
    elif name == "step":
        main = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=tc.step_size, gamma=tc.gamma,
        )
    else:
        raise ValueError(
            f"Unknown lr_scheduler: '{name}'. "
            f"Supported: cosine, linear, step, reduce_on_plateau, none"
        )

    if warmup_steps > 0:
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=tc.warmup_start_factor,
            end_factor=tc.warmup_end_factor,
            total_iters=warmup_steps,
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup, main], milestones=[warmup_steps],
        )
    else:
        scheduler = main

    return scheduler, False


class Trainer:
    """Training loop with AMP, gradient clipping, early stopping, and optional WandB."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        eval_loader: DataLoader,
        config: Config,
        device: torch.device,
        rank: int = 0,
        is_ddp: bool = False,
        run_dir: Optional[Path] = None,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.eval_loader = eval_loader
        self.config = config
        self.device = device
        self.rank = rank
        self.is_ddp = is_ddp

        # Optimizer with separate weight decay for embedding vs net
        tc = config.training
        param_groups = self._build_param_groups(model.module if is_ddp else model, tc)
        if tc.optimizer == "adam":
            self.optimizer = torch.optim.Adam(param_groups, lr=tc.lr)
        elif tc.optimizer == "adamw":
            self.optimizer = torch.optim.AdamW(param_groups, lr=tc.lr)
        else:
            raise ValueError(f"Unknown optimizer: {tc.optimizer}")

        if rank == 0:
            emb_n = sum(p.numel() for p in param_groups[0]["params"])
            net_n = sum(p.numel() for p in param_groups[1]["params"])
            logger.info(
                f"Optimizer: {tc.optimizer} | "
                f"Embedding params: {emb_n:,} (wd={param_groups[0]['weight_decay']}) | "
                f"Net params: {net_n:,} (wd={param_groups[1]['weight_decay']})"
            )

        # Scheduler
        total_steps = len(train_loader) * tc.epochs
        self.scheduler, self.scheduler_epoch_level = build_scheduler(
            self.optimizer, tc, total_steps
        )

        # AMP
        self.use_amp = tc.use_amp and device.type == "cuda"
        self.scaler = GradScaler("cuda", enabled=self.use_amp)

        # Loss
        self.criterion = nn.BCEWithLogitsLoss()

        # Early stopping state
        self.best_metric = -float("inf")
        self.patience_counter = 0

        # Checkpoint dir (rank 0 only — only rank 0 saves checkpoints)
        if self.rank == 0:
            if run_dir is not None:
                self.checkpoint_dir = Path(run_dir)
            else:
                self.checkpoint_dir = Path(config.checkpoint_dir) / f"{config.model.name}_{config.dataset.name}"
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        else:
            self.checkpoint_dir = None

        # WandB (rank 0 only)
        self.wandb_run = None
        if config.wandb_enabled and self.rank == 0:
            from src.utils.logging import init_wandb
            self.wandb_run = init_wandb(
                config.to_dict(),
                project=config.wandb_project,
                name=f"{config.model.name}_{config.dataset.name}",
            )

    @staticmethod
    def _build_param_groups(model: nn.Module, tc) -> list:
        """Split parameters into embedding and net groups with separate weight decay."""
        emb_wd = tc.embedding_weight_decay if tc.embedding_weight_decay is not None else tc.weight_decay
        net_wd = tc.weight_decay

        emb_params = []
        net_params = []
        emb_param_ids = set()

        # Collect embedding parameters (the 'embedding' sub-module)
        if hasattr(model, "embedding"):
            for p in model.embedding.parameters():
                if p.requires_grad:
                    emb_params.append(p)
                    emb_param_ids.add(id(p))

        # Everything else goes to net group
        for p in model.parameters():
            if p.requires_grad and id(p) not in emb_param_ids:
                net_params.append(p)

        return [
            {"params": emb_params, "weight_decay": emb_wd},
            {"params": net_params, "weight_decay": net_wd},
        ]

    def train(self) -> Dict[str, Any]:
        """Run full training loop. Returns best test metrics."""
        tc = self.config.training
        if tc.early_stopping_metric not in ("auc", "gauc", "ne", "logloss"):
            raise ValueError(f"Unknown early stopping metric: {tc.early_stopping_metric}")
        if tc.epochs < 1 or len(self.train_loader) == 0:
            raise ValueError("Training requires at least one epoch and one full batch. Check training.batch_size.")
        best_test_metrics = {}
        # Per-loop-depth loss at every training step (for multi-exit models)
        # Each entry: {"global_step": int, "epoch": int, "losses": [loss_step0, ...]}
        self._per_loop_loss_history: list[dict] = []

        for epoch in range(1, tc.epochs + 1):
            # Set epoch for DistributedSampler
            if self.is_ddp and hasattr(self.train_loader.sampler, "set_epoch"):
                self.train_loader.sampler.set_epoch(epoch)

            train_loss = self._train_epoch(epoch)

            # Evaluation, logging, and checkpointing on rank 0 only
            if self.rank == 0:
                eval_model = self.model.module if self.is_ddp else self.model
                eval_metrics = evaluate(eval_model, self.eval_loader, self.device, use_amp=self.use_amp)

                logger.info(
                    f"Epoch {epoch}/{tc.epochs} | "
                    f"Train Loss: {train_loss:.4f} | "
                    f"Test AUC: {eval_metrics['auc']:.4f} GAUC: {eval_metrics['gauc']:.4f} "
                    f"NE: {eval_metrics['ne']:.4f} LogLoss: {eval_metrics['logloss']:.4f}"
                )

                # WandB logging
                if self.wandb_run is not None:
                    import wandb
                    wandb.log({
                        "epoch": epoch,
                        "train/loss": train_loss,
                        **{f"test/{k}": v for k, v in eval_metrics.items()},
                    })

                # Early stopping check
                current_metric = eval_metrics.get(tc.early_stopping_metric, eval_metrics["auc"])
                # For logloss and NE, lower is better
                if tc.early_stopping_metric in ("logloss", "ne"):
                    current_metric = -current_metric

                if current_metric > self.best_metric:
                    self.best_metric = current_metric
                    self.patience_counter = 0
                    best_test_metrics = dict(eval_metrics, epoch=epoch)
                    self._save_checkpoint(epoch, eval_metrics)
                    logger.info(f"  -> New best model saved ({tc.early_stopping_metric}: {eval_metrics.get(tc.early_stopping_metric, eval_metrics['auc']):.4f})")
                else:
                    self.patience_counter += 1

                should_stop = self.patience_counter >= tc.early_stopping_patience
            else:
                should_stop = False

            # All ranks must apply the same epoch-level scheduler update.
            if self.scheduler is not None and self.scheduler_epoch_level:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    metric = eval_metrics[tc.early_stopping_metric] if self.rank == 0 else 0.
                    if self.is_ddp:
                        value = torch.tensor(metric, dtype=torch.float64, device=self.device)
                        dist.broadcast(value, src=0)
                        metric = value.item()
                    self.scheduler.step(metric)
                else:
                    self.scheduler.step()

            # Synchronize early stopping across all ranks
            if self.is_ddp:
                stop_tensor = torch.tensor([1 if should_stop else 0],
                                           device=self.device)
                dist.broadcast(stop_tensor, src=0)
                should_stop = stop_tensor.item() == 1
                dist.barrier(device_ids=[self.device.index])

            if should_stop:
                if self.rank == 0:
                    logger.info(f"Early stopping at epoch {epoch}")
                break

        # Log final best (rank 0 only)
        if self.rank == 0 and best_test_metrics:
            logger.info(
                f"Best Test Metrics: AUC={best_test_metrics['auc']:.4f} "
                f"GAUC={best_test_metrics['gauc']:.4f} "
                f"NE={best_test_metrics['ne']:.4f} "
                f"LogLoss={best_test_metrics['logloss']:.4f}"
            )

        # Compare every depth on the checkpoint selected by the final exit.
        if self.rank == 0 and best_test_metrics:
            eval_model = self.model.module if self.is_ddp else self.model
            if hasattr(eval_model, "predict_all_loops"):
                if best_test_metrics["epoch"] != epoch:
                    saved = torch.load(self.checkpoint_dir / "best.pt", map_location="cpu",
                                       weights_only=True, mmap=True)
                    eval_model.load_state_dict(saved["model_state_dict"])
                    del saved
                logger.info("Evaluating all depths at epoch %d", best_test_metrics["epoch"])
                best_test_metrics.update(evaluate_oracle(
                    eval_model, self.eval_loader, self.device, use_amp=self.use_amp,
                ))
            with (self.checkpoint_dir / "metrics.json").open("w") as f:
                json.dump(best_test_metrics, f, indent=2, allow_nan=False)

        # Save per-loop-depth loss history to JSON for plotting
        if self.rank == 0 and self._per_loop_loss_history:
            history_path = self.checkpoint_dir / "per_loop_loss.json"
            with open(history_path, "w") as f:
                json.dump(self._per_loop_loss_history, f)
            logger.info(f"Per-loop-depth loss history saved to {history_path}")

        if self.wandb_run is not None:
            import wandb
            wandb.finish()

        return best_test_metrics

    def _train_epoch(self, epoch: int) -> float:
        """Train for one epoch. Returns average loss."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        tc = self.config.training
        bal_coeff = self.config.model.moe_balance_coeff
        log_interval = self.config.log_every_n_steps
        t0 = time.time()

        # --- Hook to capture loop_block hidden states for repr diagnostics ---
        # Captures only global tokens (last G positions), same as what enters
        # _exit_and_predict: H.sum(streams)[:, -G:, :].reshape(B, G*d)
        _loop_hiddens: list[torch.Tensor] = []

        raw_model = self.model.module if self.is_ddp else self.model
        _hook_handle = None
        if hasattr(raw_model, 'loop_block') and hasattr(self, '_per_loop_loss_history'):
            _fc = raw_model.embedding.fc
            _G = len(_fc.sparse_features) + len(_fc.dense_features) + len(_fc.multihot_features)

            def _capture_loop_hidden(module, inp, out):
                with torch.no_grad():
                    # out: (B, L, n, d) → collapse streams → global tokens → flatten
                    x = out.sum(dim=-2)                  # (B, L, d)
                    flat = x[:, -_G:, :].reshape(x.size(0), -1)  # (B, G*d)
                    if len(_loop_hiddens) == 0:
                        x_in = inp[0].sum(dim=-2)
                        _loop_hiddens.append(x_in[:, -_G:, :].reshape(x_in.size(0), -1).detach())
                    _loop_hiddens.append(flat.detach())

            _hook_handle = raw_model.loop_block.register_forward_hook(_capture_loop_hidden)

        for step, batch in enumerate(self.train_loader, 1):
            _loop_hiddens.clear()
            batch_dev = {
                k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }

            with autocast(self.device.type, enabled=self.use_amp):
                if bal_coeff > 0:
                    output, aux_loss = self.model(
                        batch_dev, balance_mode=self.config.model.moe_balance_mode,
                    )
                else:
                    output = self.model(batch_dev)
                labels = batch_dev["labels"]
                if isinstance(output, list):
                    # Multi-exit loss
                    loss_type = getattr(self.config.model, 'loop_loss_type', 'sum')
                    if loss_type == "last":
                        loss = self.criterion(output[-1], labels)
                    else:
                        loss = sum(self.criterion(lg, labels) for lg in output) / len(output)
                else:
                    loss = self.criterion(output, labels)

                # Record training loss history for all models
                if hasattr(self, '_per_loop_loss_history'):
                    with torch.no_grad():
                        gs = (epoch - 1) * len(self.train_loader) + step
                        if isinstance(output, list):
                            # Multi-exit: per-loop losses
                            record = {
                                "global_step": gs, "epoch": epoch,
                                "losses": [
                                    F.binary_cross_entropy_with_logits(lg, labels).item()
                                    for lg in output
                                ],
                            }
                            # Repr diagnostics from hook-captured hidden states
                            if len(_loop_hiddens) > 1:
                                cos_sims = []
                                l2_rels = []
                                for t in range(1, len(_loop_hiddens)):
                                    h_t = _loop_hiddens[t]
                                    h_tm1 = _loop_hiddens[t - 1]
                                    cos = F.cosine_similarity(h_t, h_tm1, dim=-1).mean().item()
                                    diff_norm = (h_t - h_tm1).norm(dim=-1)
                                    base_norm = h_tm1.norm(dim=-1).clamp(min=1e-8)
                                    rel = (diff_norm / base_norm).mean().item()
                                    cos_sims.append(cos)
                                    l2_rels.append(rel)
                                record["cos_sim"] = cos_sims
                                record["l2_rel"] = l2_rels
                        else:
                            # Single-exit: just one loss value
                            record = {
                                "global_step": gs, "epoch": epoch,
                                "losses": [loss.item()],
                            }
                        self._per_loop_loss_history.append(record)

                # MoE load balancing auxiliary loss
                if bal_coeff > 0:
                    loss = loss + bal_coeff * aux_loss

            self.optimizer.zero_grad()
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            if tc.clip_grad_norm:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), tc.max_grad_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            if self.scheduler is not None and not self.scheduler_epoch_level:
                self.scheduler.step()

            loss_val = loss.item()
            if math.isnan(loss_val) or math.isinf(loss_val):
                raise RuntimeError(
                    f"Training diverged: loss is {loss_val} at epoch {epoch} step {step}. "
                    f"Consider reducing the learning rate or checking model numerics."
                )

            total_loss += loss_val
            num_batches += 1

            if self.rank == 0 and step % log_interval == 0:
                elapsed = time.time() - t0
                avg_loss = total_loss / num_batches
                lr = self.optimizer.param_groups[0]["lr"]
                logger.info(
                    f"  Epoch {epoch} Step {step}/{len(self.train_loader)} | "
                    f"Loss: {avg_loss:.4f} | LR: {lr:.2e} | "
                    f"Time: {elapsed:.1f}s"
                )

        # Clean up hook
        if _hook_handle is not None:
            _hook_handle.remove()

        return total_loss / max(num_batches, 1)

    def _save_checkpoint(
        self,
        epoch: int,
        eval_metrics: Dict[str, float],
    ) -> None:
        """Save model checkpoint. Only called on rank 0."""
        path = self.checkpoint_dir / "best.pt"
        model_to_save = self.model.module if self.is_ddp else self.model
        torch.save(
            {
                "model_state_dict": model_to_save.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "epoch": epoch,
                "config": self.config.to_dict(),
                "metrics": eval_metrics,
            },
            path,
        )
