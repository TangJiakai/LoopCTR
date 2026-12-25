from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ruamel.yaml import YAML


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base. Override values take precedence."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _apply_overrides(cfg: dict, overrides: List[str]) -> dict:
    """Apply dot-separated CLI overrides like 'model.d_model=128'."""
    for override in overrides:
        if "=" not in override:
            continue
        key_path, value_str = override.split("=", 1)
        keys = key_path.split(".")
        d = cfg
        for k in keys[:-1]:
            if k not in d:
                d[k] = {}
            d = d[k]
        # Try to parse the value as int, float, bool, or keep as string
        d[keys[-1]] = _parse_value(value_str)
    return cfg


def _parse_value(s: str) -> Any:
    """Parse a string value to appropriate Python type."""
    if s.lower() == "true":
        return True
    if s.lower() == "false":
        return False
    if s.lower() == "none":
        return None
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        pass
    # Handle lists like [1,2,3]
    if s.startswith("[") and s.endswith("]"):
        items = s[1:-1].split(",")
        return [_parse_value(item.strip()) for item in items if item.strip()]
    # Handle dicts like {key1:val1,key2:val2}
    if s.startswith("{") and s.endswith("}"):
        inner = s[1:-1].strip()
        if not inner:
            return {}
        result = {}
        for pair in inner.split(","):
            pair = pair.strip()
            if ":" not in pair:
                continue
            k, v = pair.split(":", 1)
            result[k.strip()] = _parse_value(v.strip())
        return result
    return s


def load_yaml(path: str) -> dict:
    """Load a single YAML file and return as dict."""
    yaml = YAML(typ='safe')  # Save plain Python values in checkpoints.
    with open(path, "r") as f:
        data = yaml.load(f)
    return data if data is not None else {}


def load_config(config_paths: List[str], overrides: Optional[List[str]] = None) -> dict:
    """Load and merge multiple YAML config files, then apply CLI overrides.

    Merge order: configs are merged left to right, later files override earlier ones.
    CLI overrides are applied last.
    """
    merged = {}
    for path in config_paths:
        cfg = load_yaml(path)
        merged = _deep_merge(merged, cfg)
    if overrides:
        merged = _apply_overrides(merged, overrides)
    return merged


@dataclass
class TrainingConfig:
    epochs: int = 50
    batch_size: int = 4096
    test_batch_size: int = 32768
    optimizer: str = "adam"
    lr: float = 1e-3
    weight_decay: float = 1e-5
    embedding_weight_decay: Optional[float] = None  # if set, use separate weight decay for embedding
    # LR scheduler: cosine, linear, step, reduce_on_plateau, none
    lr_scheduler: str = "cosine"
    warmup_steps: int = 1000
    warmup_start_factor: float = 1e-8
    warmup_end_factor: float = 1.0
    # cosine
    eta_min: float = 0.0
    # linear
    linear_start_factor: float = 1.0
    linear_end_factor: float = 0.0
    # step
    step_size: int = 10
    gamma: float = 0.1
    # reduce_on_plateau
    rop_factor: float = 0.1
    rop_patience: int = 3
    rop_min_lr: float = 1e-6
    # general
    clip_grad_norm: bool = False
    max_grad_norm: float = 1.0
    early_stopping_patience: int = 5
    early_stopping_metric: str = "auc"
    num_workers: int = 8
    use_amp: bool = False

    @classmethod
    def from_dict(cls, d: dict) -> TrainingConfig:
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in d.items() if k in valid_keys})


@dataclass
class DatasetConfig:
    name: str = ""
    data_dir: str = ""
    user_id_field: str = "user_id"

    @classmethod
    def from_dict(cls, d: dict) -> DatasetConfig:
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in d.items() if k in valid_keys})


@dataclass
class ModelConfig:
    name: str = "loopctr"
    embed_dim: int = 64
    dropout: float = 0.1
    # LoopCTR specific
    n_heads: int = 4
    d_ff: int = 256
    d_attn: int = 64
    num_experts: int = 4
    top_k: int = 2
    loop_count: int = 2
    n_streams: int = 2
    long_seq_threshold: int = 200
    qformer_num_queries: int = 16
    qformer_n_heads: int = 4
    qformer_num_layers: int = 1
    head_hidden_dims: List[int] = field(default_factory=lambda: [128, 64])
    # MoE load balancing
    moe_balance_coeff: float = 0.01
    moe_balance_mode: str = "masked"
    # Multi-exit loss type: "sum" (uniform all steps) or "last" (final step only)
    loop_loss_type: str = "sum"

    @classmethod
    def from_dict(cls, d: dict) -> ModelConfig:
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {}
        for k, v in d.items():
            if k in valid_keys:
                filtered[k] = v
        return cls(**filtered)


@dataclass
class Config:
    seed: int = 42
    deterministic: bool = True
    training: TrainingConfig = field(default_factory=TrainingConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    wandb_project: str = "loopctr"
    wandb_enabled: bool = False
    checkpoint_dir: str = "outputs/"
    log_every_n_steps: int = 100

    @classmethod
    def from_dict(cls, d: dict) -> Config:
        training = TrainingConfig.from_dict(d.get("training", {}))
        dataset = DatasetConfig.from_dict(d.get("dataset", {}))
        model = ModelConfig.from_dict(d.get("model", {}))
        obj = cls(
            seed=d.get("seed", 42),
            deterministic=d.get("deterministic", True),
            training=training,
            dataset=dataset,
            model=model,
            wandb_project=d.get("wandb_project", "loopctr"),
            wandb_enabled=d.get("wandb_enabled", False),
            checkpoint_dir=d.get("checkpoint_dir", "outputs/"),
            log_every_n_steps=d.get("log_every_n_steps", 100),
        )
        obj._raw_dict = copy.deepcopy(d)
        return obj

    def to_dict(self) -> Dict[str, Any]:
        """Return the raw config dict (only keys explicitly set in YAML/CLI)."""
        if hasattr(self, "_raw_dict"):
            return self._raw_dict
        from dataclasses import asdict
        return asdict(self)
