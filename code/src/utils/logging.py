import logging
import sys
from typing import Any, Dict, Optional


def setup_logger(name: str = "loopctr", level: int = logging.INFO) -> logging.Logger:
    """Set up a console logger with a standard format."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(level)
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(level)
    fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(fmt)
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def init_wandb(
    config: Dict[str, Any],
    project: str = "loopctr",
    name: Optional[str] = None,
    enabled: bool = True,
) -> Optional[Any]:
    """Initialize Weights & Biases run. Returns the run object or None."""
    if not enabled:
        return None
    try:
        import wandb
        run = wandb.init(project=project, name=name, config=config)
        return run
    except Exception as e:
        logger = setup_logger()
        logger.warning(f"Failed to init wandb: {e}. Continuing without wandb.")
        return None
