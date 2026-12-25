"""Evaluate one fixed inference depth of a trained LoopCTR checkpoint."""
import argparse
import json
import pickle
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from train import build_model
from src.data.dataset import CTRCollator, CTRDataset
from src.data.feature_config import DatasetFeatureConfig
from src.engine.evaluator import evaluate
from src.utils.config import Config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--loops", type=int, required=True, help="Inference depth, e.g. 0")
    parser.add_argument("--data-dir", type=Path, help="Override the dataset directory")
    parser.add_argument("--batch-size", type=int, help="Override evaluation batch size")
    args = parser.parse_args()

    saved = torch.load(args.checkpoint, weights_only=True, map_location="cpu", mmap=True)
    config = Config.from_dict(saved["config"])
    if not 0 <= args.loops <= config.model.loop_count:
        parser.error(f"--loops must be between 0 and {config.model.loop_count}")
    data_dir = args.data_dir or Path(config.dataset.data_dir)
    with (data_dir / "vocab.pkl").open("rb") as f:
        vocab = pickle.load(f)
    features = DatasetFeatureConfig.from_dataset(config.dataset.name, vocab)
    test_data = CTRDataset.from_file(data_dir / "test.pkl", features, n=vocab.get("test_count", 0))
    loader = DataLoader(test_data, batch_size=args.batch_size or config.training.test_batch_size,
                        collate_fn=CTRCollator(features))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(config.model.name, features, config.model)
    model.load_state_dict(saved["model_state_dict"])
    model.loop_count = args.loops
    scores = evaluate(model.to(device), loader, device,
                      use_amp=config.training.use_amp and device.type == "cuda")
    print(json.dumps(dict(dataset=config.dataset.name, epoch=saved["epoch"],
                          L=config.model.loop_count, i=args.loops, **scores), indent=2))


if __name__ == "__main__":
    main()
