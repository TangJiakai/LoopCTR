"""CPU regression checks using generated records only. Run from code/."""
import json
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

from scripts.make_demo import make_demo
from scripts.train import build_model
from src.data.dataset import CTRCollator, CTRDataset
from src.data.feature_config import DatasetFeatureConfig
from src.engine.trainer import Trainer
from src.utils.config import Config, load_config


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        torch.manual_seed(42)
        torch.set_num_threads(1)

    def fixture(self, name):
        directory = self.root / name
        make_demo(directory, name)
        with (directory / "vocab.pkl").open("rb") as f:
            fc = DatasetFeatureConfig.from_dataset(name, pickle.load(f))
        config = Config.from_dict(load_config(
            ["configs/base.yaml", f"configs/datasets/{name}.yaml", "configs/models/loopctr.yaml"],
            ["model.loop_count=3", "training.epochs=2", "training.num_workers=0"],
        ))
        model = build_model("loopctr", fc, config.model)

        def loader(split):
            data = CTRDataset.from_file(directory / f"{split}.pkl", fc)
            return DataLoader(data, batch_size=8, collate_fn=CTRCollator(fc))

        return model, config, loader("train"), loader("test")

    def test_fixed_depth_matches_all_exits(self):
        for name in ("amazon", "taobaoads", "kuaivideo"):
            with self.subTest(name=name):
                model, _, train, test = self.fixture(name)
                batch = next(iter(train))
                outputs = model(batch)
                self.assertEqual(len(outputs), 4)
                sum(x.mean() for x in outputs).backward()
                for param in model.parameters():
                    if param.grad is not None:
                        self.assertTrue(torch.isfinite(param.grad).all())
                model.eval()
                batch = next(iter(test))
                with torch.no_grad():
                    logits = model.predict_all_loops(batch)
                    for i, expected in enumerate(logits):
                        model.loop_count = i
                        with patch.object(model.loop_block, "forward", wraps=model.loop_block.forward) as loop:
                            torch.testing.assert_close(model(batch), expected)
                            self.assertEqual(loop.call_count, i)

    def test_balance_matches_valid_token_reference_at_every_router(self):
        model, config, train, _ = self.fixture("kuaivideo")
        batch = next(iter(train))
        with torch.no_grad():
            global_emb, _, groups = model.embedding(batch)
        glob = torch.ones(global_emb.shape[:2], dtype=torch.bool)
        seq = torch.cat(groups, dim=1)
        active_queries = seq.any(1, keepdim=True).expand_as(glob)
        entry = model.entry_block
        loop = model.loop_block
        exit_block = model.exit_block
        exits = model.loop_count + 1
        masks = {
            entry.attn.router: groups + [glob],
            entry.ffn_moe.router: groups + [glob],
            loop.attn.router: [torch.cat([seq, glob], dim=1)] * model.loop_count,
            loop.ffn_moe.router: [torch.cat([seq, glob], dim=1)] * model.loop_count,
            exit_block.cross_attn.v_moe.router: [seq] * exits,
            exit_block.cross_attn.o_moe.router: [active_queries] * exits,
            exit_block.ffn_moe.router: [active_queries] * exits,
        }
        calls = {router: [] for router in masks}
        for router in masks:
            handle = router.register_forward_hook(lambda r, inputs, out: calls[r].append(out))
            self.addCleanup(handle.remove)

        def reference(tokens):
            e = tokens.size(-1)
            ids = tokens.topk(config.model.top_k, dim=-1).indices.flatten()
            freq = torch.bincount(ids, minlength=e) / ids.numel()
            return e * (freq * tokens.softmax(-1).mean(0)).sum()

        for mode in ("masked", "paper"):
            for outputs in calls.values():
                outputs.clear()
            _, loss = model(batch, balance_mode=mode)
            expected = 0
            for router, outputs in calls.items():
                self.assertEqual(len(outputs), len(masks[router]))
                if mode == "paper":
                    expected += reference(outputs[-1].flatten(0, 1))
                else:
                    valid = [x[m] for x, m in zip(outputs, masks[router])]
                    expected += sum(len(x) * reference(x) for x in valid) / sum(map(len, valid))
            torch.testing.assert_close(loss, expected)
            params = [r.weight for r in masks]
            actual_grad = torch.autograd.grad(loss, params, retain_graph=True)
            torch.testing.assert_close(actual_grad, torch.autograd.grad(expected, params))

    def test_empty_histories_and_depth_changes(self):
        model, config, train, _ = self.fixture("amazon")
        batch = next(iter(train))
        batch["seq_lengths_0"].zero_()
        batch["seq_values_0"].zero_()
        config.model.long_seq_threshold = 1
        compressed = build_model("loopctr", train.dataset.fc, config.model)
        for net in (model, compressed):
            # Uniform probabilities give exactly 1 per active router. Empty
            # histories leave only global tokens in Entry and (if used) Loop.
            for name, param in net.named_parameters():
                if name.endswith("router.weight"):
                    torch.nn.init.zeros_(param)
            for depth, expected in ((3, 4.), (0, 2.)):
                net.loop_count = depth
                net.zero_grad()
                outputs, loss = net(batch, balance_mode="masked")
                torch.testing.assert_close(loss, torch.tensor(expected))
                self.assertTrue(torch.isfinite(torch.stack(outputs)).all())
                (loss + sum(x.mean() for x in outputs)).backward()
                for p in net.parameters():
                    if p.grad is not None:
                        self.assertTrue(torch.isfinite(p.grad).all())

    def test_selected_checkpoint_used_for_depth_metrics(self):
        model, config, train, test = self.fixture("amazon")
        trainer = Trainer(model, train, test, config, torch.device("cpu"), run_dir=self.root)
        # Force epoch 1 to win even if a different torch version changes the ranking.
        scores = [dict(auc=auc, gauc=0.5, ne=1., logloss=0.7) for auc in (0.8, 0.6)]
        with patch("src.engine.trainer.evaluate", side_effect=scores):
            trainer.train()
        saved = torch.load(self.root / "best.pt", map_location="cpu", weights_only=True)
        self.assertEqual(saved["epoch"], 1)
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, saved["model_state_dict"][key])
        report = json.loads((self.root / "metrics.json").read_text())
        self.assertEqual(report["epoch"], 1)
        self.assertEqual(len(report["per_step_auc"]), 4)
        self.assertEqual(sum(report["optimal_depth_dist"].values()), len(test.dataset))

    def test_count_mismatch_and_incomplete_cache(self):
        _, _, train, _ = self.fixture("amazon")
        fc = train.dataset.fc
        directory = self.root / "amazon"
        path = directory / "train.pkl"
        (directory / "train.cache" / "seq_g0_values.npy").unlink()
        rebuilt = CTRDataset.from_file(path, fc)
        self.assertEqual(rebuilt[3]["seq_values_0"].tolist(), train.dataset[3]["seq_values_0"].tolist())
        for count in (31, 33):
            with self.assertRaises(ValueError):
                CTRDataset.from_file(path, fc, n=count)


if __name__ == "__main__":
    unittest.main()
