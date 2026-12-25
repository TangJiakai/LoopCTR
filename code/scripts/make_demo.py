"""Create small synthetic CTR records for checking the local training pipeline."""
import argparse
import pickle
from pathlib import Path

import numpy as np


def make_demo(directory: Path, dataset: str = "amazon"):
    rng = np.random.default_rng(42)
    if dataset == "amazon":
        vocab = dict(user_count=9, item_count=33, cate_count=5)
    elif dataset == "taobaoads":
        vocab = dict(non_seq_cols=["userid", "adgroup_id", "price"], dense_cols=["price"],
                     seq_cols=["btag_his", "cate_his", "brand_his"], userid_count=9,
                     adgroup_id_count=33, btag_his_count=5, cate_his_count=5, brand_his_count=33)
    elif dataset == "kuaivideo":
        visual = rng.normal(size=(33, 8)).astype(np.float32)
        visual[0] = 0
        vocab = dict(user_count=9, item_count=33, item_emb_matrix=visual)
    else:
        raise ValueError(dataset)

    def example(i):
        uid, label = i // 2 % 8 + 1, i % 2
        item = int(rng.integers(1, 33))
        hist = rng.integers(1, 33, size=i % 6).tolist()
        cats = [(v - 1) % 4 + 1 for v in hist]
        if dataset == "amazon":
            return dict(user_id=uid, label=label, target_item_id=item,
                        target_item_category=(item - 1) % 4 + 1,
                        hist_item_ids=hist, hist_categories=cats)
        if dataset == "taobaoads":
            return dict(userid=uid, label=label, adgroup_id=item, price=float(item),
                        btag_his=[1] * len(hist), cate_his=cats, brand_his=hist)
        return dict(user_id=uid, label=label, item_id=item,
                    pos_items=hist[::2], neg_items=hist[1::2])

    directory.mkdir(parents=True, exist_ok=False)
    for name, obj in (("vocab", vocab), ("train", [example(i) for i in range(32)]),
                      ("test", [example(i) for i in range(16)])):
        with (directory / f"{name}.pkl").open("xb") as file:
            pickle.dump(obj, file)
    print(f"Created synthetic {dataset} data in {directory}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="A new directory, never overwritten")
    parser.add_argument("--dataset", choices=["amazon", "taobaoads", "kuaivideo"], default="amazon")
    args = parser.parse_args()
    make_demo(args.directory, args.dataset)
