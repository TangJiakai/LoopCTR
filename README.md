# 「ICLR '27」LoopCTR: Unlocking the Loop Scaling Power for Click-Through Rate Prediction



Jiakai Tang, Runfeng Zhang, Weiqiu Wang, Yifei Liu, Chuan Wang, Xu Chen, Yeqiu Yang, Jian Wu, and Yuning Jiang

[Quick start](#quick-start) | [Public datasets](#public-datasets) | [Paper settings](#paper-settings) | [Evaluation](#evaluation) | [Citation](#citation)

**Train with three loops. Predict with zero.** LoopCTR reuses one Transformer block during training and supervises the prediction at every depth, including depth zero. At inference, the same checkpoint can skip the shared block and predict directly from the Entry and Exit blocks.

```text
Features → Entry → h₀ → Loop → h₁ → Loop → h₂ → Loop → h₃
                   ↓           ↓           ↓           ↓
                 Exit        Exit        Exit        Exit
                   ↓           ↓           ↓           ↓
                  p₀          p₁          p₂          p₃
```

All four predictions use the same Exit head in [LoopCTR](code/src/models/loopctr.py). The Entry block projects heterogeneous features and processes each history group separately. Asymmetric attention lets global tokens read the histories while keeping history tokens independent of global tokens. Within the shared block, Hyper-Connected Residuals (HCR) mix two residual streams using input-dependent coefficients. Mixture-of-Experts routing selects the top two of four experts.

## Quick start

Use Python 3.10+ and PyTorch 2.4+. The small example runs on CPU. Start at the repository root in a Bash shell.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cd code
```

Create a temporary Amazon-shaped dataset, train for one epoch, and compare two inference depths on the same weights. The synthetic records only check the pipeline.

```bash
demo=$(mktemp -d)
python scripts/make_demo.py "$demo/data"
CUDA_VISIBLE_DEVICES=-1 bash scripts/run.sh amazon loopctr \
  dataset.data_dir="$demo/data" checkpoint_dir="$demo/runs" \
  model.loop_count=3 training.batch_size=8 training.test_batch_size=8 training.num_workers=0

checkpoint=$(find "$demo/runs" -name best.pt -print -quit)
CUDA_VISIBLE_DEVICES=-1 python scripts/evaluate.py "$checkpoint" --loops 0
CUDA_VISIBLE_DEVICES=-1 python scripts/evaluate.py "$checkpoint" --loops 3
```

The two JSON outputs should report the same `epoch` and `L=3`, with `i=0` and `i=3`. Training with `model.loop_count=0` is a separate baseline that never trains the shared block.

## Public datasets

This release contains the LoopCTR model, training and evaluation code, and input schemas for Amazon Electronics, TaobaoAds, and KuaiVideo. Supply preprocessed data for benchmark runs. The release excludes raw-data conversion scripts, paper checkpoints, baseline implementations, and the proprietary InHouse dataset.

From `code/`, the default path is `../dataset/<name>/`. Override it with `dataset.data_dir=/path/to/split_directory`.

```text
dataset/amazon/
├── vocab.pkl
├── train.pkl
└── test.pkl
```

Use trusted pickle files only. Each split contains a list of dictionaries or consecutive pickled batches of such lists. Each record has a binary `label`. Reserve ID 0 for padding and include that row in each vocabulary size. Supply histories as unpadded lists in the desired order. The loader keeps the first positions up to the length limit. Align fields from the same history position by position.

| Dataset | Record fields besides label | Required entries in vocab.pkl |
| --- | --- | --- |
| `amazon` | `user_id`, `target_item_id`, `target_item_category`, `hist_item_ids`, `hist_categories` | `user_count`, `item_count`, `cate_count`. Histories share the item and category vocabularies and keep up to 100 events. |
| `taobaoads` | `userid` and the fields listed in the vocabulary, including the aligned `btag_his`, `cate_his`, `brand_his` histories | `non_seq_cols`, `seq_cols`, and a `<field>_count` for each categorical field. Use `dense_cols=["price"]` for price and `max_seq_len=50`. |
| `kuaivideo` | `user_id`, `item_id`, `pos_items`, `neg_items` | `user_count`, `item_count`, and a NumPy `item_emb_matrix` with one row per item ID including padding. Positive and negative histories each keep up to 100 events. |

Optional `train_count` and `test_count` entries give the exact row counts. Omit them to let the loader count records. The first load builds NumPy caches beside the split files. See [feature definitions](code/src/data/feature_config.py) and [example records](code/scripts/make_demo.py).

## Paper settings

In LoopCTR(**i**/**L**), **L** is the number of training loops and **i** is the inference depth. The generic YAML defaults to two loops and one epoch. The commands below apply the dataset-specific overrides for the paper's three-loop runs. Run them from `code/` with your prepared data.

```bash
bash scripts/run.sh amazon loopctr model.loop_count=3 model.moe_balance_mode=paper \
  training.epochs=100 training.test_batch_size=2048

bash scripts/run.sh taobaoads loopctr model.loop_count=3 model.d_attn=64 \
  model.moe_balance_mode=paper

bash scripts/run.sh kuaivideo loopctr model.loop_count=3 \
  training.weight_decay=0.0005 model.moe_balance_coeff=0.0
```

The public runs use seed 42, AdamW, a learning rate of 0.001, and a global batch size of 2,048. Amazon uses an epoch cap of 100 with early stopping after two epochs without improvement. The original run selected epoch 2. TaobaoAds and KuaiVideo each train for one epoch.

The launcher merges [base settings](code/configs/base.yaml), the [dataset configuration](code/configs/datasets), the [model configuration](code/configs/models/loopctr.yaml), then command-line overrides. It uses `torchrun` when multiple devices are visible. For a single accelerator, prefix the command with `CUDA_VISIBLE_DEVICES=0`. Reduce `training.test_batch_size` if evaluation exceeds available memory.

### MoE load balancing

For new runs, the default `model.moe_balance_mode=masked` excludes padding from both the top-k assignment counts and the mean router probabilities. Each router contributes the average of its per-call losses weighted by valid token count. This includes all Entry groups, loop iterations and prediction depths. Examples that bypass Exit contribute no Exit assignments. The trainer sums the router contributions and applies `model.moe_balance_coeff` once.

The Amazon and TaobaoAds commands above use `model.moe_balance_mode=paper` to reproduce the original objective, which counted padding and used each router's last call. The reported scores come from those original runs. Omit this override to train with the corrected objective. KuaiVideo disables the auxiliary loss with `model.moe_balance_coeff=0.0`. Neither mode changes the checkpoint format or requires a flag at inference.

### Reported results

AUC values from Table 2 of the paper. Each row uses one checkpoint at two fixed inference depths.

| Dataset | LoopCTR(0/3) | LoopCTR(3/3) |
| --- | ---: | ---: |
| Amazon | 0.8715 | 0.8726 |
| TaobaoAds | 0.6439 | 0.6436 |
| KuaiVideo | 0.7448 | 0.7448 |

## Evaluation

The original [training workflow](code/src/engine/trainer.py) selects `best.pt` by **test AUC at the final exit** after each epoch. This uses the test split for model selection, so the scores can be optimistic. For a fresh held-out evaluation, supply a validation split as `test.pkl` during training, then run `scripts/evaluate.py` with `--data-dir` pointing to a separate directory containing the untouched test split and the same vocabulary.

Each run writes to `code/outputs/<run>/` by default.

| File | Contents |
| --- | --- |
| `best.pt` | Selected epoch, model and optimizer states, configuration, and final-exit metrics |
| `metrics.json` | Selected checkpoint's AUC, GAUC, NE, log loss, per-depth results, and Oracle diagnostics |
| `per_loop_loss.json` | Training losses by step and depth |
| `train.log` | Run configuration, epoch metrics, and checkpoint selection |

Use `python scripts/evaluate.py "$checkpoint" --loops 0` for the zero-loop path. The evaluator accepts depths from 0 through **L**. After training, the [post-hoc Oracle](code/src/engine/evaluator.py) uses the true label to choose the lowest-loss exit per example over that same range. It measures potential headroom. A deployed predictor cannot use this choice.

[GAUC](code/src/utils/metrics.py) weights each eligible user's AUC by impression count and skips users with only one label class. NE divides mean binary log loss by the entropy of the empirical click rate. Higher AUC and GAUC and lower NE indicate better predictions.

The reference PyTorch implementation evaluates all experts before gathering the top two outputs. The paper's active matrix FLOPs assume sparse dispatch. For timing comparisons, record the execution path, batch size, and input lengths.

To run the CPU checks from `code/`, use `python -m unittest discover -s tests`. They cover all three input schemas, checkpoint selection, and zero-loop inference.

## Citation

```bibtex
@inproceedings{tang2027loopctr,
  title     = {{LoopCTR}: Unlocking the Loop Scaling Power for Click-Through Rate Prediction},
  author    = {Tang, Jiakai and Zhang, Runfeng and Wang, Weiqiu and Liu, Yifei and
               Wang, Chuan and Chen, Xu and Yang, Yeqiu and Wu, Jian and Jiang, Yuning},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```

This project is for research purposes.
