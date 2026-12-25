#!/bin/bash
# Usage:
#   bash scripts/run.sh <dataset> <model> [overrides...]
#
# Examples (Multi-GPU):
#   bash scripts/run.sh amazon loopctr
#   bash scripts/run.sh taobaoads loopctr training.epochs=10 training.lr=5e-4
#   bash scripts/run.sh kuaivideo loopctr training.batch_size=2048
# Examples (Single GPU):
#   CUDA_VISIBLE_DEVICES=0 bash scripts/run.sh amazon loopctr
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CODE_DIR="$(dirname "$SCRIPT_DIR")"

cd "$CODE_DIR"

DATASET="${1:?Usage: bash scripts/run.sh <dataset> <model> [overrides...]}"
MODEL="${2:?Usage: bash scripts/run.sh <dataset> <model> [overrides...]}"
shift 2

# Resolve model config path
if [ -f "configs/models/${MODEL}.yaml" ]; then
    MODEL_CFG="configs/models/${MODEL}.yaml"
else
    echo "Error: config not found for model '${MODEL}'"
    echo "Looked in: configs/models/${MODEL}.yaml"
    exit 1
fi

echo "=== Dataset: ${DATASET} | Model: ${MODEL} ==="
echo "=== Overrides: $@ ==="

# Auto-detect GPU count for DDP (respect CUDA_VISIBLE_DEVICES)
NUM_GPUS=$(python -c 'import torch; print(torch.cuda.device_count())')

if [ "$NUM_GPUS" -gt 1 ]; then
    echo "=== Multi-GPU: ${NUM_GPUS} GPUs (DDP via torchrun) ==="
    torchrun --nproc_per_node="$NUM_GPUS" scripts/train.py \
        --config configs/base.yaml "configs/datasets/${DATASET}.yaml" "$MODEL_CFG" \
        "$@"
else
    echo "=== Single process ==="
    python -u scripts/train.py \
        --config configs/base.yaml "configs/datasets/${DATASET}.yaml" "$MODEL_CFG" \
        "$@"
fi
