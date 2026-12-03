#!/bin/bash

set -euo pipefail

# =========================================================
# LW-EDSR x2 semantic-weight experiment
# =========================================================

DATA_DIR="data/edsr_data"
CLASSIFIER="weights/resnet18_ucmerced_x1_best.pth"

EPOCHS=100
BATCH_SIZE=4
PATIENCE=15
SEED=123
LR=0.0001

WEIGHTS=(0 10 50 70 100)

TRAIN_SCRIPT="train_light_weight_ucmerced.py"
EVAL_SCRIPT="evaluate_x2_semantic_sweep.py"

# Check required files and datasets
test -f "$TRAIN_SCRIPT"
test -f "$CLASSIFIER"
test -d "$DATA_DIR/x2/train"
test -d "$DATA_DIR/x1/train"
test -d "$DATA_DIR/x1/val"
test -d "$DATA_DIR/x1/test"

mkdir -p outputs/x2_semantic_sweep

# =========================================================
# TRAIN ALL FIVE MODELS
# =========================================================

for W in "${WEIGHTS[@]}"; do

    EXP="x2_lambda_${W}"
    OUT="outputs/x2_semantic_sweep/${EXP}"

    echo ""
    echo "================================================="
    echo "Training LW-EDSR x2"
    echo "Semantic weight: ${W}"
    echo "Output: ${OUT}"
    echo "================================================="

    python "$TRAIN_SCRIPT" \
        --scale 2 \
        --data-dir "$DATA_DIR" \
        --output-dir "$OUT" \
        --seed "$SEED" \
        --epochs "$EPOCHS" \
        --batch-size "$BATCH_SIZE" \
        --patience "$PATIENCE" \
        --lr "$LR" \
        --semantic-loss \
        --lambda-semantic "$W" \
        --semantic-weights "$CLASSIFIER" \
        --feature-layer layer3

    echo "Completed weight ${W}"

done

echo ""
echo "All x2 training experiments completed."
echo "Results: outputs/x2_semantic_sweep/"
python "$EVAL_SCRIPT" \
    --data-dir "$DATA_DIR" \
    --classifier "$CLASSIFIER" \
    --experiment-root outputs/x2_semantic_sweep \
    --weights 0 10 50 70 100 \
    --batch-size 32

echo ""
echo "All experiments completed."
echo "Results: outputs/x2_semantic_sweep/"
