

#!/bin/bash

set -euo pipefail

# =========================================================
# LW-EDSR x4 semantic-weight experiment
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
EVAL_SCRIPT="evaluate_x4_semantic_sweep.py"

# Check required files
test -f "$TRAIN_SCRIPT"
test -f "$EVAL_SCRIPT"
test -f "$CLASSIFIER"
test -d "$DATA_DIR/x4/train"
test -d "$DATA_DIR/x1/test"

mkdir -p outputs/x4_semantic_sweep

# =========================================================
# TRAIN ALL FIVE MODELS
# =========================================================

for W in "${WEIGHTS[@]}"; do

    EXP="x4_lambda_${W}"
    OUT="outputs/x4_semantic_sweep/${EXP}"

    echo ""
    echo "================================================="
    echo "Training LW-EDSR x4"
    echo "Semantic weight: ${W}"
    echo "Output: ${OUT}"
    echo "================================================="

    python "$TRAIN_SCRIPT" \
        --scale 4 \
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

# =========================================================
# EVALUATE ALL FIVE MODELS
# =========================================================

python "$EVAL_SCRIPT" \
    --data-dir "$DATA_DIR" \
    --classifier "$CLASSIFIER" \
    --experiment-root outputs/x4_semantic_sweep \
    --weights 0 10 50 70 100 \
    --batch-size 32

echo ""
echo "All experiments completed."
echo "Results: outputs/x4_semantic_sweep/"
