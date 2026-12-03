

#!/bin/bash

# Stop if any command fails
set -e

# Configuration
SEED=42
DATA_DIR="data/edsr_data"
EPOCHS=100
BATCH_SIZE=4
SEMANTIC_WEIGHTS="weights/resnet18_ucmerced_x1_best.pth"

# Upscaling scales
SCALES=(3)

# Semantic loss weights
LAMBDA_VALUES=(2 5 8)

# Run all experiments
for SCALE in "${SCALES[@]}"; do
    for LAMBDA in "${LAMBDA_VALUES[@]}"; do

        echo "=========================================="
        echo "Training: Scale x${SCALE}, Semantic Weight ${LAMBDA}"
        echo "=========================================="

        python train_light_weight_ucmerced.py \
            --scale "$SCALE" \
            --seed "$SEED" \
            --data-dir "$DATA_DIR" \
            --epochs "$EPOCHS" \
            --batch-size "$BATCH_SIZE" \
            --semantic-loss \
            --semantic-weights "$SEMANTIC_WEIGHTS" \
            --lambda-semantic "$LAMBDA"

        echo "Completed: Scale x${SCALE}, Lambda ${LAMBDA}"

    done
done

echo "=========================================="
echo "ALL 18 EXPERIMENTS COMPLETED!"
echo "=========================================="
