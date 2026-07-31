#!/bin/bash
#
# Stage 1 + stage 2.
#
# Extra arguments are Hydra overrides passed to both stages, so only use keys
# that exist in both configs (seeds, markets, device, wandb, seq_len, ...).
# For stage-specific keys such as patience or swa_start, run the two scripts
# separately instead.

set -e

cd "$(dirname "$0")/.."

echo "===== Stage 1: teacher training ====="
bash scripts/train_teachers.sh "$@"

echo "===== Stage 2: student distillation ====="
bash scripts/distill_student.sh "$@"
