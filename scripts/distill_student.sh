#!/bin/bash
#
# Stage 2: distill the stage-1 teachers into a single student.
# Needs stage 1 to have finished for every teacher — the student trains on
# output/tips_teacher-{bias}_{market}/pred_train_s{seed}.npy
#
# Extra arguments are Hydra overrides, e.g.
#   bash scripts/distill_student.sh seeds=[0] markets=[csi300] swa_start=10

set -e

cd "$(dirname "$0")/.."
mkdir -p data model output

python -m src.student_main "$@"
