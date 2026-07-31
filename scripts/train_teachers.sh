#!/bin/bash
#
# Stage 1: train one Transformer teacher per (attention bias, market, seed).
# Extra arguments are Hydra overrides, e.g.
#   bash scripts/train_teachers.sh seeds=[0] markets=[csi300] device=cuda:5

set -e

cd "$(dirname "$0")/.."
mkdir -p data model output

python -m src.teacher_main "$@"
