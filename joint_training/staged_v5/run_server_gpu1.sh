#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=1
python3 -u joint_training/staged_v5/train.py \
  --prepare-pretrained --upper-updates 1000 --lower-steps 4000000 \
  --device cuda --output joint_training/staged_v5/runs/overdue_tau2400_seed43
