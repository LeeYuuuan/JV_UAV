#!/usr/bin/env bash
set -euo pipefail
# Run from ~/Code/JV_UAV. GPU0 standalone lower continuation remains untouched.
export CUDA_VISIBLE_DEVICES=3
python3 joint_training/prepare_upper350.py --source-run "$HOME/Code/P1_J/runs/fixed_g095_l095_seed46_entropy0.01_u4000"
python3 joint_training/prepare_lower_transfer.py --source runs/reward_v10_return_fixed_v2_serial_seed43/policy_latest.pt
python3 -u joint_training/train.py \
  --config joint_training/configs/joint_dual_transfer.yaml \
  --upper-pretrained joint_training/pretrained/upper350_seed46/paper1_seed46_fixed001_u4000_actor.pt \
  --lower-pretrained joint_training/pretrained/dual_v1_lower/lower_v10_actor.pt \
  --device cuda --frames 4096000 \
  --output joint_training/runs/joint_v2_dual_transfer_seed43
