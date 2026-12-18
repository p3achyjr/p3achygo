#!/usr/bin/env bash
# Replay trainer: fresh model from config/<RUN_ID>.json, trained on the v4 self-play
# chunks from R2 (gens 150-850) as a sliding window, with the 25M recipe of the
# Dec 2026 nbtres / tx3 runs (v4-b20c384nbtres, v4-b18c384nbtres3). No self-play.
# One process builds the goldens (shuffler subprocess) and trains on them.
# Resumable: re-running continues from $RUN/trainer_state.json.
#
# Usage: ./sh/replay_on_v4.sh <run_id> [gpu=0]
#   e.g. ./sh/replay_on_v4.sh v4-b20c384nbtres 0
# Env overrides: REUSE (training samples per new data row, default 2.0),
#   LR_GEN_STEPS (default 400:1e-4,850:6e-5), SHUFFLER (default build/shuffler).
# Print the step plan only: add --plan_only as the third argument.
#
# Recipe: Batch Renorm (rmax 3, dmax 5, 5M-sample ramp) on the trunk BNs, trunk BN
# eps 1e-4, soft clip c=6 on the post-transformer BNs, adaptive WD, center-1 gamma
# WD 0.25, no WD on trunk betas. The runs also soft clipped conv_down.bn and the nbt
# reduce_bn / expand_bn at c=10 from mid-run (config keys trunk_bn_zclip_extra /
# trunk_bn_zclip_extra_c, written into the live checkpoint). This script does not
# add them to a fresh model.
set -euo pipefail
cd "$(dirname "$0")/.."
RUN_ID="${1:?run_id (config/<run_id>.json)}"
GPU="${2:-0}"
RUN="$HOME/p3achygo-data/$RUN_ID-replay"
mkdir -p "$RUN/models"

export PYTHONPATH="$PWD/python:$PWD" P3ACHYGO_BACKEND=torch CUDA_VISIBLE_DEVICES="$GPU"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True RCLONE_S3_NO_CHECK_BUCKET=true

python -m rl_loop.replay_train_loop \
  --run_id="$RUN_ID" \
  --work_dir="$RUN/work" \
  --models_dir="$RUN/models" \
  --state_path="$RUN/trainer_state.json" \
  --val_ds_path="$HOME/p3achygo-data/v4/val.tfrecord.zz" \
  --bin_path="${SHUFFLER:-$PWD/build/shuffler}" \
  --source=r2:p3achygo/v4/chunks \
  --start_gen=150 --end_gen=850 --gens_per_step=5 \
  --reuse="${REUSE:-2.0}" --parallel=8 --max_pending=9 \
  --lr_gen_steps="${LR_GEN_STEPS:-400:1e-4,850:6e-5}" --live_ckpt_every_gens=25 \
  --batch_renorm --brn_rmax=3 --brn_dmax=5 --brn_ramp_samples=5000000 \
  --trunk_bn_eps=1e-4 --trunk_bn_zclip=6 --trunk_bn_zclip_scope=post_transformer \
  --adaptive_wd --gamma_center1_wd_factor=0.25 --trunk_beta_noreg \
  ${3:-} 2>&1 | tee -a "$RUN/train.log"
