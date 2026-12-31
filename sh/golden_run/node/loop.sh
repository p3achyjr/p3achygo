#!/bin/bash
# The RL loop on all GPUs, training on the first, every model promoted. BN clip and eps come from the checkpoint config.
# GPUS_OVERRIDE (for example 0,1,2) limits the GPUs, for a host that crashes at full load.
. "$(dirname "$0")/env.sh"; cd $C && . /root/venv/bin/activate; export PYTHONPATH=$C/python P3ACHYGO_BACKEND=torch PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TF="--batch_renorm --brn_rmax=3 --brn_dmax=5 --brn_ramp_samples=5000000 --adaptive_wd --gamma_center1_wd_factor=0.25 --trunk_beta_noreg"
GPUS=$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd,); [ -s $S/GPUS_OVERRIDE ] && GPUS=$(cat $S/GPUS_OVERRIDE)
echo "=== loop started $(date -u +%FT%TZ), $(cat $C/CODE_SHA), gpus $GPUS, train_flags $TF" >> $D/sp.log
exec python -m python.rl_loop.train_sp_eval --bin_dir=$C/build --run_id=$RUN_ID --local_run_dir=$D --local_only --gpu_ids=$GPUS --auto_promote --train_flags="$TF" >> $D/sp.log 2>&1
