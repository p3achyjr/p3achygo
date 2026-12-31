#!/bin/bash
. "$(dirname "$0")/env.sh"; cd $C && . /root/venv/bin/activate; export PYTHONPATH=$C/python P3ACHYGO_BACKEND=torch
exec python -m python.rl_loop.shuffle --bin_path=$C/build/shuffler --run_id=$RUN_ID --local_run_dir=$D --local_only >> $D/shuf.log 2>&1
