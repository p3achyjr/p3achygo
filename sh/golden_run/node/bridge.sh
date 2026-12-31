#!/bin/bash
# bridge.sh publish|pull: node side of remote_sp (self-play on a second machine).
. "$(dirname "$0")/env.sh"; cd $C && . /root/venv/bin/activate; export PYTHONPATH=$C/python P3ACHYGO_BACKEND=torch
exec python -m python.rl_loop.remote_sp --role=$1 --run_id=$RUN_ID --local_run_dir=$D --remote=$REMOTE/$RUN_ID-remote-sp >> $S/$1.log 2>&1
