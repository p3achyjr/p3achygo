#!/bin/bash
# worker.sh DIR BUILD_DIR VAL_DS: self-play for the run on this machine's GPU (rl_loop/remote_sp). Pause: touch DIR/PAUSE. Stop: kill -TERM $(cat DIR/pid).
# The checkout must have the same C++ code, sp_loop and run config as the node.
DIR=$(realpath "$1"); BUILD=$(realpath "$2"); VAL=$(realpath "$3"); cd "$(dirname "$0")/../../.." || exit 1; export PYTHONPATH=$PWD/python P3ACHYGO_BACKEND=torch; RUN_ID=${RUN_ID:-v4}
mkdir -p $DIR; echo $$ > $DIR/pid; exec python -m python.rl_loop.remote_sp --role=work --run_id=$RUN_ID --local_run_dir=$DIR --remote=${REMOTE:-r2:p3achygo}/$RUN_ID-remote-sp --bin_dir=$BUILD --val_ds_path=$VAL >> $DIR/work.log 2>&1
