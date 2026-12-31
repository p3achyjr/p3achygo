# Settings of the golden-run scripts on the node. Source this file.
export RUN_ID=${RUN_ID:-v4} REMOTE=${REMOTE:-r2:p3achygo}
export S=/root/scratch/golden         # these scripts, logs, state markers
export C=/root/p3achygo-main          # code (git archive, unpacked by setup.sh)
export D=/root/p3achygo-data/$RUN_ID  # run dir
export RCLONE_S3_NO_CHECK_BUCKET=true LD_LIBRARY_PATH=/opt/tensorrt/lib:${LD_LIBRARY_PATH:-}
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $S/setup.log; }
cuda_ok() { timeout 30 python3 -c 'import ctypes,sys; sys.exit(ctypes.CDLL("libcuda.so.1").cuInit(0) != 0)'; }
