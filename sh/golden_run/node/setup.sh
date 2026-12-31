#!/bin/bash
# Set up a fresh node and launch the run from its newest promoted model on R2. local/deploy.sh copies this directory and starts it.
# Builds while the data downloads, runs a 3-minute throughput test, checks the state, then calls resume.sh. Reads R2 only; the run itself uploads.
# Result file: $S/RESULT (LAUNCHED or FAIL ...). Inputs in $S: GEN, chunk_files.txt, code.tgz, CODE_SHA.
set -u; . "$(dirname "$0")/env.sh"; export DEBIAN_FRONTEND=noninteractive; GEN=$(cat $S/GEN); G4=$(printf %04d $GEN); L=$S/downloads; O=$S/tput; N=$(nvidia-smi -L | wc -l)
mkdir -p $L $O $D/{models,model_cands/_onnx,goldens,chunks,sgf}
fail() { log "FAIL $*"; echo "FAIL $*" > $S/RESULT; exit 1; }
log "gen $GEN on $(nproc) cores, $(free -g | awk '/Mem/{print $2}') GB RAM, $(df -BG --output=avail / | tail -1) free, $N GPUs"
cuda_ok || fail "CUDA does not work, replace the node"
[ "$(df -BG --output=avail / | tail -1 | tr -dc 0-9)" -ge 150 ] || fail "less than 150 GB free"
apt-get update -qq > $L/apt.log 2>&1; apt-get install -y -qq build-essential cmake libboost-dev libmimalloc-dev zlib1g-dev tmux >> $L/apt.log 2>&1 || fail apt
# get NAME COMMAND...: 6 tries, each limited to 3 h.
get() { local n=$1; shift; [ -e $L/$n.ok ] && return 0
  for t in 1 2 3 4 5 6; do echo "try $t $(date -u +%T)" >> $L/$n.log
    timeout 3h "$@" --stats 60s --stats-one-line -v --timeout 90s --contimeout 30s --retries 5 --low-level-retries 20 >> $L/$n.log 2>&1 && { touch $L/$n.ok; return 0; }; sleep 15; done; return 1; }
log downloads
get debs rclone copy $REMOTE/setup-cache/debs10/ /root/debs10/ --transfers 8 &
get deps rclone copy $REMOTE/setup-cache/deps-src-20261117.tgz $L/ &
get venv rclone copy $REMOTE/setup-cache/venv-py3123-torch2.11-cu130.tar /root/ --multi-thread-streams 32 &
get val rclone copy $REMOTE/$RUN_ID/val.tfrecord.zz $D/ &
get root rclone copy $REMOTE/$RUN_ID/ $D/ --max-depth 1 --include '/{COUNTER,MIN_GEN,batch_num.txt,elo_history.txt}' &
get model rclone copy $REMOTE/$RUN_ID/models/ $D/models/ --include "model_$G4.pt" &
get cands rclone copy $REMOTE/$RUN_ID/model_cands/ $D/model_cands/ --include "/{model_$G4,live_model}.pt" --include "/_onnx/model_$G4.onnx" --include "/_live/live_$G4.pt" &
get base rclone copy $REMOTE/$RUN_ID/model_cands/adaptive_baseline.json $D/model_cands/ &
get gsize rclone copy $REMOTE/$RUN_ID/goldens/ $D/goldens/ --include "chunk_$G4.size" &
get chunks rclone copy $REMOTE/$RUN_ID/chunks/ $D/chunks/ --files-from $S/chunk_files.txt --transfers 64 --checkers 64 --no-traverse &
need() { for x in "$@"; do for i in $(seq 1 2400); do [ -e $L/$x.ok ] && break; [ $i = 2400 ] && fail "download $x"; sleep 3; done; done; }
need debs deps; log "TRT + deps here"
mkdir -p /opt/trt-10.14/root; for d in /root/debs10/*.deb; do dpkg-deb -x "$d" /opt/trt-10.14/root & done; wait
ln -sfn /opt/trt-10.14/root/usr/lib/x86_64-linux-gnu /opt/trt-10.14/lib; ln -sfn /opt/trt-10.14/root/usr/include/x86_64-linux-gnu /opt/trt-10.14/include; ln -sfn /opt/trt-10.14 /opt/tensorrt
[ -e /usr/local/lib/libmimalloc.so ] || ln -s "$(ls /usr/lib/x86_64-linux-gnu/libmimalloc.so* | head -1)" /usr/local/lib/libmimalloc.so
mkdir -p /root/deps-src && tar xzf $L/deps-src-20261117.tgz -C /root/deps-src || fail deps; mkdir -p $C && tar xzf $S/code.tgz -C $C && find $C -type f -exec touch {} + && cp $S/CODE_SHA $C/ || fail code
export PATH=/usr/local/cuda/bin:$PATH; cd $C; mkdir -p build
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=ON -DUSE_TENSORRT=ON -DBUILD_TESTS=ON -DFETCHCONTENT_SOURCE_DIR_ABSL=/root/deps-src/absl-src -DFETCHCONTENT_SOURCE_DIR_DOCTEST=/root/deps-src/doctest-src -DFETCHCONTENT_SOURCE_DIR_INDICATORS=/root/deps-src/indicators-src -DFETCHCONTENT_SOURCE_DIR_PROTOBUF=/root/deps-src/protobuf-src > build/configure.log 2>&1 || fail configure
cmake --build build -j120 > build/build.log 2>&1 || { grep -E "error:|Error " build/build.log | head; fail build; }; for b in selfplay shuffler eval build_and_run_trt_engine; do [ -x build/$b ] || fail "missing $b"; done; log "built"
need cands val model base; export LD_PRELOAD=
eng() { mkdir -p $O/all$1; CUDA_VISIBLE_DEVICES=$1 build/build_and_run_trt_engine --onnx_path=$D/model_cands/_onnx/model_$G4.onnx --ds_path=$D/val.tfrecord.zz --batch_size=96 --out_dir=$O/all$1 --engine_name=m.trt > $O/all$1/log 2>&1; }
for g in $(seq 0 $((N-1))); do eng $g & done; wait; cp $O/all0/m.trt $D/model_cands/_onnx/model_$G4.trt || fail engine; log "engine: $(grep -h -E 'Avg Policy|Avg Outcome' $O/all0/log | awk '{print $NF}' | paste -sd' ')"
for g in $(seq 0 $((N-1))); do R=$O/sp$g; mkdir -p $R/{chunks,sgf}; { sleep 185; echo; } | CUDA_VISIBLE_DEVICES=$g LD_PRELOAD=/usr/local/lib/libmimalloc.so build/selfplay --num_threads=192 --model_path=$D/model_cands/_onnx/model_$G4.trt --recorder_path=$R --flush_interval=384 --gen=$GEN --id=TPUT$g --gumbel_selected_k=16 --gumbel_selected_n=400 --gumbel_default_k=7 --gumbel_default_n=80 --use_seen_state_prob=0.05 --sel_mult_base=0.0 --sel_mult_scale_factor=0.0 --bias_cache_lambda=0.3 --bias_cache_alpha=0.8 --nonroot_var_scale_prior_visits=-1 --nn_timeout_us=3000 --nn_batch_size=96 --surprise_weighting=banded --variable_fast_search > $R/log 2>&1 & done
sleep 90; c0=$(awk '/usage_usec/{print $2}' /sys/fs/cgroup/cpu.stat); sleep 60; c1=$(awk '/usage_usec/{print $2}' /sys/fs/cgroup/cpu.stat); nvidia-smi --query-gpu=index,utilization.gpu,power.draw,clocks.sm,temperature.gpu --format=csv,noheader > $O/smi_sp; echo "cpu cores in use $(( (c1-c0)/60000000 ))" > $O/cpu; wait
python3 - $O $N <<'PY' | tee $O/report
import re,sys
O,N=sys.argv[1],int(sys.argv[2]); tot=ctot=0
for g in range(N):
    e=float(re.search(r"Avg Inference Time: ([\d.]+)us",open(f"{O}/all{g}/log").read())[1]); l=open(f"{O}/sp{g}/log").read(); m=re.search(r"(\d+) rows in (\d+) engine runs, mean batch ([\d.]+), (\d+) runs fired",l)
    ts=lambda p:(lambda x:int(x[1])*3600+int(x[2])*60+float(x[3]))(re.search(r"\w\d{4} (\d\d):(\d\d):([\d.]+) .*"+p,l)); T=(ts("Self-Play Done")-ts("Spawned"))%86400; r=int(m[1])/T; tot+=r; ctot+=96e6/e
    print(f"GPU {g}: engine {e/1000:.2f} ms = {96e6/e:.0f} rows/s | self-play {r:.0f} rows/s = {100*r*e/96e6:.0f}% | mean batch {m[3]}, timeouts {100*int(m[4])/int(m[2]):.1f}%")
print(f"TOTAL self-play {tot:.0f} rows/s of {ctot:.0f} = {100*tot/ctot:.0f}%")
PY
cat $O/cpu $O/smi_sp | tee -a $O/report; echo TPUT_END >> $O/report; pct=$(grep -oP 'TOTAL.*= \K\d+' $O/report); log "throughput ${pct:-?}% of ceiling"; [ "${pct:-0}" -ge 60 ] || fail "throughput"
timeout 30 python3 -c 'import ctypes,sys; sys.exit(ctypes.CDLL("libcuda.so.1").cuInit(0)!=0)' || fail "CUDA after test"
need root gsize chunks venv; [ -d /root/venv ] || tar xf /root/venv-py3123-torch2.11-cu130.tar -C /root || fail venv; log "all data here"
for f in COUNTER MIN_GEN batch_num.txt; do [ -s $D/$f ] || fail "missing $f"; done
[ "$(ls $D/chunks | wc -l)" = "$(wc -l < $S/chunk_files.txt)" ] || fail "chunk count"; for f in models/model_$G4.pt model_cands/{model_$G4.pt,live_model.pt,adaptive_baseline.json,_onnx/model_$G4.trt} goldens/chunk_$G4.size; do [ -s $D/$f ] || fail "missing $f"; done; cmp -s $D/models/model_$G4.pt $D/model_cands/model_$G4.pt || fail "model files differ"
/root/venv/bin/python -c "import torch; [torch.ones(1,device=i).sum().item() for i in range(torch.cuda.device_count())]" 2>/dev/null || fail torch
touch $S/SETUP_DONE; bash $S/resume.sh; { echo 'setsid nohup bash /root/scratch/golden/resume.sh > /dev/null 2>&1 < /dev/null &'; cat /root/onstart.sh; echo; } > /root/onstart.new && cat /root/onstart.new > /root/onstart.sh; sleep 90; n=$(grep -c "Spawned 192" $D/sp.log); log "launched, $n of $N self-play processes playing, util $(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | paste -sd,)"; [ $n -ge $N ] && echo LAUNCHED > $S/RESULT || fail "self-play did not start"
