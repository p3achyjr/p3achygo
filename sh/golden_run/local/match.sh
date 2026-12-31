#!/bin/bash
# match.sh GEN OUT_DIR [WORKER_DIR]: 96 games of model GEN vs KataGo s5095 (1600 vs 1200 visits, symmetry retries on, opening temperature on, 64 games at once).
# Waits until the model is on R2. Pauses the local self-play worker during the match. One line per match in OUT_DIR/results.tsv.
# Needs these settings (paths on the match machine): BUILD (build_and_run_trt_engine), VAL_DS, GTP (p3achygo gtp with --batch), GTP_CFG, BATCH_MATCH
# (batch_match.py), KATAGO (run_katago.sh), KATA_DIR (kata1.bin.gz, gtp_1200.cfg).
set -u; GEN=$1; G4=$(printf %04d $GEN); M=$(realpath "$2"); X=$M/$G4; W=${3:-$M}; PY=python; RD=${REMOTE:-r2:p3achygo}/${RUN_ID:-v4}/model_cands/_onnx; : "${BUILD:?}" "${VAL_DS:?}" "${GTP:?}" "${GTP_CFG:?}" "${BATCH_MATCH:?}" "${KATAGO:?}" "${KATA_DIR:?}"; export TRT_CUDA_GRAPH=0
t() { TZ=America/New_York date '+%m-%d %H:%M EST'; }; done_() { rm -f $W/PAUSE; echo "$(t) $*"; exit 0; }
until rclone lsf $RD/model_$G4.onnx 2>/dev/null | grep -q onnx; do sleep 300; done; sleep 60; mkdir -p $X $W
rclone copy $RD/model_$G4.onnx $X/ || done_ "gen $GEN: download failed"
touch $W/PAUSE; for i in $(seq 1 60); do pgrep -f "/selfplay .*$W" > /dev/null || break; sleep 5; done
$BUILD/build_and_run_trt_engine --onnx_path=$X/model_$G4.onnx --batch_size=32 --out_dir=$X --engine_name=m.trt --ds_path=$VAL_DS > $X/trt.log 2>&1 || done_ "gen $GEN: engine build failed"
RUN=$X/match; [ -e $RUN ] && done_ "gen $GEN: $RUN exists"; mkdir -p $RUN
$PY $BATCH_MATCH --games 96 --concurrency 64 --komi 7.5 --scorer a --a-name p3achygo-gold$G4 --a "$GTP --model_path=$X/m.trt --config=$GTP_CFG --n=1600 --batch --batch_games 64 --verbose" \
  --b-name kata1-s5095420928 --b "$KATAGO gtp -model $KATA_DIR/kata1.bin.gz -config $KATA_DIR/gtp_1200.cfg -batch -override-config logDir=$RUN/kata_gtp_logs,batchMaxGames=64" \
  --sgf-dir $RUN/sgf --out $RUN/results.json --log-dir $RUN/logs > $RUN/match.log 2>&1 < /dev/null
R=$($PY - $RUN/match.log <<'PY'
import re,sys
from math import log10,sqrt
w={"B":[0,0],"W":[0,0]}
for l in open(sys.argv[1]):
    m=re.search(r"\] game \d+: (\S+)\(B\) vs (\S+)\(W\) -> ([BW])\+",l)
    if m: u="B" if "p3achygo" in m[1] else "W"; w[u][1]+=1; w[u][0]+=m[3]==u
k=w["B"][0]+w["W"][0]; n=w["B"][1]+w["W"][1]; p=k/n; z=1.96; c=(p+z*z/2/n)/(1+z*z/n); h=z*sqrt(p*(1-p)/n+z*z/4/n/n)/(1+z*z/n); e=lambda x:-400*log10(1/x-1) if 0<x<1 else float("nan")
print(f"{k}/{n}\tB {w['B'][0]}/{w['B'][1]}\tW {w['W'][0]}/{w['W'][1]}\tElo {e(p):+.0f} [{e(c-h):+.0f},{e(c+h):+.0f}]")
PY
); printf "%s\t%s\t%s\n" $GEN "$R" "$(t)" >> $M/results.tsv; done_ "gen $GEN vs s5095: $R"
