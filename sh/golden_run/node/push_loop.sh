#!/usr/bin/env bash
# Mirror the run dir to R2 every 10 min (copy only, never delete).
# Small dirs first; chunks/sgf restricted to recent files with --no-traverse (no full remote listing).
set -u; . "$(dirname "$0")/env.sh"; exec >> $S/push.log 2>&1; R=$REMOTE/$RUN_ID; ST=/root/.r2_stage/$RUN_ID; mkdir -p $ST
while true; do
  for sub in goldens model_cands models; do
    rclone copy --no-update-modtime --transfers 16 --checkers 16 --exclude "*.trt" --exclude "*.partial" $D/$sub $R/$sub 2>&1 | grep -v "^$" | tail -2
  done
  cp $D/batch_num.txt $D/elo_history.txt $D/COUNTER $D/MIN_GEN $ST/ 2>/dev/null; cp $D/*.log $ST/ 2>/dev/null
  rclone copy --no-update-modtime $ST $R 2>&1 | tail -1
  echo "$(date -u +%FT%TZ) small push done (goldens $(ls $D/goldens | wc -l), cands $(ls $D/model_cands | wc -l), models $(ls $D/models | wc -l))"
  for sub in chunks sgf; do
    rclone copy --no-update-modtime --no-traverse --max-age 48h --transfers 16 --checkers 16 $D/$sub $R/$sub 2>&1 | grep -v "^$" | tail -2
  done
  echo "$(date -u +%FT%TZ) push pass done (chunks $(ls $D/chunks | wc -l))"
  sleep 600
done
