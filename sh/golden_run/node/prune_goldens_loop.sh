#!/usr/bin/env bash
# Every 30 min: delete a local
# goldens/chunk_NNNN.tfrecord.zz only if $REMOTE/$RUN_ID/goldens has an object of the same name AND same size, and it is
# not among the newest KEEP chunks. .size marker files are kept (tiny). Never touches R2 (read-only listing).
# Usage: prune_goldens_loop.sh [once] ; DRY=1 prints instead of deleting.
set -u; . "$(dirname "$0")/env.sh"; D=$D/goldens; R=$REMOTE/$RUN_ID/goldens; KEEP=3; LOG=$S/prune.log
while true; do
  remote=$(rclone lsf --files-only --format sp --include "chunk_*.tfrecord.zz" "$R/" 2>/dev/null)
  if [ -n "$remote" ]; then
    n=0; freed=0
    for f in $(ls $D | grep -E "^chunk_[0-9]{4}\.tfrecord\.zz$" | sort | head -n -$KEEP); do
      [ -n "$(find "$D/$f" -mmin +10)" ] || continue
      sz=$(stat -c %s "$D/$f")
      grep -qxF "$sz;$f" <<< "$remote" || { echo "$(date -u +%FT%TZ) skip $f (not on R2 with size $sz)" >> $LOG; continue; }
      if [ "${DRY:-0}" = 1 ]; then echo "would delete $f ($sz)"; else rm -f "$D/$f"; fi
      n=$((n+1)); freed=$((freed+sz))
    done
    echo "$(date -u +%FT%TZ) pruned $n golden chunks, $((freed/1000000000)) GB (dry=${DRY:-0})" | tee -a $LOG
  else
    echo "$(date -u +%FT%TZ) R2 listing failed or empty; nothing pruned" | tee -a $LOG
  fi
  [ "${1:-}" = once ] && break; sleep 1800
done
