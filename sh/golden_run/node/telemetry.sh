#!/bin/bash
# Power, temperature and memory every 10 s, synced to disk, so the last lines survive a host crash.
. "$(dirname "$0")/env.sh"; L=$S/telemetry.log; while true; do echo "$(date -u +%FT%TZ) $(timeout 8 nvidia-smi --query-gpu=power.draw,temperature.gpu,temperature.memory,clocks.sm,utilization.gpu --format=csv,noheader,nounits | tr -d ' ' | paste -sd' ') load $(cut -d' ' -f1 /proc/loadavg) $(sensors 2>/dev/null | grep -m1 -i tctl | awk '{print $2}')" >> $L; sync $L; sleep 10; done
