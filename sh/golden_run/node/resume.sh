#!/bin/bash
# (Re)start everything from the state on disk, in tmux session $RUN_ID. setup.sh adds it to /root/onstart.sh, so a host reboot resumes the run.
# touch $S/NO_AUTOSTART to prevent that. The push window writes to $REMOTE/$RUN_ID.
. "$(dirname "$0")/env.sh"; exec >> $S/resume.log 2>&1; echo "=== $(date -u +%FT%TZ) resume, host booted $(uptime -s)"
[ -e $S/NO_AUTOSTART ] && { echo "NO_AUTOSTART"; exit 0; }; [ -e $S/SETUP_DONE ] || { echo "setup not done"; exit 1; }
tmux has-session -t $RUN_ID 2>/dev/null && { echo "already running"; exit 0; }
for i in $(seq 1 60); do cuda_ok && break; sleep 10; done; cuda_ok || { echo "CUDA does not work"; exit 1; }
tmux new-session -d -s $RUN_ID -n shuf "bash $S/shuffle.sh; exec bash"
w() { tmux new-window -t $RUN_ID -n "$1" "bash $S/$2; exec bash"; }
w loop loop.sh; w push push_loop.sh; w prune prune_goldens_loop.sh; w publish "bridge.sh publish"; w pull "bridge.sh pull"; w telem telemetry.sh; echo started
