#!/bin/bash
# deploy.sh PORT HOST [REF]: launch the run on a new node from its newest model on R2. Waits for ssh, copies ../node, the code at REF (default
# origin/main), the chunk list and rclone.conf (R2 credentials), starts node/setup.sh and prints its result.
set -u; PORT=$1; HOST=root@$2; REF=${3:-origin/main}; export RUN_ID=${RUN_ID:-v4} REMOTE=${REMOTE:-r2:p3achygo}; HERE=$(cd "$(dirname "$0")" && pwd); N=/root/scratch/golden; T=$(mktemp -d)
H="ssh -p $PORT -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=40 $HOST"; t() { date '+%m-%d %H:%M %Z'; }; Q='password|vast\.ai|Have fun|AI agents'
git -C "$HERE" fetch -q origin; (cd "$(git -C "$HERE" rev-parse --show-toplevel)" && git archive --format=tar.gz -o $T/code.tgz "$REF" && git rev-parse "$REF" > $T/CODE_SHA) || exit 1
GEN=$(rclone lsf $REMOTE/$RUN_ID/models/ | sed -nE 's/model_0*([0-9]+)\.pt/\1/p' | sort -n | tail -1); MIN=$(rclone cat $REMOTE/$RUN_ID/MIN_GEN); echo $GEN > $T/GEN; rclone lsf $REMOTE/$RUN_ID/chunks/ > $T/all.txt
python3 - $T $MIN <<'PY' || exit 1
import re, sys
T, lo = sys.argv[1], int(sys.argv[2]); F = open(T + "/all.txt").read().split()
stem = lambda f: re.sub(r"\.(tfrecord\.zz|done|stats)$", "", f)
ok = {stem(f) for f in F if f.endswith(".done")} & {stem(f) for f in F if f.endswith(".tfrecord.zz")}; ok = {s for s in ok if int(s[3:7]) >= lo}
open(T + "/chunk_files.txt", "w").write("".join(f + "\n" for f in F if stem(f) in ok and stem(f) != f)); print(len(ok), "chunks, gens", lo, "to", max(int(s[3:7]) for s in ok))
PY
rm $T/all.txt; echo "$(t) gen $GEN, code $(cut -c1-7 $T/CODE_SHA)"
for i in $(seq 1 360); do timeout 60 $H 'echo UP' 2>/dev/null | grep -q UP && break; [ $i = 360 ] && { echo "$(t) node never answered"; exit 1; }; sleep 15; done; echo "$(t) node up"
$H "command -v rclone rsync tmux > /dev/null || (apt-get update -qq && apt-get install -y -qq rclone rsync tmux) > /dev/null 2>&1; mkdir -p $N /root/.config/rclone" 2>/dev/null
rsync -a -e "ssh -p $PORT -o BatchMode=yes" "$HERE/../node/" $T/ $HOST:$N/ 2>/dev/null && scp -q -P $PORT -o BatchMode=yes ~/.config/rclone/rclone.conf $HOST:/root/.config/rclone/ 2>/dev/null || { echo "$(t) copy failed"; exit 1; }
$H "chmod 600 /root/.config/rclone/rclone.conf; cd $N; setsid nohup env RUN_ID=$RUN_ID REMOTE=$REMOTE bash setup.sh > setup.out 2>&1 < /dev/null &" 2>/dev/null; echo "$(t) setup started"; bad=0
while :; do r=$(timeout 60 $H "cat $N/RESULT 2>/dev/null; echo POLL" 2>/dev/null); echo "$r" | grep -q POLL && bad=0 || bad=$((bad+1)); echo "$r" | grep -q "LAUNCHED\|FAIL" && break; [ $bad -ge 20 ] && { echo "$(t) node unreachable"; exit 1; }; sleep 20; done
echo "$(t)"; $H "cd $N; cat RESULT setup.log tput/report" 2>&1 | grep -vi -E "$Q"
