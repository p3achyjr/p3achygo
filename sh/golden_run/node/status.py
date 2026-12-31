"""Runs on the node. Prints one JSON line: health numbers + per-gen training/val losses parsed from sp.log."""

import glob, json, os, re, subprocess, sys, time

D = (
    sys.argv[1]
    if len(sys.argv) > 1
    else "/root/p3achygo-data/" + os.environ.get("RUN_ID", "v4")
)
LOG = sys.argv[2] if len(sys.argv) > 2 else D + "/sp.log"
gens = {}
g = None
q = lambda k, l: re.search(rf"\b{k} = ([\d.]+)", l)
exits = tb = nonfin = 0
tr = {}
for l in open(LOG, errors="replace"):
    if m := re.search(r"Training model (\d+)\.\.\.", l):
        g = int(m[1])
        gens[g] = {}
    elif g is not None and re.match(r"\[batch \d+\] rl:", l):
        for k in (
            "policy",
            "outcome",
            "loss",
        ):  # first number = moving average; the mean over the gen's lines is the gen's training loss
            if m := q(k, l):
                tr.setdefault((g, k), []).append(float(m[1]))
    elif g is not None:
        for k, p in (
            ("val_policy", "Avg Policy Loss: "),
            ("val_outcome", "Avg Outcome Loss: "),
            ("val_top1", "Correct Move Percentage: "),
            ("val_oacc", "Correct Outcome Percentage: "),
        ):
            if p in l:
                gens[g][k] = float(l.split(p)[1].split()[0])
    exits += "Selfplay Process Exited Unexpectedly" in l
    tb += l.startswith("Traceback")
    nonfin += "NON-FINITE" in l
for (g, k), v in tr.items():
    gens[g]["tr_" + k] = sum(v) / len(v)
sh = lambda c: subprocess.run(
    c, shell=True, capture_output=True, text=True
).stdout.strip()
o = dict(time=time.time(), gens=gens, exits=exits, traceback=tb, nonfinite=nonfin)
if len(sys.argv) <= 2:
    M = [os.path.getmtime(f) for f in glob.glob(D + "/models/model_*.pt")]
    C = [os.path.getmtime(f) for f in glob.glob(D + "/chunks/*.done")]
    anon = int(
        re.search(r"^anon (\d+)", open("/sys/fs/cgroup/memory.stat").read(), re.M)[1]
    )
    mx = open("/sys/fs/cgroup/memory.max").read().strip()
    ev = open("/sys/fs/cgroup/memory.events").read()
    push = sh(
        "grep 'small push done' /root/scratch/golden/push.log | tail -1 | cut -d' ' -f1"
    )
    o.update(
        boot=sh("uptime -s"),
        model=max(
            int(re.search(r"(\d+)\.pt", f)[1])
            for f in glob.glob(D + "/models/model_*.pt")
        ),
        model_age_h=(time.time() - max(M)) / 3600,
        chunk_age_min=(time.time() - max(C)) / 60,
        sp=int(sh("pgrep -c -x selfplay") or 0),
        shuffler=int(sh("pgrep -c -x shuffler") or 0),
        ngpu=(
            len(open("/root/scratch/golden/GPUS_OVERRIDE").read().split(","))
            if os.path.exists("/root/scratch/golden/GPUS_OVERRIDE")
            else int(sh("nvidia-smi -L | wc -l") or 0)
        ),
        util=sh(
            "nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | paste -sd,"
        ),
        anon_gib=anon / 2**30,
        max_gib=None if mx == "max" else int(mx) / 2**30,
        oom=int(re.search(r"^oom_kill (\d+)", ev, re.M)[1]),
        disk_free_gb=int(sh("df -BG --output=avail / | tail -1").strip().rstrip("G")),
        push_age_min=(
            (time.time() - float(sh(f"date -d {push} +%s"))) / 60 if push else None
        ),
        shuf_tb=int(sh(f"grep -c ^Traceback {D}/shuf.log") or 0),
    )
print(json.dumps(o))
