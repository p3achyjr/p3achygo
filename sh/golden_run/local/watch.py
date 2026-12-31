"""Local monitor of the golden run. Polls status.py every 5 min, writes gens.tsv + status.json, and EXITS with a message when something needs
attention, so a caller can react. Usage: watch.py OUT_DIR PORT HOST [--first] (--first: also exits when the first new gen has val numbers).
Overfitting (info only), from 8 gens on: the 4-gen mean of a val loss is above its best earlier 4-gen mean (outcome +.004, policy +.012).
The report also gives the training loss: val up with train down points to overfitting, both up points to something else. Val = val_mix, first ~96k rows.
"""

import json, os, subprocess, sys, time

W, port, host = os.path.abspath(sys.argv[1]), sys.argv[2], sys.argv[3]
first = "--first" in sys.argv
now = lambda: time.strftime("%m-%d %H:%M EST")
K = ("tr_policy", "tr_outcome", "val_policy", "val_outcome", "val_top1", "val_oacc")


def leave(m):
    print(now(), m)
    sys.exit(0)


def overfit(g):
    ks = [k for k in sorted(g) if all(x in g[k] for x in K)]
    if len(ks) < 8:
        return None
    W4 = [ks[i : i + 4] for i in range(len(ks) - 3)]
    a = W4[-1]
    mean = lambda q, x: sum(g[k][x] for k in q) / 4
    r = []
    for x, lim in (("outcome", 0.004), ("policy", 0.012)):
        best = min(W4[:-4], key=lambda q: mean(q, "val_" + x))
        up = mean(a, "val_" + x) - mean(best, "val_" + x)
        if up > lim:
            r.append(
                f"val {x} {mean(best, 'val_' + x):.4f} (gens {best[0]}-{best[-1]}) -> {mean(a, 'val_' + x):.4f}, train {x} {mean(best, 'tr_' + x):.4f} -> {mean(a, 'tr_' + x):.4f}"
            )
    return f"gens {a[0]}-{a[-1]} vs best: " + "; ".join(r) if r else None


def main():
    bad = low = 0
    base = None
    seen = (
        json.load(open(W + "/overfit_seen.json"))
        if os.path.exists(W + "/overfit_seen.json")
        else []
    )
    while True:
        r = subprocess.run(
            [
                "ssh",
                "-p",
                port,
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=30",
                host,
                "timeout 60 python3 /root/scratch/golden/status.py",
            ],
            capture_output=True,
            text=True,
            timeout=150,
        )
        try:
            s = json.loads(r.stdout.strip().splitlines()[-1])
        except Exception:
            bad += 1
            if bad >= 6:
                leave(f"NODE UNREACHABLE for {bad} polls: {r.stderr[-200:]}")
            time.sleep(300)
            continue
        bad = 0
        g = {int(k): v for k, v in s["gens"].items()}
        base = base or s
        json.dump(s, open(W + "/status.json", "w"))
        with open(W + "/gens.tsv", "w") as f:
            f.write("gen\t" + "\t".join(K) + "\n")
            [
                f.write(f"{k}\t" + "\t".join(str(g[k].get(x, "")) for x in K) + "\n")
                for k in sorted(g)
            ]
        busy = s["sp"] >= s["ngpu"] - 1
        low = 0 if busy and s["shuffler"] else low + 1
        A = []
        if s["boot"] != base["boot"]:
            A.append(
                f"host rebooted at {s['boot']} UTC, selfplay {s['sp']}/{s['ngpu']}"
            )
        if low >= 3:
            A.append(
                f"processes missing: selfplay {s['sp']}/{s['ngpu']}, shuffler {s['shuffler']}"
            )
        if s["exits"] > base["exits"]:
            A.append(f"self-play crashed {s['exits'] - base['exits']} times")
        if s["traceback"] > base["traceback"] or s["shuf_tb"] > base["shuf_tb"]:
            A.append("traceback in logs")
        if s["nonfinite"] > base["nonfinite"] + 20:
            A.append(f"non-finite gradient steps: {s['nonfinite'] - base['nonfinite']}")
        if s["oom"] > base["oom"]:
            A.append("process killed for memory")
        if s["max_gib"] and s["anon_gib"] > 0.88 * s["max_gib"]:
            A.append(f"memory {s['anon_gib']:.0f} of {s['max_gib']:.0f} GiB")
        if s["disk_free_gb"] < 40:
            A.append(f"disk {s['disk_free_gb']} GB free")
        if s["model_age_h"] > 7:
            A.append(f"no new model for {s['model_age_h']:.1f} h")
        if s["chunk_age_min"] > 120 and time.time() - T0 > 7200:
            A.append(f"no new games for {s['chunk_age_min']:.0f} min")
        if s["push_age_min"] and s["push_age_min"] > 90:
            A.append(f"no upload for {s['push_age_min']:.0f} min")
        for k in sorted(g):  # sudden val jump against the previous gen
            if (
                "val_policy" in g[k]
                and "val_policy" in g.get(k - 1, {})
                and k > base_g(base)
                and (
                    g[k]["val_policy"] - g[k - 1]["val_policy"] > 0.06
                    or g[k]["val_outcome"] - g[k - 1]["val_outcome"] > 0.02
                )
            ):
                A.append(f"val jump at gen {k}")
        if A:
            leave("ALERT: " + " | ".join(A) + f" (gen {s['model']})")
        o = overfit(g)
        if o and o.split(" vs")[0] not in seen:
            seen.append(o.split(" vs")[0])
            json.dump(seen, open(W + "/overfit_seen.json", "w"))
            leave("OVERFIT SIGNAL (info): " + o)
        if first and any("val_oacc" in v for v in g.values()):
            leave("FIRST GEN: " + json.dumps(g))
        time.sleep(300)


base_g = lambda b: max(
    [int(k) for k, v in b["gens"].items() if "val_policy" in v] or [0]
)
T0 = time.time()
if __name__ == "__main__":
    main()
