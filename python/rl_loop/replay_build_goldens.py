"""
Golden builder for replay training (`replay_train_loop.py`, which runs it as a
subprocess with --role=all or alone with --role=build). Rebuilds a sliding
training window over an existing run's raw self-play chunks: --reuse training
samples per new data row, drawn uniformly from the training window as it stood at
that point. --end_gen stops early, --window_rows fixes the window size, and
--plan_only prints the step plan with total samples (the trainer's
--lr_wsd_total_samples).

Step t ends its window at generation E_t = start_gen + t * gens_per_step.
  N_t = rows produced through generation E_t (from the raw chunk filenames)
  W_t = training_window_size(N_t)            (the source run's window formula)
  S_t = reuse * (N_t - N_{t-1})              (step 0: --initial_samples)
S_t is split over m = ceil(S_t / max_golden_rows) one-shot shuffler runs, each
with --max_gen=E_t --train_window_size=W_t --p=S_t / (m * rows in the window).

All goldens are planned up front from the source as listed at start (the source is
treated as static) and built by up to --parallel concurrent shuffler runs, at most
--max_pending ahead of the slowest trainer. Raw chunks are downloaded from R2
into --work_dir/chunks just ahead of the window and removed once no remaining
golden needs them; goldens go to --work_dir/goldens with a manifest and are
removed once all --num_consumers trainers mark them `.trained[.<tag>]`.
Restart-safe: goldens with a manifest or a .consumed marker are skipped. R2 is
only read.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import time

from absl import flags, logging
from pathlib import Path

from rl_loop.shuffle_metadata import training_window_size

FLAGS = flags.FLAGS

flags.DEFINE_string("bin_path", "", "Path to the shuffler binary.")
flags.DEFINE_string("source", "", "rclone path of the raw self-play chunks.")
flags.DEFINE_string("work_dir", "", "Local dir; uses <work_dir>/chunks and /goldens.")
flags.DEFINE_integer("start_gen", -1, "Window end of step 0.")
flags.DEFINE_integer("gens_per_step", 5, "Generations the window end moves per step.")
flags.DEFINE_float("reuse", 2.0, "Training samples per new data row.")
flags.DEFINE_integer("initial_samples", 1_000_000, "Samples for step 0.")
flags.DEFINE_integer(
    "max_golden_rows", 2_000_000, "Rows per golden (shuffler cap 2.048M)."
)
flags.DEFINE_integer(
    "max_pending", 3, "Untrained goldens to keep ahead of the trainer."
)
flags.DEFINE_integer(
    "parallel",
    1,
    "Shuffler runs in flight at once.",
)
flags.DEFINE_integer(
    "num_consumers",
    1,
    "Trainers sharing these goldens (each marks chunk_N.trained[.<tag>]).",
)
flags.DEFINE_integer(
    "end_gen",
    0,
    "If > 0: last window end (else: the source tip as listed at start).",
)
flags.DEFINE_integer(
    "window_rows",
    0,
    "If > 0: fixed training window (rows) instead of the source run's formula.",
)
flags.DEFINE_bool(
    "plan_only",
    False,
    "Print the step plan and total samples (for --lr_wsd_total_samples), then exit.",
)

SP_CHUNK_RE = re.compile(r"gen(\d+)_b(\d+)_g(\d+)_n(\d+)_t(\d+)_(.*)\.tfrecord\.zz")


def list_chunks() -> list[tuple[int, int, int, str]]:
    """(gen, timestamp, num_rows, name) of every raw chunk at the source."""
    out = subprocess.run(
        ["rclone", "lsf", FLAGS.source, "--files-only", "--include", "*.tfrecord.zz"],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    ).stdout.split()
    chunks = []
    for name in out:
        m = SP_CHUNK_RE.fullmatch(name)
        if m:
            chunks.append((int(m[1]), int(m[5]), int(m[4]), name))
    return chunks


def window_files(chunks, end_gen: int, window: int):
    """Mirrors TfRecordWatcher::PopulateInitialTrainingWindow: newest files
    (gen, then timestamp) up to `end_gen` until `window` rows are covered."""
    files, rows = [], 0
    for c in sorted((c for c in chunks if c[0] <= end_gen), reverse=True):
        if rows >= window:
            break
        files.append(c)
        rows += c[2]
    return files, rows


def run_shuffler(chunk_dir: Path, idx: int, end_gen: int, window: int, p: float):
    cmd = [
        FLAGS.bin_path,
        f"--data_path={chunk_dir}",
        f"--gen={idx}",
        "--games_this_gen=1",
        f"--train_window_size={window}",
        f"--p={p}",
        "--run_continuously=false",
        "--is_local=false",
        f"--max_gen={end_gen}",
    ]
    logging.info("Running " + " ".join(cmd))
    # stdin must stay open: any line (or EOF) on stdin tells the shuffler to stop.
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"shuffler exited {rc}")


def _window(n_t: int) -> int:
    return FLAGS.window_rows if FLAGS.window_rows > 0 else training_window_size(n_t)


def _samples(t: int, new_rows: int) -> int:
    return FLAGS.initial_samples if t == 0 else int(FLAGS.reuse * new_rows)


def jobs(chunks) -> list[dict]:
    """Every golden to build, in order: one entry per shuffler run."""
    rows_through = lambda g: sum(c[2] for c in chunks if c[0] <= g)
    tip = max(c[0] for c in chunks) - 1
    last = min(FLAGS.end_gen, tip) if FLAGS.end_gen > 0 else tip
    out, t = [], 0
    while FLAGS.start_gen + t * FLAGS.gens_per_step <= last:
        end_gen = FLAGS.start_gen + t * FLAGS.gens_per_step
        n_t = rows_through(end_gen)
        samples = _samples(t, n_t - rows_through(end_gen - FLAGS.gens_per_step))
        window = _window(n_t)
        files, window_rows = window_files(chunks, end_gen, window)
        m = max(1, math.ceil(samples / FLAGS.max_golden_rows))
        p = min(1.0, samples / (m * window_rows))
        min_gen = min(c[0] for c in files)
        for j in range(m):
            out.append(
                dict(
                    step=t,
                    end_gen=end_gen,
                    golden_in_step=j,
                    goldens_in_step=m,
                    last_of_step=(j == m - 1),
                    samples_target=samples // m,
                    step_samples=samples,
                    p=p,
                    window=window,
                    window_rows=window_rows,
                    min_gen=min_gen,
                    files=[c[3] for c in files],
                )
            )
        t += 1
    return out


def plan(chunks) -> int:
    """Logs every step's window end, window and samples; prints and returns the
    run's total samples."""
    total = 0
    for job in jobs(chunks):
        if job["golden_in_step"] == 0:
            total += job["step_samples"]
            logging.info(
                f"step {job['step']}: end_gen {job['end_gen']} window {job['window']} "
                f"samples {job['step_samples']} goldens {job['goldens_in_step']} total {total}"
            )
    print(f"total_samples {total}")
    return total


def _fetch(work: Path, chunk_dir: Path, names) -> None:
    need = [n for n in names if not (chunk_dir / n).exists()]
    if not need:
        return
    lst = work / "fetch_list.txt"
    lst.write_text("\n".join(need) + "\n")
    subprocess.run(
        [
            "rclone",
            "copy",
            FLAGS.source,
            str(chunk_dir),
            "--files-from",
            str(lst),
            "--transfers",
            "64",
            "--checkers",
            "64",
        ],
        check=True,
    )


def _sweep_consumed(golden_dir: Path) -> None:
    stems = {m.name.split(".")[0] for m in golden_dir.glob("chunk_*.trained*")}
    for stem in stems:
        markers = list(golden_dir.glob(f"{stem}.trained*"))
        if len(markers) < FLAGS.num_consumers:
            continue
        for ext in (".tfrecord.zz", ".size", ".json"):
            (golden_dir / (stem + ext)).unlink(missing_ok=True)
        for m in markers:
            m.unlink(missing_ok=True)
        (golden_dir / f"{stem}.consumed").touch()


def build_goldens() -> None:
    """Build every golden (see the module docstring); returns when all are consumed."""
    from concurrent.futures import ThreadPoolExecutor

    for name in ("source", "bin_path", "work_dir"):
        assert getattr(FLAGS, name), f"--{name} is required to build goldens"
    assert FLAGS.start_gen >= 0, "--start_gen is required to build goldens"
    work = Path(FLAGS.work_dir)
    chunk_dir, golden_dir = work / "chunks", work / "goldens"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    golden_dir.mkdir(parents=True, exist_ok=True)
    todo = jobs(list_chunks())
    logging.info(
        f"{len(todo)} goldens over {todo[-1]['step'] + 1} steps, window ends [{FLAGS.start_gen}, {todo[-1]['end_gen']}]"
    )

    def done(k):
        return (golden_dir / f"chunk_{k:04d}.json").exists() or (
            golden_dir / f"chunk_{k:04d}.consumed"
        ).exists()

    def build(k):
        job = todo[k]
        # The shuffler's own temp/output names are keyed by --gen, so runs don't collide.
        run_shuffler(chunk_dir, k, job["end_gen"], job["window"], job["p"])
        manifest = {x: job[x] for x in job if x not in ("files", "step_samples")}
        tmp = golden_dir / f"chunk_{k:04d}.json.tmp"
        tmp.write_text(json.dumps(manifest))
        tmp.replace(golden_dir / f"chunk_{k:04d}.json")
        logging.info(f"golden {k} ready (step {job['step']}, end_gen {job['end_gen']})")

    pool = ThreadPoolExecutor(max_workers=FLAGS.parallel)
    inflight = {}  # k -> future
    k_next = 0
    while True:
        _sweep_consumed(golden_dir)
        for k, f in list(inflight.items()):
            if f.done():
                f.result()  # re-raise shuffler failures
                del inflight[k]
        while k_next < len(todo) and done(k_next):
            k_next += 1
        # Lowest golden not yet consumed by every trainer bounds how far ahead we build.
        lo = next(
            (
                k
                for k in range(len(todo))
                if not (golden_dir / f"chunk_{k:04d}.consumed").exists()
            ),
            len(todo),
        )
        if lo == len(todo):
            (golden_dir / "DONE").touch()
            logging.info("All goldens consumed; done.")
            return
        # Submit the next batch; one rclone call fetches all of its raw chunks
        # (each call pays a fixed ~1.5 min, so per-golden fetches serialize).
        batch = []
        k = k_next
        while (
            k < len(todo)
            and len(inflight) + len(batch) < FLAGS.parallel
            and k < lo + FLAGS.max_pending
        ):
            if not done(k):
                batch.append(k)
            k += 1
        if batch:
            _fetch(
                work, chunk_dir, sorted({f for b in batch for f in todo[b]["files"]})
            )
            for b in batch:
                inflight[b] = pool.submit(build, b)
            k_next = batch[-1] + 1
        # Raw chunks no longer needed by any golden still to be built.
        need = [todo[k]["min_gen"] for k in inflight]
        if k_next < len(todo):
            need.append(todo[k_next]["min_gen"])
        keep_from = min(need) if need else 10**9
        for f in chunk_dir.glob("*.tfrecord.zz"):
            mm = SP_CHUNK_RE.fullmatch(f.name)
            if mm and int(mm[1]) < keep_from:
                f.unlink()
        if k_next >= len(todo) and not inflight:
            (golden_dir / "DONE").touch()  # all built; trainers finish the rest
        time.sleep(10)
