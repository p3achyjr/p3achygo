"""
Self-play on a second machine, connected to the training node through rclone.

Roles (--role):
- publish (node): when models/ gets a new model, upload its ONNX, then LATEST.json.
- pull (node): download finished chunks of the remote worker into chunks/.
- work (second machine): follow LATEST.json, build the engine for the local GPU,
  run sp_loop with it, upload finished chunks.

Order rule: a chunk's .done file is always written last, on the remote and on the
node. The shuffler ignores a chunk without its .done file.

The run does not depend on the worker. If it stops, the node makes all the games.
Pause the worker with a file named PAUSE in its --local_run_dir.

Usage (node):   python -m python.rl_loop.remote_sp --role=publish --run_id=v4 \
                  --local_run_dir=<node run dir> --remote=r2:<bucket>/<dir>
                (and the same with --role=pull)
Usage (worker): python -m python.rl_loop.remote_sp --role=work --run_id=v4 \
                  --local_run_dir=<scratch dir> --remote=<same> --bin_dir=<build dir> \
                  --val_ds_path=<val.tfrecord.zz>
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import time

import gcs_utils as gcs
import rl_loop.config as config_module
import rl_loop.fs_utils as fs

from absl import app, flags, logging
from pathlib import Path
from queue import Queue
from rl_loop.constants import SELFPLAY_BATCH_SIZE
from threading import Thread

FLAGS = flags.FLAGS

flags.DEFINE_enum(
    "role", None, ["publish", "pull", "work"], "See the module docstring."
)
flags.DEFINE_string("run_id", "", "Run ID (config/<run_id>.json).")
flags.DEFINE_string("local_run_dir", "", "Run dir on this machine.")
flags.DEFINE_string("remote", "", "rclone path that both machines use.")
flags.DEFINE_string(
    "bin_dir", "", "work: dir with selfplay and build_and_run_trt_engine."
)
flags.DEFINE_string("val_ds_path", "", "work: val set for the engine build.")
flags.DEFINE_integer("gpu", 0, "work: GPU index.")
flags.DEFINE_integer(
    "max_gen_lag", 2, "pull: skip chunks more than this many gens old."
)
flags.DEFINE_float("stale_hours", 6.0, "work: stop if LATEST.json is older than this.")
flags.DEFINE_integer("poll_s", 30, "Poll interval.")

LATEST = "LATEST.json"
MODEL_DIR = "models"
CHUNK_DIR = "chunks"
PROJ_ROOT = Path(__file__).parent.parent.parent

_stop = False


def code_id(run_id: str) -> str:
    """Hash of everything that decides how self-play plays: C++ sources, the
    self-play loop and the run config. Both machines must have the same."""
    files = sorted(
        p for p in (PROJ_ROOT / "cc").rglob("*") if p.suffix in (".cc", ".h", ".txt")
    )
    files += [PROJ_ROOT / "python/rl_loop" / f for f in ("sp_loop.py", "constants.py")]
    files.append(PROJ_ROOT / "config" / f"{run_id}.json")
    h = hashlib.md5()
    for p in files:
        h.update(str(p.relative_to(PROJ_ROOT)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def rclone(*args: str) -> str:
    env = {**os.environ, "RCLONE_S3_NO_CHECK_BUCKET": "true"}
    return subprocess.run(
        ["rclone", *args], check=True, capture_output=True, text=True, env=env
    ).stdout


def list_done(remote: str) -> set[str]:
    """Stems of the finished chunks on the remote."""
    try:
        out = rclone("lsf", "--files-only", f"{remote}/{CHUNK_DIR}")
    except subprocess.CalledProcessError as e:
        if "directory not found" in e.stderr:  # nothing uploaded yet
            return set()
        raise
    return {f[: -len(".done")] for f in out.split() if f.endswith(".done")}


def publish_once(run_id: str, run_dir: Path, remote: str, last_gen: int) -> int:
    """Uploads the newest promoted model if it is newer than `last_gen`."""
    gen = fs.get_most_recent_model(run_id)
    if gen <= last_gen:
        return last_gen
    name = f"model_{gen:04d}.onnx"
    onnx = run_dir / gcs.MODEL_CANDS_DIR / "_onnx" / name
    rclone("copyto", str(onnx), f"{remote}/{MODEL_DIR}/{name}")
    latest = run_dir / LATEST
    latest.write_text(
        json.dumps(
            {
                "gen": gen,
                "onnx": name,
                "md5": md5(onnx),
                "code_id": code_id(run_id),
                "time": time.time(),
            }
        )
    )
    rclone("copyto", str(latest), f"{remote}/{LATEST}")
    logging.info(f"Published gen {gen}.")
    return gen


def pull_once(run_id: str, run_dir: Path, remote: str, max_gen_lag: int) -> int:
    """Moves new remote chunks into chunks/. Returns the number of chunks."""
    chunk_dir = run_dir / gcs.SP_CHUNK_DIR
    staging = run_dir / "remote_staging"
    staging.mkdir(exist_ok=True)
    min_gen = fs.get_most_recent_model(run_id) - max_gen_lag
    num_pulled = 0
    for stem in sorted(list_done(remote)):
        match = gcs.SP_CHUNK_RE.fullmatch(f"{stem}.tfrecord.zz")
        if (
            not match
            or int(match.group(1)) < min_gen
            or (chunk_dir / f"{stem}.done").exists()
        ):
            continue
        for ext in ("tfrecord.zz", "done"):
            name = f"{stem}.{ext}"
            rclone("copyto", f"{remote}/{CHUNK_DIR}/{name}", str(staging / name))
            os.replace(staging / name, chunk_dir / name)
        num_pulled += 1
        logging.info(f"Pulled {stem}.")
    return num_pulled


def upload_once(run_dir: Path, remote: str, uploaded: set[str]) -> int:
    """Uploads finished local chunks. Returns the number of chunks."""
    chunk_dir = run_dir / gcs.SP_CHUNK_DIR
    new = sorted(p.stem for p in chunk_dir.glob("*.done") if p.stem not in uploaded)
    for stem in new:
        for ext in ("tfrecord.zz", "done"):
            name = f"{stem}.{ext}"
            rclone("copyto", str(chunk_dir / name), f"{remote}/{CHUNK_DIR}/{name}")
        uploaded.add(stem)
        logging.info(f"Uploaded {stem}.")
    return len(new)


class Worker:
    """Runs sp_loop on the newest published model."""

    def __init__(self, run_id: str, run_dir: Path, remote: str):
        self.run_id, self.run_dir, self.remote = run_id, run_dir, remote
        self.onnx_dir = run_dir / gcs.MODEL_CANDS_DIR / "_onnx"
        self.onnx_dir.mkdir(parents=True, exist_ok=True)
        self.code_id = code_id(run_id)
        self.num_generations = config_module.parse(run_id).num_generations
        self.gen = -1  # gen that self-play runs on, -1 if it does not run
        self.queue = self.thread = None

    def prepare(self, latest: dict):
        """Downloads the model and builds its engine. sp_loop reads the model gen
        from models/ and the chunk gen from goldens/, so both get a marker file."""
        gen = latest["gen"]
        onnx = self.onnx_dir / latest["onnx"]
        trt = onnx.with_suffix(".trt")
        if not trt.exists():
            rclone("copyto", f"{self.remote}/{MODEL_DIR}/{onnx.name}", str(onnx))
            if md5(onnx) != latest["md5"]:
                raise RuntimeError(f"md5 mismatch for {onnx.name}")
            tmp = f"{onnx.stem}.tmp"
            subprocess.run(
                [
                    f"{FLAGS.bin_dir}/build_and_run_trt_engine",
                    f"--onnx_path={onnx}",
                    f"--ds_path={FLAGS.val_ds_path}",
                    f"--batch_size={SELFPLAY_BATCH_SIZE}",
                    f"--out_dir={self.onnx_dir}",
                    f"--engine_name={tmp}",
                ],
                check=True,
                capture_output=True,
            )
            os.replace(self.onnx_dir / tmp, trt)
        (self.run_dir / gcs.MODELS_DIR / f"model_{gen:04d}.pt").touch()
        size_name = gcs.GOLDEN_CHUNK_SIZE_FORMAT.format(gen)
        (self.run_dir / gcs.GOLDEN_CHUNK_DIR / size_name).touch()

    def start(self, gen: int):
        import rl_loop.sp_loop as sp

        self.queue, self.gen = Queue(), gen
        self.thread = Thread(
            target=sp.loop,
            args=(
                f"{FLAGS.bin_dir}/selfplay",
                self.run_id,
                str(self.run_dir),
                SELFPLAY_BATCH_SIZE,
                self.queue,
            ),
            kwargs={"gpu_device": FLAGS.gpu},
        )
        self.thread.start()
        logging.info(f"Self-play started on gen {gen}.")

    def stop(self):
        """Stops self-play. Finished games are flushed."""
        if self.thread is None:
            return
        self.queue.put(())
        self.thread.join()
        logging.info(f"Self-play stopped on gen {self.gen}.")
        self.thread, self.gen = None, -1

    def step(self):
        if (self.run_dir / "PAUSE").exists():
            self.stop()
            return
        text = rclone("cat", f"{self.remote}/{LATEST}")
        if not text:  # rclone cat of a missing file: empty output, exit code 0
            logging.info(f"No {LATEST} yet.")
            return
        latest = json.loads(text)
        if latest["code_id"] != self.code_id:
            self.stop()
            raise RuntimeError("code or config differs from the node, not playing")
        if time.time() - latest["time"] > FLAGS.stale_hours * 3600:
            self.stop()
            logging.warning(f"LATEST.json (gen {latest['gen']}) is stale, not playing.")
            return
        if latest["gen"] >= self.num_generations:
            self.stop()  # the node needs no more games
            return
        if self.thread is not None and not self.thread.is_alive():
            logging.error("Self-play thread died. Restarting it.")
            self.thread, self.gen = None, -1
        if latest["gen"] != self.gen:
            self.prepare(latest)  # the old model keeps playing during the build
            self.stop()
            self.start(latest["gen"])


def run_forever(step):
    """Calls step() every --poll_s seconds until SIGTERM/SIGINT. A failed step
    (network, R2, engine build) is logged and tried again."""
    while not _stop:
        try:
            step()
        except Exception as e:
            err = getattr(e, "stderr", None) or ""
            err = err if isinstance(err, str) else err.decode(errors="replace")
            logging.exception(f"Step failed: {err[-500:]}")
        for _ in range(FLAGS.poll_s):
            if _stop:
                break
            time.sleep(1)


def main(_):
    def on_signal(*_):
        global _stop
        _stop = True

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    run_dir = Path(FLAGS.local_run_dir)
    fs.configure_fs(mode="local", local_path=str(run_dir))
    fs.ensure_local_dirs(str(run_dir))
    run_id, remote = FLAGS.run_id, FLAGS.remote.rstrip("/")

    if FLAGS.role == "publish":
        last = {"gen": -1}

        def step():
            last["gen"] = publish_once(run_id, run_dir, remote, last["gen"])

        run_forever(step)
    elif FLAGS.role == "pull":
        run_forever(lambda: pull_once(run_id, run_dir, remote, FLAGS.max_gen_lag))
    else:
        worker = Worker(run_id, run_dir, remote)
        # Chunks on the remote are done. Anything else on disk is uploaded again.
        uploaded = set()

        def step():
            if not uploaded:
                uploaded.update(list_done(remote))
            upload_once(run_dir, remote, uploaded)
            worker.step()

        run_forever(step)
        worker.stop()
        upload_once(run_dir, remote, uploaded)


if __name__ == "__main__":
    flags.mark_flags_as_required(["role", "run_id", "local_run_dir", "remote"])
    app.run(main)
