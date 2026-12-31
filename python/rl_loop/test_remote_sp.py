"""remote_sp without a GPU or R2: a local directory is the rclone remote."""

import json
import os
import shutil
import sys
import tempfile
import time

from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
os.environ.setdefault("P3ACHYGO_BACKEND", "torch")
import rl_loop.fs_utils as fs  # noqa: E402
import rl_loop.remote_sp as rsp  # noqa: E402

from absl import flags  # noqa: E402

RUN = "v4"


def chunk(gen, worker="AAAA", batch=0):
    return f"gen{gen:04d}_b{batch:03d}_g384_n00010_t123_{worker}"


def make_run_dir(root, name, gen=850):
    d = Path(root, name)
    d.mkdir()
    fs.configure_fs(mode="local", local_path=str(d))
    fs.ensure_local_dirs(str(d))
    (d / f"models/model_{gen:04d}.pt").touch()
    (d / "model_cands/_onnx").mkdir()
    (d / f"model_cands/_onnx/model_{gen:04d}.onnx").write_text(f"net {gen}")
    return d


def put(d, stem, done=True):
    (d / f"{stem}.tfrecord.zz").write_text(stem)
    if done:
        (d / f"{stem}.done").touch()


def test_publish(root):
    node, remote = make_run_dir(root, "node_pub"), f"{root}/r_pub"
    assert rsp.publish_once(RUN, node, remote, -1) == 850
    latest = json.loads(Path(remote, "LATEST.json").read_text())
    assert latest["gen"] == 850 and latest["code_id"] == rsp.code_id(RUN)
    assert latest["md5"] == rsp.md5(Path(remote, "models/model_0850.onnx"))
    # No new model: LATEST.json stays as it is.
    os.remove(f"{remote}/LATEST.json")
    assert rsp.publish_once(RUN, node, remote, 850) == 850
    assert not Path(remote, "LATEST.json").exists()


def test_chunks_go_from_worker_to_node(root):
    worker, remote = make_run_dir(root, "worker"), f"{root}/r_ch"
    assert rsp.list_done(remote) == set()
    put(worker / "chunks", chunk(850))
    put(worker / "chunks", chunk(850, batch=1), done=False)  # still being written
    uploaded = set()
    assert rsp.upload_once(worker, remote, uploaded) == 1
    assert rsp.upload_once(worker, remote, uploaded) == 0
    assert rsp.list_done(remote) == {chunk(850)}

    put(Path(remote, "chunks"), chunk(847))  # too old
    put(Path(remote, "chunks"), chunk(848, "BBBB"))
    put(Path(remote, "chunks"), chunk(850, "CCCC"), done=False)  # upload in progress
    node = make_run_dir(root, "node_ch")
    assert rsp.pull_once(RUN, node, remote, max_gen_lag=2) == 2
    assert rsp.pull_once(RUN, node, remote, max_gen_lag=2) == 0
    got = sorted(p.name for p in (node / "chunks").iterdir())
    want = [chunk(848, "BBBB"), chunk(850)]
    assert got == sorted(f"{s}.{e}" for s in want for e in ("done", "tfrecord.zz"))
    assert (node / "chunks" / f"{chunk(850)}.tfrecord.zz").read_text() == chunk(850)


def test_worker_decisions(root):
    remote = Path(root, "r_w")
    remote.mkdir()
    run_dir = make_run_dir(root, "w_dec")
    w = rsp.Worker(RUN, run_dir, str(remote))
    # Nothing published yet: `rclone cat` gives empty output on R2.
    Path(remote, "LATEST.json").touch()
    w.step()
    calls = []
    w.prepare = lambda latest: calls.append(("prepare", latest["gen"]))
    w.stop = lambda: calls.append("stop") or setattr(w, "gen", -1)
    w.start = lambda gen: calls.append(("start", gen)) or setattr(w, "gen", gen)

    def step(**kw):
        calls.clear()
        latest = {"gen": 850, "code_id": w.code_id, "time": time.time(), **kw}
        Path(remote, "LATEST.json").write_text(json.dumps(latest))
        w.step()
        return list(calls)

    assert step() == [("prepare", 850), "stop", ("start", 850)]
    assert step() == []
    assert step(gen=851) == [("prepare", 851), "stop", ("start", 851)]
    assert step(gen=851, time=time.time() - 7 * 3600) == ["stop"]
    assert step(gen=1200) == ["stop"]
    try:
        step(code_id="other")
        raise AssertionError("a different code_id must raise")
    except RuntimeError:
        assert calls == ["stop"]
    (run_dir / "PAUSE").touch()
    assert step() == ["stop"]
    (run_dir / "PAUSE").unlink()
    assert step()[-1] == ("start", 850)


def test_failed_step_is_tried_again(root):
    calls = []

    def step():
        calls.append(1)
        rsp._stop = len(calls) == 3
        raise ValueError("bad step")

    rsp.run_forever(step)
    rsp._stop = False
    assert len(calls) == 3


if __name__ == "__main__":
    flags.FLAGS(
        [
            "test",
            "--role=work",
            "--run_id=v4",
            "--local_run_dir=x",
            "--remote=x",
            "--poll_s=0",
        ]
    )
    for f in (
        test_publish,
        test_chunks_go_from_worker_to_node,
        test_worker_decisions,
        test_failed_step_is_tried_again,
    ):
        root = tempfile.mkdtemp()
        f(root)
        shutil.rmtree(root)
        print("ok", f.__name__)
