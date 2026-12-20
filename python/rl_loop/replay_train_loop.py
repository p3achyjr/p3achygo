"""
Replay training: train a model on an existing run's self-play data, rebuilt as a
sliding training window (a fixed number of training samples per new data row),
without new self-play and without the run's own goldens.

  --role=all    (default) start the golden builder (`replay_build_goldens.py`) as a
                subprocess (log: <work_dir>/builder.log) and train on its goldens.
  --role=build  only build goldens, e.g. one builder for several trainers
                (--num_consumers=N; each trainer --role=train with its own
                --consumer_tag).
  --role=train  only train, on goldens another process builds in --golden_dir
                (default <work_dir>/goldens).
  --plan_only   print the builder's step plan and total samples (the value for
                --lr_wsd_total_samples), then exit.

The builder writes goldens `chunk_NNNN.tfrecord.zz` with a manifest
`chunk_NNNN.json`, in index order. The trainer trains one epoch on each, in
order, and differs from `train_loop.py` in three ways:

  - LR follows a sample-keyed schedule (`lr_scale_auto2` step decay and
    the 2M-sample warmup), rescaled so the first
    stage is --base_lr; or, with --lr_wsd_total_samples, warmup-stable-decay;
    or, with --lr_gen_steps, a step schedule by the golden's window-end gen
    (times the same warmup). The config's lr_schedule / lr_warmup are not used.
  - SWA is decoupled from golden boundaries: the live weights are folded into
    the SWA every --swa_period_batches batches with momentum SWA_MOMENTUM.
  - An SWA model (with recomputed BN statistics) is saved when a manifest marks
    the last golden of a replay step, named by the step's window-end generation.
    A live checkpoint (with optimizer) is saved at those step ends whose gen is
    divisible by --live_ckpt_every_gens.
"""

from __future__ import annotations

import json
import multiprocessing
import subprocess
import sys
import time

import torch

import backend_shim
import train
from dataset import ChunkDataset
from backend_shim import (
    configure_gpu,
    load_with_optimizer,
    save_model,
    summary,
    compile_for_training,
    LIVE_MODEL_NAME,
    MODEL_EXT,
)
import rl_loop.model_utils as model_utils
import rl_loop.config
from rl_loop.train import SWA_MOMENTUM, EPOCHS_PER_GEN, MOMENTUM
from loss_coeffs import LossCoeffs
from weight_snapshot import WeightSnapshotManager

from absl import app, flags, logging
from pathlib import Path

# train_loop defines --run_id/--models_dir/--val_ds_path; the trunk-norm and
# norm-control flags come from rl_loop.norm_control.
import rl_loop.norm_control as norm_control
import rl_loop.replay_build_goldens as builder
import rl_loop.train_loop as tl

FLAGS = flags.FLAGS

flags.DEFINE_enum(
    "role", "all", ["all", "build", "train"], "Build goldens, train, or both."
)
flags.DEFINE_string(
    "golden_dir", "", "--role=train: goldens directory (default <work_dir>/goldens)."
)
flags.DEFINE_string("state_path", "", "JSON file with trainer progress.")
flags.DEFINE_string(
    "consumer_tag",
    "",
    "If set, mark consumed goldens chunk_N.trained.<tag> (shared builder).",
)
flags.DEFINE_float("base_lr", 1e-4, "LR of the first schedule stage.")
flags.DEFINE_integer("swa_period_batches", 1000, "Batches between SWA updates.")
flags.DEFINE_string(
    "lr_gen_steps",
    "",
    "G1:lr1,G2:lr2,...: LR by the golden's window-end gen (lr of the first stage "
    "with gen <= Gi), times the sample warmup. Overrides the other schedules.",
)
flags.DEFINE_integer(
    "live_ckpt_every_gens",
    5,
    "Save models/_live/live_<gen> only at step ends whose window-end gen is "
    "divisible by this (the SWA model is saved at every step end).",
)
flags.DEFINE_float(
    "lr_wsd_total_samples",
    0,
    "If > 0: warmup-stable-decay (Hagele et al. 2024): sample-based warmup, hold "
    "--base_lr, then decay to 0 over the last --lr_wsd_decay_frac of this many samples.",
)
flags.DEFINE_float(
    "lr_wsd_decay_frac", 0.2, "WSD: fraction of total samples spent decaying."
)
flags.DEFINE_enum("lr_wsd_shape", "1-sqrt", ["1-sqrt", "linear"], "WSD cooldown shape.")

POLL_INTERVAL_S = 30

# Sample-keyed LR tables: (global_step_samples upper bound, factor).
_LR_WARMUP = [
    (250_000, 1 / 20),
    (500_000, 1 / 14),
    (750_000, 1 / 10),
    (1_000_000, 1 / 7),
    (1_250_000, 1 / 5),
    (1_500_000, 1 / 3),
    (1_750_000, 1 / 2),
    (2_000_000, 1 / 1.4),
]
_LR_SCALE_AUTO2 = [
    (20e6, 12.0),
    (40e6, 9.0),
    (70e6, 6.0),
    (100e6, 4.0),
    (140e6, 3.0),
    (180e6, 2.0),
    (220e6, 1.5),
    (260e6, 1.0),
    (300e6, 0.7),
    (350e6, 0.5),
    (400e6, 0.35),
    (450e6, 0.25),
    (500e6, 0.18),
    (550e6, 0.12),
    (600e6, 0.08),
]
_LR_SCALE_AUTO2_FINAL = 0.05


def sample_lr(samples: float, base_lr: float) -> float:
    """lr_scale_auto2 step decay x warmup, rescaled so the first stage is `base_lr`."""
    factor = _LR_SCALE_AUTO2_FINAL
    for bound, f in _LR_SCALE_AUTO2:
        if samples < bound:
            factor = f
            break
    return base_lr * (factor / _LR_SCALE_AUTO2[0][1]) * _warmup(samples)


def wsd_lr(
    samples: float, base_lr: float, total: float, frac: float, shape: str
) -> float:
    """Warmup-stable-decay: sample warmup x base_lr, then decay to 0 over the last `frac` of `total`."""
    start = total * (1 - frac)
    x = min(max((samples - start) / (total - start), 0.0), 1.0)
    decay = 1 - x**0.5 if shape == "1-sqrt" else 1 - x
    return base_lr * decay * _warmup(samples)


def gen_lr(spec: str, gen: int) -> float:
    """LR for window-end gen `gen` under --lr_gen_steps `spec` ("G1:lr1,G2:lr2,...")."""
    for stage in spec.split(","):
        g, lr = stage.split(":")
        if gen <= int(g):
            return float(lr)
    raise ValueError(f"gen {gen} past --lr_gen_steps {spec}")


def _warmup(samples: float) -> float:
    for bound, w in _LR_WARMUP:
        if samples < bound:
            return w
    return 1.0


class _SampleKeyedLR:
    """LR callable for the optimizer (called with its own step counter).
    `batch_num0` is the run's batch counter when optimizer step `opt_step0` runs."""

    def __init__(self, base_lr, batch_size, batch_num0, opt_step0, gen=None):
        self.base_lr, self.batch_size = base_lr, batch_size
        self.batch_num0, self.opt_step0 = batch_num0, opt_step0
        self.gen = gen  # the golden's window-end gen (for --lr_gen_steps)

    def __call__(self, opt_step=None):
        step = self.opt_step0 if opt_step is None else opt_step
        batch = self.batch_num0 + (step - self.opt_step0)
        if FLAGS.lr_gen_steps:
            return gen_lr(FLAGS.lr_gen_steps, self.gen) * _warmup(
                batch * self.batch_size
            )
        if FLAGS.lr_wsd_total_samples > 0:
            return wsd_lr(
                batch * self.batch_size,
                self.base_lr,
                FLAGS.lr_wsd_total_samples,
                FLAGS.lr_wsd_decay_frac,
                FLAGS.lr_wsd_shape,
            )
        return sample_lr(batch * self.batch_size, self.base_lr)

    def info(self) -> str:
        if FLAGS.lr_gen_steps:
            return f"gen steps {FLAGS.lr_gen_steps}, gen {self.gen}, now {self():.3g}"
        if FLAGS.lr_wsd_total_samples > 0:
            return (
                f"WSD {FLAGS.lr_wsd_shape} base {self.base_lr} total "
                f"{FLAGS.lr_wsd_total_samples:.4g} decay frac {FLAGS.lr_wsd_decay_frac}, now {self():.3g}"
            )
        return f"sample-keyed auto2, base {self.base_lr}, now {self():.3g}"


def _wait_for_golden(golden_dir: Path, idx: int, builder_proc=None):
    """Returns (chunk_path, manifest) or None when the builder is done."""
    chunk = golden_dir / f"chunk_{idx:04d}.tfrecord.zz"
    manifest = golden_dir / f"chunk_{idx:04d}.json"
    while not manifest.exists():
        if (golden_dir / "DONE").exists() and not manifest.exists():
            return None
        if builder_proc is not None and builder_proc.poll() not in (None, 0):
            raise RuntimeError(
                f"golden builder exited {builder_proc.returncode} (see its log)"
            )
        time.sleep(POLL_INTERVAL_S)
    return str(chunk), json.loads(manifest.read_text())


def _train_loop(golden_dir: Path, builder_proc=None):
    config = rl_loop.config.parse(FLAGS.run_id)
    logging.warning(
        f"Replay ignores the config's lr_schedule {config.lr_schedule} and lr_warmup; "
        f"LR is --base_lr {FLAGS.base_lr} with "
        + (
            f"WSD over {FLAGS.lr_wsd_total_samples:.4g} samples"
            if FLAGS.lr_wsd_total_samples > 0
            else "the sample-keyed auto2 schedule"
        )
        + "."
    )
    models_dir = Path(FLAGS.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    state_path = Path(FLAGS.state_path)
    state = (
        json.loads(state_path.read_text())
        if state_path.exists()
        else {"next_golden": 0, "batch_num": 0}
    )
    live_model_path = str(models_dir / LIVE_MODEL_NAME)
    swa_weights_path = models_dir / "swa_weights.pt"

    val_workers = min(8, max(1, multiprocessing.cpu_count() // 2))
    val_ds = ChunkDataset(FLAGS.val_ds_path, config.batch_size, num_workers=val_workers)

    if not Path(live_model_path).exists():
        logging.info(f"Creating new model from config '{config.model_config}'.")
        live_model = model_utils.new_model(
            "p3achygo", config.model_config, config.optimizer
        )
        norm_control.apply_at_creation(live_model)
        save_model(live_model, live_model_path)
    live_model, optimizer = load_with_optimizer(live_model_path)
    norm_control.check_loaded(live_model)
    norm_control.enable_brn(live_model, config.batch_size, state["batch_num"])
    swa_weights = (
        torch.load(swa_weights_path)
        if swa_weights_path.exists()
        else backend_shim.get_weights(live_model)
    )
    summary(live_model)
    live_model = compile_for_training(live_model)
    if norm_control.enabled():
        optimizer = tl._configure_norm_control(
            live_model, optimizer, config, 0, state["batch_num"]
        )

    loss_coeffs = LossCoeffs.RLCoeffs()
    loss_coeffs.w_outcome *= 0.4  # as rl_loop/train.py does for ConvMuon
    num_workers = min(8, max(1, multiprocessing.cpu_count() // 2))
    period = FLAGS.swa_period_batches

    while True:
        got = _wait_for_golden(golden_dir, state["next_golden"], builder_proc)
        if got is None:
            logging.info("Builder is done and all goldens are trained.")
            return
        chunk_path, manifest = got
        batch_num = state["batch_num"]
        # drop_last: fixed batch shape, so cudagraph trees don't record a new graph per golden.
        # Goldens mirrored from a run carry the exact record count as "samples";
        # without it, len() reads the shuffler's .size sidecar.
        ds = ChunkDataset(
            chunk_path,
            config.batch_size,
            num_workers=num_workers,
            drop_last=True,
            num_records=manifest.get("samples"),
        )
        num_batches = len(ds)

        inner = getattr(optimizer, "inner_optimizer", optimizer)
        lr_schedule = _SampleKeyedLR(
            FLAGS.base_lr,
            config.batch_size,
            batch_num,
            getattr(inner, "_global_step", 0),
            gen=manifest["end_gen"],
        )
        optimizer = backend_shim.make_optimizer(
            live_model, config, lr_schedule, True, loaded_state=optimizer
        )
        # Snapshot at local steps where the run's batch counter hits a multiple
        # of the SWA period.
        first = period - (batch_num % period)
        ss_manager = WeightSnapshotManager(list(range(first, num_batches + 1, period)))
        logging.info(
            f"Golden {state['next_golden']} ({manifest}): {num_batches} batches, "
            f"batch_num {batch_num}, LR {lr_schedule.info()}, "
            f"SWA snapshots at {ss_manager.ss_steps}"
        )
        inner = getattr(optimizer, "inner_optimizer", optimizer)
        logging.info(
            f"Optimizer {type(inner).__name__}: "
            f"aurora={getattr(inner, 'aurora', None)}, "
            f"wd={getattr(inner, 'weight_decay', None)}, "
            f"adam_wd={getattr(inner, 'adam_weight_decay', None)}, "
            f"adam_lr_ratio={getattr(inner, 'adam_lr_ratio', None)}, "
            f"momentum={getattr(inner, 'momentum', None)}, "
            f"wd_lr_exponent={getattr(inner, 'wd_lr_exponent', None)}"
        )
        if FLAGS.batch_renorm:
            from backend_torch.model_layers_common import set_brn_step

            set_brn_step(live_model.blocks, batch_num)
        batch_num, optimizer = train.train(
            live_model,
            ds,
            EPOCHS_PER_GEN,
            MOMENTUM,
            optimizer=optimizer,
            lr_schedule=lr_schedule,
            log_interval=100,
            mode=train.Mode.RL,
            coeffs=loss_coeffs,
            save_interval=None,
            save_path=None,
            is_gpu=True,
            batch_num=batch_num,
            ss_manager=ss_manager,
        )
        if ss_manager.snapshots:
            swa_weights = backend_shim.swa_avg_weights(
                [swa_weights] + ss_manager.snapshots, swa_momentum=SWA_MOMENTUM
            )

        if manifest.get("last_of_step"):
            end_gen = manifest["end_gen"]
            if norm_control.enabled():
                norm_control.log_norms(live_model, optimizer, end_gen)
            swa_model = backend_shim.clone_model(live_model)
            backend_shim.set_weights(swa_model, swa_weights)
            backend_shim.recompute_bn_statistics(swa_model, ds)
            logging.info(f"Validation, live model (window end gen {end_gen})...")
            train.val(live_model, mode=train.Mode.RL, val_ds=val_ds, batch_num=end_gen)
            logging.info(f"Validation, SWA model (window end gen {end_gen})...")
            train.val(swa_model, mode=train.Mode.RL, val_ds=val_ds, batch_num=end_gen)
            model_utils.save(swa_model, str(models_dir), end_gen)
            if end_gen % FLAGS.live_ckpt_every_gens == 0:
                live_ckpt_dir = models_dir / "_live"
                live_ckpt_dir.mkdir(exist_ok=True)
                save_model(
                    live_model,
                    str(live_ckpt_dir / f"live_{end_gen:04d}{MODEL_EXT}"),
                    optimizer=optimizer,
                )

        # Restart point: live + optimizer, SWA weights, then the state file last.
        save_model(live_model, live_model_path, optimizer=optimizer)
        torch.save(swa_weights, swa_weights_path)
        state = {"next_golden": state["next_golden"] + 1, "batch_num": batch_num}
        tmp = state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state))
        tmp.replace(state_path)
        # Marker for the builder: this golden has been consumed.
        tag = f".{FLAGS.consumer_tag}" if FLAGS.consumer_tag else ""
        (golden_dir / f"chunk_{state['next_golden'] - 1:04d}.trained{tag}").touch()


def main(_):
    if FLAGS.plan_only:
        builder.plan(builder.list_chunks())
        return
    if FLAGS.role == "build":
        builder.build_goldens()
        return
    for name in ("run_id", "models_dir", "val_ds_path", "state_path"):
        if not getattr(FLAGS, name):
            logging.error(f"No --{name} specified.")
            return
    if FLAGS.role == "train":
        if not (FLAGS.golden_dir or FLAGS.work_dir):
            logging.error("--role=train needs --golden_dir or --work_dir.")
            return
        golden_dir = Path(FLAGS.golden_dir or Path(FLAGS.work_dir, "goldens"))
        configure_gpu()
        _train_loop(golden_dir)
        return
    # --role=all: the builder runs as a subprocess with the same flags.
    assert not FLAGS.golden_dir, "--role=all uses <work_dir>/goldens; drop --golden_dir"
    assert FLAGS.num_consumers == 1, "--role=all has one trainer; --num_consumers=1"
    work = Path(FLAGS.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    with open(work / "builder.log", "a") as log:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "rl_loop.replay_train_loop",
                *sys.argv[1:],
                "--role=build",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )
    logging.info(f"Golden builder pid {proc.pid}, log {work / 'builder.log'}")
    try:
        configure_gpu()
        _train_loop(work / "goldens", proc)
        proc.wait()
    finally:
        if proc.poll() is None:
            proc.terminate()


if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)  # pytype: disable=attribute-error
    sys.stderr.reconfigure(line_buffering=True)  # pytype: disable=attribute-error
    app.run(main)
