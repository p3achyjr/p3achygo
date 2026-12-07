from __future__ import annotations

import math
import multiprocessing
from typing import Any
import train
import backend_shim
from dataset import ChunkDataset

from absl import logging
from constants import *
from lr_schedule import ConstantLRSchedule
from backend_shim import P3achyGoModel
from rl_loop.config import RunConfig
from weight_snapshot import WeightSnapshotManager
from loss_coeffs import LossCoeffs

EPOCHS_PER_GEN = 1
MOMENTUM = 0.9
SWA_MOMENTUM = 0.75


def get_ss_timestamps(num_batches):
    TARGET_INTERVAL = 1000
    if num_batches < 1500:
        return []
    num_snapshots = (num_batches - 501) // TARGET_INTERVAL
    interval = int(num_batches / (num_snapshots + 1))
    return [(i + 1) * interval for i in range(num_snapshots)]


# Sample-based LR warmup over the first 2M samples: (samples below, LR multiplier).
_LR_WARMUP = (
    (250_000, 1.0 / 20.0),
    (500_000, 1.0 / 14.0),
    (750_000, 1.0 / 10.0),
    (1_000_000, 1.0 / 7.0),
    (1_250_000, 1.0 / 5.0),
    (1_500_000, 1.0 / 3.0),
    (1_750_000, 1.0 / 2.0),
    (2_000_000, 1.0 / 1.4),
)


def lr_warmup_scale(samples: int) -> float:
    for limit, scale in _LR_WARMUP:
        if samples < limit:
            return scale
    return 1.0


class WarmupLRSchedule:
    """LR = base_lr x lr_warmup_scale(samples trained so far).

    The optimizer calls the schedule with its own step counter, which does not
    survive a restart, so samples are counted from the global `batch_num` at
    the start of this gen plus the steps taken since `step0` (the optimizer's
    counter at that point; set after the optimizer exists)."""

    def __init__(self, base_lr: float, batch_num: int, batch_size: int):
        self.base_lr = base_lr
        self.batch_num = batch_num
        self.batch_size = batch_size
        self.step0 = None

    def __call__(self, step=None):
        local = 0 if self.step0 is None or step is None else max(0, step - self.step0)
        samples = (self.batch_num + local) * self.batch_size
        return self.base_lr * lr_warmup_scale(samples)

    def info(self) -> str:
        return (
            f"sample warmup x base {self.base_lr} from batch {self.batch_num} "
            f"(now x{lr_warmup_scale(self.batch_num * self.batch_size):.4g})"
        )


def get_lr(config: RunConfig, model_gen: int) -> float:
    if config.lr_warmup or config.lr_growth_window <= 0:
        warmup_t = 1.0  # no per-gen growth window
    else:
        warmup_t = min(
            1.0, max(0.0, (model_gen - config.start_gen) / config.lr_growth_window)
        )
    lr_scale = 0.1 + 0.9 * warmup_t

    lr = config.lr
    next_gen, next_lr = None, None
    for gen, gen_lr in config.lr_schedule or []:
        if gen > model_gen:
            next_gen, next_lr = gen, gen_lr
            break
        lr = gen_lr

    window = config.lr_transition_window
    if window > 0 and next_gen is not None and (next_gen - model_gen) <= window:
        t = 0.5 * (1.0 - math.cos(math.pi * (1.0 - (next_gen - model_gen) / window)))
        lr = lr + t * (next_lr - lr)

    bs_scale = (
        math.sqrt(config.batch_size / 256)
        if config.optimizer == "muon"
        else config.batch_size / 256
    )
    return lr_scale * lr * bs_scale


def train_one_gen(
    live_model: P3achyGoModel,
    last_swa_model: P3achyGoModel,
    optimizer: Any,
    model_gen: int,
    chunk_path: str,
    val_ds: ChunkDataset,
    config: RunConfig,
    log_interval=100,
    is_gpu=True,
    batch_num=0,
    chunk_size=None,
    drop_last=False,
):
    """
    Trains through dataset held at `chunk_path`.
    """

    def get_ss_timestamps(num_batches: int) -> list[int]:
        TARGET_INTERVAL = 1000
        if num_batches < 1500:
            return []
        num_snapshots = (num_batches - 501) // TARGET_INTERVAL
        interval = int(num_batches / (num_snapshots + 1))
        return [(i + 1) * interval for i in range(num_snapshots)]

    batch_size = config.batch_size
    if config.lr_warmup:
        lr_schedule = WarmupLRSchedule(get_lr(config, model_gen), batch_num, batch_size)
    else:
        lr_schedule = ConstantLRSchedule(get_lr(config, model_gen))

    # `num_workers=0` would block the GPU on single-threaded tfrecord
    # decompression — 60% of step time on b8c128tfmr / RTX 5090. Empirically
    # 2 workers wins ~80%, 8 saturates; cap at hw_threads/2 to avoid
    # over-subscribing small boxes. See profile_workers_sweep.py for the
    # measurement.
    num_workers = min(8, max(1, multiprocessing.cpu_count() // 2))
    # drop_last (continuous train loop only): every training step is exactly `batch_size`.
    # In a long-lived process a partial last batch per worker gave a new shape almost every
    # gen, and cudagraph trees recorded + kept new graphs for each one (GPU memory grew until
    # OOM). Drops < num_workers*batch_size samples per gen. The per-gen subprocess
    # (train_one_gen.py, self-play) exits after each gen, so it keeps every sample.
    # `chunk_size` is the chunk's record count (the shuffler's .size file).
    ds = ChunkDataset(
        chunk_path,
        batch_size,
        num_workers=num_workers,
        drop_last=drop_last,
        num_records=chunk_size,
    )
    num_batches = len(ds)

    logging.info(f"Batch Size: {batch_size}")
    logging.info(f"Learning Rate Schedule: {lr_schedule.info()}")

    # `optimizer` is opaque — None on cold start, an in-memory optimizer
    # on in-process hot-reload, or a state_dict on cross-process resume.
    # `make_optimizer` sniffs the type internally.
    optimizer = backend_shim.make_optimizer(
        live_model, config, lr_schedule, is_gpu, loaded_state=optimizer
    )
    inner_optimizer = getattr(optimizer, "inner_optimizer", optimizer)
    if isinstance(lr_schedule, WarmupLRSchedule):
        lr_schedule.step0 = inner_optimizer._global_step
    if isinstance(inner_optimizer, backend_shim.ConvMuon):
        logging.info(
            f"Using ConvMuon Optimizer"
            f"\n  Learning Rate={inner_optimizer.learning_rate}"
            f"\n  Weight Decay={inner_optimizer.weight_decay}"
            f"\n  Effective Weight Decay={inner_optimizer.effective_weight_decay:.4g}"
            f"\n  AdamW Weight Decay={inner_optimizer.adam_weight_decay}"
            f"\n  Effective AdamW Weight Decay={inner_optimizer.effective_adam_weight_decay:.4g}"
            f"\n  AdamW LR Ratio={inner_optimizer.adam_lr_ratio}"
            f"\n  Head LR Factor={inner_optimizer.head_lr_factor}"
            f"\n  Momentum={inner_optimizer.momentum}"
            f"\n  Aurora={getattr(inner_optimizer, 'aurora', False)}"
            f"\n  WD Auto Scale={config.wd_auto_scale}"
            f"\n  WD LR Exponent={inner_optimizer.wd_lr_exponent}"
            f"\n  WD LR Max={inner_optimizer.wd_lr_max}"
            f"\n  Global ClipNorm={inner_optimizer.global_clipnorm}"
        )
    else:
        logging.info(
            f"Using SGD Optimizer"
            f"\n  Learning Rate={inner_optimizer.learning_rate}"
            f"\n  Momentum={getattr(inner_optimizer, 'momentum', None)}"
            f"\n  Global ClipNorm={inner_optimizer.global_clipnorm}"
        )

    ss_manager = WeightSnapshotManager(get_ss_timestamps(num_batches))
    last_swa_weights = backend_shim.get_weights(last_swa_model)
    loss_coeffs = LossCoeffs.RLCoeffs()
    if model_gen <= 100:
        # downweight some terms as at this point it is just noise.
        loss_coeffs.w_q_score *= 0.5
        loss_coeffs.w_q_score_err *= 0.5
        loss_coeffs.w_pi_soft *= 0.25
    if isinstance(inner_optimizer, backend_shim.ConvMuon):
        # observed severe overfitting for outcome head.
        loss_coeffs.w_outcome *= 0.4

    logging.info(f"Loss Coefficients: {loss_coeffs}")
    old_batch_num = batch_num
    _train_kwargs = dict(
        optimizer=optimizer,
        lr_schedule=lr_schedule,
        log_interval=log_interval,
        mode=train.Mode.RL,
        coeffs=loss_coeffs,
        save_interval=None,
        save_path=None,
        is_gpu=is_gpu,
        batch_num=batch_num,
        ss_manager=ss_manager,
    )
    batch_num, optimizer = train.train(
        live_model, ds, EPOCHS_PER_GEN, MOMENTUM, **_train_kwargs
    )

    print(
        f"SWA Momentum: {SWA_MOMENTUM}, "
        + f"Num Batches: {num_batches}, "
        + f"Num Batches in Chunk: {batch_num - old_batch_num}, "
        + f"Num Snapshots: {len(ss_manager.snapshots)}, "
        + f"Snapshots: {get_ss_timestamps(num_batches)}"
    )
    # num_batches_in_chunk = batch_num - old_batch_num
    # new_weights = model_utils.avg_weights(last_swa_weights, model.get_weights(),
    #                                       num_batches_in_chunk)
    new_weights = backend_shim.swa_avg_weights(
        [last_swa_weights]
        + ss_manager.snapshots
        + [backend_shim.get_weights(live_model)],
        swa_momentum=SWA_MOMENTUM,
    )
    print(f"Last Model: {model_gen}, Next Model: {model_gen + 1}")
    swa_model = backend_shim.clone_model(live_model)
    backend_shim.set_weights(swa_model, new_weights)
    backend_shim.recompute_bn_statistics(swa_model, ds)
    # model.set_weights(new_weights)
    logging.info(f"Running validation for live model...")
    train.val(live_model, mode=train.Mode.RL, val_ds=val_ds, batch_num=model_gen + 1)
    logging.info(f"Running validation for new model...")
    train.val(swa_model, mode=train.Mode.RL, val_ds=val_ds, batch_num=model_gen + 1)

    return batch_num, live_model, swa_model, optimizer
