"""
Norm control for the torch trainers (train_loop.py,
replay_train_loop.py, train_one_gen.py): adaptive weight decay on the trunk
weight matrices, per-group weight decay (input / output / noreg groups), optional
center-1 decay of trunk norm gammas, and no decay on trunk norm betas.

Adaptive WD and beta noreg are on by default. Adaptive WD needs a baseline norm
(the net's norm at initialization), read from --adaptive_wd_baseline_path
or <models_dir>/adaptive_baseline.json. The baseline is written automatically
only when training starts from the initial net (gen 0, batch 0); for a run
past that without a baseline file, training refuses to start unless
--adaptive_wd_init_baseline (write it from the current model) or
--noadaptive_wd is given.
"""

from __future__ import annotations

import json

from absl import flags, logging
from pathlib import Path

FLAGS = flags.FLAGS

flags.DEFINE_boolean(
    "adaptive_wd",
    True,
    "Adaptive WD on the trunk weight matrices: decay x "
    "2^(2 tanh(3 ln(norm / baseline))).",
)
flags.DEFINE_string(
    "adaptive_wd_baseline_path",
    "",
    "Adaptive WD baseline JSON {'norm', 'normal_norm', 'input_norm', ...}. "
    "Empty = <models_dir>/adaptive_baseline.json.",
)
flags.DEFINE_boolean(
    "adaptive_wd_init_baseline",
    False,
    "If the baseline file is missing and training starts past gen 0, write it "
    "from the current model instead of failing.",
)
flags.DEFINE_float(
    "gamma_center1_wd_factor",
    0.0,
    "If > 0, trunk BN gammas decay toward 1 at this factor x the muon WD "
    "(center-1 gamma weight decay; 0.25 is a typical value with Muon).",
)
flags.DEFINE_boolean(
    "trunk_beta_noreg", True, "No weight decay on trunk BN betas (noreg group)."
)


def trunk_roots(model) -> list:
    """Trunk modules: the blocks, plus fixscaleonenorm's trunk-final BN."""
    tfb = getattr(model, "trunk_final_bn", None)
    return [model.blocks] + ([tfb] if tfb is not None else [])


def trunk_bns(model) -> list:
    import torch

    return [
        m
        for r in trunk_roots(model)
        for m in r.modules()
        if isinstance(m, torch.nn.BatchNorm2d)
    ]


def trunk_gammas_betas(model) -> tuple:
    """Trunk norm gammas and betas: BatchNorm weight/bias, FixScaleNorm
    gamma/beta, FixScaleBatchNorm beta (it has no gamma)."""
    import torch
    from backend_torch.model_layers_common import FixScaleBatchNorm, FixScaleNorm

    gammas, betas = [], []
    for r in trunk_roots(model):
        for m in r.modules():
            if isinstance(m, FixScaleNorm):
                gammas += [m.gamma] if m.gamma is not None else []
                betas.append(m.beta)
            elif isinstance(m, FixScaleBatchNorm):
                betas.append(m.beta)
            elif isinstance(m, torch.nn.BatchNorm2d):
                gammas.append(m.weight)
                betas.append(m.bias)
    return gammas, betas


def trunk_weight_params(model) -> list:
    """Trunk weight matrices (ndim >= 2): the set whose norm adaptive WD holds."""
    return [p for p in model.blocks.parameters() if p.requires_grad and p.ndim >= 2]


def enabled(center1_rate: float = 0.0) -> bool:
    return bool(
        FLAGS.adaptive_wd
        or FLAGS.gamma_center1_wd_factor > 0
        or FLAGS.trunk_beta_noreg
        or center1_rate > 0
    )


def baseline_path(models_dir: str) -> Path:
    if FLAGS.adaptive_wd_baseline_path:
        return Path(FLAGS.adaptive_wd_baseline_path)
    return Path(models_dir, "adaptive_baseline.json")


def configure(
    live_model,
    optimizer,
    config,
    lr,
    is_gpu,
    model_gen,
    batch_num,
    models_dir,
    center1_rate: float = 0.0,
):
    """Build the optimizer if needed (so norm control is set before the first
    step) and configure adaptive WD, per-group WD, center-1 gamma WD and
    beta noreg. `optimizer` may be None, a state dict, or an optimizer object;
    `center1_rate` > 0 is train_one_gen's per-step gamma pull toward 1."""
    from backend_shim import make_optimizer
    from backend_torch.optimizer import wd_param_groups

    if optimizer is None or isinstance(optimizer, dict):
        optimizer = make_optimizer(
            live_model, config, lr, is_gpu, loaded_state=optimizer
        )
    inner = getattr(optimizer, "inner_optimizer", optimizer)
    weights = trunk_weight_params(live_model)
    # 2026-11-30: adaptive ratio measured on the "normal" weight-decay group
    # (trunk matrices minus attention Q/K/V/O), separate "input" baseline, head
    # ("output") decay fixed (no LR / adaptive scaling).
    wd_groups = wd_param_groups(live_model)
    normal_baseline = input_baseline = None
    if FLAGS.adaptive_wd:
        bp = baseline_path(models_dir)
        if not bp.exists():
            fresh = model_gen == 0 and batch_num == 0
            if not fresh and not FLAGS.adaptive_wd_init_baseline:
                raise RuntimeError(
                    f"Adaptive WD is on but there is no baseline at {bp} and training "
                    f"starts at gen {model_gen} / batch {batch_num}, not from the "
                    "initial net. Copy the "
                    "run's baseline there (or set --adaptive_wd_baseline_path), pass "
                    "--adaptive_wd_init_baseline to write it from the current model, "
                    "or pass --noadaptive_wd."
                )
            bp.write_text(
                json.dumps(
                    {
                        "norm": inner.params_norm(weights),
                        "normal_norm": inner.params_norm(wd_groups["normal"]),
                        "input_norm": inner.params_norm(wd_groups["input"]),
                        "gen": model_gen,
                        "batch_num": batch_num,
                    }
                )
            )
            logging.info(f"Wrote adaptive WD baseline {bp} from gen {model_gen}")
        bj = json.loads(bp.read_text())
        normal_baseline = bj.get("normal_norm")
        input_baseline = bj.get("input_norm")
        if not (normal_baseline and input_baseline):
            raise RuntimeError(
                f"{bp} lacks normal_norm/input_norm (per-group WD baselines); add "
                "them from the run's initial model"
            )
    all_gammas, all_betas = trunk_gammas_betas(live_model)
    use_center1 = FLAGS.gamma_center1_wd_factor > 0 or center1_rate > 0
    gammas = all_gammas if use_center1 else []
    betas = all_betas if FLAGS.trunk_beta_noreg else []
    inner.configure_norm_control(
        adaptive_params=weights if normal_baseline else (),
        baseline_norm=normal_baseline,
        adaptive_measure_params=wd_groups["normal"],
        input_params=wd_groups["input"],
        input_baseline=input_baseline,
        output_params=wd_groups["output"],
        output_center1_params=wd_groups["output_gamma"],
        center1_params=gammas,
        center1_rate=center1_rate,
        center1_wd_factor=FLAGS.gamma_center1_wd_factor,
        noreg_params=betas,
    )
    logging.info(
        f"Norm control: adaptive WD on {len(weights) if normal_baseline else 0} trunk "
        f"weights, ratio measured on {len(wd_groups['normal'])} 'normal' (baseline "
        f"{normal_baseline}, now {inner.params_norm(wd_groups['normal']):.4f}); input "
        f"{len(wd_groups['input'])} (baseline {input_baseline}, now "
        f"{inner.params_norm(wd_groups['input']):.4f}); output {len(wd_groups['output'])} + "
        f"{len(wd_groups['output_gamma'])} gammas (fixed WD); "
        f"center-1 WD x{FLAGS.gamma_center1_wd_factor} (rate {center1_rate}) on "
        f"{len(gammas)} trunk gammas; noreg on {len(betas)} trunk betas"
    )
    return optimizer


def log_norms(live_model, optimizer, gen):
    import torch

    inner = getattr(optimizer, "inner_optimizer", optimizer)
    gammas, betas = trunk_gammas_betas(live_model)
    g = torch.cat([p.detach().flatten() for p in gammas])
    b = torch.cat([p.detach().flatten() for p in betas])
    logging.info(
        f"Norm control end of gen {gen}: trunk weight norm "
        f"{inner.params_norm(trunk_weight_params(live_model)):.4f} "
        f"(ratio {inner.last_norm_ratio}, adaptive scale {inner._adaptive_scale:.4f}); "
        f"input ratio {inner.last_input_norm_ratio} scale {inner._input_scale:.4f}; "
        f"trunk gamma median {g.median():.4f} mean {g.mean():.4f}; "
        f"beta |median| {b.abs().median():.4f}; lr {inner.learning_rate:.4g}"
    )
