"""
Trunk normalization options and norm control for the torch trainers
(train_loop.py, replay_train_loop.py, train_one_gen.py); every flag here is
defined once and means the same thing in each trainer.

Trunk BN options:
  --batch_renorm / --brn_rmax / --brn_dmax / --brn_ramp_samples: Batch Renorm on
    the trunk BNs (`enable_brn`, every run).
  --trunk_bn_eps, --trunk_bn_zclip / --trunk_bn_zclip_scope: part of the model's
    function, set when a trainer creates a new model (`apply_at_creation`) and
    saved in its config; a loaded model must match (`check_loaded`).

Norm control: adaptive weight decay on the trunk weight matrices, per-group
weight decay (input / output / noreg groups), optional center-1 decay of trunk
norm gammas, and no decay on trunk norm betas.

Everything here is off by default (opt in with --adaptive_wd, --trunk_beta_noreg,
--gamma_center1_wd_factor). Adaptive WD needs a baseline norm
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

flags.DEFINE_boolean("batch_renorm", False, "Batch Renorm on the trunk BNs.")
flags.DEFINE_float("brn_rmax", 3.0, "Batch Renorm r clip target.")
flags.DEFINE_float("brn_dmax", 5.0, "Batch Renorm d clip target.")
flags.DEFINE_float(
    "brn_ramp_samples",
    0.0,
    "Ramp rmax/dmax from 1/0 toward their targets over this many training "
    "samples, as 1 - exp(-samples / brn_ramp_samples). 0 = no ramp.",
)
flags.DEFINE_float(
    "trunk_bn_eps",
    0.0,
    "If > 0: trunk BN eps of a newly created model (saved in its config). 0 = default.",
)
flags.DEFINE_float(
    "trunk_bn_zclip",
    0.0,
    "If > 0: soft clip c*tanh(z/c) on trunk BNs' normalized value, in training "
    "and inference, for a newly created model (saved in its config).",
)
flags.DEFINE_enum(
    "trunk_bn_zclip_scope",
    "all",
    ["all", "post_transformer"],
    "Which trunk BNs --trunk_bn_zclip clips: all, or only each BN whose input is "
    "a transformer layer stack's output (transformer_btl conv_up, nbt_attn res1).",
)

flags.DEFINE_boolean(
    "adaptive_wd",
    False,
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
    "trunk_beta_noreg", False, "No weight decay on trunk BN betas (noreg group)."
)


def trunk_bns(model) -> list:
    import torch

    return [m for m in model.blocks.modules() if isinstance(m, torch.nn.BatchNorm2d)]


def apply_at_creation(model) -> None:
    """Apply --trunk_bn_eps / --trunk_bn_zclip to a newly created model and record
    them in its config (every later load re-applies them). The run config's
    model_config can set the same options (backend_torch.model_utils.new_model);
    a flag and the model_config must not both set one."""
    for flag, key in (
        ("trunk_bn_eps", "trunk_bn_eps"),
        ("trunk_bn_zclip", "trunk_bn_zclip"),
    ):
        assert not (
            getattr(FLAGS, flag) > 0 and model._config.get(key)
        ), f"--{flag} and model_config {key} both set; use one"
    if FLAGS.trunk_bn_eps > 0:
        bns = trunk_bns(model)
        for m in bns:
            m.eps = FLAGS.trunk_bn_eps
        model._config["trunk_bn_eps"] = FLAGS.trunk_bn_eps
        logging.info(f"Trunk BN eps {FLAGS.trunk_bn_eps} on {len(bns)} BNs")
    if FLAGS.trunk_bn_zclip > 0:
        from backend_torch.model import zclip_bns
        from backend_torch.model_layers_common import set_bn_zclip

        n = set_bn_zclip(
            model.blocks,
            FLAGS.trunk_bn_zclip,
            zclip_bns(model, FLAGS.trunk_bn_zclip_scope),
        )
        model._config["trunk_bn_zclip"] = FLAGS.trunk_bn_zclip
        model._config["trunk_bn_zclip_scope"] = FLAGS.trunk_bn_zclip_scope
        logging.info(
            f"Trunk BN soft clip c={FLAGS.trunk_bn_zclip} on {n} BNs "
            f"(scope {FLAGS.trunk_bn_zclip_scope})"
        )


def check_loaded(model) -> None:
    """If --trunk_bn_eps / --trunk_bn_zclip are given, a loaded model must match
    them (they are fixed at creation; the model config re-applies them on every
    load, so omitting the flags when resuming is fine)."""
    if FLAGS.trunk_bn_eps > 0:
        bad = {m.eps for m in trunk_bns(model) if m.eps != FLAGS.trunk_bn_eps}
        assert (
            not bad
        ), f"model trunk BN eps {bad} != --trunk_bn_eps {FLAGS.trunk_bn_eps}"
    if FLAGS.trunk_bn_zclip > 0:
        zc = model._config.get("trunk_bn_zclip", 0.0) or 0.0
        assert zc == FLAGS.trunk_bn_zclip, f"model zclip {zc} != --trunk_bn_zclip"
        zs = model._config.get("trunk_bn_zclip_scope")
        if zs is not None:  # None: a 2026-12-05/06 screen checkpoint (name match)
            assert zs == FLAGS.trunk_bn_zclip_scope, f"model zclip scope {zs!r} != flag"


def enable_brn(model, batch_size: int, batch_num: int) -> None:
    """--batch_renorm: switch the trunk BNs to Batch Renorm, ramp counter at the
    current global batch."""
    if not FLAGS.batch_renorm:
        return
    from backend_torch.model_layers_common import enable_batch_renorm, set_brn_step

    ramp_batches = int(round(FLAGS.brn_ramp_samples / batch_size))
    n = enable_batch_renorm(
        model.blocks, FLAGS.brn_rmax, FLAGS.brn_dmax, ramp_batches, ramp_exp=True
    )
    set_brn_step(model.blocks, batch_num)
    logging.info(
        f"Batch Renorm on {n} trunk BNs: rmax {FLAGS.brn_rmax} dmax {FLAGS.brn_dmax}, "
        f"exp ramp {ramp_batches} batches, at batch {batch_num}"
    )


def trunk_gammas_betas(model) -> tuple:
    """Trunk BatchNorm gammas (weight) and betas (bias)."""
    bns = trunk_bns(model)
    return [m.weight for m in bns], [m.bias for m in bns]


def trunk_weight_params(model) -> list:
    """Trunk weight matrices (ndim >= 2): the set whose norm adaptive WD holds."""
    return [p for p in model.blocks.parameters() if p.requires_grad and p.ndim >= 2]


def enabled() -> bool:
    return bool(
        FLAGS.adaptive_wd or FLAGS.gamma_center1_wd_factor > 0 or FLAGS.trunk_beta_noreg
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
):
    """Build the optimizer if needed (so norm control is set before the first
    step) and configure adaptive WD, per-group WD, center-1 gamma WD and
    beta noreg. `optimizer` may be None, a state dict, or an optimizer object."""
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
    gammas = all_gammas if FLAGS.gamma_center1_wd_factor > 0 else []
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
        f"center-1 WD x{FLAGS.gamma_center1_wd_factor} on "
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
