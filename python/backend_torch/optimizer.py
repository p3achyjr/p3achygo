"""
PyTorch-native ConvMuon optimizer.

Matches KataGo / torch upstream momentum convention (EMA), diverging from
Keras ConvMuon which uses standard accumulation.

Key design choices:
  - Momentum: EMA  buf = buf*β + g*(1-β)  (matches KataGo, torch upstream)
  - Nesterov:  update = g*(1-β) + buf*β  (grad.lerp(buf, β))
  - 4D conv:   flatten [H, W, in, out] → [H*W*in, out] before NS
  - LR scale:  adj_lr = lr × sqrt(max(flat, out)) × rms_rate  (Moonlight)
  - WD:        per-param (base_kind, factor) tag — base_kind ∈ {"muon","adam"}
               picks which scalar (`weight_decay` / `adam_weight_decay`) the
               factor multiplies, resolved at step time so the setters
               actually propagate.

Usage:
    groups, wd_factors = build_convmuon_param_groups(
        model, lr=1e-3, exclude_layers=[r".*policy_head.*"]
    )
    opt = ConvMuon(
        groups,
        wd_factors=wd_factors,
        weight_decay=0.1,
        adam_weight_decay=0.004,
        adam_lr_ratio=1.0,
    )
    opt.learning_rate = lr_schedule_or_float
    opt.weight_decay = new_muon_wd  # propagates on next step
"""

from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor
from torch.optim import Optimizer


# WD factor (relative to the base scalar named in the first slot)
# e.g. ("muon", 0.1) → wd = base_muon_wd * 0.1 * lr_scale
WdTag = Tuple[str, float]


# Per-category multipliers applied to the muon base WD. Mirrors keras
# ConvMuon._WD_SCALE_FACTORS exactly. Module-level so the helper can use
# it without importing the class; aliased onto ConvMuon below for callers
# that historically read `ConvMuon._WD_SCALE`.
_WD_SCALE = {
    "gamma": 0.1,
    # 2026-11-30: every beta and bias is in a no-decay group (noreg / input_noreg /
    # output_noreg, WD ~1e-6, i.e. none). Were 1e-3 / 1e-2 / 1e-2.
    "beta": 0.0,
    "body_bias": 0.0,
    "head_bias": 0.0,
    "qkvo": 0.5,
    "rope_theta": 0.0,
    # RMSNorm gains (transformer attn/ffn `.rms.weight`): no weight decay; every "norm"
    # param of the transformer blocks is in the `noreg` group. Before 2026-11-30 they fell
    # through to the 1-D default (full AdamW WD toward 0) and decayed to ~0.2-0.3.
    "norm_gain": 0.0,
}


@torch.compile
def _newtonschulz(G: Tensor, steps: int) -> Tensor:
    """NS orthogonalization on a 2D tensor. Matches Keras ConvMuon coefficients.

    Not used by `_muon_step` directly anymore (we always go through the
    batched variant for uniform handling). Kept for the parity test in
    `test_optimizer_torch.py` and as a reference implementation.
    """
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    if G.size(0) > G.size(1):
        X = X.mT
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        X = torch.addmm(X, torch.addmm(A, A, A, beta=b, alpha=c), X, beta=a)
    if G.size(0) > G.size(1):
        X = X.mT
    return X.to(dtype=G.dtype)


@torch.compile(mode="reduce-overhead")
def _newtonschulz_batched(Gs: Tensor, steps: int) -> Tensor:
    """Batched NS5: input shape `(B, M, N)`, output same shape.

    Matches `_newtonschulz` element-wise in the batch dimension. All B
    tensors must share the same `(M, N)` (call once per shape group).
    Uses `bmm`/`baddbmm` so the inner matmul chain becomes one kernel
    launch per matmul *across all B params*, instead of B per matmul.
    """
    a, b, c = 3.4445, -4.7750, 2.0315
    X = Gs.bfloat16()
    if X.size(1) > X.size(2):
        X = X.mT  # (B, N, M)
    # Per-batch Frobenius norm (over the last two dims).
    norm = X.flatten(1).norm(dim=1).view(-1, 1, 1)  # (B, 1, 1)
    X = X / (norm + 1e-7)
    for _ in range(steps):
        A = torch.bmm(X, X.mT)  # (B, N, N)
        # baddbmm(mat=A, b1=A, b2=A, beta=b, alpha=c) → b*A + c*(A@A).
        inner = torch.baddbmm(A, A, A, beta=b, alpha=c)
        # baddbmm(mat=X, b1=inner, b2=X, beta=a, alpha=1) → a*X + inner @ X
        X = torch.baddbmm(X, inner, X, beta=a)
    if Gs.size(1) > Gs.size(2):
        X = X.mT
    return X.to(dtype=Gs.dtype)


def _aurora_polar_batched(
    Gs: Tensor,
    steps: int,
    pp_iterations: int = 2,
    pp_beta: float = 0.5,
    eps: float = 1e-7,
) -> Tensor:
    """Aurora: leverage-uniform polar factor (port of KataGo `muon._aurora_polar`).

    For non-square matrices, iteratively rescales the rows of the tall
    orientation so the polar factor has uniform row norms (sqrt(n/m)) before
    orthogonalizing; this gives every neuron an update of equal size instead
    of one proportional to its gradient's leverage. Square matrices fall back
    to plain NS5. Input/output shape `(B, M, N)`.
    """
    m, n = Gs.size(1), Gs.size(2)
    if m == n:
        return _newtonschulz_batched(Gs, steps).clone()
    transposed = m < n
    G32 = (Gs.mT if transposed else Gs).float()
    if transposed:
        m, n = n, m
    D = 1.0 / G32.norm(dim=-1, keepdim=True).clamp(min=eps)
    U = G32
    for k in range(pp_iterations):
        # `.clone()`: reduce-overhead NS reuses its output buffer across calls.
        U = _newtonschulz_batched(D * G32, steps).clone().float()
        if k < pp_iterations - 1:
            row_sq = U.pow(2).sum(dim=-1, keepdim=True).clamp(min=eps * eps)
            D = D * ((n / m) / row_sq).pow(pp_beta)
    U = U.to(dtype=Gs.dtype)
    return U.mT if transposed else U


# ---------------------------------------------------------------------------
# Param-group builder (free function — separates classification from update)
# ---------------------------------------------------------------------------


def _param_out_dim(param: Tensor) -> int:
    """Output-feature dim of a torch parameter.

    torch convention is "out leading": `Linear.weight` has shape
    `(out_features, in_features)`, `Conv2d.weight` has shape
    `(out_channels, in_channels, H, W)`. So `shape[0]` is always the
    output dim — both 2D and 4D. (Keras' `Dense.kernel` is `(in, out)`,
    which is where the previous `shape[-1]` reading came from.)
    """
    return param.shape[0]


def _is_muon_param(name: str, param: Tensor, exclude_patterns) -> bool:
    if param.ndim < 2:
        return False
    if "embedding" in name.lower():
        return False
    if any(p.search(name) for p in exclude_patterns):
        return False
    out_dim = _param_out_dim(param)
    flat_dim = param.numel() // out_dim
    return out_dim > 4 and flat_dim > 4


def _wd_category(name: str, is_bn: bool) -> Optional[str]:
    """Match keras' classifier on torch-style param names. Recognizes BOTH
    naming conventions:
    - keras: `transformer_attention/{query,key,value,output}/kernel`
    - torch native: `transformer_attn.{Q,K,V,O}.weight`
    """
    n = name.lower()
    if n.endswith(".rms.weight"):
        return "norm_gain"
    if is_bn:
        if n.endswith(".weight"):
            return "gamma"
        if n.endswith(".bias"):
            return "beta"
    if n.endswith((".gamma", ".scale")):
        return "gamma"
    if n.endswith(".beta"):
        return "beta"
    if n.endswith(".log_theta"):
        return "rope_theta"  # learnable RoPE θ — no weight decay (scale 0.0)
    if n.endswith(".bias"):
        return "head_bias" if ("policy_head" in n or "value_head" in n) else "body_bias"
    # qkvo: match either keras-style ".query.kernel" etc., or the torch-native
    # transformer module's ".transformer_attn.Q.weight" / .K / .V / .O.
    if "transformer_attention" in n and any(
        n.endswith(s)
        for s in (".query.kernel", ".key.kernel", ".value.kernel", ".output.kernel")
    ):
        return "qkvo"
    if "transformer_attn" in n and n.endswith(
        (".q.weight", ".k.weight", ".v.weight", ".o.weight")
    ):
        return "qkvo"
    return None


def _ns_input_shape(p: Tensor) -> Tuple[int, int]:
    """The 2D shape NS5 sees after the conv-flatten.

    Matches KataGo / Keller-Jordan upstream: 4D conv `(Cout, Cin, H, W)`
    flattens to `(Cout, Cin*H*W)` via plain `view(len(p), -1)`. 2D
    `(Cout, Cin)` is passed through unchanged. NS5's internal transpose
    handles the wide-vs-tall choice.
    """
    if p.ndim == 4:
        Cout, Cin, H, W = p.shape
        return (Cout, Cin * H * W)
    return tuple(p.shape)


def _flatten_to_2d(g: Tensor) -> Tensor:
    """Flatten a Muon-path gradient to the 2D matrix NS5 operates on.

    Matches KataGo `muon.muon_update`: 4D conv `(Cout, Cin, H, W)` becomes
    `(Cout, Cin*H*W)` via `view(len(g), -1)`; 2D Linear `(Cout, Cin)` is
    returned as-is.
    """
    if g.ndim == 4:
        # `.reshape` (not `.view`) because channels_last grads have non-
        # contiguous strides that view rejects.
        return g.reshape(g.size(0), -1)
    return g


def _build_muon_ns_groups(muon_params: List[Tensor]) -> List[Dict]:
    """Bucket muon params by their NS-input shape.

    Returns a list of dicts:
        {"shape": (M, N), "indices": [...], "adj_lr_factor": float}
    where `indices` points into `muon_params` and `adj_lr_factor` is the
    LR-independent part of Moonlight scaling (`sqrt(max(M, N))`); the step
    just multiplies by the current `lr * rms_rate`.
    """
    shape_to_group: Dict[Tuple[int, int], int] = {}
    out: List[Dict] = []
    for i, p in enumerate(muon_params):
        s = _ns_input_shape(p)
        if s not in shape_to_group:
            shape_to_group[s] = len(out)
            out.append(
                {
                    "shape": s,
                    "indices": [],
                    "adj_lr_factor": math.sqrt(max(s[0], s[1])),
                }
            )
        out[shape_to_group[s]]["indices"].append(i)
    return out


def _collect_named_params(
    params_or_model,
) -> Tuple[List[Tuple[str, Tensor]], set]:
    """Accept an `nn.Module` or an iterable of (name, param) pairs.
    Returns (named_params, bn_param_ids)."""
    if isinstance(params_or_model, torch.nn.Module):
        named = list(params_or_model.named_parameters())
        bn_ids: set = set()
        for _, mod in params_or_model.named_modules():
            if isinstance(
                mod,
                (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d),
            ):
                if mod.weight is not None:
                    bn_ids.add(id(mod.weight))
                if mod.bias is not None:
                    bn_ids.add(id(mod.bias))
        return named, bn_ids
    return list(params_or_model), set()


def build_convmuon_param_groups(
    params_or_model,
    *,
    lr: float = 1e-3,
    adam_lr_ratio: float = 1.0,
    head_lr_factor: Optional[float] = None,
    exclude_layers: Optional[List[str]] = None,
    momentum: float = 0.95,
    nesterov: bool = True,
    ns_steps: int = 6,
    adam_betas: Tuple[float, float] = (0.9, 0.999),
    adam_eps: float = 1e-7,
) -> Tuple[List[dict], Dict[int, WdTag]]:
    """Walk a torch model (or iterable of named parameters), classify each
    parameter into the muon or adamw update path, and compute its weight-decay
    *factor* relative to the optimizer's base scalars.

    Returns:
        param_groups: list of dicts ready to pass to `ConvMuon.__init__`.
                      Two groups: "muon" and "adamw" (either may be absent).
        wd_factors:   dict mapping `id(param) -> (base_kind, multiplier)`,
                      where `base_kind ∈ {"muon", "adam"}` selects which of
                      `weight_decay` / `adam_weight_decay` the multiplier
                      scales.

    Tags by case:
      - Categorized param (gamma/beta/body_bias/head_bias/qkvo): always
        ("muon", scale_factor) — keras applies the scaled WD against the
        muon base regardless of whether the param goes through the muon or
        adam update path.
      - Uncategorized muon-path param: ("muon", 1.0)
      - Uncategorized adam-path param: ("adam", 1.0)
    """
    exclude_patterns = [re.compile(p) for p in (exclude_layers or [])]
    named, bn_ids = _collect_named_params(params_or_model)

    muon_params, adamw_params = [], []
    wd_factors: Dict[int, WdTag] = {}

    for name, param in named:
        if not param.requires_grad:
            continue
        cat = _wd_category(name, is_bn=id(param) in bn_ids)
        scale = _WD_SCALE.get(cat) if cat else None
        if _is_muon_param(name, param, exclude_patterns):
            muon_params.append(param)
            wd_factors[id(param)] = ("muon", scale if scale is not None else 1.0)
        else:
            adamw_params.append(param)
            wd_factors[id(param)] = (
                ("muon", scale) if scale is not None else ("adam", 1.0)
            )

    head_params = []
    if head_lr_factor is not None:
        head_ids = {id(p) for n, p in named if _HEAD_RE.search(n)}
        head_params = [p for p in adamw_params if id(p) in head_ids]
        adamw_params = [p for p in adamw_params if id(p) not in head_ids]

    groups: List[dict] = []
    if muon_params:
        groups.append(
            {
                "params": muon_params,
                "lr": lr,
                "group": "muon",
                "momentum": momentum,
                "nesterov": nesterov,
                "ns_steps": ns_steps,
                # Pre-bucket by NS-input shape so `_muon_step` can run a
                # batched NS5 per shape group instead of one NS5 per param.
                "ns_groups": _build_muon_ns_groups(muon_params),
            }
        )
    if adamw_params:
        groups.append(
            {
                "params": adamw_params,
                "lr": lr * adam_lr_ratio,
                "group": "adamw",
                "betas": adam_betas,
                "eps": adam_eps,
            }
        )
    if head_params:
        groups.append(
            {
                "params": head_params,
                "lr": lr * head_lr_factor,
                "group": "adamw",
                "head": True,
                "betas": adam_betas,
                "eps": adam_eps,
            }
        )
    return groups, wd_factors


# ---------------------------------------------------------------------------
# Device-side step skipping (no host sync). `skip` is a 0-dim bool tensor on
# the params' device (True = this step's grads were non-finite), or None for
# the plain ungated path. A gated scalar is a 0-dim fp32 tensor that equals
# the Python scalar (rounded to fp32 exactly as a scalar argument would be)
# when not skipped, so the not-skipped path is bitwise identical.
# ---------------------------------------------------------------------------


def _gated(skip: Optional[Tensor], value: float, skipped_value: float):
    if skip is None:
        return value
    return torch.where(skip, skipped_value, value)


def _gated_list(
    skip: Tensor, values: List[float], skipped_value: float
) -> List[Tensor]:
    """One gated tensor per distinct value (values repeat across params)."""
    cache: Dict[float, Tensor] = {}
    out = []
    for v in values:
        if v not in cache:
            cache[v] = torch.where(skip, skipped_value, v)
        out.append(cache[v])
    return out


def _foreach_mul_gated_(
    tensors: List[Tensor], factors: List[float], skip: Optional[Tensor]
) -> None:
    """tensors[i] *= factors[i], or *= 1 when skipped."""
    if skip is None:
        torch._foreach_mul_(tensors, factors)
    else:
        torch._foreach_mul_(tensors, _gated_list(skip, factors, 1.0))


def _foreach_lerp_gated_(
    selfs: List[Tensor], ends: List[Tensor], weight: float, skip: Optional[Tensor]
) -> None:
    """selfs <- lerp(selfs, ends, weight), or unchanged when skipped.

    `_foreach_lerp_` with a tensor weight reads it back to the host (a sync),
    so lerp with the Python weight out of place and blend:
    selfs*skipped + new*kept. Exact when not skipped (old*0 + new*1 == new);
    selfs and the zeroed grads are finite, so a skipped step keeps selfs."""
    if skip is None:
        torch._foreach_lerp_(selfs, ends, weight)
        return
    new = torch._foreach_lerp(selfs, ends, weight)
    torch._foreach_mul_(new, _gated(skip, 1.0, 0.0))
    torch._foreach_mul_(selfs, _gated(skip, 0.0, 1.0))
    torch._foreach_add_(selfs, new)


def _zero_grads_if(skip: Tensor, grads: List[Tensor]) -> None:
    """grads <- 0 when skipped (they may hold inf/nan), unchanged otherwise.
    nan_to_num is the identity on the finite grads of a non-skipped step. One
    flat buffer per (dtype, device): cat / nan_to_num / mul / copy back, a few
    kernels instead of one per param."""
    buckets: Dict[tuple, List[Tensor]] = {}
    for g in grads:
        buckets.setdefault((g.dtype, g.device), []).append(g)
    keep = torch.where(skip, 0.0, 1.0)
    for gs in buckets.values():
        flat = torch.cat([g.reshape(-1) for g in gs])
        torch.nan_to_num_(flat, nan=0.0, posinf=0.0, neginf=0.0)
        flat.mul_(keep)
        views = [
            v.view(g.shape) for v, g in zip(flat.split([g.numel() for g in gs]), gs)
        ]
        torch._foreach_copy_(gs, views)


# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------


class ConvMuon(Optimizer):
    """
    PyTorch-native ConvMuon. Takes precomputed param groups built by
    `build_convmuon_param_groups`. Stores per-param `(base_kind, factor)`
    weight-decay tags so the `weight_decay` / `adam_weight_decay` setters
    propagate to the next step.

    `exclude_layers` is interpreted by `build_convmuon_param_groups`, NOT
    here — patterns that classify which update path a param takes belong
    on the helper.
    """

    # Alias the module-level table so existing test/callers that look up
    # `ConvMuon._WD_SCALE["gamma"]` keep working.
    _WD_SCALE = _WD_SCALE

    def __init__(
        self,
        param_groups: List[dict],
        *,
        wd_factors: Optional[Dict[int, WdTag]] = None,
        weight_decay: float = 0.1,
        adam_weight_decay: float = 0.004,
        adam_lr_ratio: float = 1.0,
        head_lr_factor: Optional[float] = None,
        rms_rate: Optional[float] = 0.2,
        scale_weight_decay_by_rms: bool = False,
        wd_lr_exponent: Optional[float] = None,
        wd_lr_max: Optional[float] = None,
        global_clipnorm: float = float("inf"),
        aurora: bool = False,
    ):
        self._aurora = aurora
        self._base_muon_wd = weight_decay
        self._base_adam_wd = adam_weight_decay
        self._adam_lr_ratio = adam_lr_ratio
        self._head_lr_factor = head_lr_factor
        self._rms_rate = rms_rate
        self._scale_wd_by_rms = scale_weight_decay_by_rms
        self._wd_lr_exponent = wd_lr_exponent
        self._wd_lr_max = wd_lr_max
        self._global_clipnorm = global_clipnorm
        self._wd_factors: Dict[int, WdTag] = dict(wd_factors or {})
        self._global_step = 0
        self._lr_schedule = None
        # Global grad norm from the last step: a device tensor when clipping ran
        # (not synced to host), else 0.0.
        self.last_grad_norm = 0.0
        # Norm control, off by default; see configure_norm_control().
        self._adaptive_params: list = []
        self._adaptive_ids: set = set()
        self._adaptive_baseline: Optional[float] = None
        self._adaptive_every = 50
        self._adaptive_scale = 1.0
        self.last_norm_ratio: Optional[float] = None
        # Weight-decay group extras (configure_norm_control): the adaptive ratio is
        # measured on `_adaptive_measure_params` (the "normal" group) and applied to
        # `_adaptive_ids`; the input layers get their own ratio/baseline; output
        # (head) params get decay without LR scaling and without adaptive scale.
        self._adaptive_measure_params: list = []
        self._input_params: list = []
        self._input_ids: set = set()
        self._input_baseline: Optional[float] = None
        self._input_scale = 1.0
        self.last_input_norm_ratio: Optional[float] = None
        self._no_lr_scale_ids: set = set()
        self._center1_params: list = []
        self._center1_ids: set = set()
        self._center1_wd = False

        # Default any unmapped param to ("muon", 1.0) so out-of-band uses
        # (e.g. unit tests that pass a single Parameter without going through
        # the helper) keep working.
        for g in param_groups:
            for p in g["params"]:
                self._wd_factors.setdefault(id(p), ("muon", 1.0))

        super().__init__(param_groups, defaults={})

    # ------------------------------------------------------------------ #
    # Helpers                                                              #
    # ------------------------------------------------------------------ #

    def _wd_for(self, param: Tensor) -> float:
        kind, factor = self._wd_factors[id(param)]
        base = self._base_muon_wd if kind == "muon" else self._base_adam_wd
        wd = base * factor
        if id(param) in self._adaptive_ids:
            wd *= self._adaptive_scale
        if id(param) in self._input_ids:
            wd *= self._input_scale
        return wd

    def _wd_lr_scale(self, param: Tensor, lr_scale: float) -> float:
        """The "output" group decay is not LR-scaled."""
        return 1.0 if id(param) in self._no_lr_scale_ids else lr_scale

    def configure_norm_control(
        self,
        adaptive_params=(),
        baseline_norm: Optional[float] = None,
        every: int = 50,
        center1_params=(),
        center1_wd_factor: float = 0.0,
        noreg_params=(),
        adaptive_measure_params=None,
        input_params=(),
        input_baseline: Optional[float] = None,
        input_wd_factor: float = 2.0 / 3.0,
        output_params=(),
        output_center1_params=(),
        output_wd_factor: float = 0.004 / 0.009,
    ):
        """Norm control (both parts off unless given).

        Adaptive WD: every `every` steps, ratio = ||adaptive_params|| / baseline_norm
        and the decay of those params is multiplied by 2^(2 tanh(3 ln ratio))
        (adaptive weight decay), pulling the norm back to the baseline.

        Center-1 gamma weight decay (center1_wd_factor > 0; `center1_params`
        ignored otherwise): `center1_params` (AdamW path only) get the
        ordinary decoupled decay at `center1_wd_factor` x the muon base WD,
        with the same LR scaling and, when adaptive WD is on, the same adaptive
        multiplier, but decaying (p - 1) instead of p.

        noreg_params get zero weight decay (the "noreg" group).

        Per-group weight decay extras (all off unless given):
          adaptive_measure_params: the set whose norm drives the adaptive ratio
            (only the "normal" group); defaults to adaptive_params.
            The multiplier still applies to adaptive_params (+ center-1 gammas).
          input_params / input_baseline: "input" group: AdamW-path decay
            x input_wd_factor (2/3) with its own adaptive ratio vs input_baseline.
          output_params: "output" group: decay x output_wd_factor
            (0.004/0.009 of the AdamW base), no LR scaling, no adaptive scale.
          output_center1_params: output-group gammas, decayed toward 1.
        """
        self._adaptive_params = list(adaptive_params)
        self._adaptive_ids = {id(p) for p in self._adaptive_params}
        self._adaptive_baseline = baseline_norm
        self._adaptive_every = max(1, int(every))
        self._adaptive_scale = 1.0
        self._center1_wd = center1_wd_factor > 0
        self._center1_params = list(center1_params) if self._center1_wd else []
        self._center1_ids = {id(p) for p in self._center1_params}
        if self._center1_wd:
            muon_ids = {
                id(p)
                for g in self.param_groups
                if g["group"] == "muon"
                for p in g["params"]
            }
            assert not (self._center1_ids & muon_ids), "center-1 WD is AdamW-path only"
            for p in self._center1_params:
                self._wd_factors[id(p)] = ("muon", float(center1_wd_factor))
            if baseline_norm:
                self._adaptive_ids |= self._center1_ids
        for p in noreg_params:
            self._wd_factors[id(p)] = (self._wd_factors[id(p)][0], 0.0)
        self._adaptive_measure_params = (
            list(adaptive_measure_params)
            if adaptive_measure_params is not None
            else list(self._adaptive_params)
        )
        self._input_params = list(input_params)
        self._input_ids = (
            {id(p) for p in self._input_params} if input_baseline else set()
        )
        self._input_baseline = input_baseline
        self._input_scale = 1.0
        for p in self._input_params:
            self._wd_factors[id(p)] = ("adam", float(input_wd_factor))
        self._no_lr_scale_ids = set()
        for p in list(output_params) + list(output_center1_params):
            self._wd_factors[id(p)] = ("adam", float(output_wd_factor))
            self._no_lr_scale_ids.add(id(p))
        if self._center1_wd:
            self._center1_ids |= {id(p) for p in output_center1_params}

    @torch.no_grad()
    def params_norm(self, params) -> float:
        return float(
            torch.stack(torch._foreach_norm(list(params))).square().sum().sqrt()
        )

    def _lr_scale(self, lr: float) -> float:
        if self._wd_lr_exponent is None or self._wd_lr_max is None:
            return 1.0
        return min(lr / self._wd_lr_max, 1.0) ** self._wd_lr_exponent

    def _rms_wd_scale(self, param: Tensor) -> float:
        if not self._scale_wd_by_rms or self._rms_rate is None:
            return 1.0
        out_dim = _param_out_dim(param)
        flat_dim = param.numel() // out_dim
        return math.sqrt(max(flat_dim, out_dim)) * self._rms_rate

    def _adjusted_lr(self, lr: float, flat_dim: int, out_dim: int) -> float:
        """Moonlight LR scaling: lr × sqrt(max(flat, out)) × rms_rate."""
        if self._rms_rate is None:
            return lr
        return lr * math.sqrt(max(flat_dim, out_dim)) * self._rms_rate

    # ------------------------------------------------------------------ #
    # Keras-compatible LR / WD interface                                 #
    # ------------------------------------------------------------------ #

    @property
    def learning_rate(self) -> float:
        for g in self.param_groups:
            if g.get("group") == "muon":
                return g["lr"]
        return self.param_groups[0]["lr"]

    @learning_rate.setter
    def learning_rate(self, value):
        self._lr_schedule = value if callable(value) else None
        lr = float(value(0)) if callable(value) else float(value)
        for group in self.param_groups:
            group["lr"] = self._group_lr(group, lr)

    @property
    def weight_decay(self) -> float:
        return self._base_muon_wd

    @weight_decay.setter
    def weight_decay(self, value: float):
        self._base_muon_wd = float(value)

    @property
    def adam_weight_decay(self) -> float:
        return self._base_adam_wd

    @adam_weight_decay.setter
    def adam_weight_decay(self, value: float):
        self._base_adam_wd = float(value)

    @property
    def effective_weight_decay(self) -> float:
        return self._base_muon_wd * self._lr_scale(self.learning_rate)

    @property
    def effective_adam_weight_decay(self) -> float:
        return self._base_adam_wd * self._lr_scale(self.learning_rate)

    @property
    def adam_lr_ratio(self) -> float:
        return self._adam_lr_ratio

    @adam_lr_ratio.setter
    def adam_lr_ratio(self, value: float):
        self._adam_lr_ratio = float(value)
        # Re-derive adamw group LR from current muon LR.
        muon_lr = self.learning_rate
        for g in self.param_groups:
            g["lr"] = self._group_lr(g, muon_lr)

    @property
    def head_lr_factor(self) -> Optional[float]:
        return self._head_lr_factor

    @head_lr_factor.setter
    def head_lr_factor(self, value: Optional[float]):
        self._head_lr_factor = None if value is None else float(value)
        muon_lr = self.learning_rate
        for g in self.param_groups:
            g["lr"] = self._group_lr(g, muon_lr)

    def _group_lr(self, group: dict, lr: float) -> float:
        if group["group"] == "muon":
            return lr
        if group.get("head"):
            assert self._head_lr_factor is not None, "head group without head_lr_factor"
            return lr * self._head_lr_factor
        return lr * self._adam_lr_ratio

    @property
    def global_clipnorm(self) -> float:
        return self._global_clipnorm

    @global_clipnorm.setter
    def global_clipnorm(self, value: float):
        self._global_clipnorm = float(value)

    @property
    def aurora(self) -> bool:
        return self._aurora

    @aurora.setter
    def aurora(self, value: bool):
        self._aurora = bool(value)

    @property
    def wd_lr_exponent(self):
        return self._wd_lr_exponent

    @wd_lr_exponent.setter
    def wd_lr_exponent(self, value):
        self._wd_lr_exponent = value

    @property
    def wd_lr_max(self):
        return self._wd_lr_max

    @wd_lr_max.setter
    def wd_lr_max(self, value):
        self._wd_lr_max = value

    @property
    def momentum(self) -> float:
        for g in self.param_groups:
            if g.get("group") == "muon":
                return g["momentum"]
        return 0.0

    def apply(self, grads=None, variables=None):
        """Keras-compatible interface. After backward(), call apply() with no args.
        Optionally accepts explicit grads and assigns them before stepping."""
        if grads is not None and variables is not None:
            for g, v in zip(grads, variables):
                if g is not None:
                    v.grad = g
        self.step()

    # ------------------------------------------------------------------ #
    # Step                                                               #
    # ------------------------------------------------------------------ #

    def reconcile_skipped_steps(self, n: int) -> None:
        """Undo the step-counter increments of `n` steps that `step(found_inf=...)`
        skipped on device. Called with the skip count read back at the train
        loop's log interval, so counters match a host-side skip in the long run
        (between reads they run ahead by the skips not yet read back)."""
        if n <= 0:
            return
        self._global_step -= n
        for st in self.state.values():
            if "step" in st:
                st["step"] -= n

    @torch.no_grad()
    def step(self, closure=None, found_inf: Optional[Tensor] = None):
        """`found_inf`: optional 0-dim device tensor (> 0 = this step's grads are
        non-finite). When given, the skip happens on device with no host sync:
        grads are zeroed and every state / param write is gated, so a skipped
        step leaves params and optimizer state unchanged (Python step counters
        still advance; see `reconcile_skipped_steps`)."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        skip = None if found_inf is None else (found_inf > 0)

        if self._lr_schedule is not None:
            lr = float(self._lr_schedule(self._global_step))
            for group in self.param_groups:
                group["lr"] = self._group_lr(group, lr)
        if (
            self._adaptive_params
            and self._adaptive_baseline
            and (self._global_step % self._adaptive_every == 0)
        ):
            ratio = self.params_norm(
                self._adaptive_measure_params or self._adaptive_params
            ) / (self._adaptive_baseline + 1e-30)
            self.last_norm_ratio = ratio
            self._adaptive_scale = 2.0 ** (
                2.0 * math.tanh(math.log(ratio + 1e-30) * 3.0)
            )
        if (
            self._input_params
            and self._input_baseline
            and (self._global_step % self._adaptive_every == 0)
        ):
            ratio = self.params_norm(self._input_params) / (
                self._input_baseline + 1e-30
            )
            self.last_input_norm_ratio = ratio
            self._input_scale = 2.0 ** (2.0 * math.tanh(math.log(ratio + 1e-30) * 3.0))
        self._global_step += 1

        all_params = [
            p for g in self.param_groups for p in g["params"] if p.grad is not None
        ]
        if skip is not None and all_params:
            _zero_grads_if(skip, [p.grad for p in all_params])
        if self._global_clipnorm and all_params:
            # Kept as a device tensor (no `.item()` sync); read at log time.
            self.last_grad_norm = torch.nn.utils.clip_grad_norm_(
                all_params, self._global_clipnorm
            )
        else:
            self.last_grad_norm = 0.0

        # Use the muon group's lr for `_lr_scale` (sublinear WD-decay schedule
        # is keyed off the *base* lr, matching keras `_lr_scale`).
        muon_lr = self.learning_rate
        lr_scale = self._lr_scale(muon_lr)

        for group in self.param_groups:
            if group["group"] == "muon":
                self._muon_step(group, group["lr"], lr_scale, skip)
            else:
                self._adamw_step(group, group["lr"], lr_scale, skip)

        return loss

    def _muon_step(
        self, group: dict, lr: float, lr_scale: float, skip: Optional[Tensor] = None
    ):
        """Multi-tensor Muon update.

        - Pre-NS elementwise uses `_foreach_lerp_`.
        - NS5 is batched across same-shape params via `_newtonschulz_batched`
          (one matmul launch per matmul step *across all params in a shape
          bucket*, instead of one per param).
        - Post-NS update (mul_/add_) uses `_foreach_*`.

        Bucket assignment is precomputed in `build_convmuon_param_groups`
        and stored on `group["ns_groups"]` so the hot path does no Python
        grouping work per step.
        """
        momentum_coeff = group["momentum"]
        nesterov = group["nesterov"]
        ns_steps = group["ns_steps"]
        ns_groups = group["ns_groups"]

        # Fast path: when all params have gradients (the common case —
        # full-loss training), skip the filter/remap dance.
        all_grads = [p.grad for p in group["params"]]
        if all(g is not None for g in all_grads):
            params = group["params"]
            grads = all_grads
            orig_to_filt = None  # signals fast path
        else:
            # None-grad params (e.g. loss subset that doesn't touch every head)
            # are skipped entirely — neither the Muon update nor the weight-decay
            # applies, matching torch.optim.Adam convention.
            active_orig_idxs = [i for i, g in enumerate(all_grads) if g is not None]
            if not active_orig_idxs:
                return
            params = [group["params"][i] for i in active_orig_idxs]
            grads = [all_grads[i] for i in active_orig_idxs]
            orig_to_filt = {o: f for f, o in enumerate(active_orig_idxs)}

        # Lazy state init (per-param, only on first step).
        bufs = []
        for p in params:
            state = self.state[p]
            if "buf" not in state:
                state["buf"] = torch.zeros_like(p)
            bufs.append(state["buf"])

        # buf = buf*β + g*(1-β)  [EMA momentum]
        _foreach_lerp_gated_(bufs, grads, 1 - momentum_coeff, skip)
        if nesterov:
            update_gs = list(torch._foreach_lerp(grads, bufs, momentum_coeff))
        else:
            update_gs = [b.clone() for b in bufs]

        # Batched NS5 per shape bucket. Singletons go through the same
        # batched path with B=1 — slight per-call overhead, but uniform code
        # and they get the CUDA-graph win for free.
        updates: List[Optional[Tensor]] = [None] * len(params)
        adj_lrs: List[float] = [0.0] * len(params)
        adj_lr_scalar = lr * (self._rms_rate if self._rms_rate is not None else 1.0)
        for bucket in ns_groups:
            # Fast path: all params active → bucket indices ARE filtered indices.
            if orig_to_filt is None:
                filt_idxs = bucket["indices"]
            else:
                filt_idxs = [
                    orig_to_filt[i] for i in bucket["indices"] if i in orig_to_filt
                ]
                if not filt_idxs:
                    continue
            stack_inputs: List[Tensor] = []
            originals: List[torch.Size] = []
            for fi in filt_idxs:
                stack_inputs.append(_flatten_to_2d(update_gs[fi]))
                originals.append(update_gs[fi].shape)
            stacked = torch.stack(stack_inputs, dim=0)
            # `.clone()` is required because reduce-overhead mode reuses the
            # output buffer across calls; without it, bucket N+1 silently
            # overwrites bucket N's output.
            if self._aurora:
                stacked_upd = _aurora_polar_batched(stacked, ns_steps)
            else:
                stacked_upd = _newtonschulz_batched(stacked, ns_steps).clone()

            # Same per-bucket adj_lr (since adj_lr depends only on shape).
            bucket_adj_lr = (
                adj_lr_scalar * bucket["adj_lr_factor"]
                if self._rms_rate is not None
                else lr
            )
            for batch_i, fi in enumerate(filt_idxs):
                # Plain reshape — matches KataGo's `update.reshape(p.shape)`.
                # No permute needed since the flatten was a plain `view`.
                updates[fi] = stacked_upd[batch_i].reshape(originals[batch_i])
                adj_lrs[fi] = bucket_adj_lr

        # Per-param weight-decay factor: depends on (kind, factor) tag and
        # rms-by-wd toggle. Only `lr_scale` and `_base_*_wd` change between
        # steps, so all the param-shape-dependent work is already cached.
        wd_factors_list = [
            self._wd_for(p) * self._rms_wd_scale(p) * self._wd_lr_scale(p, lr_scale)
            for p in params
        ]

        _foreach_mul_gated_(params, [1.0 - lr * wd for wd in wd_factors_list], skip)
        # `_foreach_add_` takes only a scalar alpha; pre-scale updates in place.
        torch._foreach_mul_(updates, [-a for a in adj_lrs])
        if skip is not None:
            torch._foreach_mul_(updates, _gated(skip, 1.0, 0.0))
        torch._foreach_add_(params, updates)

    def _adamw_step(
        self, group: dict, lr: float, lr_scale: float, skip: Optional[Tensor] = None
    ):
        """Multi-tensor AdamW update via `torch._foreach_*`."""
        beta1, beta2 = group["betas"]
        eps = group["eps"]

        params = [p for p in group["params"] if p.grad is not None]
        if not params:
            return
        grads = [p.grad for p in params]

        # Lazy state init. Init per-param (not gated on params[0]) so a resumed
        # group that gained new params — e.g. learnable RoPE θ spliced into an
        # existing checkpoint — initializes only the newcomers; they inherit the
        # group's shared step counter so bias correction stays consistent.
        # Per-param step counter and bias correction (2026-11-30): a param that
        # joins the group mid-run (fresh m=v=0) must not inherit the group's
        # large step count, or its first ~1k updates are several times too big.
        # Params that started together keep identical steps, so behavior for
        # them is unchanged.
        ms, vs, bcs = [], [], []
        for p in params:
            if "step" not in self.state[p]:
                self.state[p]["step"] = 0
                self.state[p]["m"] = torch.zeros_like(p)
                self.state[p]["v"] = torch.zeros_like(p)
        for p in params:
            self.state[p]["step"] += 1
            ms.append(self.state[p]["m"])
            vs.append(self.state[p]["v"])
            t = self.state[p]["step"]
            bcs.append(math.sqrt(1 - beta2**t) / (1 - beta1**t))

        # m = m*β1 + g*(1-β1)
        _foreach_lerp_gated_(ms, grads, 1 - beta1, skip)
        # v = v*β2 + g²*(1-β2)
        grad_sq = torch._foreach_pow(grads, 2)
        _foreach_lerp_gated_(vs, grad_sq, 1 - beta2, skip)

        # param *= (1 - lr * wd)  per-param scalar
        wd_factors_list = [
            self._wd_for(p) * self._wd_lr_scale(p, lr_scale) for p in params
        ]
        _foreach_mul_gated_(params, [1.0 - lr * wd for wd in wd_factors_list], skip)
        if self._center1_wd:
            # p * (1 - x) + x == 1 + (p - 1) * (1 - x): decay toward 1.
            c1 = [
                (p, lr * wd)
                for p, wd in zip(params, wd_factors_list)
                if id(p) in self._center1_ids
            ]
            if c1:
                c1_params, c1_x = [p for p, _ in c1], [x for _, x in c1]
                if skip is None:
                    torch._foreach_add_(c1_params, c1_x)
                else:
                    torch._foreach_add_(c1_params, _gated_list(skip, c1_x, 0.0))

        # param += -lr * bias_corr * m / (sqrt(v) + eps)
        denom = torch._foreach_sqrt(vs)
        torch._foreach_add_(denom, eps)
        if skip is not None:
            # m is unchanged on a skipped step (finite: grads were zeroed before
            # the lerp), so m * 0 zeroes the update; m * 1 is exact otherwise.
            ms = torch._foreach_mul(ms, _gated(skip, 1.0, 0.0))
        torch._foreach_addcdiv_(params, ms, denom, [-lr * bc for bc in bcs])


# ---------------------------------------------------------------------------
# GradScaler-backed shim: exposes the same `.scale_loss / .apply` API as
# keras LossScaleOptimizer so train_step's existing code path works
# unchanged for the torch backend.
# ---------------------------------------------------------------------------


class TorchLossScaleOptimizer:
    """Wrap a torch optimizer + `torch.amp.GradScaler` so it speaks the keras
    LossScaleOptimizer API (`scale_loss`, `apply`, `dynamic_scale`,
    `initial_scale`, `built`, `inner_optimizer`).

    Used when `is_gpu=True` on torch backend so the train_step's
    `hasattr(optimizer, "scale_loss")` branch fires and we get fp16 loss
    scaling like the keras path does.
    """

    def __init__(self, inner: Optimizer, init_scale: float = 65536.0):
        self.inner_optimizer = inner
        self.scaler = torch.amp.GradScaler("cuda", init_scale=init_scale)
        self.initial_scale = init_scale
        # 0-dim device tensor from the last apply() (> 0 = step skipped), or None.
        self.last_found_inf = None

    def scale_loss(self, loss):
        return self.scaler.scale(loss)

    def apply(self, grads=None, variables=None):
        # `grads`/`variables` ignored — keras LSO's contract was to assign
        # incoming grads then step, but pure-torch grads already live on
        # `param.grad`. Just unscale and step.
        inner = self.inner_optimizer
        if not (self.scaler.is_enabled() and isinstance(inner, ConvMuon)):
            self.last_found_inf = None
            self.scaler.step(inner)
            self.scaler.update()
            return
        # `scaler.step` reads found_inf with `.item()` (a host sync that drains
        # the GPU queue every step). Instead keep it on device: unscale_ (no
        # sync), let ConvMuon gate the step on it, update the scale (no sync).
        self.scaler.unscale_(inner)
        state = self.scaler._per_optimizer_states[id(inner)]
        found_inf = sum(state["found_inf_per_device"].values())
        self.last_found_inf = found_inf
        inner.step(found_inf=found_inf)
        self.scaler.update()

    def reconcile_skipped_steps(self, n: int) -> None:
        if hasattr(self.inner_optimizer, "reconcile_skipped_steps"):
            self.inner_optimizer.reconcile_skipped_steps(n)

    @property
    def dynamic_scale(self):
        return float(self.scaler.get_scale())

    @property
    def built(self) -> bool:
        # `scaler.get_scale()` always returns a meaningful value (initial
        # scale before first step, dynamic scale after), so we can always
        # use the dynamic-scale path. The `built` flag exists purely for
        # keras-LSO API parity; for our purposes it's always True.
        return True

    # Passthrough save/load so save_model + load-from-disk both work on the
    # wrapped form the production callsites pass around.
    def state_dict(self):
        return {
            "inner": self.inner_optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
        }

    def load_state_dict(self, state):
        # Accept either the wrapper-format dict (with "inner"/"scaler" keys)
        # or a bare inner optimizer state_dict (cross-process resume from a
        # snapshot that wasn't wrapped at save time).
        if isinstance(state, dict) and "inner" in state and "scaler" in state:
            self.inner_optimizer.load_state_dict(state["inner"])
            self.scaler.load_state_dict(state["scaler"])
        else:
            self.inner_optimizer.load_state_dict(state)

    # Forward LR / WD setter API so callers that mutate scalar fields on the
    # optimizer (e.g. rl_loop's hot-reload path) hit the inner optimizer.
    @property
    def learning_rate(self):
        return self.inner_optimizer.learning_rate

    @learning_rate.setter
    def learning_rate(self, value):
        self.inner_optimizer.learning_rate = value

    @property
    def last_grad_norm(self):
        """Most-recent global grad norm computed by the inner optimizer's
        `clip_grad_norm_` call (a device tensor; `float()` it at log time).
        Available "for free" — no extra fp32 sum in train_step needed."""
        return self.inner_optimizer.last_grad_norm


# ---------------------------------------------------------------------------
# Optimizer factory
# ---------------------------------------------------------------------------

_MUON_EXCLUDE_LAYERS_TORCH = [
    r".*policy_head.*",
    r".*value_head.*",
    # 2026-11-30: the input layers (the "input" weight-decay group) train with AdamW.
    r"(^|\.)init_board_conv\.",
    r"(^|\.)init_game_layer\.",
]
# Layout before 2026-11-30 (heads only), for remapping optimizer state saved then.
_LEGACY_MUON_EXCLUDE_LAYERS_TORCH = [r".*policy_head.*", r".*value_head.*"]
# Unanchored on the left: a torch.compile'd model prefixes names with `_orig_mod.`.
_INPUT_RE = re.compile(r"(^|\.)(init_board_conv|init_game_layer)\.weight$")
_HEAD_RE = re.compile(r"(^|\.)(policy_head|value_head)\.")


def _remap_resume_state_for_added_params(inner, saved_inner, model):
    """Map a pre-learnable-θ optimizer state onto the current param set.

    Adding per-block `log_theta` grows the adamw group, so the saved positional
    optimizer state no longer lines up. Reconstruct the *old* param ordering
    (current params minus `*.log_theta`, same partition build that produced the
    saved order), match saved per-param state by identity, and leave the new
    `log_theta` params with lazily-initialized (empty) state. Existing weights
    keep their exact Adam m/v + Muon momentum buffers.

    Returns an inner-format state dict (`{"state", "param_groups"}`) in the
    current optimizer's index space.
    """
    new_params = [p for g in inner.param_groups for p in g["params"]]
    old_named = [
        (n, p) for n, p in model.named_parameters() if not n.endswith(".log_theta")
    ]
    old_groups, _ = build_convmuon_param_groups(
        old_named, exclude_layers=_MUON_EXCLUDE_LAYERS_TORCH
    )
    old_params = [p for g in old_groups for p in g["params"]]
    saved_count = sum(len(g["params"]) for g in saved_inner["param_groups"])
    if len(old_params) != saved_count:
        raise ValueError(
            f"optimizer resume: reconstructed old param count {len(old_params)} "
            f"!= saved count {saved_count}; cannot safely remap."
        )

    saved_state = saved_inner["state"]
    by_id = {id(old_params[i]): saved_state[i] for i in saved_state}
    new_state = {j: by_id[id(p)] for j, p in enumerate(new_params) if id(p) in by_id}
    # Use the fresh optimizer's param_groups for the (new) index space; the
    # config-driven hyperparams are re-applied after load anyway.
    template = inner.state_dict()
    return {"state": new_state, "param_groups": template["param_groups"]}


_ATTN_PROJ_RE = re.compile(r"\.transformer_attn\.(Q|K|V|O)\.weight$")


def wd_param_groups(model) -> Dict[str, list]:
    """Partition params into the weight-decay groups (normal / input / output)
    that need special handling (2026-11-30). Biases/betas/norm gains are handled by
    `_WD_SCALE` (all 0) and are not returned here.
      normal:       trunk (blocks.*) matrices except attention Q/K/V/O
      attn:         trunk attention Q/K/V/O ("normal_attn")
      input:        init_board_conv.weight, init_game_layer.weight ("input")
      output:       head matrices ("output")
      output_gamma: head norm gammas ("output", decayed toward 1 under center-1)
    """
    bn_ids = {
        id(p)
        for mod in model.modules()
        if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm)
        for p in mod.parameters(recurse=False)
    }
    sets: Dict[str, list] = {
        k: [] for k in ("normal", "attn", "input", "output", "output_gamma")
    }
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        name = name.removeprefix("_orig_mod.")  # torch.compile wrapper
        if name.startswith("blocks.") and p.ndim >= 2:
            sets["attn" if _ATTN_PROJ_RE.search(name) else "normal"].append(p)
        elif _INPUT_RE.search(name):
            sets["input"].append(p)
        elif _HEAD_RE.search(name):
            if p.ndim >= 2:
                sets["output"].append(p)
            elif _wd_category(name, is_bn=id(p) in bn_ids) == "gamma":
                sets["output_gamma"].append(p)
    return sets


def _remap_resume_state_by_layout(inner, saved_inner, model):
    """Map saved positional optimizer state onto the current param layout.

    Tries the param layouts this code has produced over time (current and
    pre-2026-11-30 Muon exclude lists, with and without per-block `log_theta`)
    and picks the one whose per-group sizes equal the saved ones. Saved per-param
    state is matched by identity; a param whose update path changed (Muon <->
    AdamW, e.g. the input layers moved to AdamW on 2026-11-30) gets fresh state
    (AdamW state is per-param and bias-corrected from step 0). Returns an
    inner-format state dict in the current optimizer's index space.
    """
    saved_sizes = [len(g["params"]) for g in saved_inner["param_groups"]]
    named_all = list(model.named_parameters())
    candidates = []
    for excl in (_MUON_EXCLUDE_LAYERS_TORCH, _LEGACY_MUON_EXCLUDE_LAYERS_TORCH):
        for drop_theta in (False, True):
            named = [
                (n, p)
                for n, p in named_all
                if not (drop_theta and n.endswith(".log_theta"))
            ]
            groups, _ = build_convmuon_param_groups(named, exclude_layers=excl)
            if [len(g["params"]) for g in groups] == saved_sizes:
                candidates.append(groups)
    if not candidates:
        raise ValueError(
            f"optimizer resume: no known param layout matches saved group sizes "
            f"{saved_sizes}; refusing to remap."
        )
    old_groups = candidates[0]
    old_params = [p for g in old_groups for p in g["params"]]
    old_kind = {id(p): g["group"] for g in old_groups for p in g["params"]}
    new_kind = {id(p): g["group"] for g in inner.param_groups for p in g["params"]}
    saved_state = saved_inner["state"]
    by_id = {id(old_params[i]): saved_state[i] for i in saved_state}
    new_params = [p for g in inner.param_groups for p in g["params"]]
    new_state = {
        j: by_id[id(p)]
        for j, p in enumerate(new_params)
        if id(p) in by_id and old_kind.get(id(p)) == new_kind[id(p)]
    }
    template = inner.state_dict()
    return {"state": new_state, "param_groups": template["param_groups"]}


def _maybe_remap_resume_state(inner, loaded_state, model):
    """No-op when the saved optimizer state already has the current per-group
    layout; otherwise remap it (see `_remap_resume_state_by_layout`), preserving
    wrapper (`{"inner","scaler"}`) format when present."""
    wrapper = (
        isinstance(loaded_state, dict)
        and "inner" in loaded_state
        and "scaler" in loaded_state
    )
    saved_inner = loaded_state["inner"] if wrapper else loaded_state
    if "param_groups" not in saved_inner:
        return loaded_state  # nothing we recognize to remap

    cur_sizes = [len(g["params"]) for g in inner.param_groups]
    saved_sizes = [len(g["params"]) for g in saved_inner["param_groups"]]
    if saved_sizes == cur_sizes:
        return loaded_state  # already current-format
    remapped = _remap_resume_state_by_layout(inner, saved_inner, model)
    if wrapper:
        return {"inner": remapped, "scaler": loaded_state["scaler"]}
    return remapped


def make_optimizer(model, config, lr_schedule, is_gpu, *, loaded_state=None):
    """Build (when `loaded_state is None`) or rehydrate the torch optimizer.

    `loaded_state` is opaque from the caller's perspective — pass back
    whatever `load_with_optimizer` (or a previous `make_optimizer`) gave you:
      - `None`: build a fresh optimizer.
      - A `state_dict`-shaped mapping (cross-process resume from .pt):
        build fresh, then `load_state_dict(loaded_state)`.
      - An optimizer object (in-process hot-reload across generations):
        mutate its config-driven fields in place.

    Returns the torch-native optimizer. When `is_gpu=True` the result is
    always wrapped in `TorchLossScaleOptimizer` (mirrors the keras
    LossScaleOptimizer wrap on the TF backend) so train_step's
    `hasattr(opt, "scale_loss")` branch fires.

    SGD on torch backend is not wired yet — raises NotImplementedError.
    """
    is_state_dict = isinstance(loaded_state, dict)
    have_optimizer_object = loaded_state is not None and not is_state_dict

    if have_optimizer_object:
        optimizer = loaded_state
    else:
        if config.optimizer != "muon":
            raise NotImplementedError(
                "SGD on torch backend not wired. Use config.optimizer='muon' "
                "or run on the keras (TF) backend."
            )
        seed_lr = float(lr_schedule(0)) if callable(lr_schedule) else float(lr_schedule)
        groups, wd_factors = build_convmuon_param_groups(
            model,
            lr=seed_lr,
            adam_lr_ratio=config.adam_lr_ratio,
            head_lr_factor=config.head_lr_factor,
            exclude_layers=_MUON_EXCLUDE_LAYERS_TORCH,
        )
        optimizer = ConvMuon(
            groups,
            wd_factors=wd_factors,
            weight_decay=config.muon_wd,
            adam_weight_decay=config.adam_wd,
            adam_lr_ratio=config.adam_lr_ratio,
            head_lr_factor=config.head_lr_factor,
            wd_lr_exponent=config.wd_lr_exponent,
            wd_lr_max=config.wd_lr_max,
            global_clipnorm=config.global_clipnorm,
            aurora=getattr(config, "muon_aurora", False),
        )

    # Wrap before load so the wrapper-format state_dict (with {"inner",
    # "scaler"} keys) round-trips correctly. `TorchLossScaleOptimizer.
    # load_state_dict` accepts both wrapper-format and bare-inner dicts.
    if is_gpu and not isinstance(optimizer, TorchLossScaleOptimizer):
        optimizer = TorchLossScaleOptimizer(optimizer)
    if is_state_dict:
        inner_for_remap = getattr(optimizer, "inner_optimizer", optimizer)
        loaded_state = _maybe_remap_resume_state(inner_for_remap, loaded_state, model)
        optimizer.load_state_dict(loaded_state)

    # Hot-reload config-driven fields. Always run — same code path whether we
    # built fresh, reloaded a state_dict, or got an existing optimizer object.
    inner = getattr(optimizer, "inner_optimizer", optimizer)
    inner.learning_rate = lr_schedule
    if isinstance(inner, ConvMuon):
        inner.weight_decay = config.muon_wd
        inner.adam_weight_decay = config.adam_wd
        inner.adam_lr_ratio = config.adam_lr_ratio
        inner.head_lr_factor = config.head_lr_factor
        inner.wd_lr_exponent = config.wd_lr_exponent
        inner.wd_lr_max = config.wd_lr_max
        inner.aurora = getattr(config, "muon_aurora", False)
    inner.global_clipnorm = config.global_clipnorm

    return optimizer
