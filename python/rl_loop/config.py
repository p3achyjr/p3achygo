"""
Parse config from //config
"""

import json

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple


@dataclass
class RunConfig(object):
    from_existing_run: str
    start_gen: int
    model_config: str | dict

    # Training Controls
    num_generations: int
    games_first_gen: int
    games_per_gen: int
    batch_size: int
    use_cyclic_lr: bool
    lr: float
    lr_schedule: List[Tuple[int, float]]
    min_lr: float
    max_lr: float
    extra_train_gens: int
    lr_growth_window: int
    optimizer: str  # 'sgd' or 'muon'
    adam_wd: float
    adam_lr_ratio: float
    muon_wd: float
    wd_auto_scale: bool
    wd_lr_exponent: float
    wd_lr_max: float
    global_clipnorm: float

    # Gumbel Controls
    min_train_selected_k: int
    min_train_selected_n: int
    max_train_selected_k: int
    max_train_selected_n: int
    min_train_default_k: int
    min_train_default_n: int
    max_train_default_k: int
    max_train_default_n: int
    n_growth_window: int
    k_growth_window: int
    eval_k: int
    eval_n: int
    min_eval_n: int
    eval_n_growth_window: int
    lr_transition_window: int
    use_seen_state_prob: float
    sel_mult_base: float
    sel_mult_scale_factor: float
    bias_cache_lambda: float
    bias_cache_alpha: float
    nonroot_var_scale_prior_visits: int
    nn_timeout_us: int
    # Use the Aurora polar factor (leverage-uniform Muon) for non-square Muon params.
    muon_aurora: bool = False
    # LR multiplier for policy/value head params (AdamW path), relative to the
    # global LR. None = heads use adam_lr_ratio like other AdamW params.
    head_lr_factor: Optional[float] = None
    # Path to sgfpos start positions, relative to the repo root ("" = none).
    sgfpos_path: str = ""
    # Sample-based LR warmup: LR x 1/20 .. 1/1.4 over the first 2M
    # training samples, stepped per 250k. Replaces the per-gen growth window.
    lr_warmup: bool = False
    # Policy-surprise frequency weighting in the recorder: "legacy" | "banded".
    surprise_weighting: str = "legacy"
    # Self-play NN batching. 0: round-based, one engine row per thread
    # (num_threads = engine batch). N > 0: pipelined round-free batching with
    # 2N threads queueing into the static engine of batch N (selfplay
    # --nn_batch_size). N must equal the engine batch, SELFPLAY_BATCH_SIZE.
    nn_batch_size: int = 0
    # Variable fast search (selfplay --variable_fast_search): fast-move visits vary
    # with the reused tree size, mean = the fast n.
    variable_fast_search: bool = False
    # Write .stats and .visit_count files next to the self-play chunks (selfplay
    # --write_stats). Default: only if the sel_mult calibration needs them.
    write_stats: bool = False


def parse(run_id: str) -> RunConfig:
    proj_root = Path(__file__).parent.parent.parent
    config_path = Path(proj_root, "config", run_id + ".json")

    with open(config_path) as f:
        obj = json.loads(f.read())
        from_existing_run = obj.get("from_existing_run", "")
        start_gen = obj.get("start_gen", 0)
        model_config = obj.get("model_config", "small")
        num_generations = obj.get("num_generations", 0)
        games_per_gen = obj.get("games_per_gen", 0)
        games_first_gen = obj.get("games_first_gen", games_per_gen)
        batch_size = obj.get("batch_size", 256)
        lr = obj.get("lr", 1e-2)
        lr_schedule = obj.get("lr_schedule", None)
        if lr_schedule is not None:
            lr_schedule = [(int(t[0]), float(t[1])) for t in lr_schedule]

        min_lr = obj.get("min_lr", lr)
        max_lr = obj.get("max_lr", lr)
        use_cyclic_lr = min_lr != max_lr
        extra_train_gens = obj.get("extra_train_gens", 0)
        lr_growth_window = obj.get("lr_growth_window", 0)
        optimizer = obj.get("optimizer", "sgd")
        adam_wd = obj.get("adam_wd", 0.01)
        adam_lr_ratio = obj.get("adam_lr_ratio", 1.0)
        head_lr_factor = obj.get("head_lr_factor", None)
        muon_wd = obj.get("muon_wd", 0.02)
        wd_auto_scale = obj.get("wd_auto_scale", False)
        wd_lr_exponent = obj.get("wd_lr_exponent", None)
        wd_lr_max = obj.get("wd_lr_max", None)
        global_clipnorm = obj.get("global_clipnorm", 1000.0)
        if wd_auto_scale:
            if wd_lr_exponent is None:
                wd_lr_exponent = 0.70
            if wd_lr_max is None:
                wd_lr_max = max_lr

        min_train_selected_k = obj.get("min_train_selected_k", 8)
        min_train_selected_n = obj.get("min_train_selected_n", 128)
        max_train_selected_k = obj.get("max_train_selected_k", 8)
        max_train_selected_n = obj.get("max_train_selected_n", 128)
        min_train_default_k = obj.get("min_train_default_k", 5)
        min_train_default_n = obj.get("min_train_default_n", 32)
        max_train_default_k = obj.get("max_train_default_k", 5)
        max_train_default_n = obj.get("max_train_default_n", 32)
        n_growth_window = obj.get("n_growth_window", num_generations)
        k_growth_window = obj.get("k_growth_window", num_generations)
        eval_k = obj.get("eval_k", 8)
        eval_n = obj.get("eval_n", 128)
        min_eval_n = obj.get("min_eval_n", eval_n)
        eval_n_growth_window = obj.get("eval_n_growth_window", 0)
        lr_transition_window = obj.get("lr_transition_window", 0)
        use_seen_state_prob = obj.get("use_seen_state_prob", 0.5)
        sel_mult_base = obj.get("sel_mult_base", 0.0)
        sel_mult_scale_factor = obj.get("sel_mult_scale_factor", 1.0)
        bias_cache_lambda = obj.get("bias_cache_lambda", 0.0)
        bias_cache_alpha = obj.get("bias_cache_alpha", 0.8)
        nonroot_var_scale_prior_visits = obj.get("nonroot_var_scale_prior_visits", 10)
        nn_timeout_us = obj.get("nn_timeout_us", 400)
        muon_aurora = obj.get("muon_aurora", False)
        sgfpos_path = obj.get("sgfpos_path", "")
        lr_warmup = obj.get("lr_warmup", False)
        surprise_weighting = obj.get("surprise_weighting", "legacy")
        nn_batch_size = obj.get("nn_batch_size", 0)
        variable_fast_search = obj.get("variable_fast_search", False)
        write_stats = obj.get("write_stats", sel_mult_scale_factor != 0.0)

        return RunConfig(
            from_existing_run,
            start_gen,
            model_config,
            num_generations,
            games_first_gen,
            games_per_gen,
            batch_size,
            use_cyclic_lr,
            lr,
            lr_schedule,
            min_lr,
            max_lr,
            extra_train_gens,
            lr_growth_window,
            optimizer,
            adam_wd,
            adam_lr_ratio,
            muon_wd,
            wd_auto_scale,
            wd_lr_exponent,
            wd_lr_max,
            global_clipnorm,
            min_train_selected_k,
            min_train_selected_n,
            max_train_selected_k,
            max_train_selected_n,
            min_train_default_k,
            min_train_default_n,
            max_train_default_k,
            max_train_default_n,
            n_growth_window,
            k_growth_window,
            eval_k,
            eval_n,
            min_eval_n,
            eval_n_growth_window,
            lr_transition_window,
            use_seen_state_prob,
            sel_mult_base,
            sel_mult_scale_factor,
            bias_cache_lambda,
            bias_cache_alpha,
            nonroot_var_scale_prior_visits,
            nn_timeout_us,
            muon_aurora=muon_aurora,
            head_lr_factor=head_lr_factor,
            sgfpos_path=sgfpos_path,
            lr_warmup=lr_warmup,
            surprise_weighting=surprise_weighting,
            nn_batch_size=nn_batch_size,
            variable_fast_search=variable_fast_search,
            write_stats=write_stats,
        )
