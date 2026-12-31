from __future__ import annotations

import gcs_utils as gcs
import os, secrets, shlex, time
import rl_loop.fs_utils as fs
import rl_loop.config
import rl_loop.sel_mult_calibration as calib_utils
import math

from absl import logging
from pathlib import Path
from queue import Queue
from subprocess import Popen, PIPE, STDOUT
from threading import Thread
from typing import Tuple

POLL_INTERVAL_S = 5
TFREC_GLOB = "*.tfrecord.zz"
SGF_GLOB = "*.sgf"
DONE_GLOB = "*.done"


def print_stdout(out: Popen.stdout):  # pytype : disable=unbound-type-param
    for line in out:
        print(line.rstrip())


def update_and_upload_sp_files(
    run_id: str, sp_chunk_dir: str, sgf_dir: str, sp_chunks: set[str], sgfs: set[str]
) -> Tuple[set[str], set[str]]:
    sp_chunks, new_sp_chunks = fs.file_diff(sp_chunk_dir, sp_chunks, TFREC_GLOB)
    sgfs, new_sgfs = fs.file_diff(sgf_dir, sgfs, SGF_GLOB)
    for sp_chunk in new_sp_chunks:
        # wait for `done` file.
        while sp_chunk.name.split(".")[0] not in map(
            lambda x: x.name.split(".")[0], sp_chunk_dir.glob(DONE_GLOB)
        ):
            time.sleep(0.5)
        fs.upload_sp_chunk(run_id, sp_chunk)

    for sgf in new_sgfs:
        # wait for `done` file.
        while sgf.name.split(".")[0] not in map(
            lambda x: x.name.split(".")[0], sgf_dir.glob(DONE_GLOB)
        ):
            time.sleep(0.5)
        fs.upload_sgf(run_id, sgf)

    return sp_chunks, sgfs


def loop(
    bin_path: str,
    run_id: str,
    local_run_dir: str,
    num_threads: int,
    queue: Queue | None = None,
    gpu_device: int | None = None,
):
    """
    Starts self-play binary and runs until told to stop.
    """
    (_, local_model_cands_dir, _, local_sp_chunk_dir, local_sgf_dir) = (
        fs.ensure_local_dirs(local_run_dir)
    )

    worker_id = secrets.token_hex(5)

    # keep track of self-play chunks in order to upload.
    # TODO(multi-gpu): With multiple GPU processes sharing local_run_dir, each
    # process will see the other processes' newly written chunks as "new" and
    # upload them, causing duplicate GCS uploads. Filenames include worker_id
    # so there are no overwrites, just redundant traffic. Fix by either giving
    # each GPU process a per-GPU recorder subdirectory, or filtering uploads by
    # worker_id. Not a problem in local-run mode since nothing is uploaded.
    sp_chunks = set(local_sp_chunk_dir.glob(TFREC_GLOB))
    sgfs = set(local_sgf_dir.glob(SGF_GLOB))

    config = rl_loop.config.parse(run_id)
    if config.nn_batch_size > 0:
        # Pipelined batching: twice as many threads as engine rows, so one
        # batch fills while the other runs.
        assert (
            config.nn_batch_size == num_threads
        ), f"nn_batch_size {config.nn_batch_size} must equal the engine batch {num_threads}"
        num_threads = 2 * config.nn_batch_size

    # wait for first model.
    # !! We do not do TRT conversion here. This assumes that all GPUs in the cluster
    # are running the same compute capability.
    model_gen = fs.get_most_recent_model(run_id)
    while model_gen < 0:
        logging.warning(f"No model found. Sleeping for {POLL_INTERVAL_S}s")
        time.sleep(POLL_INTERVAL_S)
        model_gen = fs.get_most_recent_model(run_id)

    # first model is now uploaded. Get it and start run.
    model_path = fs.download_model(run_id, str(local_model_cands_dir), model_gen)
    model_p = Path(model_path)
    model_path = str(model_p.parent / "_onnx" / (model_p.stem + ".trt"))

    # most recent chunk tells us which generation we are making self-play data for.
    gen = fs.get_most_recent_chunk(run_id)
    while True:

        def get_gumbel_params():
            def clamp_k(k):
                # we do not want the final round to have 3 actions to select from.
                num_rounds = int(math.log2(k))
                max_k = 2
                for _ in range(num_rounds - 1):
                    max_k = max_k * 2 + 1
                return min(max_k, k)

            # Linear growth
            c_n = min(gen / config.n_growth_window, 1.0)
            c_k = min(gen / config.k_growth_window, 1.0)
            selected_n = int(
                round(
                    config.min_train_selected_n
                    + c_n * (config.max_train_selected_n - config.min_train_selected_n)
                )
            )
            selected_k = int(
                round(
                    config.min_train_selected_k
                    + c_k * (config.max_train_selected_k - config.min_train_selected_k)
                )
            )
            selected_k = clamp_k(selected_k)
            default_n = int(
                round(
                    config.min_train_default_n
                    + c_n * (config.max_train_default_n - config.min_train_default_n)
                )
            )
            default_k = int(
                round(
                    config.min_train_default_k
                    + c_k * (config.max_train_default_k - config.min_train_default_k)
                )
            )
            return selected_n, selected_k, default_n, default_k

        selected_n, selected_k, default_n, default_k = get_gumbel_params()

        # Compute sel_mult calibration from the previous generation's stats
        # files. Falls back to C++ defaults when no stats are available (gen 0).
        calib_file = None
        sel_mult_base = config.sel_mult_base
        if gen > 0 and config.write_stats:
            calib = calib_utils.compute_calibration(local_sp_chunk_dir, gen - 1)
            calib_path = Path(local_run_dir) / f"sel_mult_calib.txt"
            if calib is not None:
                calib_utils.write_calibration_file(calib, calib_path)
                # Use 1/mean_sel_mult from last gen so average sel_mult ≈ 1.0.
                computed_base = calib_utils.compute_sel_mult_base(calib)
                if computed_base is not None:
                    logging.info(
                        f"sel_mult_base: {sel_mult_base:.4f} → {computed_base:.4f} "
                        f"(1 / sel_mult_mean={calib['sel_mult_mean']:.4f})"
                    )
                    sel_mult_base = computed_base
            if calib_path.is_file():
                calib_file = calib_file = str(calib_path)

        cmd_str = (
            f"{bin_path} --num_threads={num_threads}"
            + f" --model_path={str(model_path)}"
            + f" --recorder_path={local_run_dir}"
            + f" --flush_interval={num_threads * 2} --gen={gen}"
            + f" --id={worker_id.upper()}"
            + f" --gumbel_selected_k={selected_k}"
            + f" --gumbel_selected_n={selected_n}"
            + f" --gumbel_default_k={default_k}"
            + f" --gumbel_default_n={default_n}"
            + f" --use_seen_state_prob={config.use_seen_state_prob}"
            + f" --sel_mult_base={sel_mult_base}"
            + f" --sel_mult_scale_factor={config.sel_mult_scale_factor}"
            + f" --bias_cache_lambda={config.bias_cache_lambda}"
            + f" --bias_cache_alpha={config.bias_cache_alpha}"
            + f" --nonroot_var_scale_prior_visits={config.nonroot_var_scale_prior_visits}"
            + f" --nn_timeout_us={config.nn_timeout_us}"
            + f" --nn_batch_size={config.nn_batch_size}"
            + f" --surprise_weighting={config.surprise_weighting}"
            + (" --variable_fast_search" if config.variable_fast_search else "")
            + (" --write_stats" if config.write_stats else "")
            + (f" --sel_mult_calibration_file={calib_file}" if calib_file else "")
            + (
                f" --sgfpos_path={Path(Path(__file__).parent.parent.parent, config.sgfpos_path)}"
                if config.sgfpos_path
                else ""
            )
        )

        logging.info(f"Running Self-Play Command:\n'{cmd_str}'")
        env = os.environ.copy()
        env["LD_PRELOAD"] = "/usr/local/lib/libmimalloc.so"
        if gpu_device is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_device)
        cmd = shlex.split(cmd_str)
        selfplay_proc = Popen(
            cmd,
            stdin=PIPE,
            stdout=PIPE,
            stderr=STDOUT,
            universal_newlines=True,
            env=env,
        )
        t = Thread(target=print_stdout, args=(selfplay_proc.stdout,), daemon=True)
        t.start()

        is_done = False
        while True:
            time.sleep(POLL_INTERVAL_S)

            # Check for new chunks on local disk, and upload them.
            sp_chunks, sgfs = update_and_upload_sp_files(
                run_id, local_sp_chunk_dir, local_sgf_dir, sp_chunks, sgfs
            )

            # Shut down loop if no more self-play games are needed.
            if fs.get_most_recent_chunk(run_id) >= config.num_generations:
                logging.info("No more self-play needed. Shutting down...")
                is_done = True
                break

            # If new golden model, download and restart process.
            # next_model_gen = fs.get_most_recent_model(run_id)
            # if next_model_gen > model_gen:
            #     logging.info("Found new model. Fetching and reloading self-play.")
            #     model_gen = next_model_gen
            #     model_path = fs.download_model(run_id, str(local_run_dir), model_gen)
            #     model_p = Path(model_path)
            #     model_path = str(model_p.parent / "_onnx" / (model_p.stem + ".trt"))
            #     break

            if queue and not queue.empty():
                logging.info("Received shutdown signal. Shutting down...")
                _ = queue.get_nowait()
                is_done = True
                queue.task_done()
                break

            if selfplay_proc.poll() is not None:
                logging.warning(
                    f"Selfplay Process Exited Unexpectedly: {selfplay_proc.returncode}"
                )
                break

        selfplay_proc.communicate("\n")
        selfplay_proc.wait()

        # Upload any files that were flush on shutdown.
        _, _ = update_and_upload_sp_files(
            run_id, local_sp_chunk_dir, local_sgf_dir, sp_chunks, sgfs
        )

        if is_done:
            break
