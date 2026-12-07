"""train._DeferredStepStats: per-step loss tracking / non-finite checks read back in batches
must give the same LossTracker state and the same NON-FINITE lines (same batch numbers) as
reading every step, and hand the skipped-step count to the optimizer.

Run:
    P3ACHYGO_BACKEND=torch PYTHONPATH=python python -m pytest -q python/test/train_deferred_stats_test.py
"""

import contextlib
import io
import os
import sys
import unittest

os.environ.setdefault("P3ACHYGO_BACKEND", "torch")
sys.path.insert(0, "python")

import torch

import train


class _Result:
    def __init__(self, fields, grad_norm):
        self.__dict__.update(fields)
        self.grad_norm = grad_norm


class _Opt:
    def __init__(self):
        self.last_found_inf = None
        self.reconciled = 0

    def reconcile_skipped_steps(self, n):
        self.reconciled += n


def _results(n, device):
    g = torch.Generator().manual_seed(0)
    out = []
    for i in range(n):
        fields = {
            name: torch.rand((), generator=g).to(device) * 3
            for name in train._LOSS_FIELDS
        }
        if i == 17:
            fields["total_loss"] = torch.tensor(float("nan"), device=device)
        if i == 40:
            fields["outcome_loss"] = torch.tensor(float("inf"), device=device)
        gn = torch.rand((), generator=g).to(device)
        out.append(_Result(fields, gn))
    return out


class DeferredStatsTest(unittest.TestCase):
    def _check(self, device):
        results = _results(250, device)
        skipped = {5, 6, 7, 120}

        # Reference: per-step, as the loop did before (scaler halving check off:
        # the stub optimizer has no scaler).
        train._scale_state.update(last_scale=None, halvings_in_a_row=0)
        ref = train.LossTracker()
        ref_out = io.StringIO()
        with contextlib.redirect_stdout(ref_out):
            for i, r in enumerate(results):
                train._check_finite(1000 + i, r, _Opt(), skipped=(i in skipped))
                ref.update_losses(r)

        train._scale_state.update(last_scale=None, halvings_in_a_row=0)
        new = train.LossTracker()
        opt = _Opt()
        stats = train._DeferredStepStats()
        new_out = io.StringIO()
        with contextlib.redirect_stdout(new_out):
            for i, r in enumerate(results):
                opt.last_found_inf = torch.tensor(float(i in skipped), device=device)
                stats.add(1000 + i, r, opt)
                if (i + 1) % 100 == 0:
                    stats.flush(new, opt)
            stats.flush(new, opt)

        self.assertEqual(len(stats), 0)
        self.assertEqual(opt.reconciled, len(skipped))
        self.assertEqual(ref.n, new.n)
        for d in ("min_losses", "ema_losses", "avg_losses"):
            self.assertEqual(dict(getattr(ref, d)), dict(getattr(new, d)), d)
        self.assertEqual(ref_out.getvalue(), new_out.getvalue())
        lines = new_out.getvalue().splitlines()
        self.assertTrue(
            any(l.startswith("[batch 1017] NON-FINITE: total_loss=nan") for l in lines)
        )
        self.assertTrue(
            any(
                l.startswith("[batch 1040] NON-FINITE: outcome_loss=inf") for l in lines
            )
        )
        # 3 skips in a row at 5,6,7 -> reported at the 2nd and 3rd.
        self.assertTrue(
            any(l.startswith("[batch 1006] NON-FINITE: scaler skipped") for l in lines)
        )
        self.assertTrue(
            any(l.startswith("[batch 1007] NON-FINITE: scaler skipped") for l in lines)
        )

    def test_cpu(self):
        self._check("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_cuda(self):
        self._check("cuda")


if __name__ == "__main__":
    unittest.main()
