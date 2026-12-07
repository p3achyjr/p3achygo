"""Device-side step skipping (TorchLossScaleOptimizer.apply -> ConvMuon.step(found_inf=...))
must match GradScaler's host-side skip (`scaler.step` reads found_inf with .item()) bit for bit:
params, Muon momentum, AdamW m / v and the loss scale, over steps that include injected
inf / nan grads. Python step counters run ahead by the number of skipped steps until
`reconcile_skipped_steps` is called; after it they match.

Run (CUDA required):
    P3ACHYGO_BACKEND=torch PYTHONPATH=python python -m pytest -q python/test/torch_optimizer_skip_test.py
"""

import copy
import os
import sys
import unittest

os.environ.setdefault("P3ACHYGO_BACKEND", "torch")
sys.path.insert(0, "python")

import torch
import torch.nn as nn


class _Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(4, 8, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(8)
        self.fc = nn.Linear(8, 2)

    def forward(self, x):
        h = torch.relu(self.bn(self.conv(x)))
        return self.fc(h.mean(dim=(2, 3)))


def _make(model):
    from backend_torch.optimizer import (
        ConvMuon,
        TorchLossScaleOptimizer,
        build_convmuon_param_groups,
    )

    groups, wd_factors = build_convmuon_param_groups(
        model, lr=1e-2, adam_lr_ratio=1.0, momentum=0.95, nesterov=True, ns_steps=5
    )
    inner = ConvMuon(
        groups,
        wd_factors=wd_factors,
        weight_decay=0.05,
        adam_weight_decay=0.05,
        adam_lr_ratio=1.0,
        rms_rate=0.2,
        global_clipnorm=1.0,
    )
    # Exercise the center-1 gamma decay branch of the AdamW path.
    inner._center1_wd = True
    inner._center1_ids = {id(model.bn.weight)}
    return TorchLossScaleOptimizer(inner, init_scale=2.0**10)


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA (GradScaler)")
class DeviceSkipParityTest(unittest.TestCase):
    def test_matches_host_skip(self):
        torch.manual_seed(0)
        ref_model = _Tiny().cuda()
        new_model = copy.deepcopy(ref_model)
        ref, new = _make(ref_model), _make(new_model)
        x = torch.randn(16, 4, 5, 5, device="cuda")
        y = torch.randint(0, 2, (16,), device="cuda")
        inject = {
            3: ("conv", float("inf")),
            6: ("bn", float("nan")),
            7: ("fc", -float("inf")),
        }

        skipped = 0
        for step in range(12):
            for model, opt in ((ref_model, ref), (new_model, new)):
                model.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    loss = nn.functional.cross_entropy(model(x), y)
                opt.scale_loss(loss).backward()
                if step in inject:
                    name, val = inject[step]
                    p = {
                        "conv": model.conv.weight,
                        "bn": model.bn.weight,
                        "fc": model.fc.weight,
                    }[name]
                    p.grad.view(-1)[0] = val
            # Reference: GradScaler's own host-side skip.
            ref.scaler.step(ref.inner_optimizer)
            ref.scaler.update()
            # New: device-side skip, with no host sync anywhere in apply().
            torch.cuda.set_sync_debug_mode("error")
            try:
                new.apply()
            finally:
                torch.cuda.set_sync_debug_mode(0)
            was_skipped = bool(new.last_found_inf.item() > 0)
            self.assertEqual(was_skipped, step in inject, f"step {step}")
            skipped += was_skipped

            for (n, a), b in zip(ref_model.named_parameters(), new_model.parameters()):
                self.assertTrue(torch.equal(a, b), f"step {step}: param {n} differs")
            for a, b in zip(ref_model.parameters(), new_model.parameters()):
                sa, sb = ref.inner_optimizer.state[a], new.inner_optimizer.state[b]
                for k in sa:
                    if torch.is_tensor(sa[k]):
                        self.assertTrue(
                            torch.equal(sa[k], sb[k]), f"step {step}: state {k} differs"
                        )
            self.assertEqual(
                ref.scaler.get_scale(), new.scaler.get_scale(), f"step {step}"
            )
            # Counters run ahead by the skips; reconcile (the train loop does this at
            # its log interval) and they match.
            new.reconcile_skipped_steps(int(was_skipped))
            self.assertEqual(
                ref.inner_optimizer._global_step, new.inner_optimizer._global_step
            )
            for a, b in zip(ref_model.parameters(), new_model.parameters()):
                self.assertEqual(
                    ref.inner_optimizer.state[a].get("step"),
                    new.inner_optimizer.state[b].get("step"),
                )
        self.assertEqual(skipped, len(inject))
        for p in new_model.parameters():
            self.assertTrue(torch.isfinite(p).all())


if __name__ == "__main__":
    unittest.main()
