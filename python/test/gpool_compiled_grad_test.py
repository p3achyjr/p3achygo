"""Regression test: one torch.compile'd fp16-autocast training step must give
finite grads to every parameter (GlobalPool `amax` backward gave NaN under
Inductor + fp16, for silu models whose graph has no break before the pool).

Needs CUDA. Run:
    PYTHONPATH=python:python/test python python/test/gpool_compiled_grad_test.py -v
"""

from __future__ import annotations

import sys
import unittest

sys.path.insert(0, "python")
sys.path.insert(0, "python/test")

import torch  # noqa: E402

from model_config import ModelConfig  # noqa: E402

_TRUNK = [["nbt", {"output_channels": 64, "bottleneck_channels": 32, "conv_size": 3}]]


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class CompiledGradTest(unittest.TestCase):
    def _check(self, activation):
        from backend_torch.model_utils import compile_for_training, new_model

        torch.manual_seed(0)
        arch = {"trunk": _TRUNK, "activation": activation}
        model = new_model(ModelConfig.from_generic_arch(arch), 19, 15, 8, "t")
        model = model.cuda().train()
        compiled = compile_for_training(model)
        x = torch.randn(32, 19, 19, 15, device="cuda")
        g = torch.randn(32, 8, device="cuda")
        with torch.amp.autocast("cuda", dtype=torch.float16):
            outs = compiled(x, g)
        loss = sum(
            (o.float() ** 2).mean()
            for o in outs
            if torch.is_tensor(o) and o.is_floating_point()
        )
        (loss * 1024).backward()
        bad = [
            n for n, p in model.named_parameters() if not torch.isfinite(p.grad).all()
        ]
        self.assertEqual(bad, [])

    def test_silu(self):
        self._check("silu")

    def test_mish(self):
        self._check("mish")


if __name__ == "__main__":
    unittest.main()
