"""Tests for the model activation option (generic_arch["activation"]: "mish" | "silu"), torch.

Run:
    PYTHONPATH=python:python/test python python/test/activation_test.py -v
"""

from __future__ import annotations

import copy
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, "python")
sys.path.insert(0, "python/test")

import torch  # noqa: E402

from model_config import ModelConfig  # noqa: E402

BOARD_LEN = 19
NUM_PLANES = 15
NUM_FEATURES = 8

_TRUNK = [
    ["nbt", {"output_channels": 32, "bottleneck_channels": 16, "conv_size": 3}],
    [
        "transformer_btl",
        {"output_dim": 32, "embed_dim": 16, "num_heads": 2, "depthwise_size": 5},
    ],
]


def _arch(activation=None):
    arch = {"trunk": copy.deepcopy(_TRUNK)}
    if activation is not None:
        arch["activation"] = activation
    return arch


def _model(arch):
    from backend_torch.model_utils import new_model

    model = new_model(
        ModelConfig.from_generic_arch(arch), BOARD_LEN, NUM_PLANES, NUM_FEATURES, "t"
    )
    return model.eval()


def _inputs():
    g = torch.Generator().manual_seed(0)
    return (
        torch.randn(2, BOARD_LEN, BOARD_LEN, NUM_PLANES, generator=g),
        torch.randn(2, NUM_FEATURES, generator=g),
    )


def _fail(*a, **k):
    raise AssertionError("mish called")


class ActivationTest(unittest.TestCase):
    def test_silu_model_never_calls_mish(self):
        model = _model(_arch("silu"))
        x, g = _inputs()
        with mock.patch("torch.nn.functional.mish", _fail), torch.no_grad():
            model(x, g)

    def test_default_is_mish(self):
        model = _model(_arch())
        x, g = _inputs()
        with mock.patch("torch.nn.functional.mish", _fail), torch.no_grad():
            with self.assertRaises(AssertionError):
                model(x, g)

    def test_mish_and_silu_models_coexist(self):
        mish_model = _model(_arch("mish"))
        silu_model = _model(_arch("silu"))
        silu_model.load_state_dict(mish_model.state_dict())
        x, g = _inputs()
        with torch.no_grad():
            a, b = mish_model(x, g)[0], silu_model(x, g)[0]
            self.assertFalse(torch.allclose(a, b))
            torch.testing.assert_close(mish_model(x, g)[0], a)

    def test_save_load_keeps_silu(self):
        from backend_torch.model_utils import load_model, save_model

        model = _model(_arch("silu"))
        x, g = _inputs()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.pt")
            save_model(model, path)
            loaded = load_model(path).eval()
        with mock.patch("torch.nn.functional.mish", _fail), torch.no_grad():
            torch.testing.assert_close(loaded(x, g)[0], model(x, g)[0])

    def test_unknown_activation_raises(self):
        with self.assertRaises(ValueError):
            _model(_arch("gelu"))


if __name__ == "__main__":
    unittest.main()
