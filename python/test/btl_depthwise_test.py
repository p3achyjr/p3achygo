"""Tests for the `depthwise_size` option on `transformer_btl` blocks (torch).

`depthwise_size` > 0 adds x = x + dw_conv(mish(dw_bn(x))) after conv_down.
Without the key the block is unchanged.

Run:
    PYTHONPATH=python:python/test python python/test/btl_depthwise_test.py -v
"""

from __future__ import annotations

import copy
import os
import sys
import tempfile
import unittest

sys.path.insert(0, "python")
sys.path.insert(0, "python/test")

import torch  # noqa: E402

from model_config import ModelConfig  # noqa: E402

BOARD_LEN = 19
NUM_PLANES = 15
NUM_FEATURES = 8
EMBED = 16

_BTL = ["transformer_btl", {"output_dim": 32, "embed_dim": EMBED, "num_heads": 2}]


def _arch(depthwise_size=None):
    btl = copy.deepcopy(_BTL)
    if depthwise_size is not None:
        btl[1]["depthwise_size"] = depthwise_size
    return {"trunk": [btl, copy.deepcopy(btl)]}


def _torch_model(arch):
    from backend_torch.model_utils import new_model

    model = new_model(
        ModelConfig.from_generic_arch(arch), BOARD_LEN, NUM_PLANES, NUM_FEATURES, "t"
    )
    return model.eval()


def _torch_inputs():
    g = torch.Generator().manual_seed(0)
    return (
        torch.randn(2, BOARD_LEN, BOARD_LEN, NUM_PLANES, generator=g),
        torch.randn(2, NUM_FEATURES, generator=g),
    )


class TorchTest(unittest.TestCase):
    def test_no_key_adds_nothing(self):
        keys = _torch_model(_arch()).state_dict().keys()
        self.assertFalse([k for k in keys if ".dw_" in k])

    def test_depthwise_modules_and_param_count(self):
        plain = _torch_model(_arch())
        dw = _torch_model(_arch(5))
        conv = dw.blocks[0].dw_conv
        self.assertEqual(conv.kernel_size, (5, 5))
        self.assertEqual(conv.groups, EMBED)
        self.assertIsNone(conv.bias)
        n = lambda m: sum(p.numel() for p in m.parameters())
        # Per block: depthwise kernel EMBED*5*5 + BN gamma/beta 2*EMBED.
        self.assertEqual(n(dw) - n(plain), 2 * (EMBED * 25 + 2 * EMBED))

    def test_zero_depthwise_kernel_matches_plain_block(self):
        plain = _torch_model(_arch())
        dw = _torch_model(_arch(5))
        dw.load_state_dict(plain.state_dict(), strict=False)
        for b in dw.blocks:
            torch.nn.init.zeros_(b.dw_conv.weight)
        x, g = _torch_inputs()
        with torch.no_grad():
            torch.testing.assert_close(dw(x, g)[0], plain(x, g)[0])

    def test_save_load_round_trip(self):
        from backend_torch.model_utils import load_model, save_model

        model = _torch_model(_arch(5))
        for b in model.blocks:
            torch.nn.init.normal_(b.dw_conv.weight)
        x, g = _torch_inputs()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.pt")
            save_model(model, path)
            loaded = load_model(path).eval()
        self.assertEqual(loaded.blocks[0].depthwise_size, 5)
        with torch.no_grad():
            torch.testing.assert_close(loaded(x, g)[0], model(x, g)[0])


if __name__ == "__main__":
    unittest.main()
