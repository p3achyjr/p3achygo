"""Batch Renorm exponential ramp and the step setter."""

import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from backend_torch.model_layers_common import (  # noqa: E402
    BatchRenorm2d,
    enable_batch_renorm,
    fold_bn_zclip,
    set_bn_zclip,
    set_brn_step,
)


def _clipped_r(t: int) -> float:
    """r for one training forward at ramp step t, with batch std >> running std
    so r sits at the rmax(t) clip."""
    bn = torch.nn.Sequential(torch.nn.BatchNorm2d(1, momentum=0.0, eps=1e-4))
    enable_batch_renorm(bn, rmax=3.0, dmax=5.0, ramp_batches=100, ramp_exp=True)
    set_brn_step(bn, t)
    m = bn[0]
    m.running_var.fill_(1e-6)
    x = torch.randn(64, 1, 4, 4) * 10.0
    y = bn(x).detach()
    std = (x.var(unbiased=False) + m.eps).sqrt()
    # y = (x - mean) / std * r + d with gamma 1, beta 0; recover r from the slope.
    xs = (x - x.mean()) / std
    r = float((y - y.mean()).flatten() @ xs.flatten() / (xs.flatten() @ xs.flatten()))
    return r


def test_exp_ramp_rmax():
    for t in (0, 100, 1000):
        # brn_t is incremented before use, so the forward sees t + 1.
        a = 1.0 - math.exp(-(t + 1) / 100)
        expected = 1.0 + 2.0 * a
        r = _clipped_r(t)
        assert abs(r - expected) < 1e-3, (t, r, expected)


def _bn(eps=1e-3):
    torch.manual_seed(0)
    m = torch.nn.BatchNorm2d(3, momentum=0.01, eps=eps)
    with torch.no_grad():
        m.weight.copy_(torch.tensor([0.5, 1.5, 2.0]))
        m.bias.copy_(torch.tensor([0.1, -0.2, 0.3]))
        m.running_mean.copy_(torch.tensor([0.5, -1.0, 2.0]))
        m.running_var.copy_(torch.tensor([4.0, 0.25, 1.0]))
    return m


def test_brn_swap_and_eval():
    m = _bn()
    ref = _bn()
    seq = torch.nn.Sequential(m)
    assert enable_batch_renorm(seq, 3.0, 5.0, 0) == 1
    assert type(m) is BatchRenorm2d
    assert set(m.state_dict()) == set(ref.state_dict())
    m.eval(), ref.eval()
    x = torch.randn(8, 3, 5, 5)
    assert torch.allclose(m(x), ref(x), atol=1e-6)


def test_brn_train_forward():
    """With no clipping (rmax/dmax huge) the training forward equals the
    running-stat function, and running stats update like BatchNorm."""
    m = _bn()
    seq = torch.nn.Sequential(m)
    enable_batch_renorm(seq, 1e6, 1e6, 0)
    m.train()
    x = torch.randn(16, 3, 5, 5) * 3.0 + 1.0
    rm, rv = m.running_mean.clone(), m.running_var.clone()
    y = m(x)
    want = (x - rm[None, :, None, None]) / (rv[None, :, None, None] + m.eps).sqrt()
    want = want * m.weight[None, :, None, None] + m.bias[None, :, None, None]
    assert torch.allclose(y, want, atol=1e-4)
    assert not torch.allclose(m.running_mean, rm)
    y.sum().backward()
    assert m.weight.grad is not None and m.bias.grad is not None


def test_zclip_eval_and_fold():
    """Clipped eval = c*tanh(BN_z/c)*gamma + beta; the folded export form matches it,
    in fp32 and (loosely) in fp16."""
    m = _bn()
    seq = torch.nn.Sequential(m)
    assert set_bn_zclip(seq, 2.0) == 1 and type(m) is BatchRenorm2d
    m.eval()
    x = torch.randn(8, 3, 5, 5) * 4.0
    z = (x - m.running_mean[None, :, None, None]) / (
        m.running_var[None, :, None, None] + m.eps
    ).sqrt()
    want = (
        2.0 * torch.tanh(z / 2.0) * m.weight[None, :, None, None]
        + m.bias[None, :, None, None]
    )
    y = m(x)
    assert torch.allclose(y, want, atol=1e-5)
    assert fold_bn_zclip(seq) == 1
    assert torch.allclose(m(x), y, atol=1e-5)
    assert set(m.state_dict()) == set(_bn().state_dict())  # fold buffers not persistent
    yh = seq.half()(x.half()).float()
    assert torch.allclose(yh, y, atol=2e-2)


def test_zclip_only_subset():
    a, b = _bn(), _bn()
    seq = torch.nn.Sequential(a, b)
    assert set_bn_zclip(seq, 3.0, only=[b]) == 1
    assert type(a) is torch.nn.BatchNorm2d and b.zclip == 3.0


def test_post_transformer_scope():
    from backend_torch.model import zclip_bns
    from backend_torch.model_utils import _model_from_config
    from rl_loop.model_utils import new_model

    trunk = [
        ["nbt", {"output_channels": 32, "bottleneck_channels": 16, "conv_size": 3}],
        [
            "transformer_btl",
            {
                "embed_dim": 16,
                "num_heads": 2,
                "output_dim": 32,
                "num_blocks": 2,
                "proj_conv_size": 1,
            },
        ],
        [
            "nbt_attn",
            {
                "output_channels": 32,
                "bottleneck_channels": 16,
                "conv_size": 3,
                "num_heads": 2,
            },
        ],
    ]
    base = new_model(
        "p3achygo",
        {
            "trunk": trunk,
            "policy_head_channels": 8,
            "value_head_channels": 8,
            "c_val": 16,
        },
        "muon",
    )
    cfg = base.config_dict()
    cfg.update(trunk_bn_zclip=10.0, trunk_bn_zclip_scope="post_transformer")
    model = _model_from_config(dict(cfg))
    want = [model.blocks[1].conv_up.bn, model.blocks[2].res1.layers[0].bn]
    assert zclip_bns(model, "post_transformer") == want
    clipped = [m for m in model.modules() if getattr(m, "zclip", 0.0) > 0]
    assert len(clipped) == 2 and all(any(c is w for w in want) for c in clipped)
    assert model._config["trunk_bn_zclip_scope"] == "post_transformer"
    # 2026-12-05/06 screen checkpoints saved a name match instead of a scope.
    legacy = dict(cfg)
    legacy.pop("trunk_bn_zclip_scope")
    legacy["trunk_bn_zclip_match"] = "conv_up.bn"
    lm = _model_from_config(legacy)
    assert [
        n for n, m in lm.blocks.named_modules() if getattr(m, "zclip", 0.0) > 0
    ] == ["1.conv_up.bn"]
    # Extra BNs get their own threshold, and a reload from the saved config keeps them.
    extra = dict(cfg)
    extra.update(
        trunk_bn_zclip_extra=["0.reduce_bn", "1.conv_down.bn"],
        trunk_bn_zclip_extra_c=20.0,
    )
    em = _model_from_config(extra)
    got = {
        n: m.zclip for n, m in em.blocks.named_modules() if getattr(m, "zclip", 0.0) > 0
    }
    assert got == {
        "1.conv_up.bn": 10.0,
        "2.res1.layers.0.bn": 10.0,
        "0.reduce_bn": 20.0,
        "1.conv_down.bn": 20.0,
    }
    rm = _model_from_config(dict(em._config))
    assert {
        n: m.zclip for n, m in rm.blocks.named_modules() if getattr(m, "zclip", 0.0) > 0
    } == got


def test_model_config_trunk_bn_keys():
    """Run-config model_config trunk_bn_* keys: applied at creation (extra names
    as suffixes), saved as full names, re-applied on load."""
    from backend_torch.model_utils import _model_from_config
    from rl_loop.model_utils import new_model

    arch = {
        "trunk": [
            ["nbt", {"output_channels": 32, "bottleneck_channels": 16, "conv_size": 3}],
            [
                "transformer_btl",
                {
                    "embed_dim": 16,
                    "num_heads": 2,
                    "output_dim": 32,
                    "num_blocks": 2,
                    "proj_conv_size": 1,
                },
            ],
        ],
        "policy_head_channels": 8,
        "value_head_channels": 8,
        "c_val": 16,
        "trunk_bn_eps": 1e-4,
        "trunk_bn_zclip": 6.0,
        "trunk_bn_zclip_scope": "post_transformer",
        "trunk_bn_zclip_extra": ["conv_down.bn", "reduce_bn"],
        "trunk_bn_zclip_extra_c": 10.0,
    }
    want = {"1.conv_up.bn": 6.0, "1.conv_down.bn": 10.0, "0.reduce_bn": 10.0}
    m = new_model("p3achygo", arch, "muon")
    for model in (m, _model_from_config(dict(m._config))):
        got = {
            n: b.zclip
            for n, b in model.blocks.named_modules()
            if getattr(b, "zclip", 0.0) > 0
        }
        assert got == want, got
        eps = {
            b.eps for b in model.blocks.modules() if isinstance(b, torch.nn.BatchNorm2d)
        }
        assert eps == {1e-4}, eps
        assert not any(k.startswith("trunk_bn") for k in model._config["generic_arch"])
    assert sorted(m._config["trunk_bn_zclip_extra"]) == [
        "0.reduce_bn",
        "1.conv_down.bn",
    ]


if __name__ == "__main__":
    test_exp_ramp_rmax()
    test_brn_swap_and_eval()
    test_brn_train_forward()
    test_zclip_eval_and_fold()
    test_zclip_only_subset()
    test_post_transformer_scope()
    test_model_config_trunk_bn_keys()
    print("ok")
