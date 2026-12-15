"""replay_train_loop --lr_gen_steps: LR by the golden's window-end gen."""

import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
os.environ.setdefault("P3ACHYGO_BACKEND", "torch")
from rl_loop.replay_train_loop import (
    FLAGS,
    _SampleKeyedLR,
    _warmup,
    gen_lr,
)  # noqa: E402

SPEC = "400:1e-4,650:6e-5,850:4e-5"


def test_gen_lr_stages():
    assert gen_lr(SPEC, 150) == 1e-4
    assert gen_lr(SPEC, 400) == 1e-4
    assert gen_lr(SPEC, 405) == 6e-5
    assert gen_lr(SPEC, 650) == 6e-5
    assert gen_lr(SPEC, 655) == 4e-5
    assert gen_lr(SPEC, 850) == 4e-5
    with pytest.raises(ValueError):
        gen_lr(SPEC, 855)


def test_schedule_uses_gen_and_warmup():
    FLAGS(["test"])
    FLAGS.lr_gen_steps = SPEC
    try:
        s = _SampleKeyedLR(1e-4, 256, batch_num0=1_000_000, opt_step0=0, gen=655)
        assert math.isclose(s(10), 4e-5 * _warmup((1_000_000 + 10) * 256))
        assert math.isclose(s(10), 4e-5)  # past the 2M-sample warmup
        s = _SampleKeyedLR(1e-4, 256, batch_num0=0, opt_step0=0, gen=150)
        assert math.isclose(s(0), 1e-4 * _warmup(0))  # inside the warmup
    finally:
        FLAGS.lr_gen_steps = ""
