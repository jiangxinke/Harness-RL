"""CPU contracts for bounded temperature scaling and chunk recomputation."""

import importlib.util
import sys
import types
from argparse import Namespace
from pathlib import Path

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from slime.utils import ppo_utils


@pytest.fixture
def loss_module(monkeypatch):
    mpu = types.SimpleNamespace(
        get_context_parallel_world_size=lambda: 1,
        get_context_parallel_rank=lambda: 0,
        get_tensor_model_parallel_group=lambda: None,
        get_tensor_model_parallel_rank=lambda: 0,
    )
    megatron = types.ModuleType("megatron")
    core = types.ModuleType("megatron.core")
    core.mpu = mpu
    megatron.core = core
    monkeypatch.setitem(sys.modules, "megatron", megatron)
    monkeypatch.setitem(sys.modules, "megatron.core", core)
    path = Path(ppo_utils.__file__).parents[1] / "backends" / "megatron_utils" / "loss.py"
    name = "slime.backends.megatron_utils._temperature_contract"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def test_loss_temperature_stays_within_chunk(loss_module):
    class TraceDivisions(TorchDispatchMode):
        def __init__(self):
            self.temperature_shapes = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if str(func).startswith("aten.div.") and len(args) > 1 and isinstance(args[1], float):
                if args[1] == 0.8:
                    self.temperature_shapes.append(tuple(args[0].shape))
            return func(*args, **(kwargs or {}))

    raw = torch.arange(13 * 17, dtype=torch.float32).reshape(1, 13, 17).sin().requires_grad_()
    original = raw.detach().clone()
    trace = TraceDivisions()
    with trace:
        _, result = loss_module.get_log_probs_and_entropy(
            raw,
            args=Namespace(rollout_temperature=0.8, log_probs_chunk_size=4, entropy_coef=0.0, allgather_cp=False),
            unconcat_tokens=[torch.arange(5), torch.arange(8)],
            total_lengths=[5, 8],
            response_lengths=[2, 3],
            with_entropy=True,
        )
        torch.cat(result["log_probs"]).sum().backward()
    assert trace.temperature_shapes
    assert all(shape[0] <= 4 for shape in trace.temperature_shapes)
    assert torch.equal(raw.detach(), original)
    assert all(not value.requires_grad for value in result["entropy"])


@pytest.mark.parametrize("mode", ["none", "metric", "both", "lp_only", "entropy_only"])
@pytest.mark.parametrize("masked", [False, True])
def test_chunked_temperature_matches_unchunked_gradient(mode, masked):
    initial = torch.arange(9 * 14, dtype=torch.float32).reshape(14, 9).sin().t()
    assert not initial.is_contiguous()
    tokens = torch.arange(9)
    keep_mask = initial > 0 if masked else None
    with_entropy = mode != "none"
    with_entropy_grad = mode not in ("none", "metric")
    outputs, gradients = [], []
    for chunk_size in [-1, 4]:
        raw = initial.detach().clone().requires_grad_()
        values = ppo_utils.calculate_log_probs_and_entropy(
            raw, tokens, None, with_entropy=with_entropy, with_entropy_grad=with_entropy_grad,
            chunk_size=chunk_size, log_prob_keep_mask=keep_mask, temperature=0.8,
        )
        weights = torch.linspace(-0.3, 0.7, 9)
        weights[:2] = 0
        objective = (values[0].squeeze(-1) * weights).sum()
        if mode == "both":
            objective = objective + 0.03 * (values[1] * weights).sum()
        elif mode == "entropy_only":
            objective = (values[1] * weights).sum()
        gradients.append(torch.autograd.grad(objective, raw)[0])
        outputs.append(values)
        assert torch.equal(raw.detach(), initial)
        if with_entropy:
            assert values[1].requires_grad == with_entropy_grad
        else:
            assert values[1] is None
    for left, right in zip(outputs[0], outputs[1], strict=True):
        if left is not None:
            torch.testing.assert_close(left, right, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(*gradients, atol=2e-6, rtol=2e-5)
    assert not gradients[1][:2].count_nonzero()


@pytest.mark.parametrize("chunk_size", [-1, 0, 4])
@pytest.mark.parametrize("with_entropy", [False, True])
def test_empty_temperature_output_keeps_contract(chunk_size, with_entropy):
    raw = torch.empty(0, 7, requires_grad=True)
    log_probs, entropy = ppo_utils.calculate_log_probs_and_entropy(
        raw, torch.empty(0, dtype=torch.long), None, chunk_size=chunk_size,
        with_entropy=with_entropy, temperature=0.8,
    )
    assert log_probs.shape == (0,) and not log_probs.requires_grad
    if with_entropy:
        assert entropy.shape == (0,) and not entropy.requires_grad
    else:
        assert entropy is None


@pytest.mark.parametrize("invalid_inactive", [False, True])
def test_chunked_zero_gradient_rows_stay_finite(invalid_inactive):
    raw = torch.arange(35, dtype=torch.float32).reshape(5, 7).sin()
    if invalid_inactive:
        raw[:2] = float("nan")
    raw.requires_grad_()
    log_probs, entropy = ppo_utils.calculate_log_probs_and_entropy(
        raw, torch.arange(5), None, chunk_size=2, with_entropy=True,
        log_prob_keep_mask=torch.zeros_like(raw, dtype=torch.bool), temperature=0.8,
    )
    gradient = torch.autograd.grad(log_probs[2:].sum() + 0.03 * entropy[2:].sum(), raw)[0]
    assert gradient.isfinite().all()
    assert not gradient[:2].count_nonzero()
