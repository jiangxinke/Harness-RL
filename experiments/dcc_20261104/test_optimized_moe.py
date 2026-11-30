import copy
import importlib.util
from pathlib import Path

import pytest
import torch

SPEC = importlib.util.spec_from_file_location(
    "optimized_moe", Path(__file__).with_name("optimized_moe.py")
)
moe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(moe)


@pytest.mark.parametrize("length", [1, 3, 17])
@pytest.mark.parametrize("normalized", [True, False])
@pytest.mark.parametrize("expert_group_size", [1, 3, 8])
@pytest.mark.parametrize("batched_max_tokens", [8, 16384])
def test_dispatch_matches_native_outputs_and_gradients(length, normalized, expert_group_size, batched_max_tokens):
    from types import MethodType

    from transformers import Qwen3MoeConfig
    from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeSparseMoeBlock

    torch.manual_seed(42)
    cfg = Qwen3MoeConfig(
        hidden_size=16,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=8,
        norm_topk_prob=normalized,
    )
    native = Qwen3MoeSparseMoeBlock(cfg)
    optimized = copy.deepcopy(native)
    optimized._dcc_expert_group_size = expert_group_size
    optimized._dcc_batched_max_tokens = batched_max_tokens
    optimized.forward = MethodType(
        moe.batched_forward if expert_group_size > 1 else moe.forward, optimized
    )
    inputs = torch.randn(2, length, 16, requires_grad=True)
    other = inputs.detach().clone().requires_grad_(True)
    actual, _ = optimized(other)
    expected, _ = native(inputs)
    torch.testing.assert_close(actual, expected)
    expected.square().sum().backward()
    actual.square().sum().backward()
    torch.testing.assert_close(other.grad, inputs.grad)
    for left, right in zip(native.parameters(), optimized.parameters(), strict=True):
        if left.grad is not None:
            torch.testing.assert_close(left.grad, right.grad)
