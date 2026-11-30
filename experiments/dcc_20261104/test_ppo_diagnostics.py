"""CPU checks for PPO telemetry, actual loss weighting and checkpoint replay."""

import ast
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).parent))
from ppo_diagnostics import (
    PPO_SUM_FIELDS,
    ppo_diagnostic_sums,
    summarize_ppo_diagnostics,
)
from train_lora import old_to_new_kl


def diagnostic(values, advantage=1.0, denominator=None, epsilon=0.2):
    values = torch.as_tensor(values, dtype=torch.float64)
    return ppo_diagnostic_sums(values, values.clamp(-20, 20).exp(), advantage,
                               len(values) if denominator is None else denominator, epsilon)


@pytest.mark.parametrize("advantage,positive,negative", [(1.0, 1, 0), (-1.0, 0, 1)])
def test_actual_clipping_depends_on_advantage_sign_and_exact_ratio_boundaries(advantage, positive, negative):
    # The helper receives the same ratio tensor used in the actual surrogate.
    ratio = torch.tensor([0.5, 0.8, 1, 1.2, 2], dtype=torch.float64)
    sums = ppo_diagnostic_sums(ratio.log(), ratio, advantage, 5, 0.2)
    result = summarize_ppo_diagnostics(sums, 0.2)
    assert result["ratio_below_lower"]["numerator"] == 1
    assert result["ratio_above_upper"]["numerator"] == 1
    assert result["surrogate_clipped_positive"]["numerator"] == positive
    assert result["surrogate_clipped_negative"]["numerator"] == negative
    assert result["surrogate_clipped"] == {"numerator": 1, "denominator": 5, "fraction": 0.2}
    unused = "negative" if advantage > 0 else "positive"
    assert result[f"surrogate_clipped_{unused}"]["fraction"] is None


def test_log_threshold_neighbors_and_safety_clamp_are_distinct_from_ppo_clip():
    values = torch.tensor([math.log(0.8) - 1e-8, math.log(0.8) + 1e-8,
                           math.log(1.2) - 1e-8, math.log(1.2) + 1e-8,
                           -30, -20, 20, 30], dtype=torch.float64)
    result = summarize_ppo_diagnostics(diagnostic(values), 0.2)
    assert result["ratio_below_lower"]["numerator"] == 3
    assert result["ratio_above_upper"]["numerator"] == 3
    assert result["logratio_clamp_changed"] == {
        "numerator": 2, "denominator": 8, "fraction": 0.25,
        "below_minus20": 1, "above_plus20": 1,
    }


def test_clipping_uses_actual_safety_clamped_ratio_when_epsilon_is_near_one():
    # Raw delta -30 is below log(1-eps), but the actual loss ratio is exp(-20),
    # above this extremely low bound. A raw-log-threshold shortcut is wrong.
    result = summarize_ppo_diagnostics(diagnostic([-30], -1, epsilon=1 - math.exp(-21)),
                                       1 - math.exp(-21))
    assert result["ratio_below_lower"]["numerator"] == 0
    assert result["surrogate_clipped"]["numerator"] == 0
    assert result["logratio_clamp_changed"]["below_minus20"] == 1


def test_histogram_edges_and_empty_objective_are_explicit():
    result = summarize_ppo_diagnostics(diagnostic([-5, -4, -1, -.25, 0, .25, 1, 4, 5]), 0.2)
    assert result["raw_logratio_histogram"]["counts"] == [1, 1, 1, 1, 1, 1, 1, 2]
    assert sum(result["raw_logratio_histogram"]["counts"]) == result["optimized_response_tokens"]
    for advantage in (0.0, 1e-8, -1e-8):
        empty = summarize_ppo_diagnostics(diagnostic([-30, 30], advantage, denominator=0), 0.2)
        assert empty["optimized_response_tokens"] == 0
        assert empty["surrogate_clipped"]["fraction"] is None
        assert empty["objective_weighted_clip"]["denominator"] == 0
        assert empty["objective_weighted_clip"]["fraction"] is None


def test_unequal_episodes_chunks_ranks_and_padding_preserve_global_denominators():
    first = torch.tensor([math.log(2)] * 2)
    second = torch.zeros(8)
    serial = diagnostic(first, 1, 2) + diagnostic(second, -1, 8)
    # The two pieces of episode one retain denominator two on different ranks.
    ranks = [diagnostic(first[:1], 1, 2),
             diagnostic(first[1:], 1, 2) + diagnostic(second[:3], -1, 8),
             diagnostic(second[3:], -1, 8)]
    ranks[2] += diagnostic([30], 0, 2)  # Duplicate FSDP padding pass.
    assert torch.allclose(sum(ranks), serial, rtol=0, atol=1e-15)
    result = summarize_ppo_diagnostics(sum(ranks), .2)
    assert result["surrogate_clipped"]["fraction"] == .2
    assert result["objective_weighted_clip"]["numerator"] == 1
    assert result["objective_weighted_clip"]["denominator"] == 2
    assert result["objective_weighted_clip"]["fraction"] == .5
    local_mean = sum(summarize_ppo_diagnostics(rank, .2)["surrogate_clipped"]["fraction"] for rank in ranks) / 3
    assert local_mean != result["surrogate_clipped"]["fraction"]


def test_checkpoint_replay_does_not_duplicate_counters_or_change_gradients():
    base = torch.linspace(-1, 1, 601, dtype=torch.float64)
    with_stats = base.clone().requires_grad_()
    without_stats = base.clone().requires_grad_()
    calls = []

    def chunk_loss(value):
        calls.append(True)
        stats = diagnostic(value, -1, len(base))
        return value.square().sum(), stats

    outputs = [checkpoint(chunk_loss, with_stats[i:i + 256], use_reentrant=False)
               for i in range(0, len(base), 256)]
    loss = sum(x[0] for x in outputs)
    stats = sum(x[1] for x in outputs)
    loss.backward()
    without_stats.square().sum().backward()
    assert len(calls) > len(outputs), "checkpoint replay was not exercised"
    assert torch.equal(with_stats.grad, without_stats.grad)
    assert not stats.requires_grad
    assert torch.allclose(stats, diagnostic(base, -1, len(base)), rtol=0, atol=1e-15)
    assert summarize_ppo_diagnostics(stats, .2)["optimized_response_tokens"] == 601


def test_nonfinite_values_are_visible_and_rejected_before_publication():
    sums = diagnostic([0, float("nan"), float("inf")])
    assert sums[PPO_SUM_FIELDS.index("nonfinite")] == 2
    with pytest.raises(ValueError, match="nonfinite token"):
        summarize_ppo_diagnostics(sums, .2)
    with pytest.raises(ValueError, match="denominator"):
        diagnostic([0], denominator=0)
    with pytest.raises(ValueError, match="clip_epsilon"):
        diagnostic([0], epsilon=1)


def test_actual_forward_loss_masks_tokens_preserves_gradients_and_smoke_return():
    # Execute the actual nested trainer function with a tiny CPU model rather
    # than duplicating its masking/chunking/return integration in this test.
    source = ast.parse(Path(__file__).with_name("train_lora.py").read_text())
    main = next(node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    function = next(node for node in main.body if isinstance(node, ast.FunctionDef) and node.name == "forward_loss")
    full_logits = torch.zeros((1, 605, 2), requires_grad=True)
    calls = []

    def wrapped(*, input_ids, logits_to_keep, use_cache):
        calls.append(True)
        return SimpleNamespace(logits=full_logits[:, logits_to_keep])

    namespace = {"torch": torch, "device": "cpu", "wrapped": wrapped,
                 "cfg": {"temperature": .8, "clip_epsilon": .2},
                 "old_to_new_kl": old_to_new_kl, "ppo_diagnostic_sums": ppo_diagnostic_sums}
    # Execute only a trusted local function AST, with no imported model code.
    exec(compile(ast.Module(body=[function], type_ignores=[]), "train_lora.forward_loss", "exec"), namespace)  # noqa: S102
    mask = torch.tensor([False, True] * 300)
    ratios = torch.linspace(.5, 2, 600)
    # Values at masked-out positions are large but must never enter telemetry.
    raw_logratio = torch.where(mask, ratios.log(), torch.tensor(30.0))
    old = -math.log(2) - raw_logratio
    sample = {"tokens": [0] * 605, "response_length": 600,
              "loss_mask": mask.tolist(), "rollout_log_probs": old.tolist()}
    result, sums = namespace["forward_loss"](sample, -1.0, 300, return_ppo_statistics=True)
    assert len(calls) == 1 and len(result) == 4
    assert result[3] == 300
    expected_ratio = (-math.log(2) - old[mask]).clamp(-20, 20).exp()
    expected_loss = -torch.minimum(-expected_ratio, -expected_ratio.clamp(.8, 1.2)).sum() / 300
    assert result[0] == pytest.approx(float(expected_loss), abs=1e-7)
    summary = summarize_ppo_diagnostics(sums, .2)
    assert summary["optimized_response_tokens"] == 300
    assert summary["logratio_clamp_changed"]["numerator"] == 0
    assert summary["objective_weighted_clip"]["denominator"] == pytest.approx(1)
    actual_gradient = full_logits.grad.clone()
    full_logits.grad = None
    selected = full_logits[:, 4:604][:, mask][0]
    logp = (selected.float() / .8).log_softmax(-1)[:, 0]
    ratio = (logp - old[mask]).clamp(-20, 20).exp()
    (-torch.minimum(-ratio, -ratio.clamp(.8, 1.2)).sum() / 300).backward()
    assert torch.equal(actual_gradient, full_logits.grad)
    full_logits.grad = None
    legacy = namespace["forward_loss"](sample, -1.0, 300)
    assert len(legacy) == 4 and all(isinstance(value, (int, float)) for value in legacy)
