"""Tests for multi-role Central+Subagent training, role-balanced PPO loss, and per-token credit."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

_ROOT = Path(__file__).resolve().parents[1]
_EXP = _ROOT / "experiments" / "dcc_20261104"
if str(_EXP) not in sys.path:
    sys.path.insert(0, str(_EXP))

from ppo_diagnostics import ppo_diagnostic_sums, summarize_ppo_diagnostics
from train_lora import (
    allowed_train_roles,
    build_episode_segments,
    compute_chunk_ppo_loss,
    compute_episode_role_weights,
    compute_sample_token_advantages,
    validate_episode_samples,
)

from slime_plugins.stackplanner.config import TrainingConfig, TrainingMode
from slime_plugins.stackplanner.routing import Backend, training_routes


def _make_sample(role: str, tokens: int, reward: float = 1.0, *, decisions=None, dcc_adv=None, ep_id="ep-1"):
    mask = [0, 0] + [1] * tokens
    return {
        "tokens": list(range(10, 10 + len(mask) + 2)),
        "response_length": len(mask),
        "loss_mask": mask,
        "rollout_log_probs": [-0.5] * len(mask),
        "reward": reward,
        "metadata": {"role": role, "episode_id": ep_id},
        "train_metadata": {
            **({"decision_id": [None, None] + list(decisions)} if decisions is not None else {}),
            **({"dcc_advantage": [0.0, 0.0] + list(dcc_adv)} if dcc_adv is not None else {}),
        },
    }


def test_training_config_validates_multirole_and_credit_fields():
    cfg = TrainingConfig.from_mapping(
        {
            "run_id": "multirole-test",
            "experiment": "BENCHMARK",
            "custom_generate_function": "slime_plugins.stackplanner.benchmark_training:generate",
            "mode": "shared-all-agents",
            "train_roles": ["central", "researcher", "coder"],
            "role_loss_balance": "episode-balanced",
            "central_loss_weight": 0.5,
            "credit_method": "potential_rl",
            "credit_config": {"tau_min": 0.02},
            "record_dcc_trace": True,
        }
    )
    assert cfg.mode is TrainingMode.SHARED_ALL_AGENTS
    assert cfg.role_loss_balance == "episode-balanced"
    assert cfg.credit_method == "potential_rl"
    assert cfg.record_dcc_trace is True

    with pytest.raises(ValueError, match="credit_method"):
        TrainingConfig.from_mapping({"run_id": "bad", "credit_method": "unknown"})
    with pytest.raises(ValueError, match="central_loss_weight"):
        TrainingConfig.from_mapping({"run_id": "bad", "central_loss_weight": 1.0})
    with pytest.raises(ValueError, match="role_loss_balance"):
        TrainingConfig.from_mapping({"run_id": "bad", "role_loss_balance": "invalid"})


def test_training_routes_support_explicit_train_roles_without_dcc_merge():
    cfg = TrainingConfig.from_mapping(
        {
            "run_id": "route-test",
            "experiment": "BENCHMARK",
            "custom_generate_function": "slime_plugins.stackplanner.benchmark_training:generate",
            "mode": "shared-all-agents",
            "train_roles": ["central", "researcher"],
        }
    )
    router = training_routes(cfg, ["researcher", "coder", "perception"])
    assert router.route("central").trainable is True
    assert router.route("researcher").trainable is True
    assert router.route("coder").trainable is False
    assert router.route("summarizer").backend is Backend.FROZEN
    assert router.route("summarizer").trainable is False


def test_validate_episode_samples_enforces_role_policy():
    def _ns(role, reward=1.0):
        return SimpleNamespace(
            remove_sample=False,
            reward=reward,
            loss_mask=[0, 1, 1],
            metadata={"role": role},
        )

    # Central-only rejects subagent samples.
    with pytest.raises(ValueError, match="Central-only"):
        validate_episode_samples(
            [_ns("central"), _ns("researcher")],
            {"mode": "central-only"},
            adapter_name="step0",
            model="base",
        )

    # Shared-all-agents accepts central + subagents, tags model_version, rejects summarizer.
    samples = [_ns("central"), _ns("researcher"), _ns("coder")]
    reward = validate_episode_samples(
        samples,
        {"mode": "shared-all-agents"},
        adapter_name="step1",
        model="base",
    )
    assert reward == 1.0
    assert all(s.metadata["model_version"] == "step1" for s in samples)
    assert allowed_train_roles({"mode": "shared-all-agents"}) is None

    with pytest.raises(ValueError, match="summarizer"):
        validate_episode_samples(
            [_ns("central"), _ns("summarizer")],
            {"mode": "shared-all-agents"},
            adapter_name="step1",
            model="base",
        )


def test_episode_balanced_role_weights_prevent_subagent_token_domination():
    samples = [
        _make_sample("central", 200),
        _make_sample("researcher", 2000),
        _make_sample("coder", 400),
    ]
    weights = compute_episode_role_weights(samples, role_loss_balance="episode-balanced", central_loss_weight=0.5)
    # Central total mass == 0.5; researcher and coder each == 0.25; sum == 1.0.
    assert weights["central"] * 200 == pytest.approx(0.5, abs=1e-12)
    assert weights["researcher"] * 2000 == pytest.approx(0.25, abs=1e-12)
    assert weights["coder"] * 400 == pytest.approx(0.25, abs=1e-12)
    assert sum(weights[s["metadata"]["role"]] * sum(s["loss_mask"]) for s in samples) == pytest.approx(1.0, abs=1e-12)

    # Central-only parity: episode-balanced equals flat to < 1e-12.
    central_only = [_make_sample("central", 120), _make_sample("central", 80)]
    w_flat = compute_episode_role_weights(central_only, role_loss_balance="flat")
    w_bal = compute_episode_role_weights(central_only, role_loss_balance="episode-balanced", central_loss_weight=0.5)
    assert abs(w_flat["central"] - w_bal["central"]) < 1e-12


def test_per_token_decision_advantages_and_ppo_clip_parity():
    sample = _make_sample(
        "researcher",
        4,
        decisions=["d1", "d1", "d2", "d2"],
        ep_id="ep-9",
    )
    token_advs = compute_sample_token_advantages(
        sample,
        episode_advantage=0.0,
        decision_advantages={("ep-9", "d1"): 1.0, ("ep-9", "d2"): -1.0},
    )
    assert token_advs == [1.0, 1.0, -1.0, -1.0]

    # Build segments keeps this segment active even though episode_advantage == 0.0.
    episodes = [{"samples": [sample]}]
    segments, summary = build_episode_segments(
        episodes,
        [0.0],
        role_loss_balance="episode-balanced",
        decision_advantages={("ep-9", "d1"): 1.0, ("ep-9", "d2"): -1.0},
    )
    assert len(segments) == 1
    assert summary["researcher"]["active_segments"] == 1
    assert summary["researcher"]["tokens"] == 4

    # Verify scalar vs uniform-tensor PPO loss parity (< 1e-7) and mixed-sign clipping.
    torch.manual_seed(0)
    logits = torch.randn(4, 16)
    labels = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    old = torch.tensor([-2.5, -2.5, -2.5, -2.5], dtype=torch.float32)

    loss_scalar, _, lr_s, r_s = compute_chunk_ppo_loss(logits, labels, old, 0.75, temperature=0.8, clip_epsilon=0.2)
    loss_vec, _, lr_v, r_v = compute_chunk_ppo_loss(
        logits, labels, old, torch.full((4,), 0.75), temperature=0.8, clip_epsilon=0.2
    )
    assert torch.max(torch.abs(loss_scalar - loss_vec)).item() < 1e-7

    diag_scalar = ppo_diagnostic_sums(lr_s, r_s, 0.75, 4.0, 0.2)
    diag_vec = ppo_diagnostic_sums(lr_v, r_v, torch.full((4,), 0.75), 4.0, 0.2)
    assert torch.max(torch.abs(diag_scalar - diag_vec)).item() < 1e-7

    # Mixed-sign advantages: ratios [1.5, 1.5, 0.5, 0.5] with adv [+1, -1, +1, -1]
    # Clip triggers on index 0 (pos & ratio>1.2) and index 3 (neg & ratio<0.8).
    lr_mix = torch.log(torch.tensor([1.5, 1.5, 0.5, 0.5], dtype=torch.float32))
    r_mix = lr_mix.exp()
    adv_mix = torch.tensor([1.0, -1.0, 1.0, -1.0], dtype=torch.float32)
    diag_mix = summarize_ppo_diagnostics(ppo_diagnostic_sums(lr_mix, r_mix, adv_mix, 4.0, 0.2), 0.2)
    assert diag_mix["optimized_response_tokens"] == 4
    assert diag_mix["surrogate_clipped_positive"]["numerator"] == 1
    assert diag_mix["surrogate_clipped_positive"]["denominator"] == 2
    assert diag_mix["surrogate_clipped_negative"]["numerator"] == 1
    assert diag_mix["surrogate_clipped_negative"]["denominator"] == 2
