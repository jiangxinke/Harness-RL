"""Unit and integration tests for unified multi-role credit assignment operators."""

from __future__ import annotations

import pytest

from slime_plugins.stackplanner.credit_assignment import compute_batch_advantages
from slime_plugins.stackplanner.dcc_graph import State


def _multi_role_episodes():
    """Two episodes on the same question with Central + Researcher lanes."""
    return [
        {
            "episode_id": "ep-win",
            "question_id": "q1",
            "reward": 1.0,
            "decisions": [
                {
                    "decision_id": "c0",
                    "actor_lane": "central",
                    "step_index": 0,
                    "total_steps": 2,
                    "state_key": "start",
                    "state_summary": "Start NBA trade review for Team A",
                    "next_state_key": "delegated-good",
                    "next_state_summary": "Delegated to researcher with CBA Article VII",
                    "action_phase": "active",
                    "process_reward": 0.4,
                },
                {
                    "decision_id": "c1",
                    "actor_lane": "central",
                    "step_index": 1,
                    "total_steps": 2,
                    "state_key": "delegated-good",
                    "state_summary": "Delegated to researcher with CBA Article VII",
                    "next_state_key": "delivered-true",
                    "next_state_summary": "Delivered Answer True for Team A",
                    "action_phase": "terminal",
                    "terminal_delivery": True,
                    "process_reward": 0.6,
                },
                {
                    "decision_id": "r0",
                    "actor_lane": "researcher",
                    "step_index": 0,
                    "total_steps": 1,
                    "state_key": "start",  # Intentionally same key as Central to verify lane isolation.
                    "state_summary": "Start NBA trade review for Team A",
                    "next_state_key": "found-apron",
                    "next_state_summary": "Located First Apron threshold $178,132,000",
                    "action_phase": "active",
                    "terminal_delivery": False,
                    "process_reward": 0.5,
                },
            ],
        },
        {
            "episode_id": "ep-loss",
            "question_id": "q1",
            "reward": 0.0,
            "decisions": [
                {
                    "decision_id": "c0",
                    "actor_lane": "central",
                    "step_index": 0,
                    "total_steps": 2,
                    "state_key": "start",
                    "state_summary": "Start NBA trade review for Team A",
                    "next_state_key": "delegated-bad",
                    "next_state_summary": "Delegated without checking CBA Article VII",
                    "action_phase": "active",
                    "process_reward": 0.0,
                },
                {
                    "decision_id": "c1",
                    "actor_lane": "central",
                    "step_index": 1,
                    "total_steps": 2,
                    "state_key": "delegated-bad",
                    "state_summary": "Delegated without checking CBA Article VII",
                    "next_state_key": "delivered-false",
                    "next_state_summary": "Delivered Answer False",
                    "action_phase": "terminal",
                    "terminal_delivery": True,
                    "process_reward": 0.0,
                },
                {
                    "decision_id": "r0",
                    "actor_lane": "researcher",
                    "step_index": 0,
                    "total_steps": 1,
                    "state_key": "start",
                    "state_summary": "Start NBA trade review for Team A",
                    "next_state_key": "missed-apron",
                    "next_state_summary": "Skipped apron threshold check",
                    "action_phase": "active",
                    "terminal_delivery": False,
                    "process_reward": 0.0,
                },
            ],
        },
    ]


def test_grpo_broadcasts_episode_zscore_and_zeroes_uniform_groups():
    eps = _multi_role_episodes()
    advs, diag = compute_batch_advantages(eps, {"credit_method": "grpo"}, return_diagnostics=True)
    assert diag["method"] == "grpo"
    assert advs[("ep-win", "c0")] == pytest.approx(1.0, abs=1e-4)
    assert advs[("ep-win", "r0")] == pytest.approx(1.0, abs=1e-4)
    assert advs[("ep-loss", "c0")] == pytest.approx(-1.0, abs=1e-4)
    assert advs[("ep-loss", "r0")] == pytest.approx(-1.0, abs=1e-4)

    # All-fail (0/2) cohort produces exact zeros.
    all_fail = [dict(ep, reward=0.0) for ep in eps]
    advs_zero = compute_batch_advantages(all_fail, {"credit_method": "grpo"})
    assert all(v == 0.0 for v in advs_zero.values())


def test_gigpo_isolates_actor_lanes_and_rewards_shorter_winning_paths():
    # Episode A wins in 1 researcher step, Episode B wins in 4 researcher steps,
    # both starting at the same researcher state. Central has a separate lane.
    eps = [
        {
            "episode_id": "fast",
            "question_id": "q1",
            "reward": 1.0,
            "decisions": [
                {
                    "decision_id": "c0",
                    "actor_lane": "central",
                    "step_index": 0,
                    "total_steps": 1,
                    "state_key": "shared",
                    "state_summary": "shared summary text",
                    "next_state_key": "end",
                    "action_phase": "active",
                },
                {
                    "decision_id": "r0",
                    "actor_lane": "researcher",
                    "step_index": 0,
                    "total_steps": 1,
                    "state_key": "shared",
                    "state_summary": "shared summary text",
                    "next_state_key": "end",
                    "action_phase": "active",
                },
            ],
        },
        {
            "episode_id": "slow",
            "question_id": "q1",
            "reward": 1.0,
            "decisions": [
                {
                    "decision_id": "r0",
                    "actor_lane": "researcher",
                    "step_index": 0,
                    "total_steps": 4,
                    "state_key": "shared",
                    "state_summary": "shared summary text",
                    "next_state_key": "mid",
                    "action_phase": "active",
                },
            ],
        },
    ]
    advs, diag = compute_batch_advantages(
        eps,
        {"credit_method": "gigpo", "credit_config": {"gamma": 0.95, "step_weight": 1.0}},
        return_diagnostics=True,
    )
    # Central has only 1 episode -> step advantage must be 0.0 (NOT grouped with Researcher!).
    assert advs[("fast", "c0")] == pytest.approx(0.0, abs=1e-9)
    # Researcher forms 1 anchor group across fast vs slow -> fast gets positive step advantage, slow gets negative!
    assert diag["anchor_groups"] == 1
    assert advs[("fast", "r0")] > 0.5
    assert advs[("slow", "r0")] < -0.5


def test_g2po_differentiates_branching_edges_with_lane_isolation():
    eps = _multi_role_episodes()
    advs, diag = compute_batch_advantages(eps, {"credit_method": "g2po"}, return_diagnostics=True)
    assert diag["method"] == "g2po"
    assert diag["branching_nodes"] >= 2  # Both central:start and researcher:start branch.
    assert advs[("ep-win", "c0")] > advs[("ep-loss", "c0")]
    assert advs[("ep-win", "r0")] > advs[("ep-loss", "r0")]

    # All-fail cohort stays exactly zero (no artificial node/edge noise).
    all_fail = [dict(ep, reward=0.0) for ep in eps]
    advs_fail = compute_batch_advantages(all_fail, {"credit_method": "g2po"})
    assert all(v == 0.0 for v in advs_fail.values())


def test_graphpo_merges_paraphrases_blocks_causal_cycles_and_rewards_efficiency():
    # Mock encoder: "mid-a" and "mid-b" are near-identical (cos=0.99);
    # "root" and "mid-a" ALSO have cos=0.99, but root -> mid-a is causal so merge MUST be blocked!
    vectors = {
        "root": [1.0, 0.0, 0.0],
        "mid-a": [0.995, 0.1, 0.0],
        "mid-b": [0.995, 0.1, 0.0],
        "end-short": [0.0, 1.0, 0.0],
        "end-long": [0.0, 0.0, 1.0],
    }

    def mock_encoder(texts):
        return [vectors.get(t, [0.0, 0.0, 1.0]) for t in texts]

    eps = [
        {
            "episode_id": "short-win",
            "question_id": "q1",
            "reward": 1.0,
            "decisions": [
                {
                    "decision_id": "d0",
                    "actor_lane": "central",
                    "step_index": 0,
                    "total_steps": 2,
                    "state_key": "root",
                    "state_summary": "root",
                    "next_state_key": "mid-a",
                    "next_state_summary": "mid-a",
                },
                {
                    "decision_id": "d1",
                    "actor_lane": "central",
                    "step_index": 1,
                    "total_steps": 2,
                    "state_key": "mid-a",
                    "state_summary": "mid-a",
                    "next_state_key": "end-short",
                    "next_state_summary": "end-short",
                },
            ],
        },
        {
            "episode_id": "long-win",
            "question_id": "q1",
            "reward": 1.0,
            "decisions": [
                {
                    "decision_id": "d0",
                    "actor_lane": "central",
                    "step_index": 0,
                    "total_steps": 4,
                    "state_key": "root",
                    "state_summary": "root",
                    "next_state_key": "mid-b",
                    "next_state_summary": "mid-b",
                },
                {
                    "decision_id": "d1",
                    "actor_lane": "central",
                    "step_index": 1,
                    "total_steps": 4,
                    "state_key": "mid-b",
                    "state_summary": "mid-b",
                    "next_state_key": "end-long",
                    "next_state_summary": "end-long",
                },
            ],
        },
    ]

    advs, diag = compute_batch_advantages(
        eps,
        {"credit_method": "graphpo", "credit_config": {"similarity_threshold": 0.92, "efficiency_weight": 0.3}},
        encoder=mock_encoder,
        return_diagnostics=True,
    )
    # mid-a and mid-b merge (quotient_merges == 1), while root <-> mid is blocked causally!
    assert diag["quotient_merges"] == 1
    assert diag["causal_blocks"] >= 1
    # Shorter winning branch from shared quotient state gets higher efficiency advantage.
    assert advs[("short-win", "d1")] > advs[("long-win", "d1")]

    # Explicit NBA True vs False claim conflict prevents GraphPO merge even at cosine == 1.0.
    s_true = State(("rulearena_nba", "q1"), "delivered", (("claim", "nba verdict", (True, "A", "Team A")),), (), False)
    s_false = State(("rulearena_nba", "q1"), "delivered", (("claim", "nba verdict", (False, None, None)),), (), False)
    conflict_eps = [
        {
            "episode_id": "t",
            "question_id": "q1",
            "reward": 1.0,
            "decisions": [
                {
                    "decision_id": "d0",
                    "actor_lane": "central",
                    "state_key": "k1",
                    "state_summary": "root",
                    "next_state_key": "k-true",
                    "next_state_summary": "mid-a",
                    "next_state": s_true,
                }
            ],
        },
        {
            "episode_id": "f",
            "question_id": "q1",
            "reward": 0.0,
            "decisions": [
                {
                    "decision_id": "d0",
                    "actor_lane": "central",
                    "state_key": "k1",
                    "state_summary": "root",
                    "next_state_key": "k-false",
                    "next_state_summary": "mid-b",
                    "next_state": s_false,
                }
            ],
        },
    ]
    _, diag_conflict = compute_batch_advantages(
        conflict_eps,
        {"credit_method": "graphpo", "credit_config": {"similarity_threshold": 0.92}},
        encoder=mock_encoder,
        return_diagnostics=True,
    )
    assert diag_conflict["quotient_merges"] == 0


def test_potential_rl_local_conserved_and_zero_terminal_noise_guard():
    # All-fail (0/2) cohort where ep-progress actually makes grounded process progress (+0.4) vs 0.0.
    eps_progress = [dict(ep, reward=0.0) for ep in _multi_role_episodes()]
    advs_local, diag_local = compute_batch_advantages(
        eps_progress,
        {"credit_method": "potential_rl", "credit_config": {"merge": "exact", "credit": "local"}},
        return_diagnostics=True,
    )
    assert diag_local["method"] == "potential_rl"
    assert diag_local["comparison_groups"] >= 2
    assert advs_local[("ep-win", "c0")] > 0.4
    assert advs_local[("ep-loss", "c0")] < -0.4
    assert advs_local[("ep-win", "r0")] > 0.4
    assert advs_local[("ep-loss", "r0")] < -0.4

    # Conserved credit mode runs cleanly and differentiates progress.
    advs_cons, diag_cons = compute_batch_advantages(
        eps_progress,
        {"credit_method": "potential_rl", "credit_config": {"merge": "exact", "credit": "conserved"}},
        return_diagnostics=True,
    )
    assert diag_cons["credit"] == "conserved"
    assert advs_cons[("ep-win", "c0")] > advs_cons[("ep-loss", "c0")]

    # Tiny noise (1e-4) in a 0/2 cohort is suppressed by ZERO_TERMINAL_TAU_MIN!
    eps_noise = [
        {
            "episode_id": "n0",
            "question_id": "q1",
            "reward": 0.0,
            "decisions": [
                {
                    "decision_id": "c0",
                    "actor_lane": "central",
                    "state_key": "start",
                    "next_state_key": "end",
                    "process_reward": 0.0,
                }
            ],
        },
        {
            "episode_id": "n1",
            "question_id": "q1",
            "reward": 0.0,
            "decisions": [
                {
                    "decision_id": "c0",
                    "actor_lane": "central",
                    "state_key": "start",
                    "next_state_key": "end",
                    "process_reward": 1e-4,
                }
            ],
        },
    ]
    advs_noise = compute_batch_advantages(
        eps_noise,
        {"credit_method": "potential_rl", "credit_config": {"merge": "exact", "credit": "local"}},
    )
    assert all(abs(v) < 0.01 for v in advs_noise.values())


def test_potential_rl_runs_end_to_end_on_real_dcc_replay_manifests():
    from test_sp_dcc_replay import _delegation_episode, _researcher_trace, _turn

    child = _researcher_trace()
    child[3:3] = _turn(
        child[0]["scope"],
        "explain",
        child[-1]["messages"],
        dict(type="ai", content='"The complete clause stays inside the specialist trace."'),
    )
    reference = _delegation_episode(specialist_trace=child)
    weak_a = dict(reference, id="weak-a", record_id="weak-a", posterior_reference=False, policy="weak", terminal_score=1.0)
    weak_b = dict(reference, id="weak-b", record_id="weak-b", posterior_reference=False, policy="weak", terminal_score=0.0)

    episodes = [
        {"episode_id": "weak-a", "question_id": "q-dcc", "reward": 1.0, "dcc_episode": weak_a},
        {"episode_id": "weak-b", "question_id": "q-dcc", "reward": 0.0, "dcc_episode": weak_b},
    ]
    advs, diag = compute_batch_advantages(
        episodes,
        {"credit_method": "potential_rl", "credit_config": {"merge": "exact", "credit": "local"}},
        reference_episodes=[reference],
        return_diagnostics=True,
    )
    assert diag["mode"] == "dcc_replay"
    assert diag["decisions"] > 0
    assert any(ep_id == "weak-a" and val > 0 for (ep_id, _), val in advs.items())
    assert any(ep_id == "weak-b" and val < 0 for (ep_id, _), val in advs.items())


def test_credit_assignment_integrates_with_train_lora_segments():
    from experiments.dcc_20261104 import train_lora

    # Use 0/2 cohort with distinct process rewards so c0 vs c1 vs r0 get distinct non-zero advantages.
    episodes = [dict(ep, reward=0.0) for ep in _multi_role_episodes()]
    advs = compute_batch_advantages(
        episodes,
        {"credit_method": "potential_rl", "credit_config": {"merge": "exact", "credit": "local"}},
    )
    win_episode_payload = {
        "samples": [
            {
                "tokens": [1, 2, 3, 4, 5, 6],
                "loss_mask": [0, 0, 1, 1, 1, 1],
                "rollout_log_probs": [-0.5, -0.5, -0.5, -0.5],
                "metadata": {"role": "central", "episode_id": "ep-win"},
                "train_metadata": {"decision_id": [None, None, "c0", "c0", "c1", "c1"]},
            },
            {
                "tokens": [1, 2, 7, 8],
                "loss_mask": [0, 0, 1, 1],
                "rollout_log_probs": [-0.4, -0.4],
                "metadata": {"role": "researcher", "episode_id": "ep-win"},
                "train_metadata": {"decision_id": [None, None, "r0", "r0"]},
            },
        ]
    }
    segments, role_summary = train_lora.build_episode_segments(
        [win_episode_payload],
        [0.0],
        role_loss_balance="episode-balanced",
        central_loss_weight=0.5,
        decision_advantages=advs,
    )
    assert len(segments) == 2
    # Central has two distinct decisions (c0 != c1) or matching floats; verify exact lookup.
    c0_adv, c1_adv, r0_adv = advs[("ep-win", "c0")], advs[("ep-win", "c1")], advs[("ep-win", "r0")]
    if isinstance(segments[0][1], list):
        assert segments[0][1] == pytest.approx([c0_adv, c0_adv, c1_adv, c1_adv])
    else:
        assert segments[0][1] == pytest.approx(c0_adv)
    assert segments[1][1] == pytest.approx(r0_adv)
    assert set(role_summary.keys()) == {"central", "researcher"}
    assert role_summary["central"]["tokens"] == 4
    assert role_summary["researcher"]["tokens"] == 2


def test_potential_rl_conserved_on_plain_rollout_batches():
    # Plain rollout samples (no explicit process_reward) must preserve non-zero conserved advantages.
    plain_episodes = [
        {
            "episode_id": "p-win",
            "question_id": "q-plain",
            "reward": 1.0,
            "samples": [
                {
                    "prompt": "NBA trade question",
                    "response": "Checked cap and delivered Answer: True.",
                    "loss_mask": [0, 1, 1],
                    "metadata": {"role": "central"},
                }
            ],
        },
        {
            "episode_id": "p-loss",
            "question_id": "q-plain",
            "reward": 0.0,
            "samples": [
                {
                    "prompt": "NBA trade question",
                    "response": "Delivered Answer: False.",
                    "loss_mask": [0, 1, 1],
                    "metadata": {"role": "central"},
                }
            ],
        },
    ]
    advs = compute_batch_advantages(
        plain_episodes,
        {"credit_method": "potential_rl", "credit_config": {"merge": "exact", "credit": "conserved"}},
    )
    assert advs[("p-win", "p-win:central:seg0")] > 0.5
    assert advs[("p-loss", "p-loss:central:seg0")] < -0.5



