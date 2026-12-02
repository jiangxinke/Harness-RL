from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from slime_plugins.stackplanner.dcc_graph import State, build_graph


def _state(*items, phase="ongoing", unknown=False):
    return State(("nba", "audit"), phase, tuple(("located", "concept", item) for item in items), (), unknown)


def _rollout(
    identity, states, *, score, reference=False, lane="central", episode_terminal=True
):
    return {
        "id": f"{identity}/{lane}",
        "episode_id": identity,
        "policy": "strong" if reference else "weak",
        "actor_lane": lane,
        "episode_terminal": episode_terminal,
        "terminal_score": score,
        "posterior_reference": reference,
        "states": states,
        "actions": [
            {
                "decision_id": f"{identity}:{lane}:{step}",
                "terminal_delivery": episode_terminal and step == len(states) - 2,
                "receipts": [{"source": "CBA", "line": step + 1}],
            }
            for step in range(len(states) - 1)
        ],
    }


def test_exact_graph_preserves_distinct_terminal_results_on_same_observed_state():
    review = _state("scenario", "CBA")
    ended = _state("scenario", "CBA", phase="delivered")
    runs = [
        _rollout("reference", (review, review, ended), score=1.0, reference=True),
        _rollout("weak", (_state("CBA", "scenario"), ended), score=0.0),
    ]

    graph = build_graph(runs, (), score=False)

    assert [row["node"] for row in graph["state_mapping"]] == [0, 0, 1, 0, 1]
    assert [row["occurrences"] for row in graph["exact_nodes"]] == [[0, 1, 3], [2, 4]]
    assert [
        (
            edge["decision_id"],
            edge["source"],
            edge["target"],
            edge["target_occurrence"],
            edge["terminal_score"],
        )
        for edge in graph["edges"]
    ] == [
        ("reference:central:0", 0, 0, 1, 1.0),
        ("reference:central:1", 0, 1, 2, 1.0),
        ("weak:central:0", 0, 1, 4, 0.0),
    ]
    assert [edge["posterior_reference"] for edge in graph["edges"]] == [
        True,
        True,
        False,
    ]
    assert graph["edges"][1]["receipts"] == [{"source": "CBA", "line": 2}]
    assert all(edge["reward"] is None for edge in graph["edges"])
    assert graph["comparison_groups"] == []
    assert [
        (row["terminal_occurrence"], row["terminal_score"])
        for row in graph["trajectories"]
    ] == [(2, 1.0), (4, 0.0)]


def test_only_marked_actor_lane_carries_terminal_occurrence():
    states = (_state("scenario"), _state("scenario", phase="delivered"))
    runs = [
        _rollout("one", states, score=1.0),
        _rollout("one", states, score=1.0, lane="researcher", episode_terminal=False),
    ]

    graph = build_graph(runs, (), score=False)

    assert [edge["target"] for edge in graph["edges"]] == [1, 1]
    assert [row.get("terminal_occurrence") for row in graph["trajectories"]] == [
        1,
        None,
    ]


@pytest.mark.parametrize("distance", [False, True], ids=["exact", "distance"])
def test_graph_keeps_unknown_occurrences_and_their_actions(distance):
    visible = _state("scenario")
    unknown = _state("scenario", phase="delivered", unknown=True)
    runs = [
        _rollout("one", (visible, unknown), score=None),
        _rollout("two", (visible, unknown), score=0.0),
    ]
    if distance:
        graph = build_graph(runs, (), merge="jaccard", threshold=1.0, score=False)
    else:
        graph = build_graph(runs, (), score=False)

    assert [row["node"] for row in graph["state_mapping"]] == [0, 1, 0, 2]
    assert [(edge["source"], edge["target"]) for edge in graph["edges"]] == [
        (0, 1),
        (0, 2),
    ]
    assert graph["occurrences"][1]["state"]["unknown"]
    assert graph["occurrences"][3]["state"]["unknown"]


def test_team_nodes_share_conclusions_across_roles_and_materials():
    start = _state()
    conclusion = replace(start, facts=(("conclusion", "contract salary", "120 USD"),))
    runs = [_rollout("a", [start, conclusion], lane="coder", score=1.0),
            _rollout("b", [start, conclusion], lane="researcher", score=0.0)]
    for lane, material in zip(runs, ["contract", "ledger"], strict=True):
        lane["actions"][0]["receipts"] = [material]
    graph = build_graph(runs, ())
    first, second = graph["edges"]
    assert first["target"] == second["target"]
    assert first["decision_id"] != second["decision_id"]
    assert first["receipts"] != second["receipts"]
    assert graph["statistics"]["intermediate_node_share"] == 1


def test_similarity_preserves_directional_evidence_and_verification():
    concepts = _state("parent", "child")
    relation = replace(concepts, facts=(*concepts.facts, ("located", "directed relation", ("parent", "child"))))
    verified = replace(relation, verification=(("verification", ("parent", "child"), "satisfied"),))
    run = _rollout("a", [concepts, relation, verified], score=1)
    graph = build_graph([run], (), merge="jaccard", threshold=0)
    assert len(graph["nodes"]) == 3
    assert all(edge["source"] != edge["target"] for edge in graph["edges"])


def test_scored_graph_requires_attributed_process_reward():
    check = SimpleNamespace(id="trade", scope="CBA")
    before = _state()
    after = _state("CBA")
    graph = build_graph(
        [_rollout("one", (before, after), score=1.0, episode_terminal=False)], (check,), score=True
    )

    edge = graph["edges"][0]
    assert edge["reward"] is None
    assert edge["conserved_reward"] is None


@pytest.mark.parametrize("choices,comparable", [
    (("auto", "auto"), True), (("auto", "required"), False), ((None, None), False),
])
def test_local_comparison_requires_known_matching_tool_choices(choices, comparable):
    states = (_state("scenario"), _state("scenario", phase="delivered"))
    runs = []
    for index, choice in enumerate(choices):
        run = _rollout(str(index), states, score=float(index))
        conditions = dict(visible_input="same", materials=("scenario",), tool_permissions="read", pending=False, remaining_graph_steps=5)
        if choice is not None:
            conditions["tool_choice"] = choice
        run["actions"][0].update(goal="audit", conditions=conditions, process_reward=float(index), decision_order=0)
        runs.append(run)
    graph = build_graph(runs, (SimpleNamespace(id="rule", scope="trade"),), score=True)
    assert bool(graph["comparison_groups"]) == comparable
    assert [e["action_advantage"] for e in graph["edges"]] == pytest.approx([-1, 1] if comparable else [0, 0], abs=0.001)

def test_team_progress_cannot_supply_private_input_to_local_comparison():
    shared = _state("grounded rule")
    runs = [_rollout(str(i), [shared, shared], score=i) for i in range(2)]
    for i, run in enumerate(runs):
        run["actions"][0].update(goal="audit", process_reward=float(i), decision_order=0,
            conditions=dict(visible_input=("no receipt", "received rule")[i], materials=(), pending=False,
                            tool_permissions="read", tool_choice="auto", remaining_graph_steps=4))
    graph = build_graph(runs, (), score=True)
    assert len(graph["nodes"]) == 1
    assert not graph["comparison_groups"]
    assert all(edge["action_advantage"] == 0 for edge in graph["edges"])


def test_judge_compares_both_directions_and_keeps_one_sided_progress(monkeypatch):
    import json
    import sys

    prompts = []
    def create(**request):
        prompts.append(json.loads(request["messages"][1]["content"]))
        verdict = "equivalent" if len(prompts) == 1 else "A ahead"
        body = json.dumps(dict(verdict=verdict, facts=["located concept"]))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=body))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    settings = {}

    def openai_client(**kwargs):
        settings.update(kwargs)
        return client

    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.delenv("DEEPSEEK_BASE_URL", raising=False)
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=openai_client))
    runs = [_rollout("a", [_state("term")], score=1), _rollout("b", [_state("word")], score=0)]
    for run in runs:
        run["question"] = "Locate the relevant concept."
    graph = build_graph(runs, (), merge="judge", model="deepseek-test-revision")
    assert settings == {"base_url": "https://api.deepseek.com", "api_key": "test-key"}
    assert len(graph["nodes"]) == 2
    assert len(prompts) == 2
    assert prompts[0]["A"] == prompts[1]["B"] and prompts[0]["B"] == prompts[1]["A"]
    assert all(set(prompt) == {"A", "B", "question"} for prompt in prompts)
    assert not next(iter(graph["comparisons"].values()))["accepted"]


def test_comparison_group_normalizes_ephemeral_ids_and_remaining_steps():
    states = (_state("scenario"), _state("scenario", phase="delivered"))
    runs = []
    for idx, (rem, run_id) in enumerate([(8, "run-12345678abcdef"), (5, "run-fedcba87654321")]):
        run = _rollout(f"ep-{idx}", states, score=float(idx))
        run["actions"][0].update(
            goal="audit",
            process_reward=float(idx),
            decision_order=0,
            conditions=dict(
                visible_input=f"Check CBA rule with session {run_id} call_abcd12345678",
                materials=("scenario",),
                tool_permissions="read",
                tool_choice="auto",
                pending=False,
                remaining_graph_steps=rem,
            ),
        )
        runs.append(run)
    graph = build_graph(runs, (SimpleNamespace(id="rule", scope="trade"),), score=True)
    assert len(graph["comparison_groups"]) == 1
    assert [e["action_advantage"] for e in graph["edges"]] == pytest.approx([-1.0, 1.0], abs=0.001)


def test_zero_terminal_group_guards_tiny_process_reward_noise():
    states = (_state("scenario"), _state("scenario", phase="delivered"))
    # All trajectories fail (0/2 terminal spread == 0) with tiny 1e-4 process noise.
    runs = []
    for idx, reward in enumerate([0.0, 1e-4]):
        run = _rollout(f"fail-{idx}", states, score=0.0)
        run["actions"][0].update(
            goal="audit",
            process_reward=reward,
            decision_order=0,
            conditions=dict(
                visible_input="same-prompt",
                materials=("scenario",),
                tool_permissions="read",
                tool_choice="auto",
                pending=False,
                remaining_graph_steps=4,
            ),
        )
        runs.append(run)
    graph = build_graph(runs, (SimpleNamespace(id="rule", scope="trade"),), score=True)
    assert len(graph["comparison_groups"]) == 1
    assert graph["comparison_groups"][0]["zero_terminal_guarded"] is True
    assert all(abs(e["action_advantage"]) < 0.01 for e in graph["edges"])

    # Meaningful process progress (>= tau_min) in an all-fail group still differentiates.
    runs_signal = []
    for idx, reward in enumerate([0.0, 0.25]):
        run = _rollout(f"sig-{idx}", states, score=0.0)
        run["actions"][0].update(
            goal="audit",
            process_reward=reward,
            decision_order=0,
            conditions=dict(
                visible_input="same-prompt",
                materials=("scenario",),
                tool_permissions="read",
                tool_choice="auto",
                pending=False,
                remaining_graph_steps=4,
            ),
        )
        runs_signal.append(run)
    graph_sig = build_graph(runs_signal, (SimpleNamespace(id="rule", scope="trade"),), score=True)
    assert graph_sig["comparison_groups"][0]["zero_terminal_guarded"] is False
    assert [e["action_advantage"] for e in graph_sig["edges"]] == pytest.approx([-1.0, 1.0], abs=0.002)



def test_judge_filters_one_sided_gain_and_merges_equivalent_wording():
    runs = [_rollout(str(i), [state], score=0) for i, state in enumerate(
        [_state("term"), _state("word"), _state("term", "word")])]
    for run in runs:
        run["question"] = "Locate the concept."
    calls = []

    def judge(question, left, right):
        calls.append((left, right))
        return {"verdict": "equivalent", "facts": ["Both labels identify the same concept."]}

    graph = build_graph(runs, (), merge="judge", model="test-v1", judge_fn=judge)
    assert len(calls) == 2
    assert len(graph["nodes"]) == 2
    assert sum(row["accepted"] for row in graph["comparisons"].values()) == 1


def test_direct_methods_reach_pairs_with_one_sided_progress():
    states = [_state("term"), _state("term", "word")]
    runs = [_rollout(str(i), [state], score=0) for i, state in enumerate(states)]
    for run in runs:
        run["question"] = "Locate the concept."
    calls = []

    def judge(question, left, right):
        calls.append((left, right))
        return {"verdict": "equivalent", "facts": ["word restates term"]}

    judged = build_graph(runs, (), merge="judge-direct", model="test", judge_fn=judge)
    scored = build_graph(runs, (), merge="jaccard-score", threshold=0.65)
    assert len(calls) == 2
    assert len(judged["nodes"]) == len(scored["nodes"]) == 1
    assert next(iter(scored["comparisons"].values()))["similarity"] == pytest.approx(2/3)


def test_batch_review_records_one_explicit_verdict_per_complete_pair():
    states = [_state("one"), _state("two"), _state("one", "two")]
    runs = [_rollout(str(i), [state], score=0) for i, state in enumerate(states)]
    for run in runs:
        run["question"] = "Locate both concepts."
    calls = []

    def judge(question, left, right):
        calls.append((left, right))
        return {"verdict": "different or conflicting", "facts": []}

    graph = build_graph(runs, (), merge="judge-batch", model="test-review", judge_fn=judge)
    assert len(calls) == len(graph["comparisons"]) == 3
    assert all("batch_verdict" in r and "reverse" not in r for r in graph["comparisons"].values())
    assert len(graph["nodes"]) == 3
