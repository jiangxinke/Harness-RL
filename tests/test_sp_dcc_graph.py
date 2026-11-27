from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from slime_plugins.stackplanner import dcc_graph
from slime_plugins.stackplanner.dcc_graph import (
    State,
    build_distance_graph,
    build_exact_graph,
)


def _state(*evidence, phase="review", progress=(), unknown=False):
    return State(
        context=("nba", "trade-006", "rule-v1"),
        phase=phase,
        evidence=evidence,
        knowledge=(),
        verification=(),
        progress=progress,
        critical=(),
        facts=(),
        unknown=unknown,
    )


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
                "receipts": [{"source": "CBA", "line": step + 1}],
            }
            for step in range(len(states) - 1)
        ],
    }


def test_exact_graph_preserves_distinct_terminal_results_on_same_observed_state():
    review = _state("scenario", "CBA")
    ended = _state("scenario", "CBA", phase="ended")
    runs = [
        _rollout("reference", (review, review, ended), score=1.0, reference=True),
        _rollout("weak", (_state("CBA", "scenario"), ended), score=0.0),
    ]

    graph = build_exact_graph(runs, (), score=False)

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
    assert all(
        edge[field] is None
        for edge in graph["edges"]
        for field in ("phi_before", "phi_after", "reward")
    )
    assert graph["comparison_groups"] == []
    assert [
        (row["terminal_occurrence"], row["terminal_score"])
        for row in graph["trajectories"]
    ] == [(2, 1.0), (4, 0.0)]


def test_only_marked_actor_lane_carries_terminal_occurrence():
    states = (_state("scenario"), _state("scenario", phase="ended"))
    runs = [
        _rollout("one", states, score=1.0),
        _rollout("one", states, score=1.0, lane="researcher", episode_terminal=False),
    ]

    graph = build_exact_graph(runs, (), score=False)

    assert [edge["target"] for edge in graph["edges"]] == [1, 1]
    assert [row.get("terminal_occurrence") for row in graph["trajectories"]] == [
        1,
        None,
    ]


@pytest.mark.parametrize("distance", [False, True], ids=["exact", "distance"])
def test_graph_keeps_unknown_occurrences_and_their_actions(distance):
    visible = _state("scenario")
    unknown = _state("scenario", phase="ended", unknown=True)
    runs = [
        _rollout("one", (visible, unknown), score=None),
        _rollout("two", (visible, unknown), score=0.0),
    ]
    if distance:
        graph = build_distance_graph(runs, (), alpha=0.5, threshold=1.0, score=False)
    else:
        graph = build_exact_graph(runs, (), score=False)

    assert [row["node"] for row in graph["state_mapping"]] == [0, 1, 0, 2]
    assert [(edge["source"], edge["target"]) for edge in graph["edges"]] == [
        (0, 1),
        (0, 2),
    ]
    assert graph["occurrences"][1]["state"]["unknown"]
    assert graph["occurrences"][3]["state"]["unknown"]


@pytest.mark.parametrize(
    "with_checks", [False, True], ids=["no-checks", "frozen-check"]
)
def test_distance_graph_builds_without_scores_and_updates_historical_edges(
    monkeypatch, with_checks
):
    def reject_potential(*_args):
        pytest.fail("Building a topology-only graph calculated a potential")

    monkeypatch.setattr(dcc_graph, "_potential", reject_potential)
    check = SimpleNamespace(id="trade", scope="CBA")
    checks = (check,) if with_checks else ()
    progress = ((check.id, (1, 0, 0, 0)),) if with_checks else ()
    first = _state("a", "b", progress=progress)
    second = _state("a", "b", "c", "d", progress=progress)
    third = _state("b", "c", "d", progress=progress)
    ended = _state("a", "b", phase="ended", progress=progress)
    refs = [
        _rollout("one", (first, ended), score=1.0, reference=True),
        _rollout("two", (second, ended), score=0.0, reference=True),
    ]
    weak = _rollout("three", (third, ended), score=0.0)
    options = {"alpha": 0.5, "threshold": 0.25, "score": False}

    base = build_distance_graph(refs, checks, **options)
    extended = build_distance_graph([weak], checks, previous=base, **options)
    batch = build_distance_graph([*refs, weak], checks, **options)

    assert [node["exact_nodes"] for node in base["nodes"]] == [[0, 2], [1]]
    assert [node["exact_nodes"] for node in extended["nodes"]] == [[0], [1], [2, 3]]
    assert [(edge["source"], edge["target"]) for edge in extended["edges"]] == [
        (0, 1),
        (2, 1),
        (2, 1),
    ]
    assert extended == batch


def test_distance_graph_preserves_different_progress_and_conflicting_facts():
    check = SimpleNamespace(id="trade", scope="CBA")
    pending = ((check.id, (0, 0, 0, 0)),)
    observed = ((check.id, (1, 0, 0, 0)),)
    first = replace(_state("a", progress=pending), facts=((check.id, "team", "A"),))
    different_progress = _state("a", "b", progress=observed)
    conflicting = replace(
        _state("a", "c", progress=pending), facts=((check.id, "team", "B"),)
    )
    runs = [
        _rollout("one", (first, different_progress), score=1.0, episode_terminal=False),
        _rollout("two", (conflicting,), score=0.0, episode_terminal=False),
    ]

    graph = build_distance_graph(runs, (check,), alpha=0.5, threshold=1.0, score=False)

    assert [row["node"] for row in graph["state_mapping"]] == [0, 1, 2]


def test_scored_graph_remains_available_to_existing_callers():
    check = SimpleNamespace(id="trade", scope="CBA")
    before = _state(progress=((check.id, (0, 0, 0, 0)),))
    after = _state("CBA", progress=((check.id, (1, 0, 0, 0)),))
    graph = build_exact_graph(
        [_rollout("one", (before, after), score=1.0, episode_terminal=False)], (check,)
    )

    edge = graph["edges"][0]
    assert (edge["phi_before"], edge["phi_after"], edge["reward"]) == (0.0, 0.15, 0.15)
