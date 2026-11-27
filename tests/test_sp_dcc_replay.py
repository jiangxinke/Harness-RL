from __future__ import annotations

import json

import pytest

from slime_plugins.stackplanner.dcc_graph import build_distance_graph, build_exact_graph
from slime_plugins.stackplanner.dcc_replay import (
    ReplayHistory,
    extend_replay,
    replay_group,
)


_CENTRAL_TOOLS = ("sp_delegate", "sp_finish")
_HANDOFF_PATH = "/mnt/user-data/uploads/a.txt"
_HANDOFF_QUOTE = "exact midline quote"
_HIDDEN_QUOTE = "A different line stays private."
_HANDOFF_TEXT = f"Appendix\nThe {_HANDOFF_QUOTE} is here.\n{_HIDDEN_QUOTE}"


def _event(kind, scope, **fields):
    return {
        "kind": kind,
        "scope": scope,
        "role": "central" if scope == "central" else "researcher",
        **fields,
    }


def _turn(scope, decision_id, messages, answer, **request_fields):
    return [
        _event(
            "model_request",
            scope,
            decision_id=decision_id,
            messages=messages,
            **request_fields,
        ),
        _event("model_response", scope, decision_id=decision_id, messages=[answer]),
    ]


def _tool_result(scope, decision_id, call, receipt):
    return _event(
        "tool_result",
        scope,
        decision_id=decision_id,
        call=call,
        receipts=[receipt],
        execution_messages=[receipt],
    )


def _episode(trace, *, identity="reference-1"):
    return {
        "id": identity,
        "context": ("nba", "trade-006"),
        "policy": "strong",
        "posterior_reference": True,
        "terminal_score": 1.0,
        "termination": "completed",
        "final_answer": "Answer: False.",
        "trace": trace,
        "sources": {
            "rules.txt": {
                "source": "CBA",
                "version": "v1",
                "text": "The complete clause stays inside the specialist trace.",
            }
        },
    }


def _researcher_trace(
    *,
    path="rules.txt",
    version="v1",
    text="The complete clause stays inside the specialist trace.",
):
    scope = "delegate-call:researcher"
    request = {"type": "human", "content": "Read the reference rules."}
    call = {"id": "read-call", "name": "read_file", "args": {"path": path}}
    utterance = {"type": "ai", "content": "", "tool_calls": [call]}
    receipt = {
        "type": "tool",
        "tool_call_id": call["id"],
        "name": call["name"],
        "source": path,
        "version": version,
        "status": "success",
        "content": text,
    }
    return [
        *_turn(scope, "specialist-read", [request], utterance),
        _tool_result(scope, "specialist-read", call, receipt),
        _event(
            "scope_end",
            scope,
            status="completed",
            messages=[request, utterance, receipt],
        ),
    ]


def _delegation_episode(
    identity="reference-1",
    *,
    result="The researcher reviewed the reference rules.",
    receipt_visible=True,
    next_tools=_CENTRAL_TOOLS,
    next_tool_choice="auto",
    answer_text="Answer: False.",
    specialist_trace=None,
):
    request = {"type": "human", "content": "Review the trade."}
    call = {
        "id": "delegate-call",
        "name": "sp_delegate",
        "args": {"target_agent": "researcher", "task": "Read the reference rules."},
    }
    utterance = {"type": "ai", "content": "", "tool_calls": [call]}
    receipt = {
        "type": "tool",
        "tool_call_id": call["id"],
        "name": call["name"],
        "status": "success",
        "content": json.dumps({"action_type": "DELEGATE", "result": result}),
    }
    answer = {"type": "ai", "content": answer_text}
    followup = [request, utterance, *([receipt] if receipt_visible else [])]
    delegate_decision = f"{identity}-delegate"
    return _episode(
        [
            *_turn(
                "central",
                delegate_decision,
                [request],
                utterance,
                tools=list(_CENTRAL_TOOLS),
                conditions={
                    "tool_choice": "auto",
                    "tool_permissions": "captured",
                    "remaining_graph_steps": 8,
                },
                pending_calls=[],
            ),
            *(
                specialist_trace
                if specialist_trace is not None
                else _researcher_trace()
            ),
            _tool_result("central", delegate_decision, call, receipt),
            *_turn(
                "central",
                f"{identity}-answer",
                followup,
                answer,
                tools=list(next_tools),
                conditions={
                    "tool_choice": next_tool_choice,
                    "tool_permissions": "captured",
                    "remaining_graph_steps": 7,
                },
                pending_calls=[],
            ),
            _event(
                "scope_end", "central", status="completed", messages=[*followup, answer]
            ),
        ],
        identity=identity,
    )


def test_replay_builds_central_actions_and_preserves_delegate_receipt():
    episode = _delegation_episode()
    delegate = next(
        event
        for event in episode["trace"]
        if event["kind"] == "tool_result" and event["scope"] == "central"
    )
    rollouts, checks = replay_group([episode], reference_only=True)
    graph = build_exact_graph(rollouts, checks, score=False)

    assert len(rollouts) == 1
    assert [edge["decision_id"] for edge in graph["edges"]] == [
        "reference-1-delegate",
        "reference-1-answer",
    ]
    delegation = graph["edges"][0]
    assert delegation["calls"] == (delegate["call"],)
    assert delegation["visible_receipts"] == delegate["receipts"]
    assert delegation["raw_receipts"] == delegate["receipts"]
    assert all(edge["actor_lane"] == "central" for edge in graph["edges"])
    assert all(row["state"]["evidence"] == () for row in graph["occurrences"])
    assert (
        graph["trajectories"][0]["terminal_occurrence"]
        == graph["edges"][-1]["target_occurrence"]
    )


def test_replay_preserves_one_unknown_observation_without_central_decisions():
    episode = _episode(_researcher_trace())

    rollouts, checks = replay_group([episode], reference_only=True)
    graph = build_exact_graph(rollouts, checks, score=False)

    assert len(rollouts) == len(graph["occurrences"]) == len(graph["nodes"]) == 1
    assert graph["occurrences"][0]["state"]["unknown"]
    assert graph["edges"] == []
    assert graph["trajectories"][0]["terminal_occurrence"] is None
    assert graph["trajectories"][0]["terminal_score"] == 1.0


@pytest.mark.parametrize(
    "changed_request",
    [
        {"next_tools": ("sp_finish",)},
        {"next_tool_choice": {"type": "function", "function": {"name": "sp_finish"}}},
    ],
    ids=["tool-permissions", "tool-choice"],
)
def test_workflow_keeps_different_effective_central_requests_separate(changed_request):
    episodes = [
        _delegation_episode("one"),
        _delegation_episode("two", **changed_request),
    ]
    rollouts, checks = replay_group(episodes, reference_only=True)
    first, second = (rollout["states"] for rollout in rollouts)

    assert first[0] == second[0]
    assert (
        first[1].phase,
        first[1].evidence,
        first[1].facts,
        first[1].verification,
    ) == (
        second[1].phase,
        second[1].evidence,
        second[1].facts,
        second[1].verification,
    )
    assert first[1].workflow != second[1].workflow
    for graph in (
        build_exact_graph(rollouts, checks, score=False),
        build_distance_graph(rollouts, checks, alpha=0.5, threshold=1.0, score=False),
    ):
        edges = graph["edges"]
        assert edges[0]["source"] == edges[2]["source"]
        assert edges[0]["target"] == edges[1]["source"]
        assert edges[2]["target"] == edges[3]["source"]
        assert edges[0]["target"] != edges[2]["target"]


def _check_with_citation(name, quote, line):
    refs = [{"source": _HANDOFF_PATH, "line": line, "quote": quote}]
    return {
        "scope": "trade",
        "check": name,
        "object": "Team A",
        "facts": {"rule excerpt": {"value": quote, "refs": refs}},
        "verdict": "satisfied",
        "refs": refs,
        "report": {"text": "Answer: False.", "refs": refs},
    }


@pytest.mark.parametrize(
    "handoff", ["visible", "raw-only", "fabricated", "wrong-line", "child-only"]
)
def test_only_visible_grounded_delegate_quote_can_support_a_central_check(handoff):
    claim = {
        "source": _HANDOFF_PATH,
        "line": 1 if handoff == "wrong-line" else 2,
        "quote": "invented midline quote"
        if handoff == "fabricated"
        else _HANDOFF_QUOTE,
    }
    result = "The researcher reviewed the reference rules."
    if handoff != "child-only":
        result = f"<dcc_evidence>{json.dumps([claim])}</dcc_evidence>"
    progress = [
        _check_with_citation("reported excerpt", _HANDOFF_QUOTE, 2),
        _check_with_citation("unreported adjacent line", _HIDDEN_QUOTE, 3),
    ]
    episode = _delegation_episode(
        result=result,
        receipt_visible=handoff != "raw-only",
        answer_text=f"Answer: False.\n<dcc_progress>{json.dumps(progress)}</dcc_progress>",
        specialist_trace=_researcher_trace(
            path=_HANDOFF_PATH, version="v2", text=_HANDOFF_TEXT
        ),
    )
    episode["sources"][_HANDOFF_PATH] = {
        "source": "appendix",
        "version": "v2",
        "text": _HANDOFF_TEXT,
    }

    rollouts, checks = replay_group([episode], reference_only=True)
    before_delegate, after_delegate, terminal = rollouts[0]["states"]

    assert before_delegate.evidence == ()
    assert bool(rollouts[0]["actions"][0]["visible_receipts"]) is (
        handoff != "raw-only"
    )
    if handoff == "visible":
        (check,) = checks
        (ref,) = check.proofs[0].evidence
        assert (ref.source, ref.version, ref.line, ref.column, ref.quote) == (
            "appendix",
            "v2",
            2,
            4,
            _HANDOFF_QUOTE,
        )
        assert after_delegate.evidence == (ref.id,)
        assert terminal.evidence == (ref.id,)
        assert terminal.progress == ((check.id, (1, 1, 1, 1)),)
    else:
        assert checks == ()
        assert after_delegate.evidence == terminal.evidence == ()
        assert terminal.knowledge == ()


def test_old_central_state_schema_replays_workflow_even_without_new_episodes():
    fresh, expected, _ = extend_replay(
        None, [_delegation_episode()], reference_only=True
    )
    legacy_checkpoint = fresh.to_checkpoint()
    legacy_checkpoint.pop("state_schema")
    old = ReplayHistory.from_checkpoint(legacy_checkpoint)

    current, reprojected, rebuilt = extend_replay(old, [], reference_only=True)

    assert rebuilt
    assert current.graph_scope == fresh.graph_scope
    assert current.state_schema == fresh.state_schema
    assert current.state_schema != old.state_schema
    assert reprojected == expected
