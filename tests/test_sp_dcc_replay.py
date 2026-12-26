from __future__ import annotations

import json

import pytest

from slime_plugins.stackplanner.dcc_graph import build_graph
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
                    "tool_permissions": tuple(next_tools),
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
    graph = build_graph(rollouts, checks, score=False)

    assert {r["role"] for r in rollouts} == {"central", "researcher"}
    assert [edge["decision_id"] for edge in graph["edges"]] == [
        "reference-1-delegate",
        "reference-1-answer",
        "specialist-read",
    ]
    delegation = graph["edges"][0]
    assert delegation["calls"] == (delegate["call"],)
    assert delegation["visible_receipts"] == delegate["receipts"]
    assert delegation["raw_receipts"] == delegate["receipts"]
    assert graph["edges"][-1]["actor_lane"] == "researcher"
    assert all(set(row["state"]) == {"context", "phase", "facts", "verification", "unknown"} for row in graph["occurrences"])
    assert (
        graph["trajectories"][0]["terminal_occurrence"]
        == graph["edges"][1]["target_occurrence"]
    )


def test_replay_preserves_one_unknown_observation_without_central_decisions():
    episode = _episode(_researcher_trace())

    rollouts, checks = replay_group([episode], reference_only=True)
    graph = build_graph(rollouts, checks, score=False)

    central, = [r for r in rollouts if r["role"] == "central"]
    assert len(central["states"]) == 1 and central["states"][0].unknown
    assert [edge["decision_id"] for edge in graph["edges"]] == ["specialist-read"]
    assert all(r["terminal_occurrence"] is None for r in graph["trajectories"])
    assert graph["episode_scores"] == {"reference-1": 1.0}


@pytest.mark.parametrize(
    "changed_request",
    [
        {"next_tools": ("sp_finish",)},
        {"next_tool_choice": {"type": "function", "function": {"name": "sp_finish"}}},
    ],
    ids=["tool-permissions", "tool-choice"],
)
def test_tool_constraints_stay_on_actions_sharing_a_local_state(changed_request):
    episodes = [
        _delegation_episode("one"),
        _delegation_episode("two", **changed_request),
    ]
    rollouts, checks = replay_group(episodes, reference_only=True)
    first, second = (r["states"] for r in rollouts if r["role"] == "central")

    assert first[0] == second[0]
    assert first[1] == second[1]
    for graph in (
        build_graph(rollouts, checks, score=False),
        build_graph(rollouts, checks, merge="jaccard", threshold=1.0, score=False),
    ):
        edges = [e for e in graph["edges"] if e["actor_lane"] == "central"]
        assert edges[1]["conditions"] != edges[3]["conditions"]
        assert edges[0]["source"] == edges[2]["source"]
        assert edges[0]["target"] == edges[1]["source"]
        assert edges[2]["target"] == edges[3]["source"]
        assert edges[0]["target"] == edges[2]["target"]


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

    assert before_delegate.facts == ()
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
        assert (check.id, "evidence") in rollouts[0]["event_boundaries"][1]["active_milestones"]
        assert (check.id, "knowledge") in rollouts[0]["event_boundaries"][2]["active_milestones"]
        assert all(fact[0] != "check progress" for state in rollouts[0]["states"] for fact in state.facts)
        assert any(row["evidence"] for row in rollouts[0]["actions"][0]["deliveries"])
        assert not terminal.verification  # A located quotation is not a verified conclusion.
    else:
        assert checks == ()
        assert not terminal.verification


def test_old_checkpoint_requires_raw_rollouts():
    with pytest.raises(ValueError, match="raw rollout"):
        ReplayHistory.from_checkpoint({"state_schema": 10})


@pytest.mark.parametrize("late", [False, True])
def test_private_work_and_delivery_credit_belong_to_original_decision(late):
    child = _researcher_trace()
    request, response, result, end = child
    receipt = result["receipts"][0]
    quote = receipt["content"]
    refs = [{"source": "rules.txt", "line": 1, "quote": quote}]
    finding = {"scope": "trade", "check": "candidate", "object": "Team A",
               "facts": {"clause": {"value": quote, "refs": refs}},
               "verdict": "satisfied", "refs": refs}
    body = json.dumps(finding)
    child[3:3] = _turn(request["scope"], "child-finding", end["messages"], {"type": "ai", "content": body})
    episode = _delegation_episode(result=f"<dcc_evidence>{json.dumps(refs)}</dcc_evidence><dcc_progress>{json.dumps([finding])}</dcc_progress>",
                                  specialist_trace=child)
    if late:
        receipt_pos = next(i for i, ev in enumerate(episode["trace"])
                           if ev["scope"] == "central" and ev["kind"] == "tool_result")
        episode["trace"][receipt_pos:receipt_pos] = _turn(
            "central", "intervening", [*episode["trace"][0]["messages"], episode["trace"][1]["messages"][0]],
            {"type": "ai", "content": ""}, tools=list(_CENTRAL_TOOLS), pending_calls=["delegate-call"],
        )
    runs, checks = replay_group([episode])
    assert len(checks) == 1
    states = runs[0]["states"]
    assert states[0].facts == ()
    if late:
        assert (checks[0].id, "knowledge_delivered") not in runs[0]["event_boundaries"][1]["active_milestones"]
    graphs = [build_graph(runs, checks, score=True),
              build_graph(runs, checks, merge="jaccard", threshold=0.2, score=True)]
    for graph in graphs:
        edges = graph["edges"]
        rewards = {edge["decision_id"]: edge["reward"] for edge in edges}
        expected = {"specialist-read": .15, "child-finding": .125,
                    "reference-1-delegate": .125, "reference-1-answer": 0}
        if late:
            expected["intervening"] = 0
        assert rewards == pytest.approx(expected)
        assert edges[0]["deliveries"][0]["visible_at_decision_id"] == "reference-1-answer"
    # Withholding the receipt preserves the private execution and its partial
    # credit, but the Central evidence remains empty at the next decision.
    private_episode = _delegation_episode(specialist_trace=child, receipt_visible=False)
    private_runs, private_checks = replay_group([private_episode])
    private_graph = build_graph(private_runs, private_checks, score=True)
    edge = private_graph["edges"][0]
    assert (private_checks[0].id, "knowledge_delivered") not in private_runs[0]["event_boundaries"][1]["active_milestones"]
    assert edge["deliveries"] == []
    assert edge["reward"] is None
    assert "handoff_never_observed" in edge["reward_missing"]
    private_rewards = {e["decision_id"]: e["reward"] for e in private_graph["edges"]}
    assert private_rewards["specialist-read"] == pytest.approx(.15)


def test_structured_goal_preserves_period_order_and_reference_scope():
    from slime_plugins.stackplanner.dcc_replay import _delegation_goal

    def goal(text, refs=("source",)):
        return _delegation_goal(dict(task=text, input_refs=list(refs)), {"source": "doc", "/uploads/source": "doc"})

    assert goal("Verify A's salary in 2025") == goal("Look up A's annual salary for 2025", ("/uploads/source",))
    assert goal("Verify A's salary in 2025") != goal("Verify A's salary in 2026")
    assert goal("Verify A's salary in 2025") != goal("Verify A's salary in 2025", ("other",))
    assert goal("Determine the relationship type between Foo and Bar.") != goal(
        "Determine the relationship type between Bar and Foo.")


def test_visible_clipped_read_survives_compaction_without_private_tail():
    from slime_plugins.stackplanner.dcc_replay import Evidence

    trace = _researcher_trace()
    end = trace.pop()
    request, call, full = end["messages"]
    clipped = {**full, "content": "The complete clause\n...<truncated>", "truncated": True}
    answer = {"type": "ai", "content": "Reviewing."}
    scope = end["scope"]
    trace.extend(_turn(scope, "clipped", [request, call, clipped], answer, effective_history=True))
    trace.extend(_turn(scope, "compacted", [request], answer, effective_history=True))
    trace.append({**end, "messages": [request, answer]})
    lanes, _ = replay_group([_episode(trace)], reference_only=True)
    lane = next(r for r in lanes if r["role"] == "researcher")
    assert "parent_delegation_ambiguous_or_absent" in lane["missing"]
    expected = (Evidence("CBA", "v1", 1, 0, "The complete clause").id,)
    assert lane["actions"][0]["deliveries"][0]["evidence"] == expected
    assert all(state.complete for state in lane["states"][1:])


def test_finre_assignment_pair_is_ordered_and_independent_of_phrasing():
    from slime_plugins.stackplanner.dcc_environment import Observation, environment_extractor

    def pair(task):
        envelope = "<sp-subagent-task>" + json.dumps(dict(task=task)) + "</sp-subagent-task>"
        return environment_extractor("finauditing_finre")(Observation(envelope, (), ()))["target_elements"]

    assert pair("Search for 'AlphaMember' and 'BetaAxis' in the filing.") == (
        ("AlphaMember", "BetaAxis"),)
    assert pair("Determine the relationship between AlphaMember and BetaAxis.") != pair(
        "Determine the relationship between BetaAxis and AlphaMember.")


def test_replay_records_evidence_sources_without_changing_credit(monkeypatch):
    from slime_plugins.stackplanner import dcc_replay

    trace = []
    messages = [{"type": "human", "content": "Read the rules."}]
    for i in range(3):
        call = {"name": "read_file", "args": {"path": "rules.txt"}, "id": f"call-{i}"}
        response = {"type": "ai", "content": "", "tool_calls": [call]}
        receipt = {"type": "tool", "tool_call_id": call["id"], "name": "read_file",
                   "content": "same receipt", "status": "success"}
        trace.extend(_turn("central", f"d{i}", list(messages), response))
        trace.append(_tool_result("central", f"d{i}", call, receipt))
        messages.extend([response, receipt])
    trace.extend(_turn("central", "d3", messages, {"type": "ai", "content": "Done."}))
    lanes, checks = replay_group([_episode(trace)])
    links = lanes[0].pop("evidence_links")
    assert links == [dict(scope="central", decision_id="d3", source_decision_id="d2",
                          action='read_file{"path": "rules.txt"}')]
    monkeypatch.setattr(dcc_replay, "evidence_links", lambda trace: ())
    baseline, baseline_checks = replay_group([_episode(trace)])
    assert baseline[0].pop("evidence_links") == []
    assert (lanes, checks) == (baseline, baseline_checks)
