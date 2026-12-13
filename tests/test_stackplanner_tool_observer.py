from __future__ import annotations

import copy
import json
import os
import re
import subprocess
import sys

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from deerflow.subagents.step_events import capture_new_step_messages
from slime_plugins.stackplanner.tool_observer import ToolObserver


def native_events(messages, *, task_id="private-task"):
    captured = []
    capture_new_step_messages(messages, captured, set(), 0)
    return [
        {"type": "task_running", "task_id": task_id, "message_index": index, "message": message}
        for index, message in enumerate(captured, start=1)
    ]


def request(call_id="private-call", name="bash"):
    return AIMessage(
        content="PRIVATE_ASSISTANT_TEXT",
        tool_calls=[{"id": call_id, "name": name, "args": {"command": "PRIVATE_COMMAND", "secret": "PRIVATE_ARG"}}],
    )


def result(call_id="private-call", name="bash", *, status="success", meta=None, artifact=None):
    return ToolMessage(
        content="PRIVATE_TOOL_OUTPUT",
        tool_call_id=call_id,
        name=name,
        status=status,
        additional_kwargs={"deerflow_tool_meta": meta} if meta is not None else {},
        artifact=artifact,
    )


def observe(messages, *, task_id="private-task"):
    observer = ToolObserver("private-episode")
    for event in native_events(messages, task_id=task_id):
        observer.observe(event)
    return observer


def test_real_native_capture_pairs_messages_without_trusting_default_success():
    observer = observe([request(), result()])
    snapshot = observer.snapshot()
    assert snapshot["counts"]["requested"] == snapshot["counts"]["returned"] == snapshot["counts"]["paired"] == 1
    assert snapshot["counts"]["success"] == 0
    assert snapshot["counts"]["unknown"] == 1
    assert snapshot["calls"][0]["native_status"] == "unknown"
    assert snapshot["calls"][0]["exit_code"] is None


@pytest.mark.parametrize("status", ["success", "error", "partial_success"])
def test_explicit_native_producer_status_is_counted_after_pairing(status):
    observer = observe([request(), result(meta={"status": status, "source": "tool_return"})])
    expected = "unknown" if status == "success" else status
    assert observer.snapshot()["counts"][expected] == 1
    assert observer.snapshot()["calls"][0]["native_status"] == expected


@pytest.mark.parametrize("source", ["content_analysis", "progress_middleware", "unrecognized", None])
def test_text_derived_or_unknown_metadata_never_establishes_success(source):
    observer = observe([request(), result(meta={"status": "success", "source": source})])
    assert observer.snapshot()["counts"]["success"] == 0
    assert observer.snapshot()["counts"]["unknown"] == 1


def test_native_exception_or_explicit_error_is_an_error():
    for message in (result(status="error"), result(meta={"status": "error", "source": "exception"})):
        observer = observe([request(), message])
        assert observer.snapshot()["counts"]["error"] == 1


@pytest.mark.parametrize("path", ["message", "artifact", "metadata"])
@pytest.mark.parametrize("code", [0, 3, -9])
def test_only_structured_native_integer_exit_codes_are_accepted(path, code):
    messages = native_events([request(), result()])
    message = messages[-1]["message"]
    if path == "message":
        message["exit_code"] = code
    elif path == "artifact":
        message["artifact"] = {"exit_code": code, "output": "PRIVATE_ARTIFACT"}
    else:
        message["additional_kwargs"] = {"deerflow_tool_meta": {"exit_code": code}}
    observer = ToolObserver("private-episode")
    for event in messages:
        observer.observe(event)
    snapshot = observer.snapshot()
    assert snapshot["calls"][0]["exit_code"] == code
    assert snapshot["counts"]["success" if code == 0 else "error"] == 1


@pytest.mark.parametrize("code", [True, False, "0", "1", None, [], {}, 0.0])
def test_absent_or_invalid_exit_code_does_not_infer_execution(code):
    observer = observe([request(), result(artifact={"exit_code": code})])
    assert observer.snapshot()["counts"]["unknown"] == 1
    assert observer.snapshot()["calls"][0]["exit_code"] is None


def test_text_that_claims_python_success_or_failure_is_not_inspected():
    messages = native_events([request(), result()])
    messages[-1]["message"]["content"] = 'Python executed successfully. Exit Code: 0. {"exit_code": 0}'
    observer = ToolObserver("private-episode")
    for event in messages:
        observer.observe(event)
    assert observer.snapshot()["counts"]["unknown"] == 1
    messages[-1]["message"]["content"] = "Error: Traceback. Exit Code: 99"
    observer.observe(messages[-1])
    assert observer.snapshot()["counts"]["unknown"] == 1
    assert observer.snapshot()["counts"]["returned"] == 1


def test_multiple_calls_interleaved_tasks_and_replayed_chunks_are_not_double_counted():
    observer = ToolObserver("private-episode")
    for task in ("private-task-a", "private-task-b"):
        messages = native_events(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"id": "call-a", "name": "bash", "args": {}},
                        {"id": "call-b", "name": "read_file", "args": {}},
                    ],
                ),
                result(
                    "call-b",
                    "read_file",
                    meta={"source": "tool_return", "status": "success"},
                    artifact={"exit_code": 0},
                ),
                result("call-a", artifact={"exit_code": 0}),
            ],
            task_id=task,
        )
        for event in [*messages, *messages]:
            observer.observe(event)
    snapshot = observer.snapshot()
    assert snapshot["counts"]["requested"] == snapshot["counts"]["returned"] == snapshot["counts"]["paired"] == 4
    assert snapshot["counts"]["success"] == 4
    assert len({call["call_hash"] for call in snapshot["calls"]}) == 4


def test_unmatched_tool_result_is_not_a_paired_success_and_can_arrive_before_request():
    observer = ToolObserver("private-episode")
    events = native_events([request(), result(artifact={"exit_code": 0})])
    observer.observe(events[1])
    assert observer.snapshot()["counts"]["unmatched_results"] == 1
    assert observer.snapshot()["counts"]["success"] == 0
    observer.observe(events[0])
    assert observer.snapshot()["counts"]["success"] == 1


@pytest.mark.parametrize("conflict", ["name", "status", "exit_code"])
def test_conflicting_call_identity_or_result_evidence_fails_closed(conflict):
    observer = ToolObserver("private-episode")
    events = native_events([request(), result(artifact={"exit_code": 0})])
    for event in events:
        observer.observe(event)
    changed = copy.deepcopy(events[-1])
    if conflict == "name":
        changed["message"]["name"] = "PRIVATE_NOT_ALLOWED_TOOL"
    elif conflict == "status":
        changed["message"]["status"] = "error"
    else:
        changed["message"]["artifact"]["exit_code"] = 2
    observer.observe(changed)
    assert observer.snapshot()["counts"]["success"] == 0
    assert observer.snapshot()["counts"]["conflicts"] == 1
    assert observer.snapshot()["calls"][0]["native_status"] == "unknown"


def test_status_and_exit_code_disagreement_in_same_result_is_unknown():
    observer = observe([request(), result(status="error", artifact={"exit_code": 0})])
    assert observer.snapshot()["counts"]["conflicts"] == 1
    assert observer.snapshot()["counts"]["unknown"] == 1


def test_cancelled_task_does_not_promote_pending_tool_request_to_success():
    observer = observe([request()])
    observer.observe({"type": "task_cancelled", "task_id": "private-task", "result": "success"})
    snapshot = observer.snapshot()
    assert snapshot["counts"]["pending"] == 1
    assert snapshot["counts"]["paired"] == snapshot["counts"]["success"] == 0
    assert snapshot["calls"][0]["native_status"] == "unknown"


def test_missing_call_ids_are_not_synthesized_or_paired_by_tool_name():
    observer = ToolObserver("private-episode")
    events = native_events([request(), result(artifact={"exit_code": 0})])
    events[0]["message"]["tool_calls"][0].pop("id")
    events[1]["message"].pop("tool_call_id")
    for event in events:
        observer.observe(event)
    assert observer.snapshot()["calls"] == []
    events = native_events([request("first-call"), result("other-call", artifact={"exit_code": 0})])
    for event in events:
        observer.observe(event)
    assert observer.snapshot()["counts"]["pending"] == 1
    assert observer.snapshot()["counts"]["unmatched_results"] == 1
    assert observer.snapshot()["counts"]["paired"] == observer.snapshot()["counts"]["success"] == 0


def test_result_name_can_be_omitted_when_call_identity_matches_request():
    observer = observe([request(), result(name=None, artifact={"exit_code": 0})])
    assert observer.snapshot()["calls"][0]["tool_name"] == "bash"
    assert observer.snapshot()["counts"]["success"] == 1


def test_content_analysis_exit_code_and_nested_evidence_are_not_trusted():
    observer = observe(
        [
            request(),
            result(
                meta={"source": "content_analysis", "status": "success", "exit_code": 0},
                artifact={"execution_verification": {"passed": True, "exit_code": 0}},
            ),
        ]
    )
    assert observer.snapshot()["counts"]["unknown"] == 1
    assert observer.snapshot()["calls"][0]["exit_code"] is None


def test_unallowed_tool_names_and_missing_ids_never_claim_success():
    observer = observe(
        [request(name="PRIVATE_UNKNOWN_TOOL"), result(name="PRIVATE_UNKNOWN_TOOL", artifact={"exit_code": 0})]
    )
    assert observer.snapshot()["counts"]["success"] == 0
    assert all(call["tool_name"] is None for call in observer.snapshot()["calls"])
    for event in native_events([request(), result(artifact={"exit_code": 0})]):
        event.pop("task_id")
        observer.observe(event)
    assert observer.snapshot()["counts"]["success"] == 0


@pytest.mark.parametrize(
    "event", [None, [], {}, {"type": "task_completed", "result": "success"}, {"type": "task_running", "message": []}]
)
def test_non_step_and_malformed_events_are_ignored(event):
    observer = ToolObserver("private-episode")
    observer.observe(event)
    assert observer.snapshot()["calls"] == []


def test_observation_keeps_only_whitelisted_evidence_and_does_not_mutate_input():
    events = native_events([request(), result(artifact={"exit_code": 0, "private": "PRIVATE_ARTIFACT"})])
    before = copy.deepcopy(events)
    observer = ToolObserver("private-episode")
    for event in events:
        observer.observe(event)
    snapshot = observer.snapshot()
    assert before == events
    serialized = json.dumps(snapshot) + repr(vars(observer))
    for private in ("PRIVATE_", "private-episode", "private-task", "private-call", "command", "content", "args"):
        assert private not in serialized
    for call in snapshot["calls"]:
        assert set(call) == {
            "episode_hash",
            "task_hash",
            "call_hash",
            "tool_name",
            "request_count",
            "result_count",
            "native_status",
            "exit_code",
            "conflict_count",
            "observed_seconds",
            "timing_source",
        }
        for key in ("episode_hash", "task_hash", "call_hash"):
            assert re.fullmatch("[0-9a-f]{64}", call[key])
    snapshot["calls"][0]["tool_name"] = "PRIVATE_MUTATION"
    assert observer.snapshot()["calls"][0]["tool_name"] == "bash"


def test_native_elapsed_time_handles_buffering_replay_and_overlapping_tools():
    observer = ToolObserver("episode")
    for task, name, start, end in (("first", "web_fetch", 1, 5), ("second", "read_file", 3, 6)):
        sent, received = native_events([request(name=name), result(name=name)], task_id=task)
        observer.observe(dict(received, occurred_at=f"2025-01-01T00:00:0{end}Z"))
        observer.observe(dict(sent, occurred_at=f"2025-01-01T00:00:0{start}+00:00"))
        observer.observe(dict(received, occurred_at="2025-01-01T00:00:09Z"))
    snapshot = observer.snapshot()
    assert sorted(call["observed_seconds"] for call in snapshot["calls"]) == [3, 4]
    assert snapshot["observed_tool_seconds"] == 5
    assert "2025-01-01" not in json.dumps(snapshot)


@pytest.mark.parametrize("stamp", [None, 1, "invalid", "2025-01-01T00:00:03", "2025-01-01T00:00:01Z"])
def test_incomplete_or_reversed_timing_is_not_zero(stamp):
    observer = ToolObserver("episode")
    sent, received = native_events([request(), result()])
    observer.observe(dict(sent, occurred_at="2025-01-01T00:00:02Z"))
    observer.observe(dict(received, occurred_at=stamp))
    snapshot = observer.snapshot()
    assert snapshot["counts"]["paired"] == 1
    assert snapshot["calls"][0]["observed_seconds"] is None
    assert snapshot["observed_tool_seconds"] is None


def test_episode_domains_keep_identical_task_and_call_ids_separate():
    first = observe([request(), result()]).snapshot()
    observer = ToolObserver("different-private-episode")
    for event in native_events([request(), result()]):
        observer.observe(event)
    second = observer.snapshot()
    for key in ("episode_hash", "task_hash", "call_hash"):
        assert first["calls"][0][key] != second["calls"][0][key]


def test_helper_import_does_not_load_model_gpu_ray_or_native_runtime():
    code = """
import sys
from slime_plugins.stackplanner.tool_observer import ToolObserver
assert ToolObserver('episode').snapshot()['calls'] == []
assert not any(name in sys.modules for name in ('torch', 'ray', 'langchain_core', 'deerflow'))
"""
    subprocess.run([sys.executable, "-c", code], env=os.environ.copy(), check=True, timeout=10)
