"""A host-designated data auditor retains native role and completion checks."""

import copy
from types import SimpleNamespace

import pytest
from langchain_core.messages import HumanMessage

from deerflow.sp.agent_tools import SPFinishAvailabilityMiddleware, build_sp_control_tools
from deerflow.sp.memory import TaskMemoryStack


def contract():
    return {
        "version": 1,
        "mode": "benchmark",
        "authoritative": True,
        "immutable": True,
        "delivery_mode": "inline",
        "output_parse_mode": "text",
        "output_schema": {"type": "string", "enum": ["Reversal", "Inappropriateness", "CombinationErr"]},
        "source_requirements": {
            "audit_agent": "coder",
            "task_kind": "data_processing",
            "document_ids": [],
            "files": [{"path": "/mnt/user-data/uploads/facts.txt", "total_lines": 1}],
        },
    }


class Request:
    def __init__(self, state, *, tools=None, messages=None):
        self.state = state
        self.tools = build_sp_control_tools() if tools is None else tools
        self.messages = [HumanMessage(content="Audit original public files.")] if messages is None else messages

    def override(self, **changes):
        return Request(self.state, tools=changes.get("tools", self.tools), messages=changes.get("messages", self.messages))


def test_public_computational_audit_binds_coder_with_execution_tools():
    state = {"sp_loop_run_id": "run", "sp_non_interactive": True, "sp_task_contract": contract()}
    before = copy.deepcopy(state)
    selected = SPFinishAvailabilityMiddleware()._filter_request(Request(state))
    assert [tool.name for tool in selected.tools] == ["sp_delegate"]
    note = selected.messages[-1]
    assert note.name == "sp_public_source_audit_required"
    assert 'target_agent="coder"' in note.content
    assert "data_processing" in note.content and "bash" in note.content
    assert "unrelated coder" not in note.content
    assert state == before


@pytest.mark.parametrize(
    "change",
    [
        {"authoritative": False},
        {"immutable": False},
        {"mode": "ordinary"},
        {"delivery_mode": "artifact"},
        {"source_requirements": {"audit_agent": "coder"}},
        {"output_schema": {"type": "invalid"}},
        {"output_schema": {"$ref": "https://example.org/schema"}},
    ],
)
def test_computational_profile_requires_bound_host_file_contract(change):
    from deerflow.sp.source_access import is_computational_file_audit

    assert is_computational_file_audit(contract()) is True
    assert is_computational_file_audit({**contract(), **change}) is False
    assert is_computational_file_audit({"metadata": contract()}) is False


def test_completed_computational_audit_still_requires_full_source_coverage():
    stack = TaskMemoryStack()
    stack.append_delegate("Audit sources", run_id="run", metadata={"target_agent": "coder"})
    stack.append_observe("Inappropriateness", actor="coder", run_id="run", metadata={"completion_status": "complete", "evidence_gaps": []})
    state = {"sp_loop_run_id": "run", "sp_non_interactive": True, "sp_task_contract": contract(), "sp_task_memory": stack.to_dict()}
    missing = SPFinishAvailabilityMiddleware()._filter_request(Request(state))
    assert [tool.name for tool in missing.tools] == ["sp_delegate"]
    state["sp_source_access"] = {"run_id": "run", "reads": {"/mnt/user-data/uploads/facts.txt": [[1, 1]]}}
    complete = SPFinishAvailabilityMiddleware()._filter_request(Request(state))
    assert complete.tools == []
    assert complete.messages[-1].name == "sp_text_delivery_protocol"


def test_computational_audit_keeps_actual_final_payload_validation():
    from deerflow.sp.subagents import SPSubagentTask
    from deerflow.sp.subagents.dr2_adapter import _requires_inline_file_audit_payload

    task = SPSubagentTask(action_id="audit", subagent_type="coder", task="Audit public files", description="data audit", context_refs={"task_contract": contract()}, metadata={"task_kind": "data_processing"})
    assert _requires_inline_file_audit_payload(task) is True
    task.context_refs = {"task_contract": {**contract(), "authoritative": False}}
    assert _requires_inline_file_audit_payload(task) is False


def test_computational_auditor_prompt_explains_mandatory_execution_before_raw_final():
    from deerflow.sp.subagents import SPSubagentTask
    from deerflow.sp.subagents.dr2_adapter import render_sp_subagent_prompt

    task = SPSubagentTask(action_id="audit", subagent_type="coder", task="Audit original public data.", description="data audit", context_refs={"task_contract": contract()}, metadata={"task_kind": "data_processing"})
    original = copy.deepcopy(task)
    prompt = render_sp_subagent_prompt(task)
    assert "<public-computational-audit-execution>" in prompt
    assert "must call the native bash tool" in prompt
    assert "successful execution-tool result" in prompt
    assert "Prefetched reads and grep results alone" in prompt
    assert "original source files" in prompt
    assert "quoted heredoc" in prompt
    assert "actual line breaks" in prompt
    assert "one command per bash call" in prompt
    assert "avoid shell pipelines" in prompt
    assert "Python standard library" in prompt
    request = Request({"sp_loop_run_id": "run", "sp_non_interactive": True, "sp_task_contract": contract()})
    note = SPFinishAvailabilityMiddleware()._filter_request(request).messages[-1]
    assert "quoted heredoc" in note.content
    assert "one command per bash call" in note.content
    assert "Python standard library" in note.content
    assert task == original


@pytest.mark.parametrize("role,changes", [("researcher", {}), ("coder", {"authoritative": False}), ("coder", {"immutable": False})])
def test_execution_prompt_is_scoped_to_the_bound_computational_auditor(role, changes):
    from deerflow.sp.subagents import SPSubagentTask
    from deerflow.sp.subagents.dr2_adapter import render_sp_subagent_prompt

    task = SPSubagentTask(action_id="other", subagent_type=role, task="Audit original data.", description="ordinary audit", context_refs={"task_contract": {**contract(), **changes}}, metadata={"task_kind": "data_processing"})
    assert "<public-computational-audit-execution>" not in render_sp_subagent_prompt(task)


def test_researcher_cannot_gain_bash_from_computational_metadata():
    from deerflow.sp.runtime import _apply_task_tool_policy
    from deerflow.sp.subagents import SPSubagentTask
    from deerflow.subagents.builtins.sp_specialists import RESEARCHER_CONFIG

    task = SPSubagentTask(action_id="spoof", subagent_type="researcher", task="Audit", description="metadata is not permission", metadata={"tool_names": ["bash"], "public_file_auditor": "coder"})
    with pytest.raises(ValueError, match="forbidden"):
        _apply_task_tool_policy(RESEARCHER_CONFIG, task, available_tools=[SimpleNamespace(name="bash")])


def test_data_auditor_retains_validated_computation_tools_in_research_stage():
    from deerflow.sp.runtime import _apply_sp_stage_tool_policy, _apply_task_tool_policy
    from deerflow.sp.subagents import SPSubagentTask
    from deerflow.subagents.builtins.sp_specialists import CODER_CONFIG

    tools = ["read_file", "grep", "bash"]
    task = SPSubagentTask(
        action_id="audit",
        subagent_type="coder",
        task="Audit original public data",
        description="data audit",
        context_refs={"task_contract": contract()},
        metadata={"stage": "research", "task_kind": "data_processing", "requires_implementation": False, "tool_names": tools},
    )
    allowed = _apply_task_tool_policy(CODER_CONFIG, task, available_tools=[SimpleNamespace(name=name) for name in tools])
    assert _apply_sp_stage_tool_policy(allowed, task).tools == tools


def test_host_data_auditor_overrides_model_software_metadata(tmp_path):
    from deerflow.sp.actions import SPAction, build_default_action_router
    from deerflow.sp.subagents import SPSubagentResult, SPSubagentStatus

    class Executor:
        def execute(self, task):
            self.task = task
            return SPSubagentResult(status=SPSubagentStatus.COMPLETED, result="Inappropriateness", artifact_metadata={"completion_status": "complete"})

    executor = Executor()
    action = SPAction.create(
        "DELEGATE",
        reason="Audit public inputs",
        target_agent="coder",
        task="Compute and check the original financial evidence.",
        stage="research",
        metadata={"task_kind": "software_change", "coder_task_kind": "software_change", "requires_implementation": True, "verification_only": True},
    )
    state = {"sp_task_contract": contract(), "thread_data": {"outputs_path": str(tmp_path / "outputs")}}
    build_default_action_router(delegate_executor=executor).execute(action, state=state, run_id="run")
    assert executor.task.metadata["task_kind"] == "data_processing"
    assert executor.task.metadata["coder_task_kind"] == "data_processing"
    assert executor.task.metadata["requires_implementation"] is False
    assert "verification_only" not in executor.task.metadata
    assert "bash" in executor.task.metadata["tool_names"]


@pytest.mark.parametrize("execution", ["ok", "quoted_heredoc", "failed", "masked", "absent"])
def test_computational_auditor_preserves_execution_evidence_guard(execution):
    from deerflow.sp.subagents import SPSubagentTask
    from deerflow.sp.subagents.dr2_adapter import normalize_dr2_subagent_result

    task = SPSubagentTask(action_id="audit", subagent_type="coder", task="Calculate and audit original financial figures.", description="data audit", context_refs={"task_contract": contract()}, metadata={"task_kind": "data_processing"})
    messages = []
    passed = execution in {"ok", "quoted_heredoc"}
    if execution != "absent":
        command = {
            "quoted_heredoc": "python3 - <<'PY'\nprint(1+1)\nPY",
            "masked": "grep -E 'left|right' /mnt/user-data/uploads/facts.txt | grep -c 'parent='",
        }.get(execution, "python -c 'print(1+1)'")
        messages.extend(
            [
                {"type": "ai", "tool_calls": [{"id": "calc", "name": "bash", "args": {"command": command}}]},
                {"type": "tool", "name": "bash", "tool_call_id": "calc", "status": "success", "content": "Traceback (most recent call last):\nAssertionError\nexit code: 1" if execution == "failed" else "2\nexit code: 0"},
            ]
        )
    messages.append({"type": "ai", "content": "Inappropriateness"})
    result = normalize_dr2_subagent_result(SimpleNamespace(status="completed", result="Inappropriateness", ai_messages=messages), task=task)
    assert result.completion_status == ("complete" if passed else "partial")
    assert result.artifact_metadata["execution_verification"]["passed"] is passed


@pytest.mark.parametrize("raw,final", [("Receipt: Reversal", "Receipt: Reversal"), ("Reversal", "Unexecuted audit receipt")])
def test_computational_audit_rejects_receipts_or_mismatched_actual_final(raw, final):
    from deerflow.sp.subagents import SPSubagentTask
    from deerflow.sp.subagents.dr2_adapter import normalize_dr2_subagent_result

    task = SPSubagentTask(action_id="audit", subagent_type="coder", task="Calculate and audit original financial figures.", description="data audit", context_refs={"task_contract": contract()}, metadata={"task_kind": "data_processing"})
    messages = [
        {"type": "ai", "tool_calls": [{"id": "calc", "name": "bash", "args": {"command": "python -c 'print(1+1)'"}}]},
        {"type": "tool", "name": "bash", "tool_call_id": "calc", "content": "2\nexit code: 0"},
        {"type": "ai", "content": final},
    ]
    result = normalize_dr2_subagent_result(SimpleNamespace(status="completed", result=raw, artifact_content="Reversal", artifact_metadata={"completion_status": "complete"}, ai_messages=messages), task=task)
    assert result.completion_status == "partial"
    assert result.artifact_metadata["evidence_gaps"]
