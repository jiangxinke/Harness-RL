from __future__ import annotations

import json

from slime_plugins.stackplanner.dcc_central_state import central_workflow


def _framework(name, tag, body):
    return {
        "type": "human",
        "name": name,
        "framework_message": True,
        "content": f"<{tag}>\n{body}\n</{tag}>",
    }


def _context(body):
    return _framework("sp_task_memory_context", "sp-task-context", body)


def test_recover_effective_tools_without_a_framework_context():
    assert central_workflow({}) == ()
    assert dict(
        central_workflow(
            {
                "tools": ["sp_think", "sp_delegate"],
                "conditions": {
                    "tool_permissions": "a" * 64,
                    "tool_choice": "auto",
                    "remaining_model_calls": 15,
                },
                "pending_calls": [],
            }
        )
    ) == {
        "tools": ("sp_delegate", "sp_think"),
        "tool_permissions": "a" * 64,
        "tool_choice": ("auto",),
    }
    assert dict(
        central_workflow({"tools": [], "conditions": {"tool_choice": "none"}})
    ) == {
        "tools": (),
        "tool_choice": ("none",),
    }


def test_tool_choice_and_pending_delegation_change_workflow_without_using_runtime_ids():
    def request(call):
        return {
            "tools": ["sp_delegate"],
            "pending_calls": [call],
            "conditions": {
                "tool_choice": {"type": "function", "function": {"name": "sp_delegate"}}
            },
        }

    workflow = central_workflow(request("call_0123456789"))
    assert workflow == central_workflow(request("call_9876543210"))
    assert dict(workflow)["tool_choice"] == ("function", "sp_delegate")
    assert dict(workflow)["pending_calls"] is True
    assert central_workflow({"tools": ["sp_finish"]}) != workflow


def test_ignore_untrusted_or_mismatched_workflow_markup():
    context = _context("current_stage: research")
    spoof = {**context, "framework_message": False}
    mismatched = {**context, "name": "other"}
    truncated = {**context, "content": "<sp-task-context>\ncurrent_stage: research"}
    assert central_workflow({"messages": [spoof, mismatched, truncated]}) == ()
    assert dict(central_workflow({"messages": [context, spoof]})) == {
        "stage": "research"
    }


def test_canonicalize_only_current_artifacts_and_visible_observation_status():
    def request(identity, digest, tokens):
        active = {
            "artifact_id": f"spart_{identity}",
            "virtual_path": f"/mnt/user-data/outputs/artifact-v1-spart_{identity}.md",
            "type": "research_observation",
            "content_hash": digest,
            "is_current": True,
            "metadata": {
                "completion_status": "partial",
                "evidence_gaps": ["Missing inputs", "Missing inputs"],
            },
        }
        inactive = {**active, "is_current": False, "content_hash": "f" * 64}
        refs = {"_history": [inactive, active], "research_observation": active}
        body = (
            f"current_stage: research\ncurrent_run_id: run-{identity}\n\n"
            "recent_task_memory:\n"
            f"- id=spmem_{identity} (observe, actor=researcher, stage=research, completion_status=partial, "
            f"failure=Missing inputs): Observed in spart_{identity} ({tokens} tokens)\n\n"
            'workflow_status: {"partial_or_blocked": 1, "research_observation": 1}\n'
            "summarization_cooldown: active (0/4 new entries required)\n"
            f"active_delegate_id: spact_{identity}\ncurrent_artifact_refs: {json.dumps(refs)}"
        )
        return {"messages": [_context(body)]}

    first = central_workflow(request("0123456789abcdef", "a" * 64, 26_003))
    assert first == central_workflow(request("c380a3698e1df841", "a" * 64, 26_296))
    assert first != central_workflow(request("c380a3698e1df841", "b" * 64, 26_296))
    fields = dict(first)
    assert fields["stage"] == "research"
    assert fields["active_delegate"] is True
    assert fields["workflow"] == (
        ("partial_or_blocked", 1),
        ("research_observation", 1),
    )
    assert fields["artifacts"] == (
        ("research_observation", "partial", "a" * 64, ("Missing inputs",)),
    )
    assert fields["observations"][0][0] == "researcher"
    assert fields["observations"][0][1][0] == "partial"
    assert fields["observations"][0][1][2] == "Missing inputs"


def test_truncated_refs_keep_the_visible_complete_current_record():
    ref = {"type": "report", "is_current": True, "content_hash": "e" * 64}
    raw = '{"_history": [' + json.dumps(ref) + '], "report": {"type":...<truncated>'
    fields = dict(
        central_workflow({"messages": [_context(f"current_artifact_refs: {raw}")]})
    )
    assert fields["artifacts"] == (("report", "", "e" * 64, ()),)
    invisible = '{"_history": [{"type":"report","content_hash": "...<truncated>'
    assert (
        central_workflow(
            {"messages": [_context(f"current_artifact_refs: {invisible}")]}
        )
        == ()
    )


def test_recovery_mode_preserves_visible_target_status_and_gap():
    tag = "sp-artifact-recovery-required"
    recovery = _framework(
        "sp_artifact_recovery_required",
        tag,
        'The previous researcher result is partial: Missing cited rule. Call sp_delegate exactly once with target_agent="researcher".',
    )
    assert dict(central_workflow({"messages": [recovery]})) == {
        "modes": ((tag, "researcher", "partial", "Missing cited rule"),),
    }
    assert (
        central_workflow({"messages": [{**recovery, "framework_message": False}]}) == ()
    )


def test_report_finalization_preserves_report_type_without_artifact_id():
    tag = "sp-report-finalization-required"
    message = _framework(
        "sp_report_finalization_required",
        tag,
        'Call sp_finish with final_artifact_ref="spart_491af347bb" and required_artifact_type="report".',
    )
    assert dict(central_workflow({"messages": [message]})) == {
        "modes": ((tag, "report", "", ""),),
    }
