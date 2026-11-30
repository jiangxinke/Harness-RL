"""Optional bounded observation of ordinary public deliveries and native gaps."""

from __future__ import annotations

import inspect
import json
import re
import threading
from contextlib import contextmanager
from pathlib import Path

_LIMIT = 65_536
_REASONING = re.compile(r"</?(?:think|analysis|reasoning)\b", re.IGNORECASE)
_CREDENTIAL = re.compile(
    r"\b(?:ragflow-|sk-)[A-Za-z0-9_-]{8,}|\bBearer\s+[^\s\"']+|"
    r"(?:[\"']?(?:api[_-]?key|authorization|access[_-]?token|password|secret)[\"']?\s*[:=]\s*)(?:\"[^\"]*\"|'[^']*'|[^\s,;}]+)",
    re.IGNORECASE,
)


def _text(content):
    if isinstance(content, list):
        content = "".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
        )
    return content if isinstance(content, str) else None


def _public_copy(content, limit=_LIMIT):
    text = _text(content)
    if text is None or _REASONING.search(text):
        return None
    return _CREDENTIAL.sub("[redacted credential]", text)[:limit]


def _gaps(metadata):
    return [
        _public_copy(str(gap), 1000) or "[nonpublic content omitted]"
        for gap in (metadata.get("evidence_gaps") or [])[:12]
    ]


def public_candidate_event(raw, result, task=None):
    """Copy only ordinary final text; never provider reasoning or tool bodies."""
    messages = getattr(raw, "ai_messages", None) or []
    final = next(
        (
            message
            for message in reversed(messages)
            if isinstance(message, dict)
            and message.get("type", message.get("role")) in {"ai", "assistant"}
        ),
        {},
    )
    content = _text(final.get("content"))
    ordinary = not final.get("tool_calls") and not final.get("invalid_tool_calls")
    public = _public_copy(content) if ordinary else None
    raw_value = getattr(raw, "result", None)
    metadata = result.artifact_metadata or {}
    return {
        "event": "subagent_public_candidate",
        "agent": getattr(task, "subagent_type", None),
        "ordinary_final_content": public,
        "content_truncated": len(content) > _LIMIT if public is not None else None,
        "raw_result_matches_final": isinstance(raw_value, str)
        and isinstance(content, str)
        and raw_value.strip() == content.strip(),
        "raw_result_type": type(raw_value).__name__,
        "called_tools": [call.get("name") for call in final.get("tool_calls") or []],
        "invalid_tool_count": len(final.get("invalid_tool_calls") or []),
        "completion_status": result.completion_status,
        "stop_reason": getattr(result, "stop_reason", None),
        "evidence_gaps": _gaps(metadata),
    }


@contextmanager
def observe_delivery(output):
    """Observe one serial worker episode, restoring every hook even on failure.

    The wrappers return the original result objects and never modify requests,
    candidates, source ledgers, sampling, budgets or native acceptance checks.
    """
    from deerflow.sp.actions.handlers import delegate as delegate_handler
    from deerflow.sp.agent_tools import SPFinishAvailabilityMiddleware
    from deerflow.sp.subagents import dr2_adapter
    from langchain_core.messages import AIMessage
    from slime_plugins.stackplanner.benchmark_training import BenchmarkTrainingModel

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    lock, patches = threading.Lock(), []

    def record(event):
        try:
            with lock, (output / "tool-audit.jsonl").open("a") as handle:
                handle.write(json.dumps(event, ensure_ascii=False) + "\n")
        except OSError:
            pass  # Observation failure cannot change the native inference result.

    def patch(owner, name, replacement):
        patches.append((owner, name, inspect.getattr_static(owner, name)))
        setattr(owner, name, replacement)

    normalize = dr2_adapter.normalize_dr2_subagent_result
    generate = BenchmarkTrainingModel._agenerate
    handle_success = delegate_handler.DelegateHandler._handle_success
    check_output = SPFinishAvailabilityMiddleware._output_contract_update

    def audit(raw, *, task=None):
        result = normalize(raw, task=task)
        record(public_candidate_event(raw, result, task))
        return result

    async def model_call(self, messages, stop=None, run_manager=None, **kwargs):
        result = await generate(
            self, messages, stop=stop, run_manager=run_manager, **kwargs
        )
        message = result.generations[0].message
        role = self._registration()[1]
        metadata = message.response_metadata or {}
        usage = metadata.get("token_usage") or {}
        event = {
            "event": "model_call",
            "role": role,
            "called_tools": [call.get("name") for call in message.tool_calls or []],
            "content_characters": len(_text(message.content) or ""),
            "finish_reason": metadata.get("finish_reason"),
            "token_usage": {
                key: usage[key]
                for key in (
                    "prompt_tokens",
                    "completion_tokens",
                    "total_tokens",
                    "reasoning_tokens",
                )
                if isinstance(usage.get(key), int)
            },
        }
        if (
            role == "central"
            and not message.tool_calls
            and not message.invalid_tool_calls
        ):
            event["ordinary_final_content"] = _public_copy(message.content)
        record(event)
        return result

    def completion(self, action, context, delegate_entry, result, **kwargs):
        handled = handle_success(
            self, action, context, delegate_entry, result, **kwargs
        )
        metadata = result.artifact_metadata or {}
        checks = metadata.get("quality_checks") or {}
        record(
            {
                "event": "delegate_completion",
                "agent": action.target_agent,
                "stage": action.stage,
                "completion_status": metadata.get("completion_status"),
                "stop_reason": result.stop_reason,
                "evidence_gaps": _gaps(metadata),
                "quality_checks": {
                    key: {
                        "passed": value.get("passed"),
                        "evidence_gap_count": len(value.get("evidence_gaps") or []),
                    }
                    for key, value in checks.items()
                    if isinstance(value, dict)
                },
            }
        )
        return handled

    def output_check(cls, state):
        update = check_output(state)
        messages = state.get("messages") or []
        latest = messages[-1] if messages else None
        if (
            update is not None
            and isinstance(latest, AIMessage)
            and not latest.tool_calls
            and not latest.invalid_tool_calls
        ):
            from deerflow.sp.output_contract import output_contract_gaps

            gaps = output_contract_gaps(state, _text(latest.content))
            if gaps:
                record(
                    {
                        "event": "public_format_repair",
                        "candidate_delivery": _public_copy(latest.content),
                        "revision_reasons": _gaps({"evidence_gaps": gaps}),
                    }
                )
        return update

    try:
        patch(dr2_adapter, "normalize_dr2_subagent_result", audit)
        patch(BenchmarkTrainingModel, "_agenerate", model_call)
        patch(delegate_handler.DelegateHandler, "_handle_success", completion)
        patch(
            SPFinishAvailabilityMiddleware,
            "_output_contract_update",
            classmethod(output_check),
        )
        yield
    finally:
        for owner, name, original in reversed(patches):
            setattr(owner, name, original)
