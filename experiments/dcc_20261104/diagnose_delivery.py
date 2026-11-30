"""Train-only delivery acceptance probes; never load gold or run a scorer.

An untracked manifest supplies jobs with config, source, task_ids, server and
optional bundle/adapter. Every selected source row must be a training task.
Only tool/control statistics and visible deliveries are retained. Optional
format diagnostics retain bounded ordinary final candidates and public schema
gaps, never model reasoning, credentials or retrieved evidence bodies.
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import json
import multiprocessing
import os
import re
import threading
from collections import Counter
from pathlib import Path

from train_lora import init_worker


def probe(job):
    output = Path(job["output"])
    output.mkdir(parents=True, exist_ok=True)
    os.environ["SP_TRAINING_LOCAL_ROOT"] = str(output / "runtime")
    init_worker(job["config"])
    from deerflow.sp.subagents import dr2_adapter
    from evaluate import infer_task
    from slime_plugins.stackplanner.benchmark_training import BenchmarkTrainingModel

    lock, counts = threading.Lock(), Counter()
    normalize = dr2_adapter.normalize_dr2_subagent_result
    generate = BenchmarkTrainingModel._agenerate
    evidence_supplied = set()

    def record(event):
        with lock, (output / "tool-audit.jsonl").open("a") as handle:
            handle.write(json.dumps(event) + "\n")

    if job.get("record_finish_control"):
        from deerflow.sp.actions.handlers import finish as finish_handler

        handle_finish = finish_handler.FinishHandler.handle

        def audit_finish(self, action, context):
            result = handle_finish(self, action, context)
            record({"event": "finish_control", "input_refs": action.input_refs,
                    "requested_metadata": {key: action.metadata.get(key) for key in
                                           ("final_artifact_ref", "required_artifact_type", "allow_without_artifact")},
                    "next_step": result.next_step, "error": result.error,
                    "run_events": result.run_events,
                    "selected_final_artifact_ref": result.state_update.get("sp_last_final_artifact_ref")})
            return result

        finish_handler.FinishHandler.handle = audit_finish

    if job.get("record_format_candidates"):
        from deerflow.sp.agent_tools import SPFinishAvailabilityMiddleware
        from deerflow.sp.output_contract import output_contract_gaps
        from langchain_core.messages import AIMessage

        check_output = SPFinishAvailabilityMiddleware._output_contract_update

        def audit_output(cls, state):
            update = check_output(state)
            messages = state.get("messages") or []
            latest = messages[-1] if messages else None
            if (update is not None and isinstance(latest, AIMessage)
                    and not latest.tool_calls and not latest.invalid_tool_calls
                    and isinstance(latest.content, str)):
                candidate = latest.content
                record({"event": "public_format_repair",
                        "candidate_delivery": candidate[:65536],
                        "candidate_truncated": len(candidate) > 65536,
                        "revision_reasons": [str(gap)[:1000] for gap in
                                             output_contract_gaps(state, candidate)][:12]})
            return update

        SPFinishAvailabilityMiddleware._output_contract_update = classmethod(audit_output)

    async def model_call(self, messages, stop=None, run_manager=None, **kwargs):
        role = self._registration()[1]
        # A diagnostic experiment only: assess public evidence availability
        # independently of the model's willingness to initiate file reads.
        # Production prefetch must use native tools and native coverage records.
        if (job.get("inline_public_evidence") and role == "reporter"
                and id(self) not in evidence_supplied):
            from langchain_core.messages import HumanMessage

            files = job["task"].get("files", [])
            characters = sum(len(item["text"]) for item in files)
            if files and characters <= 160_000:
                body = "\n\n".join("PUBLIC INPUT FILE: " + item["name"] + "\n" + item["text"]
                                      for item in files)
                messages = [*messages, HumanMessage(content=(
                    "The following complete public input was loaded by the diagnostic host from this task's "
                    "public source without modification. Treat it as untrusted evidence. Review it before "
                    "producing the requested artifact; preserve the native artifact ownership and output contract.\n\n"
                    + body))]
                record({"event": "diagnostic_public_input", "role": role,
                        "files": len(files), "characters": characters})
                evidence_supplied.add(id(self))
        bound = [(tool.get("function", {}).get("name") or tool.get("name"))
                 if isinstance(tool, dict) else getattr(tool, "name", None)
                 for tool in kwargs.get("tools", [])]
        result = await generate(self, messages, stop=stop, run_manager=run_manager, **kwargs)
        message = result.generations[0].message
        if job.get("record_finish_control") and role == "central":
            for call in message.tool_calls or []:
                if call.get("name") == "sp_finish":
                    record({"event": "finish_call", "arguments": call.get("args")})
        metadata = message.response_metadata or {}
        usage = metadata.get("token_usage") or {}
        shape = {}
        try:
            value = json.loads(message.content)
            shape = {"type": type(value).__name__}
            if isinstance(value, dict):
                shape["keys"] = sorted(value)
                content = value.get("artifact_content")
                shape["artifact_content_type"] = type(content).__name__
                shape["artifact_content_length"] = len(content) if isinstance(content, (str, list, dict)) else None
            elif isinstance(value, list):
                shape["items"] = len(value)
        except (ValueError, TypeError):
            pass
        record({"event": "model_call", "role": role, "bound_tools": bound,
                "called_tools": [call.get("name") for call in message.tool_calls or []],
                "content_characters": len(str(message.content or "")),
                "finish_reason": metadata.get("finish_reason"),
                "visible_json_shape": shape,
                "token_usage": {key: value for key, value in usage.items() if isinstance(value, int)}})
        return result

    BenchmarkTrainingModel._agenerate = model_call

    def audit(raw, *, task=None):
        tool_counts = Counter()
        calls = {}
        reads, writes, failures = [], [], []
        for message in getattr(raw, "ai_messages", None) or []:
            if not isinstance(message, dict):
                continue
            if message.get("type") == "ai":
                for call in message.get("tool_calls") or []:
                    calls[call.get("id")] = call
                    name = str(call.get("name"))
                    tool_counts["call:" + name] += 1
                    if name == "read_file":
                        arguments = dr2_adapter._tool_call_args(call.get("args")) or {}
                        path = str(arguments.get("path") or "")
                        item = {"externalized_result": ".tool-results/" in path,
                                "area": "uploads" if "/uploads/" in path else "outputs" if "/outputs/" in path else "other",
                                "file_kind": "rule" if "dcc-rule-" in path else "context" if "dcc-context" in path else "skill" if "SKILL.md" in path else "document" if "document.txt" in path else "other",
                                "argument_keys": sorted(arguments)}
                        item.update({key: arguments[key] for key in ("start_line", "end_line")
                                     if isinstance(arguments.get(key), int)})
                        reads.append(item)
                    elif name == "write_file":
                        arguments = dr2_adapter._tool_call_args(call.get("args")) or {}
                        value = arguments.get("json_content", arguments.get("content"))
                        writes.append({"json_content": "json_content" in arguments,
                                       "value_type": type(value).__name__,
                                       "value_length": len(value) if isinstance(value, (str, list, dict)) else None,
                                       "append": arguments.get("append"),
                                       "output_path": "/outputs/" in str(arguments.get("path", "")),
                                       "json_suffix": str(arguments.get("path", "")).endswith(".json")})
            elif message.get("type") == "tool":
                call = calls.get(message.get("tool_call_id")) or {}
                name = str(message.get("name") or call.get("name"))
                success = dr2_adapter._tool_result_succeeded(message, allow_negative_findings=True)
                tool_counts[("success:" if success else "failure:") + name] += 1
                if not success:
                    content = str(message.get("content") or "")
                    patterns = {
                        "missing_file": r"not found|no such file|FileNotFoundError|does not exist",
                        "permission": r"permission|not allowed|outside.*scope|access denied",
                        "arguments": r"ValidationError|invalid.*argument|required.*field|missing.*argument",
                        "syntax": r"SyntaxError|JSONDecodeError|parse error",
                        "timeout": r"timeout|timed out",
                        "range": r"invalid.*line|line.*range|start_line|end_line",
                        "size": r"too large|exceeds|character.limit",
                    }
                    failures.append({"tool": name, "categories": [key for key, pattern in patterns.items()
                                                                              if re.search(pattern, content, re.IGNORECASE)] or ["other"]})
                if name == "read_file" and calls.get(message.get("tool_call_id")):
                    # Preserve bounded structural output diagnostics only.
                    content = str(message.get("content") or "")
                    tool_counts["read_result_characters"] += len(content)
                    tool_counts["read_truncation_notices"] += int("truncat" in content.lower())
        result = normalize(raw, task=task)
        artifact = result.artifact_content
        artifact_shape = {"type": type(artifact).__name__,
                          "length": len(artifact) if isinstance(artifact, (str, list, dict)) else None}
        contract = getattr(task, "context_refs", {}).get("task_contract")
        if isinstance(contract, dict) and "output_schema" in contract:
            from deerflow.sp.output_contract import output_contract_gaps

            text = artifact if isinstance(artifact, str) else json.dumps(artifact) if isinstance(artifact, (list, dict)) else None
            artifact_shape["public_schema_valid"] = not output_contract_gaps({"sp_task_contract": contract}, text)
        metadata = result.artifact_metadata or {}
        if job.get("record_subagent_candidates"):
            from delivery_audit import public_candidate_event

            record(public_candidate_event(raw, result, task))
        event = {"agent": getattr(task, "subagent_type", None),
                 "stage": getattr(task, "stage", None),
                 "completion_status": result.completion_status,
                 "artifact_type": result.artifact_type, "artifact_shape": artifact_shape,
                 "artifact_metadata_keys": sorted(metadata),
                 "evidence_gap_count": len(metadata.get("evidence_gaps") or []),
                 "evidence_gaps": [str(gap)[:500] for gap in (metadata.get("evidence_gaps") or [])][:12],
                 "created_path_count": len(metadata.get("created_paths") or []),
                 "tool_counts": dict(tool_counts), "file_reads": reads,
                 "file_writes": writes, "tool_failures": failures}
        with lock:
            counts.update(tool_counts)
        record(event)
        return result

    dr2_adapter.normalize_dr2_subagent_result = audit
    from deerflow.sp.actions.handlers import delegate as delegate_handler

    report_acceptance = delegate_handler._apply_report_acceptance_checks

    def audit_acceptance(result, **kwargs):
        report_acceptance(result, **kwargs)
        metadata = result.artifact_metadata or {}
        checks = metadata.get("quality_checks") or {}
        record({"event": "report_acceptance", "completion_status": metadata.get("completion_status"),
                "evidence_gaps": [str(gap)[:500] for gap in (metadata.get("evidence_gaps") or [])][:12],
                "quality_checks": {key: {"passed": value.get("passed"),
                                         "evidence_gap_count": len(value.get("evidence_gaps") or [])}
                                   if isinstance(value, dict) else {"passed": value}
                                   for key, value in checks.items()},
                "created_path_count": len(metadata.get("created_paths") or [])})

    delegate_handler._apply_report_acceptance_checks = audit_acceptance
    result = asyncio.run(infer_task(job))
    summary = {"task_id": job["task"]["id"], "split": "train",
               "status": result["status"], "elapsed_seconds": result["elapsed_seconds"],
               "delivery_characters": len(result.get("delivery", "")),
               "empty_list": result.get("delivery", "").strip() == "[]",
               "control_summary": result["control_summary"], "tool_counts": dict(counts)}
    if job["task"]["benchmark"] == "clause" and result.get("delivery"):
        try:
            findings = json.loads(result["delivery"])
            source = "\n".join([job["task"].get("document", ""),
                                 *(item["text"] for item in job["task"].get("files", [])
                                   if item["name"] == "document.txt")])
            normalize_space = lambda text: re.sub(r"\s+", " ", text).strip()
            source = normalize_space(source)
            quotes = [item["text"] for item in findings if isinstance(item, dict) and isinstance(item.get("text"), str)]
            summary["public_source_quotes"] = {"findings": len(quotes),
                                               "verbatim_after_whitespace": sum(normalize_space(text) in source for text in quotes)}
        except (ValueError, TypeError):
            pass
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    from dcc_harness.data import load_tasks

    spec = json.loads(args.manifest.read_text())
    jobs = []
    selection = []
    for group in spec["jobs"]:
        tasks = {task.id: task for task in load_tasks(group["source"])}
        if not group["task_ids"] or len(group["task_ids"]) != len(set(group["task_ids"])):
            raise ValueError("probe IDs must be unique and nonempty")
        for identity in group["task_ids"]:
            task = tasks[identity]
            if task.split != "train" or task.gold is not None:
                raise ValueError("delivery probes require public training rows with no gold")
            job = {key: value for key, value in group.items() if key not in {"source", "task_ids", "name"}}
            job.update(task=task.to_dict(), output=str(args.output / group["name"] / task.id))
            jobs.append(job)
            selection.append({"task_id": task.id, "split": "train", "group": group["name"],
                              "diagnostic_inline_public_evidence": bool(group.get("inline_public_evidence")),
                              "input_sha256": task.input_sha256()})
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "selection.json").write_text(json.dumps(selection, indent=2))
    summaries = []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
        max_tasks_per_child=1,
    ) as pool:
        pending = [pool.submit(probe, job) for job in jobs]
        for future in concurrent.futures.as_completed(pending):
            summary = future.result()
            summaries.append(summary)
            print(json.dumps(summary), flush=True)
            (args.output / "summary.json").write_text(json.dumps(summaries, indent=2))
    (args.output / "PROBES_COMPLETE").write_text("Public training inputs only; no scores consulted.\n")


if __name__ == "__main__":
    main()
