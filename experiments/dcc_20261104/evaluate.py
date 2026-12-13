"""Paired held-out evaluation with adapter routing confined to CentralAgent.

Read fixed IDs and their original manifest from an untracked selection JSON.
Use the native graph, delivery validator and offline benchmark scorers. Frozen
specialists and auxiliary models use the same endpoint in both evaluation arms.
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import contextlib
import hashlib
import json
import multiprocessing
import os
import shutil
import subprocess
import sysconfig
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from train_lora import init_worker, post_json


def control_summary(state):
    """Record control flow without prompts, tool contents or hidden reasoning."""
    handler = state.get("sp_last_handler_result") or {}
    if not isinstance(handler, dict):
        handler = {}
    result = {
        "iteration": state.get("sp_loop_iteration"),
        "action_limit": state.get("sp_max_loop_iterations"),
        "stage": state.get("sp_current_stage"),
        "handler": {key: handler[key] for key in ("next_step", "termination", "status", "error_type")
                    if isinstance(handler.get(key), (str, bool, int))},
        "handler_error_present": bool(handler.get("error")),
    }
    contract = state.get("sp_task_contract") or {}
    required = contract.get("source_requirements") if isinstance(contract, dict) else None
    if isinstance(required, dict):
        from deerflow.sp.source_access import source_access_gaps

        access = state.get("sp_source_access") or {}
        reads, pages = access.get("reads") or {}, access.get("pages") or []
        result["source_access"] = {
            "required_files": len(required.get("files", [])),
            "required_documents": len(required.get("document_ids", [])),
            "files_read": len(reads),
            "read_ranges": sum(len(ranges) for ranges in reads.values()),
            "document_pages": len(pages),
            "inline_pages": sum(bool(page.get("inline_complete")) for page in pages),
            "externalized_pages": sum(bool(page.get("externalized_path")) for page in pages),
            "missing_items": len(source_access_gaps(state)),
        }
    memory = state.get("sp_task_memory") or {}
    entries = memory.get("entries", []) if isinstance(memory, dict) else []
    observations = []
    for entry in entries:
        if not isinstance(entry, dict) or entry.get("action") not in {"observe", "error"}:
            continue
        metadata = entry.get("metadata") or {}
        if not isinstance(metadata, dict):
            metadata = {}
        item = {key: entry[key] for key in ("actor", "action", "stage", "status")
                if isinstance(entry.get(key), str)}
        item.update({key: metadata[key] for key in (
            "completion_status", "stop_reason", "recovery_attempt", "task_kind", "requires_implementation",
        ) if isinstance(metadata.get(key), (str, bool, int))})
        for key in ("implementation_verification", "test_verification", "execution_verification"):
            verification = metadata.get(key)
            if isinstance(verification, dict) and isinstance(verification.get("passed"), bool):
                item[key + "_passed"] = verification["passed"]
        observations.append(item)
    result["observations"] = observations[-8:]
    messages = state.get("messages") or []
    for message in reversed(messages):
        if isinstance(message, dict):
            kind, calls, kwargs = message.get("type"), message.get("tool_calls", []), message.get("additional_kwargs", {})
        else:
            kind, calls, kwargs = getattr(message, "type", None), getattr(message, "tool_calls", []), getattr(message, "additional_kwargs", {})
        if kind != "ai":
            continue
        result["last_tool_names"] = [call.get("name") or call.get("function", {}).get("name") for call in calls]
        result["model_error_type"] = kwargs.get("error_type")
        break
    return result


def turn_summary(tools_schema, message, turn):
    names = [tool.get("function", {}).get("name") for tool in tools_schema or []]
    calls = []
    for call in message.get("tool_calls") or []:
        function = call.get("function", {})
        arguments = function.get("arguments") or {}
        item = {"name": function.get("name"), "argument_keys": sorted(arguments) if isinstance(arguments, dict) else []}
        if function.get("name") == "sp_delegate" and isinstance(arguments, dict):
            item.update({key: arguments[key] for key in ("target_agent", "stage") if isinstance(arguments.get(key), str)})
            metadata = arguments.get("metadata") or {}
            if isinstance(metadata, dict):
                item["tool_names"] = metadata.get("tool_names", [])
                item["skill_names"] = metadata.get("skill_names", [])
                item.update({key: metadata[key] for key in ("task_kind", "coder_task_kind", "requires_implementation")
                             if isinstance(metadata.get(key), (str, bool))})
            item["task_characters"] = len(str(arguments.get("task", "")))
        calls.append(item)
    return {"available_tools": names, "calls": calls, "content_characters": len(message.get("content") or ""),
            "input_tokens": len(turn.prompt_ids), "output_tokens": len(turn.output_ids),
            "input_token_sha256": hashlib.sha256(json.dumps(turn.prompt_ids, separators=(",", ":")).encode()).hexdigest(),
            "output_token_sha256": hashlib.sha256(json.dumps(turn.output_ids, separators=(",", ":")).encode()).hexdigest(),
            "finish_reason": turn.finish_reason, "ill_formed": turn.ill_formed}


def exception_status(error):
    """Keep policy failures in the fixed denominator; retry only infrastructure."""
    known = {
        "EpisodeDeadlineExceeded": "episode_deadline_exhausted",
        "SPCentralEmptyResponse": "empty_response",
        "SPCentralInvalidToolCall": "protocol_error",
        "SPCentralToolProtocolError": "protocol_error",
        "GraphRecursionError": "graph_recursion_capped",
        "ActionValidationError": "invalid_action",
    }
    names = [error] if isinstance(error, str) else [c.__name__ for c in type(error).__mro__]
    return next((known[name] for name in names if name in known), "infrastructure_error")


def normalize_prediction(row):
    row = dict(row)
    if row.get("status") == "runtime_error":
        row["status"] = exception_status(row.get("detail", ""))
    row.setdefault("inference_attempt", 1)
    return row


def verify_resume_manifest(inference, requested):
    """Never relabel saved predictions with a changed inference protocol."""
    path = inference / "manifest.json"
    if not path.exists():
        if (inference / "predictions.jsonl").exists():
            raise ValueError("saved predictions require their original inference manifest")
        return
    previous = json.loads(path.read_text())
    previous.setdefault("clause_syntax_grammar", False)
    previous.setdefault("clause_capped_repetition_feedback", False)
    previous.setdefault("clause_source_ready_no_reread", False)
    previous.setdefault("clause_compact_reporter", False)
    requested = {"clause_syntax_grammar": False, "clause_capped_repetition_feedback": False,
                 "clause_source_ready_no_reread": False, "clause_compact_reporter": False, **requested}
    # Enabling a passive observer changes no model input or prediction.
    keys = (set(previous) | set(requested)) - {"diagnose_delivery", "diagnose_http"}
    changed = sorted(key for key in keys if previous.get(key) != requested.get(key))
    if changed:
        raise ValueError("saved evaluation uses a different inference protocol: " + ", ".join(changed))


def needs_infrastructure_retry(row, max_retries):
    row = normalize_prediction(row)
    return (row.get("status") == "infrastructure_error"
            and row["inference_attempt"] <= max_retries)


def collect_predictions(pool, jobs, on_attempt, on_result, max_retries=2, worker=None):
    worker = worker or infer
    pending = {pool.submit(worker, job): job for job in jobs}
    while pending:
        ready, _ = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
        for future in ready:
            job = pending.pop(future)
            try:
                result = normalize_prediction(future.result())
            except Exception as exc:  # noqa: BLE001 -- audit and bound worker/transport failures.
                result = {**job.get("identity", {}), "task_id": job["task"]["id"], "status": exception_status(exc),
                          "detail": type(exc).__name__}
            result["inference_attempt"] = job.get("inference_attempt", 1)
            on_attempt(result)
            if needs_infrastructure_retry(result, max_retries):
                retry = dict(job, inference_attempt=result["inference_attempt"] + 1)
                pending[pool.submit(worker, retry)] = retry
            else:
                on_result(result)


CLAUSE_SCORING_FILES = (
    "models/roberta-large/MODEL_REVISION.json",
    "models/roberta-large/model.safetensors",
    "models/roberta-large/config.json",
    "models/roberta-large/vocab.json",
    "models/roberta-large/merges.txt",
    "nltk_data/corpora/wordnet.zip",
    "nltk_data/tokenizers/punkt/PY3/english.pickle",
    "nltk_data/tokenizers/punkt/english.pickle",
)


def verify_clause_scoring_resources(config):
    """Catch incomplete lexical-only resource roots before any model calls.

    This is a cheap presence check. The unchanged native scorer still validates
    its pinned resources and computes every official metric when scoring.
    """
    root = Path(config["reward_config"]["resource_root"]).expanduser()
    missing = [name for name in CLAUSE_SCORING_FILES if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(
            "complete CLAUSE scoring resources are required before inference; "
            "use a separate evaluation resource root when training uses lexical-only resources. "
            f"Missing under {root}: {', '.join(missing)}"
        )


def score_run(tasks, inference, output, specs, options, scoring_python=None):
    if scoring_python:
        if specs or any(task.benchmark != "clause" for task in tasks):
            raise ValueError("isolated scoring environment is reserved for native CLAUSE")
        # Keep the official Transformers pin isolated from Qwen3 inference.
        # Task objects remain host-side; labels never enter model messages.
        request = output.parent / (output.name + "-request.json")
        request.write_text(json.dumps({
            "tasks": [task.to_dict() for task in tasks],
            "inference": str(inference), "output": str(output), "options": options,
        }))
        try:
            subprocess.run([
                scoring_python, str(Path(__file__).with_name("score_clause.py")),
                "--request", str(request),
                "--native-site-packages", sysconfig.get_paths()["purelib"],
            ], check=True)
            return json.loads((output / "isolated-report.json").read_text())
        finally:
            request.unlink(missing_ok=True)
    from dcc_harness.evaluation.offline import evaluate_run

    return evaluate_run(tasks, run_dir=inference, output_dir=output,
                        specs=specs, options=options, allow_partial=True)


@contextlib.contextmanager
def bundle_scope(bundle):
    previous = os.environ.get("DCC_BUNDLE")
    if bundle:
        os.environ["DCC_BUNDLE"] = bundle
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("DCC_BUNDLE", None)
        else:
            os.environ["DCC_BUNDLE"] = previous


async def infer_task(job):
    from dcc_harness.data import Task
    from dcc_harness.datasets.benchmark_plugins import (
        build_inputs,
        configure_dataset_app,
        verify_public_source_files,
    )
    from dcc_harness.evaluation.benchmark_runner import failure_status
    from dcc_harness.evaluation.benchmarks import (
        PROTOCOL,
        DeliveryError,
        extract_delivery,
    )
    from deerflow.config.app_config import AppConfig
    from deerflow.sp.runtime import SP_SUBAGENT_REGISTRY_NAMES, make_sp_agent
    from slime_plugins.stackplanner.benchmark_data import training_plugin
    from slime_plugins.stackplanner.benchmark_training import (
        model_aliases,
        native_execution_budgets,
        native_scope,
        run_graph_safely,
    )
    from slime_plugins.stackplanner.generate import (
        _adapter_service,
        _load_training_config,
        _model_kwargs,
    )
    from slime_plugins.stackplanner.model_factory import (
        EpisodeModelFactory,
        make_openai_model_builder,
    )

    task = Task.from_dict(job["task"])
    cfg = _load_training_config()
    identity = uuid4().hex
    thread_id, run_id, user_id = (
        "eval-" + identity,
        "run-" + identity,
        "user-" + identity,
    )
    abort = threading.Event()
    server = job["server"]
    host, port = server.rsplit(":", 1)
    overrides = {"lora_path": job["adapter"]} if job["adapter"] else {}
    args = SimpleNamespace(
        hf_checkpoint=cfg.hf_checkpoint,
        sglang_router_ip=host,
        sglang_router_port=int(port),
        sglang_tool_call_parser="qwen25",
        sglang_reasoning_parser="qwen3",
        generation_kwargs=overrides,
    )
    service = _adapter_service(args, cfg)
    service.adapter.generation_kwargs = overrides
    factory = EpisodeModelFactory(
        config=cfg,
        episode_id=identity,
        policy_roles=set(SP_SUBAGENT_REGISTRY_NAMES),
        adapter=service.adapter,
        model_version=job["adapter"] or cfg.actor_model_name,
        actor_model_builder=make_openai_model_builder(
            base_url=f"http://{cfg.adapter_host}:{service.app_handle.port}/v1",
            model=cfg.actor_model_name,
            model_kwargs=_model_kwargs(cfg, evaluation=True),
        ),
        frozen_model_builder=make_openai_model_builder(
            base_url=cfg.frozen_base_url,
            model=cfg.frozen_model,
            api_key_env=cfg.frozen_api_key_env or None,
            model_kwargs=_model_kwargs(cfg, evaluation=True, frozen=True),
            recover_qwen_tool_calls=True,
            syntax_grammar_backend=job.get("syntax_grammar_backend") or cfg.frozen_syntax_grammar_backend,
        ),
    )
    plugin = training_plugin(task)
    app = configure_dataset_app(AppConfig.from_file(cfg.deer_flow_config_path), plugin)
    context = {
        "episode_id": identity,
        "thread_id": thread_id,
        "run_id": run_id,
        "user_id": user_id,
        "non_interactive": True,
        "__run_abort_event": abort,
    }
    result = {
        "task_id": task.id,
        "benchmark": task.benchmark,
        "split": task.split,
        "protocol": PROTOCOL,
        "input_sha256": task.input_sha256(),
        "status": "unfinished",
        "native_returned": False,
        "central_adapter": job["adapter"],
        "frozen_model": cfg.frozen_model,
    }
    output = Path(os.environ["SP_TRAINING_LOCAL_ROOT"]) / "eval-episodes" / run_id
    output.mkdir(parents=True)
    previous_debug_callback = service.adapter.debug_callback

    def trace_turn(_sid, _messages, tools, message, turn):
        with (output / "central-turns.jsonl").open("a") as trace:
            trace.write(json.dumps(turn_summary(tools, message, turn)) + "\n")

    service.adapter.debug_callback = trace_turn
    started = time.monotonic()
    state = {}
    semantic_reviews = []
    syntax_reviews = []
    try:
        with (
            bundle_scope(job.get("bundle")),
            model_aliases(
                app,
                factory,
                SP_SUBAGENT_REGISTRY_NAMES,
                thread_id=thread_id,
                run_id=run_id,
                abort=abort,
            ) as app,
            native_scope(app, user_id, abort),
        ):
            inputs = build_inputs(plugin, task.public_input(), thread_id, public_file_auditor=cfg.public_file_auditor)
            if job.get("execution_guidance"):
                from slime_plugins.stackplanner.prompt_guidance import attach_public_guidance

                inputs = attach_public_guidance(inputs, job["execution_guidance"])
            runtime = {
                "configurable": {
                    **context,
                    "model_name": app.models[0].name,
                    "max_concurrent_subagents": cfg.max_parallel_delegates,
                    **native_execution_budgets(cfg, public_files=task.files, app=app),
                },
                "context": context,
            }
            graph = make_sp_agent(runtime, app_config=app)
            from slime_plugins.stackplanner.quote_diagnostics import native_quote_event, quote_review_counts

            from slime_plugins.stackplanner.semantic_diagnostics import native_semantic_event
            from slime_plugins.stackplanner.syntax_diagnostics import native_syntax_event

            quote_reviews = []

            async def execute():
                nonlocal state
                with ((output / "trace.jsonl").open("w", buffering=1024 * 1024) as trace,
                      (output / "quote-review.jsonl").open("w") as quote_trace,
                      (output / "semantic-review.jsonl").open("w") as semantic_trace,
                      (output / "syntax-grammar.jsonl").open("w") as syntax_trace):
                    async for kind, payload in graph.astream(
                        inputs,
                        config={
                            "configurable": {"thread_id": thread_id},
                            "recursion_limit": max(256, cfg.max_iterations * 16),
                        },
                        context=context,
                        stream_mode=["values", "custom"],
                    ):
                        if kind == "values":
                            state = payload
                        quote_event = native_quote_event(kind, payload)
                        if quote_event is not None:
                            quote_reviews.append(quote_event)
                            quote_trace.write(json.dumps(quote_event) + "\n")
                        semantic_event = native_semantic_event(kind, payload)
                        if semantic_event is not None:
                            semantic_reviews.append(semantic_event)
                            semantic_trace.write(json.dumps(semantic_event) + "\n")
                        syntax_event = native_syntax_event(kind, payload)
                        if syntax_event is not None:
                            syntax_reviews.append(syntax_event)
                            syntax_trace.write(json.dumps(syntax_event) + "\n")
                        trace.write(
                            json.dumps(
                                {
                                    "kind": kind,
                                    **control_summary(state),
                                }
                            )
                            + "\n"
                        )

            try:
                await run_graph_safely(
                    execute(),
                    timeout=cfg.episode_timeout_seconds,
                    abort=abort,
                    run_id=run_id,
                )
            except Exception:
                if cfg.public_file_auditor is not None:
                    verify_public_source_files(task.public_input(), thread_id)
                raise
            result["native_returned"] = True
            result["quote_review"] = quote_review_counts(quote_reviews)
            if cfg.public_file_auditor is not None:
                verify_public_source_files(task.public_input(), thread_id)
            try:
                delivery, artifact = extract_delivery(
                    state, thread_id=thread_id, run_id=run_id, native_returned=True
                )
                result.update(
                    status="completed",
                    delivery=delivery,
                    final_artifact=artifact,
                    delivery_sha256=hashlib.sha256(delivery.encode()).hexdigest(),
                    delivery_source="finish_artifact"
                    if artifact
                    else "finish_text"
                    if state.get("sp_current_stage") == "finished"
                    else "native_text",
                )
            except DeliveryError as exc:
                result.update(
                    status=failure_status(state)
                    if exc.status == "unfinished"
                    else exc.status,
                    detail=type(exc).__name__,
                )
    except DeliveryError as exc:
        result.update(status=exc.status, detail=type(exc).__name__)
    except Exception as exc:  # noqa: BLE001 -- preserve failed predictions in the fixed denominator.
        result.update(status=exception_status(exc), detail=type(exc).__name__)
    finally:
        abort.set()
        try:
            await factory.abort(wait_timeout=30)
        finally:
            service.adapter.debug_callback = previous_debug_callback
    from slime_plugins.stackplanner.semantic_diagnostics import semantic_review_counts

    result["semantic_review"] = semantic_review_counts(semantic_reviews)
    from slime_plugins.stackplanner.syntax_diagnostics import syntax_grammar_counts

    result["syntax_grammar"] = syntax_grammar_counts(syntax_reviews)
    result["control_summary"] = control_summary(state)
    result["elapsed_seconds"] = time.monotonic() - started
    (output / "result.json").write_text(json.dumps(result, ensure_ascii=False))
    shutil.copytree(output, Path(job["output"]) / "episodes" / run_id)
    shutil.rmtree(output)
    return result


def infer(job):
    if not job.get("diagnose_delivery") and not job.get("diagnose_http"):
        return asyncio.run(infer_task(job))
    identity = "".join(char if char.isalnum() or char in "-_." else "_" for char in job["task"]["id"])
    output = Path(job["output"]) / "delivery-diagnostics" / ("task-" + identity) / f"attempt-{job.get('inference_attempt', 1)}"
    with contextlib.ExitStack() as observations:
        if job.get("diagnose_delivery"):
            from delivery_audit import observe_delivery

            observations.enter_context(observe_delivery(output))
        http_state = None
        if job.get("diagnose_http"):
            from experiments.dcc_clause_repair_20261119.http_audit import observe_http

            http_state = observations.enter_context(observe_http(output / "wire"))
        try:
            return asyncio.run(infer_task(job))
        finally:
            if http_state is not None:
                with contextlib.suppress(OSError):
                    (output / "http-observation.json").write_text(json.dumps(http_state))


def select_tasks(selection):
    from dcc_harness.data import load_tasks

    spec = json.loads(selection.read_text())
    mode = spec.get("selection_mode", "fixed-21")
    ids = spec.get("ids", [])
    if spec.get("training_use") is not False or not ids or len(ids) != len(set(ids)):
        raise ValueError("evaluation requires unique, explicitly non-training question IDs")
    if mode not in {"fixed-21", "full-test"}:
        raise ValueError("unknown evaluation selection mode")
    if mode == "fixed-21" and len(ids) != 21:
        raise ValueError("fixed evaluation requires 21 held-out question IDs")
    tasks = {task.id: task for task in load_tasks(spec["source"])}
    if spec.get("source_sha256") and hashlib.sha256(Path(spec["source"]).read_bytes()).hexdigest() != spec["source_sha256"]:
        raise ValueError("evaluation source differs from its frozen fingerprint")
    if mode == "full-test":
        expected = {key for key, task in tasks.items() if task.split == "test"}
        if set(ids) != expected:
            raise ValueError("full-test selection must contain every test question exactly once")
    selected = [tasks[key] for key in ids]
    if any(task.split == "train" for task in selected):
        raise ValueError("held-out evaluation cannot use training tasks")
    return selected


def bind_scoring_tasks(tasks, selection):
    """Keep private CLAUSE labels on the host, separate from generation jobs."""
    if not any(task.benchmark == "clause" for task in tasks):
        return tasks
    spec = json.loads(Path(selection).read_text())
    source = spec.get("scoring_source")
    bound = tasks
    if source:
        from dcc_harness.data import load_tasks

        private = {}
        for task in load_tasks(source):
            if task.id in private:
                raise ValueError("duplicate task ID in private scoring source")
            private[task.id] = task
        bound = []
        for task in tasks:
            label = private.get(task.id)
            if (label is None or label.benchmark != task.benchmark
                    or label.split != task.split
                    or label.input_sha256() != task.input_sha256()):
                raise ValueError("private scoring source differs from the public task")
            bound.append(label)
    if any(task.benchmark == "clause" and task.gold is None for task in bound):
        raise ValueError("CLAUSE scoring requires private annotations; set scoring_source in the selection")
    return bound


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--server", required=True)
    parser.add_argument("--syntax-grammar-backend", choices=("sglang",),
                        help="explicit frozen backend capability for opt-in syntax repair")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--bundle")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--serving-node")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--infrastructure-retries", type=int, default=2)
    parser.add_argument("--scoring-device", default="cpu")
    parser.add_argument("--scoring-python", help="isolated official CLAUSE scorer environment")
    parser.add_argument("--execution-guidance", type=Path, help="public workflow instructions applied identically to paired evaluation arms")
    parser.add_argument("--diagnose-delivery", action="store_true", help="observe bounded public final candidates and native gaps without changing inference")
    parser.add_argument("--diagnose-http", action="store_true", help="privately observe actual public HTTP messages and tool results without changing inference")
    parser.add_argument(
        "--local-root",
        type=Path,
        default=Path(tempfile.gettempdir()) / "stackplanner-evaluation",
    )
    args = parser.parse_args()
    if args.infrastructure_retries < 0:
        parser.error("--infrastructure-retries must be nonnegative")
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        parser.error("shard index must be in 0..shard-count-1")
    os.environ["SP_TRAINING_LOCAL_ROOT"] = str(args.local_root)
    init_worker(args.config)
    from dcc_harness.evaluation.benchmarks import DELIVERY_CONTRACT, PROTOCOL
    from dcc_harness.evaluation.offline import task_identity

    cfg = json.loads(Path(args.config).read_text())
    if cfg.get("mode", "central-only") != "central-only" or cfg.get("role_overrides"):
        raise ValueError("This standalone evaluator supports central-only checkpoints without role overrides")
    args.syntax_grammar_backend = args.syntax_grammar_backend or cfg.get("frozen_syntax_grammar_backend")
    from slime_plugins.stackplanner.generate import (
        _load_training_config,
        evaluation_sampling_settings,
    )

    sampling = evaluation_sampling_settings(_load_training_config())
    from slime_plugins.stackplanner.prompt_guidance import GUIDANCE_DELIVERY

    execution_guidance = args.execution_guidance.read_text().strip() if args.execution_guidance else ""
    all_tasks = select_tasks(args.selection)
    tasks = all_tasks[args.shard_index::args.shard_count]
    if not tasks:
        parser.error("selected shard is empty")
    if not args.bundle and all(task.benchmark == "clause" for task in tasks):
        verify_clause_scoring_resources(cfg)
    scoring_tasks = bind_scoring_tasks(tasks, args.selection)
    args.output.mkdir(parents=True, exist_ok=True)
    adapter_name = None
    inference = args.output / "inference"
    inference.mkdir(exist_ok=True)
    manifest = {
        "protocol": PROTOCOL,
        "phase": "inference",
        "delivery_contract": DELIVERY_CONTRACT,
        "task_inputs": [task_identity(task) for task in tasks],
        "mode": "central-only",
        "context_tokens": cfg["max_context_tokens"],
        "max_response_tokens": cfg["max_response_tokens"],
        "central_adapter": str(args.adapter) if args.adapter else None,
        "central_adapter_sha256": hashlib.sha256((args.adapter / "adapter_model.safetensors").read_bytes()).hexdigest() if args.adapter else None,
        "central_adapter_config_sha256": hashlib.sha256((args.adapter / "adapter_config.json").read_bytes()).hexdigest() if args.adapter else None,
        "frozen_model": cfg["frozen_model"],
        "harness_revision": os.environ.get("SP_HARNESS_REVISION"),
        **sampling,
        "enable_thinking": cfg["enable_thinking"],
        "frozen_enable_thinking": cfg.get("frozen_enable_thinking"),
        "frozen_repetition_penalty": cfg.get("frozen_repetition_penalty"),
        "max_iterations": cfg["max_iterations"],
        "subagent_max_turns": cfg["subagent_max_turns"],
        "subagent_timeout_seconds": cfg["subagent_timeout_seconds"],
        "max_parallel_delegates": cfg["max_parallel_delegates"],
        "native_app_config_sha256": hashlib.sha256(Path(cfg["deer_flow_config_path"]).read_bytes()).hexdigest(),
        "episode_timeout_seconds": cfg["episode_timeout_seconds"],
        "episode_deadline_policy": "keep-zero-without-resampling-v1",
        "infrastructure_retries": args.infrastructure_retries,
        "recovery_limits": {key: cfg.get(key, default) for key, default in (
            ("report_recovery_max_attempts", 3), ("delegate_recovery_max_attempts", 3),
            ("capped_delegate_recovery_max_attempts", 2))},
        "prefetch_public_sources": cfg.get("prefetch_public_sources", False),
        "public_file_auditor": cfg.get("public_file_auditor"),
        "selection_mode": json.loads(args.selection.read_text()).get("selection_mode", "fixed-21"),
        "selected_count": len(tasks),
        "full_selection_count": len(all_tasks),
        "shard_count": args.shard_count,
        "shard_index": args.shard_index,
        "execution_guidance": execution_guidance,
        "guidance_delivery": GUIDANCE_DELIVERY if execution_guidance else "none",
        "execution_guidance_sha256": hashlib.sha256(execution_guidance.encode()).hexdigest() if execution_guidance else None,
        "clause_quote_review": (
            os.environ.get("SP_CLAUSE_QUOTE_REVIEW", "").lower() in {"1", "true", "yes"}
            and all(task.benchmark == "clause" for task in tasks)
        ),
        "clause_semantic_review": (
            os.environ.get("SP_CLAUSE_SEMANTIC_REVIEW", "").lower() in {"1", "true", "yes"}
            and all(task.benchmark == "clause" for task in tasks)
        ),
        "clause_syntax_grammar": (
            os.environ.get("SP_CLAUSE_SYNTAX_GRAMMAR") == "1"
            and all(task.benchmark == "clause" for task in tasks)
        ),
        "clause_syntax_grammar_backend": args.syntax_grammar_backend,
        "clause_compact_reporter": (
            os.environ.get("SP_CLAUSE_COMPACT_REPORTER") == "1"
            and all(task.benchmark == "clause" for task in tasks)
        ),
        "clause_source_ready_no_reread": (
            os.environ.get("SP_CLAUSE_SOURCE_READY_NO_REREAD") == "1"
            and all(task.benchmark == "clause" for task in tasks)
        ),
        "clause_capped_repetition_feedback": (
            os.environ.get("SP_CLAUSE_CAPPED_REPETITION_FEEDBACK") == "1"
            and all(task.benchmark == "clause" for task in tasks)
        ),
        "diagnose_delivery": args.diagnose_delivery,
        "diagnose_http": args.diagnose_http,
    }
    verify_resume_manifest(inference, manifest)
    if (args.output / "EVALUATION_COMPLETE").exists():
        return
    (inference / "manifest.json").write_text(json.dumps(manifest, indent=2))
    predictions = inference / "predictions.jsonl"
    previous = []
    if predictions.exists():
        # A quoted contract can legally contain U+2028 inside a JSON string.
        # str.splitlines() splits that character and corrupts the JSON record.
        with predictions.open(encoding="utf-8") as stream:
            previous = [json.loads(line) for line in stream if line.strip()]
    saved = {row["task_id"]: normalize_prediction(row) for row in previous}
    done = {key for key, row in saved.items()
            if not needs_infrastructure_retry(row, args.infrastructure_retries)}
    if set(saved) - {task.id for task in tasks}:
        raise ValueError("saved evaluation contains foreign task IDs")

    def persist_predictions():
        temporary = predictions.with_suffix(".copying")
        temporary.write_text("".join(json.dumps(saved[task.id], ensure_ascii=False) + "\n"
                                     for task in tasks if task.id in saved))
        temporary.replace(predictions)

    if previous:
        persist_predictions()
    try:
        if args.adapter:
            import subprocess

            local = args.local_root / "adapters" / uuid4().hex
            shutil.copytree(args.adapter, local)
            if args.serving_node:
                subprocess.run(
                    ["ssh", "-n", args.serving_node, "mkdir", "-p", str(local.parent)], check=True
                )
                subprocess.run(
                    ["rsync", "-a", str(local), f"{args.serving_node}:{local.parent}/"],
                    check=True,
                )
            adapter_name = "eval-" + uuid4().hex
            post_json(args.server, "load_lora_adapter", {"lora_name": adapter_name, "lora_path": str(local)})
        with (
            concurrent.futures.ProcessPoolExecutor(
                max_workers=args.workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=init_worker,
                initargs=(args.config,),
            ) as pool,
            (inference / "inference-attempts.jsonl").open("a") as attempts,
        ):
            jobs = [
                {
                    "task": task.to_dict(),
                    "identity": {**task_identity(task), "protocol": PROTOCOL},
                    "server": args.server,
                    "syntax_grammar_backend": args.syntax_grammar_backend,
                    "adapter": adapter_name,
                    "bundle": args.bundle,
                    "output": str(args.output),
                    "inference_attempt": saved.get(task.id, {}).get("inference_attempt", 0) + 1,
                    "execution_guidance": execution_guidance,
                    "diagnose_delivery": args.diagnose_delivery,
                    "diagnose_http": args.diagnose_http,
                }
                for task in tasks
                if task.id not in done
            ]
            def record_attempt(result):
                attempts.write(json.dumps(result, ensure_ascii=False) + "\n")
                attempts.flush()
                saved[result["task_id"]] = result
                persist_predictions()

            def record_result(result):
                print(
                    json.dumps({"task": result["task_id"], "status": result["status"]}),
                    flush=True,
                )
            collect_predictions(pool, jobs, record_attempt, record_result,
                                max_retries=args.infrastructure_retries)
        options = {}
        specs = ()
        if args.bundle:
            benchmark = tasks[0].benchmark
            from slime_plugins.stackplanner.benchmark_data import _DCC_PLUGINS

            specs = (_DCC_PLUGINS[benchmark],)
            reward_options = cfg["reward_config"]
            options = {
                benchmark: {
                    "bundle": args.bundle,
                    "datasets": reward_options.get("datasets", {}),
                }
            }
        else:
            options = {
                "clause": {
                    "resource_root": cfg["reward_config"]["resource_root"],
                    "device": args.scoring_device,
                    "batch_size": 8,
                }
            }
        scoring = args.output / f"scoring-{uuid4().hex[:8]}"
        report = score_run(scoring_tasks, inference, scoring, specs, options, args.scoring_python)
        (args.output / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2)
        )
        shutil.copyfile(scoring / "scores.jsonl", args.output / "scores.jsonl")
        if any(
            value == "evaluation_error" for value in report.get("status_counts", {})
        ):
            raise RuntimeError(
                "official scoring infrastructure failed; preserved predictions can be rescored"
            )
        (args.output / "EVALUATION_COMPLETE").write_text(
            f"{len(tasks)} fixed questions; see selection provenance, failures and scored coverage in report.json\n"
        )
    finally:
        if adapter_name:
            post_json(args.server, "unload_lora_adapter", {"lora_name": adapter_name})


if __name__ == "__main__":
    main()
