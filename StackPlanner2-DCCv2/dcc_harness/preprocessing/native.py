"""Optional adapter to the existing BenchmarkPlugin interface; no harness edits."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path

from dcc_harness.data import PublicTask

from .loaders import inside
from .pipeline import (
    digest,
    document_inventory,
    document_mode,
    file_document_inventory,
    inline_text,
    verified_samples,
)


def _validate_inline(
    context: dict,
    document: str,
    prompt: str,
    bundle: Path,
    *,
    sample_id: str | None = None,
    _verified=None,
) -> None:
    manifest, samples = verified_samples(bundle) if _verified is None else _verified
    if (
        document_mode(manifest) != "inline"
        or "retrieval" in context
        or (bundle / "index.json").exists()
    ):
        raise ValueError(
            "inline context must belong to an inline bundle without retrieval"
        )
    if (
        not document
        or digest(document.encode("utf-8")) != context.get("inline_document_sha256")
        or document not in prompt
    ):
        raise ValueError(
            "inline document content changed or is missing from the prompt"
        )
    matches = [
        item
        for item in samples
        if (sample_id is None or item["id"] == sample_id)
        and document_inventory(item) == context["documents"]
        and [rule["sha256"] for rule in item["rules"]]
        == [rule["sha256"] for rule in context["rules"]]
    ]
    if not any(inline_text(bundle, item["documents"]) == document for item in matches):
        raise ValueError("inline evidence differs from the prepared bundle")


def _ready_index(bundle: Path) -> dict:
    from .ragflow import RagflowError, validate_sample_scopes

    state = json.loads((Path(bundle) / "index.json").read_text())
    if not state.get("ready"):
        raise ValueError("sample index is not ready")
    try:
        validate_sample_scopes(state, list(state.get("scopes", {})))
    except RagflowError as exc:
        raise ValueError(str(exc)) from None
    return state


def _validate_files(
    context: dict, bundle: Path, *, sample_id: str | None = None, _verified=None
) -> None:
    manifest, samples = verified_samples(bundle) if _verified is None else _verified
    if (
        document_mode(manifest) != "files"
        or "retrieval" in context
        or (bundle / "index.json").exists()
    ):
        raise ValueError(
            "file evidence requires a file bundle without a retrieval index"
        )
    if not any(
        (sample_id is None or sample["id"] == sample_id)
        and context["documents"] == file_document_inventory(sample)
        and [r["sha256"] for r in context["rules"]]
        == [r["sha256"] for r in sample["rules"]]
        for sample in samples
    ):
        raise ValueError("file evidence context differs from the prepared documents")


def context_for_task(task, bundle: Path) -> dict:
    """Host-side CLI lookup; private Task identifiers never enter a builder."""
    bundle = Path(bundle)
    return _context_for_task(task, bundle, lambda: verified_samples(bundle))


def contexts_for_tasks(tasks, bundle: Path) -> list[dict]:
    """Check one host batch with one fresh full asset authentication."""
    bundle = Path(bundle)
    verified = None

    def verify():
        nonlocal verified
        if verified is None:
            verified = verified_samples(bundle)
        return verified

    return [_context_for_task(task, bundle, verify) for task in tasks]


def _context_for_task(task, bundle: Path, verify) -> dict:
    row = task if isinstance(task, dict) else task.to_dict()
    metadata = row["metadata"]["dcc"]
    reference = metadata["context_file"]
    if not reference.startswith("public/contexts/"):
        raise ValueError("task context must be a prepared public context file")
    content = inside(Path(bundle), reference).read_bytes()
    if digest(content) != metadata["context_sha256"]:
        raise ValueError("public context content changed after task rendering")
    context = json.loads(content)
    if context.get("schema_version") != 2:
        raise ValueError(
            "public context uses the old input contract; render tasks again"
        )
    if context.get("document_mode") == "inline":
        _validate_inline(
            context,
            row.get("document", ""),
            row["prompt"],
            Path(bundle),
            sample_id=row["id"],
            _verified=verify(),
        )
        return context
    if context.get("document_mode") == "files":
        _validate_files(context, Path(bundle), sample_id=row["id"], _verified=verify())
        return context
    state = _ready_index(bundle)
    expected = {
        **state.get("scopes", {}).get(row["id"], {}),
        "base_url": state["base_url"],
    }
    if context["retrieval"] != expected:
        raise ValueError(
            "sample knowledge-base scope changed; render tasks again before execution"
        )
    return context


def prepare_inputs(task: PublicTask, thread_id: str) -> dict:
    from dcc_harness.datasets.benchmark_plugins import stage_files

    if not isinstance(task, PublicTask):
        raise TypeError(
            "DCC input builders require PublicTask; use task.public_input()"
        )
    files = {item.name: item.text for item in task.files}
    if "dcc-context.json" not in files:
        raise ValueError(
            "DCC inputs require public rule/context files; render tasks again"
        )
    context = json.loads(files["dcc-context.json"])
    if context.get("schema_version") != 2:
        raise ValueError(
            "public context uses the old input contract; render tasks again"
        )
    inline = context.get("document_mode") == "inline"
    evidence_names = []
    if inline:
        if task.benchmark != "dcc_inline":
            raise ValueError("inline evidence requires the dcc_inline plugin")
        _validate_inline(
            context,
            task.document,
            task.prompt,
            Path(os.environ["DCC_BUNDLE"]).resolve(),
        )
    elif context.get("document_mode") == "files":
        if task.benchmark != "dcc_files" or task.document:
            raise ValueError(
                "file evidence requires the dcc_files plugin without inline text"
            )
        _validate_files(context, Path(os.environ["DCC_BUNDLE"]).resolve())
        for doc in context["documents"]:
            evidence_names.append(doc["file"])
            if (
                doc["file"] not in files
                or digest(files[doc["file"]].encode("utf-8")) != doc["sha256"]
            ):
                raise ValueError("evidence document content changed after preparation")
    else:
        if task.document:
            raise ValueError("RAGFlow inputs must not include inline document text")
        state = _ready_index(Path(os.environ["DCC_BUNDLE"]).resolve())
        matches = [
            scope
            for scope in state["scopes"].values()
            if {**scope, "base_url": state["base_url"]} == context["retrieval"]
        ]
        if len(matches) != 1:
            raise ValueError(
                "sample knowledge-base scope changed; render tasks again before execution"
            )
    names = [rule["file"] for rule in context["rules"]] + evidence_names
    if len(set(names)) != len(names) or set(files) != {*names, "dcc-context.json"}:
        raise ValueError(
            "DCC public file inventory differs from the rule/context contract"
        )
    for rule in context["rules"]:
        if digest(files[rule["file"]].encode("utf-8")) != rule["sha256"]:
            raise ValueError("rule content changed after preparation")
    return stage_files(replace(task, document="") if inline else task, thread_id)


def make_inline_plugin():
    """Short evidence stays in the prompt; rules are staged with native tools."""
    from dcc_harness.datasets.benchmark_plugins import BenchmarkPlugin

    return BenchmarkPlugin(
        name="dcc_inline",
        prepare_task=lambda task: task.prompt,
        prepare_inputs=prepare_inputs,
        skills_path=Path(__file__).resolve().parents[2] / "configs/dcc/skills-inline",
        **_evaluation_hooks(),
    )


def make_file_plugin():
    """Expose sample-local raw evidence through existing native file tools."""
    from dcc_harness.datasets.benchmark_plugins import BenchmarkPlugin

    return BenchmarkPlugin(
        name="dcc_files",
        prepare_task=lambda task: task.prompt,
        prepare_inputs=prepare_inputs,
        skills_path=Path(__file__).resolve().parents[2] / "configs/dcc/skills-files",
        **_evaluation_hooks(),
    )


def make_plugin():
    """Register with --dataset-plugin dcc_harness.preprocessing.native:make_plugin.

    Official evaluation adapters load verified private labels only in the offline
    evaluation phase. No labels or model evaluator enter the policy inputs.
    """
    from deerflow.config.tool_config import ToolConfig

    from dcc_harness.datasets.benchmark_plugins import BenchmarkPlugin

    return BenchmarkPlugin(
        name="dcc",
        prepare_task=lambda task: task.prompt,
        prepare_inputs=prepare_inputs,
        skills_path=Path(__file__).resolve().parents[2] / "configs/dcc/skills",
        tools=(
            ToolConfig(
                name="ragflow_retrieve",
                group="dcc",
                use="dcc_harness.preprocessing.native_tools:ragflow_retrieve",
            ),
        ),
        **_evaluation_hooks(),
    )


def _evaluation_hooks():
    from dcc_harness.evaluation.dcc import plugin

    return {
        "parse_answer": plugin.parse_answer,
        "score_task": plugin.score_task,
        "aggregate": plugin.aggregate,
        "setup_evaluation": plugin.setup_evaluation,
        "evaluation_resources": plugin.RESOURCES,
        "evaluation_version": "dcc-official-adapters-v1",
    }
