"""Public input staging and actual delivery for production DCC episodes."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any
from uuid import uuid4

from .config import TrainingConfig
from .rewards import RewardResult

_ROOT = Path(__file__).resolve().parents[3]
_UPLOAD_PREFIX = "/mnt/user-data/uploads/"
_OUTPUT_PREFIX = "/mnt/user-data/outputs/"


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@lru_cache(maxsize=8)
def _tool_config_version(path):
    return _digest(Path(path).read_text(encoding="utf-8"))


@lru_cache(maxsize=8)
def _rows(path: Path) -> dict[str, dict[str, Any]]:
    rows = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            row_id = row["id"]
            if not isinstance(row_id, str) or not row_id or row_id in rows:
                raise ValueError(f"invalid or duplicate DCC row ID in {path.name}")
            rows[row_id] = row
    return rows


class DCCEpisode:
    def __init__(
        self, config: TrainingConfig, sample: Any, prompt: str, episode_id: str, *, require_shared_context: bool = True,
    ):
        self.id = episode_id
        self.record_id = f"{episode_id}:{uuid4().hex}"
        self.trace: list[dict[str, Any]] = []
        self._trace_lock = threading.Lock()
        self.team_config = {
            "actor": config.dcc_actor_policy or config.hf_checkpoint, "frozen": config.frozen_model,
            "frozen_endpoint": config.frozen_base_url, "roles": config.dcc_train_roles,
            "overrides": config.role_overrides, "role_policies": config.dcc_role_policies,
            "tool_config": _tool_config_version(config_path) if (config_path := os.environ.get("DEER_FLOW_CONFIG_PATH")) else None,
            "limits": (config.max_iterations, config.max_response_tokens, config.max_context_tokens,
                       config.max_parallel_delegates, config.subagent_max_turns),
        }
        self.base_prompt_sha256 = _digest(prompt)
        self.native_input_sha256 = None
        self.task_text = self.prompt = prompt
        self.bundle: Path | None = None
        self.public_row: dict[str, Any] | None = None
        self.sources: dict[str, dict[str, str]] = {}
        self.files: dict[str, bytes] = {}
        metadata = sample.metadata or {}
        case = metadata.get("dcc_task", {})
        if not isinstance(case, Mapping):
            raise ValueError("metadata.dcc_task must be an object")
        goal = case.get("review_goal") or metadata.get("review_goal") or _digest(prompt)
        if config.dcc_benchmark_bundle:
            self.bundle = (_ROOT / Path(config.dcc_benchmark_bundle).expanduser()).resolve()
            task_id = case.get("id") or sample.label
            public = _rows(self.bundle / "public/samples.jsonl").get(task_id)
            if public is None or case.get("dataset", public["dataset"]) != public["dataset"]:
                raise ValueError("public DCC task ID or dataset does not match the bundle")
            self.public_row = public
            self._load_sources(public)
            self._append_upload_paths()
            if question := public.get("question", "").strip():
                self.task_text = question if question in prompt else prompt
            material = tuple(sorted((row["id"], row["sha256"]) for row in public["documents"]))
            rules = tuple(sorted((row["id"], row["sha256"]) for row in public["rules"]))
            self.context = (public["dataset"], task_id, str(goal), _digest(self.prompt), material, rules)
        else:
            material = case.get("material_version") or metadata.get("material_version")
            rules = case.get("rules_version") or metadata.get("rules_version")
            if require_shared_context and (not material or not rules):
                raise ValueError("DCC custom tasks require material_version and rules_version to share a reference graph")
            version_scope = (str(material), str(rules)) if material and rules else (episode_id,)
            self.context = (str(case.get("dataset", "dcc")), str(case.get("id") or _digest(prompt)),
                            str(goal), _digest(prompt), version_scope)
            for name, source in (metadata.get("dcc_sources") or {}).items():
                content = source["text"]
                if source["version"] != _digest(content):
                    raise ValueError("DCC source content does not match its declared version")
                canonical = dict(source, source=source.get("source") or name)
                filename = Path(name).name
                if not re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9._-]{0,127}", filename):
                    filename = f"material-{_digest(name)[:16]}.txt"
                self._register_upload(name, filename, canonical, content.encode("utf-8"))
            self._append_upload_paths()

    def _append_upload_paths(self):
        paths = [filename for filename in self.files if not self.sources[filename]["text"].strip()
                 or self.sources[filename]["text"].strip() not in self.task_text]
        if paths:
            self.prompt += "\n\nPublic audit inputs available through StackPlanner's file tools:\n"
            for filename in paths:
                self.prompt += f"- {_UPLOAD_PREFIX}{filename} ({self.sources[filename]['source']})\n"

    def _register_upload(self, name, filename, source, data):
        if filename in self.files and self.sources[filename] != source:
            filename = f"material-{_digest(name)[:16]}.txt"
        for alias in (name, source["source"], filename, _UPLOAD_PREFIX + filename):
            if alias in self.sources and self.sources[alias] != source:
                raise ValueError(f"Conflicting DCC source alias {alias!r}")
            self.sources[alias] = source
        self.files[filename] = data

    def _load_sources(self, public: dict[str, Any]) -> None:
        if self.bundle is None:
            raise ValueError("DCC document sources require a benchmark bundle")
        public_root = (self.bundle / "public").resolve()
        for kind in ("documents", "rules"):
            for index, row in enumerate(public[kind]):
                name, version = row["id"], row["sha256"]
                if not re.fullmatch(r"[a-zA-Z0-9_-]+", name) or name in self.sources:
                    raise ValueError("invalid or duplicate public DCC source ID")
                path = (self.bundle / row["path"]).resolve()
                if not path.is_relative_to(public_root):
                    raise ValueError("DCC material must be inside the bundle's public directory")
                data = path.read_bytes()
                if hashlib.sha256(data).hexdigest() != version:
                    raise ValueError(f"DCC source digest mismatch for {name}")
                content = data.decode("utf-8")
                source = {"source": name, "version": version, "text": content}
                filename = f"dcc-rule-{index}.txt" if kind == "rules" else f"{name}.txt"
                self._register_upload(name, filename, source, data)

    def stage_uploads(self, thread_id: str) -> dict[str, Any]:
        if not self.files:
            return {}
        from deerflow.uploads.manager import ensure_uploads_dir

        directory = ensure_uploads_dir(thread_id)
        files = []
        for filename, data in self.files.items():
            path = directory / filename
            try:
                with path.open("xb") as handle:
                    handle.write(data)
            except FileExistsError:
                if path.is_symlink() or not path.is_file() or path.read_bytes() != data:
                    raise ValueError(f"StackPlanner upload changed during DCC retry: {filename}") from None
            files.append({"filename": filename, "path": _UPLOAD_PREFIX + filename, "size": len(data)})
        return {"files": files}

    def observe(self, event: dict[str, Any]) -> None:
        with self._trace_lock:
            self.trace.append(dict(event, episode_id=self.record_id, event_index=len(self.trace)))

    def snapshot(self) -> tuple[dict[str, Any], ...]:
        with self._trace_lock:
            return tuple(self.trace)

    def score(self, text: str, options: dict[str, Any]) -> RewardResult:
        from .dcc_scoring import score_delivery

        if self.bundle is None or self.public_row is None:
            raise ValueError("DCC built-in scoring requires a benchmark bundle")
        label = _rows(self.bundle / "private/gold.jsonl").get(self.public_row["id"])
        if label is None:
            raise ValueError("DCC private label is missing for the public task ID")
        return score_delivery(self.public_row, label, text, options)

    def manifest(
        self, *, policy: str, reward: float | None, delivery: str, delivery_path: str | None,
        termination: str, posterior_reference: bool = False,
    ) -> dict[str, Any]:
        return {
            "id": self.id,
            "record_id": self.record_id,
            "team_config": self.team_config,
            **({"split": self.public_row.get("split") if self.public_row else None,
                "input_sha256": self.native_input_sha256} if self.native_input_sha256 else {}),
            "context": self.context,
            "policy": policy,
            "posterior_reference": posterior_reference,
            "model_tier": "strong" if posterior_reference else "weak",
            "terminal_score": reward,
            "termination": termination,
            "final_answer": delivery,
            "delivery_external": delivery_path is not None,
            "delivery_path": delivery_path,
            "prompt": self.prompt,
            "task_text": self.task_text,
            "sources": self.sources,
            "trace": self.snapshot(),
        }

    def attach(self, samples: list[Any], *, policy: str, reward: float | None, delivery: str, delivery_path: str | None,
               termination: str) -> None:
        samples[0].metadata["dcc_episode"] = self.manifest(
            policy=policy, reward=reward, delivery=delivery, delivery_path=delivery_path, termination=termination,
        )


def actual_delivery(state: Mapping[str, Any], thread_id: str, fallback: str) -> tuple[str, str | None]:
    """Read the selected native final artifact when StackPlanner delivered one."""

    selected = state.get("sp_last_final_artifact_ref")
    if not selected:
        return fallback, None
    refs = state.get("sp_current_artifact_refs") or {}
    virtual = selected if isinstance(selected, str) and selected.startswith(_OUTPUT_PREFIX) else None
    candidates = [ref for ref in refs.values() if isinstance(ref, Mapping)]
    candidates.extend(ref for ref in (refs.get("_history") or ()) if isinstance(ref, Mapping))
    for ref in candidates:
        if isinstance(ref, Mapping) and selected in (ref.get("artifact_id"), ref.get("artifact_url"), ref.get("virtual_path")):
            virtual = ref.get("virtual_path") or virtual
            break
    if isinstance(virtual, str) and virtual.startswith(_OUTPUT_PREFIX):
        from deerflow.config.paths import get_paths
        from deerflow.runtime.user_context import get_effective_user_id

        base = get_paths().sandbox_outputs_dir(thread_id, user_id=get_effective_user_id()).resolve()
        path = (base / virtual.removeprefix(_OUTPUT_PREFIX)).resolve()
        if path.is_relative_to(base) and path.is_file():
            try:
                return path.read_bytes().decode("utf-8"), virtual
            except UnicodeError:
                return "", virtual
    # A selected artifact with an unresolvable location is an infrastructure failure.
    raise FileNotFoundError("StackPlanner's selected DCC delivery could not be read")
