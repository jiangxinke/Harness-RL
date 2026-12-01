#!/usr/bin/env python3
"""Self-bootstrap reference sampler and three-gate quality filter for Potential-RL.

Supports both Round 0 (base policy) and Round 1 (post-step-100 LoRA policy)
self-bootstrapped reference collection with:
  1. Adaptive Pass@K sampling (first pass K=8; automatic second pass +8 up to 16
     on questions with zero passing trajectories).
  2. Resumable JSONL checkpointing keyed by (question_id, pass_index, attempt_index).
  3. Three-gate quality filter (strict binary score == 1.0 & clean completion,
     non-empty grounded evidence facts, and non-empty dcc_replay checks).
  4. Multi-path consensus ranking selecting up to ``max_per_question`` concise
     high-consensus trajectories per question (with optional prior-round merge).
  5. Versioned bundle export (``strong_refs_self_r{round}.tar.zst``, SHA256
     manifest, and coverage audit JSON broken down by NBA complexity and FinRE
     error category).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import time
from collections import Counter, defaultdict
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _candidate in (_REPO_ROOT, _REPO_ROOT / "slime"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

from slime_plugins.stackplanner.dcc_replay import replay_group  # noqa: E402

_DISALLOWED_TERMINATIONS = frozenset(
    {
        "loop_capped",
        "repetition_capped",
        "unfinished",
        "timeout",
        "timed_out",
        "error",
        "failed",
        "cancelled",
        "max_steps",
    }
)


@dataclass(frozen=True, slots=True)
class GateDecision:
    passed: bool
    reasons: tuple[str, ...]
    grounded_fact_count: int = 0
    check_count: int = 0
    verification_check_count: int = 0
    decision_count: int = 0
    check_keys: tuple[str, ...] = ()
    check_kinds: dict[str, int] = field(default_factory=dict)


def _check_kind(check: Any) -> str:
    if isinstance(check, Mapping):
        return str(check.get("kind") or check.get("scope") or "unknown")
    verdict = str(getattr(check, "verdict", "") or "").strip().lower()
    if verdict in {"satisfied", "violated", "not_applicable"}:
        return "verification"
    scope = str(getattr(check, "scope", "") or "").strip().lower()
    return scope or "evidence"


def _canonical_check_key(check: Any) -> str:
    kind = _check_kind(check)
    if isinstance(check, Mapping):
        target = check.get("target")
        if isinstance(target, (list, tuple)):
            target_str = "|".join(str(x) for x in target)
        else:
            target_str = str(target or "")
        desc = str(check.get("id") or check.get("key") or target_str)
        return f"{kind}:{desc}"
    scope = str(getattr(check, "scope", "") or "")
    cid = str(getattr(check, "id", "") or getattr(check, "object", "") or "")
    return f"{kind}:{scope}:{cid}"


def _prepare_reference_episode(
    episode: Mapping[str, Any],
    *,
    round_index: int = 0,
    model_name: str | None = None,
) -> dict[str, Any]:
    prepared = dict(episode)
    ctx = prepared.get("context")
    if isinstance(ctx, list):
        prepared["context"] = tuple(ctx)
    prepared["posterior_reference"] = True
    prepared["model_tier"] = "strong"
    prepared["reference_source_kind"] = "self_bootstrap"
    prepared["bootstrap_round"] = int(round_index)
    if model_name and not prepared.get("model"):
        prepared["model"] = model_name
    if "production_episode_id" not in prepared and "id" in prepared:
        prepared["production_episode_id"] = prepared["id"]
    if "record_id" not in prepared and "id" in prepared:
        prepared["record_id"] = prepared["id"]
    return prepared


def _episode_for_json(episode: Mapping[str, Any]) -> dict[str, Any]:
    """Convert tuple contexts/sets into JSON-serializable structures."""

    def _convert(value: Any) -> Any:
        if isinstance(value, tuple):
            return [_convert(v) for v in value]
        if isinstance(value, list):
            return [_convert(v) for v in value]
        if isinstance(value, set):
            return sorted(_convert(v) for v in value)
        if isinstance(value, dict):
            return {str(k): _convert(v) for k, v in value.items()}
        return value

    return _convert(dict(episode))


def _count_grounded_facts(
    lanes: Sequence[Mapping[str, Any]],
    checks: Sequence[Any] = (),
) -> tuple[int, int]:
    """Count unique non-claim grounded facts, verifications, and check evidence proofs."""
    facts: set[Any] = set()
    decisions = 0
    for lane in lanes:
        decisions += len(lane.get("actions") or ())
        for state in lane.get("states") or ():
            state_facts = getattr(state, "facts", None)
            state_verif = getattr(state, "verification", None)
            if state_facts is None and isinstance(state, Mapping):
                state_facts = state.get("facts") or ()
                state_verif = state.get("verification") or ()
            for item in state_facts or ():
                # Explicit submitted verdicts ("claim", ...) do not count as grounded evidence.
                if isinstance(item, (tuple, list)) and item and item[0] == "claim":
                    continue
                facts.add(item)
            for item in state_verif or ():
                facts.add(("verification", item))
    for check in checks:
        proofs = check.get("proofs", ()) if isinstance(check, Mapping) else getattr(check, "proofs", ())
        for proof in proofs or ():
            ev_items = (
                proof.get("evidence", ())
                if isinstance(proof, Mapping)
                else getattr(proof, "evidence", ())
            )
            ver_items = (
                proof.get("verdict_evidence", ())
                if isinstance(proof, Mapping)
                else getattr(proof, "verdict_evidence", ())
            )
            for ev in (*(ev_items or ()), *(ver_items or ())):
                src = ev.get("source") if isinstance(ev, Mapping) else getattr(ev, "source", None)
                ver = ev.get("version") if isinstance(ev, Mapping) else getattr(ev, "version", None)
                span = ev.get("span") if isinstance(ev, Mapping) else getattr(ev, "span", None)
                if src or ver or span:
                    facts.add(("evidence", src, ver, span))
    return len(facts), decisions


def evaluate_candidate_gates(
    episode: Mapping[str, Any],
    *,
    min_evidence_facts: int = 1,
    min_checks: int = 1,
    round_index: int = 0,
) -> GateDecision:
    """Apply the three-gate self-bootstrap admission check to one candidate DCCEpisode."""
    reasons: list[str] = []

    # Gate 1: strict terminal accuracy == 1.0 and clean completion status.
    score = episode.get("terminal_score")
    if not isinstance(score, (int, float)) or isinstance(score, bool) or abs(float(score) - 1.0) > 1e-9:
        reasons.append("strict_score_not_one")

    termination = str(episode.get("termination") or "").strip().lower()
    if termination != "completed" or termination in _DISALLOWED_TERMINATIONS:
        reasons.append(f"unclean_termination:{termination or 'missing'}")

    meta = episode.get("metadata") if isinstance(episode.get("metadata"), Mapping) else {}
    for flag in ("loop_capped", "repetition_capped", "unfinished"):
        if meta.get(flag) or episode.get(flag):
            reasons.append(f"flagged:{flag}")

    if episode.get("missing"):
        reasons.append("missing_trace_artifacts")

    trace = episode.get("trace")
    if not isinstance(trace, list) or not trace:
        reasons.append("empty_trace")

    if reasons:
        return GateDecision(passed=False, reasons=tuple(reasons))

    # Gate 2 & Gate 3: replay with preserved dcc_replay to verify grounded facts & checks.
    prepared = _prepare_reference_episode(episode, round_index=round_index)
    try:
        lanes, checks = replay_group([prepared])
    except Exception as exc:  # noqa: BLE001
        return GateDecision(passed=False, reasons=(f"replay_error:{type(exc).__name__}",))

    grounded_count, decision_count = _count_grounded_facts(lanes, checks)
    if grounded_count < min_evidence_facts:
        reasons.append("empty_grounded_evidence")

    check_keys = tuple(sorted({_canonical_check_key(c) for c in checks}))
    kind_counts = Counter(_check_kind(c) for c in checks)
    if len(checks) < min_checks:
        reasons.append("empty_checks")

    return GateDecision(
        passed=not reasons,
        reasons=tuple(reasons),
        grounded_fact_count=grounded_count,
        check_count=len(checks),
        verification_check_count=int(kind_counts.get("verification", 0)),
        decision_count=decision_count,
        check_keys=check_keys,
        check_kinds=dict(kind_counts),
    )


def select_consensus_references(
    passing_candidates: Sequence[tuple[dict[str, Any], GateDecision]],
    *,
    max_per_question: int = 3,
) -> list[tuple[dict[str, Any], GateDecision]]:
    """Rank gate-passing candidates for one question by multi-path consensus and conciseness."""
    if not passing_candidates or max_per_question <= 0:
        return []

    # Deduplicate by episode identity keeping the richer/more concise copy.
    dedup: dict[str, tuple[dict[str, Any], GateDecision]] = {}
    for ep, dec in passing_candidates:
        ep_id = str(ep.get("record_id") or ep.get("id") or "")
        if ep_id not in dedup or dec.check_count > dedup[ep_id][1].check_count:
            dedup[ep_id] = (ep, dec)
    items = list(dedup.values())

    # Count across how many passing candidates each canonical check appears.
    check_doc_freq: Counter[str] = Counter()
    for _, dec in items:
        for key in set(dec.check_keys):
            check_doc_freq[key] += 1

    def _rank_key(entry: tuple[dict[str, Any], GateDecision]) -> tuple[int, int, int, int, str]:
        ep, dec = entry
        # Sum of peer consensus hits (only checks corroborated by >=2 paths score >0 when N>=2).
        consensus_score = sum(max(0, check_doc_freq[k] - 1) for k in set(dec.check_keys))
        return (
            consensus_score,
            dec.verification_check_count,
            dec.check_count,
            -dec.decision_count,
            str(ep.get("record_id") or ep.get("id") or ""),
        )

    ranked = sorted(items, key=_rank_key, reverse=True)
    return ranked[:max_per_question]


def _task_metadata_buckets(task: Mapping[str, Any]) -> tuple[str, str]:
    dataset = str(task.get("dataset") or (task.get("context")[0] if isinstance(task.get("context"), (list, tuple)) and task.get("context") else "unknown"))
    if dataset == "rulearena_nba":
        comp = task.get("complexity")
        if comp is None:
            comp = (task.get("metadata") or {}).get("complexity", "unknown")
        return dataset, f"complexity_{comp}"
    if dataset == "finauditing_finre":
        label = task.get("error_class") or task.get("label_class") or task.get("category")
        if label is None:
            meta = task.get("metadata") or {}
            label = meta.get("error_class") or meta.get("label") or meta.get("category") or "unknown"
        return dataset, str(label)
    return dataset, "default"


def build_coverage_audit(
    tasks: Sequence[Mapping[str, Any]],
    attempt_records: Sequence[Mapping[str, Any]],
    selected_by_question: Mapping[str, Sequence[tuple[dict[str, Any], GateDecision]]],
    *,
    round_index: int = 0,
) -> dict[str, Any]:
    """Produce a structured coverage & gate-survival audit report."""
    attempts_by_q: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    gate_failures: Counter[str] = Counter()
    for rec in attempt_records:
        q_id = str(rec.get("question_id") or "")
        attempts_by_q[q_id].append(rec)
        for reason in rec.get("gate_reasons") or ():
            gate_failures[str(reason)] += 1

    overall = {
        "total_questions": len(tasks),
        "covered_questions": 0,
        "uncovered_questions": 0,
        "second_pass_triggered": 0,
        "second_pass_rescued": 0,
        "total_attempts": len(attempt_records),
        "total_selected_references": 0,
        "sum_checks": 0,
        "sum_verification_checks": 0,
    }
    by_dataset: dict[str, dict[str, Any]] = {}
    by_stratum: dict[str, dict[str, Any]] = {}

    def _bucket(container: dict[str, dict[str, Any]], key: str) -> dict[str, Any]:
        return container.setdefault(
            key,
            {
                "questions": 0,
                "covered": 0,
                "second_pass_triggered": 0,
                "second_pass_rescued": 0,
                "selected_references": 0,
                "sum_checks": 0,
                "sum_verification_checks": 0,
            },
        )

    for task in tasks:
        q_id = str(task.get("question_id") or task.get("id") or "")
        dataset, stratum = _task_metadata_buckets(task)
        ds_bucket = _bucket(by_dataset, dataset)
        st_bucket = _bucket(by_stratum, f"{dataset}:{stratum}")

        ds_bucket["questions"] += 1
        st_bucket["questions"] += 1

        q_attempts = attempts_by_q.get(q_id, [])
        had_pass2 = any(int(a.get("pass_index", 1)) >= 2 for a in q_attempts)
        pass1_passed = any(int(a.get("pass_index", 1)) == 1 and bool(a.get("gate_passed")) for a in q_attempts)
        selected = selected_by_question.get(q_id, ())
        covered = len(selected) > 0

        if had_pass2:
            overall["second_pass_triggered"] += 1
            ds_bucket["second_pass_triggered"] += 1
            st_bucket["second_pass_triggered"] += 1
            if covered and not pass1_passed:
                overall["second_pass_rescued"] += 1
                ds_bucket["second_pass_rescued"] += 1
                st_bucket["second_pass_rescued"] += 1

        if covered:
            overall["covered_questions"] += 1
            ds_bucket["covered"] += 1
            st_bucket["covered"] += 1
            n_sel = len(selected)
            avg_checks = sum(dec.check_count for _, dec in selected) / n_sel
            avg_verif = sum(dec.verification_check_count for _, dec in selected) / n_sel
            overall["total_selected_references"] += n_sel
            overall["sum_checks"] += avg_checks
            overall["sum_verification_checks"] += avg_verif
            ds_bucket["selected_references"] += n_sel
            ds_bucket["sum_checks"] += avg_checks
            ds_bucket["sum_verification_checks"] += avg_verif
            st_bucket["selected_references"] += n_sel
            st_bucket["sum_checks"] += avg_checks
            st_bucket["sum_verification_checks"] += avg_verif
        else:
            overall["uncovered_questions"] += 1

    def _finalize(bucket: dict[str, Any], total_key: str = "questions", cov_key: str = "covered") -> dict[str, Any]:
        total = bucket[total_key]
        cov = bucket[cov_key]
        out = dict(bucket)
        out["coverage_rate"] = (cov / total) if total else 0.0
        out["mean_checks_per_covered_question"] = (out.pop("sum_checks") / cov) if cov else 0.0
        out["mean_verification_checks_per_covered_question"] = (out.pop("sum_verification_checks") / cov) if cov else 0.0
        return out

    return {
        "round_index": int(round_index),
        "overall": _finalize(overall, total_key="total_questions", cov_key="covered_questions"),
        "by_dataset": {k: _finalize(v) for k, v in sorted(by_dataset.items())},
        "by_stratum": {k: _finalize(v) for k, v in sorted(by_stratum.items())},
        "gate_failure_counts": dict(sorted(gate_failures.items())),
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_tar_zst(archive_path: Path, members: Mapping[str, bytes]) -> None:
    """Create a deterministic ``.tar.zst`` archive using zstandard (or zstd CLI)."""
    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w") as tf:
        for name, payload in sorted(members.items()):
            info = tarfile.TarInfo(name=name)
            info.size = len(payload)
            info.mtime = 0
            tf.addfile(info, io.BytesIO(payload))
    raw_tar = tar_buf.getvalue()

    try:
        import zstandard as zstd  # type: ignore[import-not-found]

        compressor = zstd.ZstdCompressor(level=6)
        archive_path.write_bytes(compressor.compress(raw_tar))
        return
    except ImportError:
        pass

    proc = subprocess.run(
        ["zstd", "-q", "-f", "-o", str(archive_path)],
        input=raw_tar,
        check=False,
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to create zstd archive {archive_path}: {proc.stderr.decode(errors='replace')}")


def load_reference_bundle(path: Path) -> list[dict[str, Any]]:
    """Load exported self-bootstrap references from JSON, JSON.GZ, or TAR.ZST."""
    path = Path(path)
    if path.name.endswith(".tar.zst"):
        try:
            import zstandard as zstd  # type: ignore[import-not-found]

            raw_tar = zstd.ZstdDecompressor().decompress(path.read_bytes())
        except ImportError:
            proc = subprocess.run(["zstd", "-d", "-c", str(path)], check=True, capture_output=True)
            raw_tar = proc.stdout
        with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:") as tf:
            for member in tf.getmembers():
                if member.name.endswith(".json") and "references" in member.name:
                    extracted = tf.extractfile(member)
                    if extracted is not None:
                        return json.loads(extracted.read().decode("utf-8"))
        raise ValueError(f"No references JSON found inside {path}")

    import gzip

    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        data = json.load(handle)
    if isinstance(data, list):
        return data
    raise ValueError(f"Expected JSON array of reference episodes in {path}")


def write_reference_bundle(
    selected_episodes: Sequence[Mapping[str, Any]],
    audit: Mapping[str, Any],
    *,
    output_dir: Path,
    round_index: int,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Emit versioned references JSON, ``strong_refs_self_r{round}.tar.zst``, SHA256, and audit JSON."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    normalized = [
        _episode_for_json(_prepare_reference_episode(ep, round_index=round_index, model_name=model_name))
        for ep in selected_episodes
    ]
    stem = f"strong_refs_self_r{int(round_index)}"
    refs_json_path = output_dir / f"{stem}.references.json"
    audit_json_path = output_dir / f"coverage_audit_r{int(round_index)}.json"
    archive_path = output_dir / f"{stem}.tar.zst"
    sha_path = output_dir / f"{stem}.sha256"

    refs_bytes = (json.dumps(normalized, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    audit_bytes = (json.dumps(dict(audit), ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    refs_json_path.write_bytes(refs_bytes)
    audit_json_path.write_bytes(audit_bytes)

    _write_tar_zst(
        archive_path,
        {
            f"{stem}/references.json": refs_bytes,
            f"{stem}/coverage_audit.json": audit_bytes,
        },
    )

    manifest_entries = {
        archive_path.name: _sha256_file(archive_path),
        refs_json_path.name: _sha256_file(refs_json_path),
        audit_json_path.name: _sha256_file(audit_json_path),
    }
    sha_lines = [f"{digest}  {name}" for name, digest in sorted(manifest_entries.items())]
    sha_path.write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    return {
        "archive_path": str(archive_path),
        "references_json_path": str(refs_json_path),
        "audit_json_path": str(audit_json_path),
        "sha256_path": str(sha_path),
        "sha256": manifest_entries,
        "selected_count": len(normalized),
    }


class BootstrapCheckpointStore:
    """Append-only resumable JSONL store for self-bootstrap rollout attempts."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.records: dict[tuple[str, int, int], dict[str, Any]] = {}
        if self.path.is_file():
            with self.path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    key = (str(row["question_id"]), int(row["pass_index"]), int(row["attempt_index"]))
                    self.records[key] = row

    def has(self, question_id: str, pass_index: int, attempt_index: int) -> bool:
        return (str(question_id), int(pass_index), int(attempt_index)) in self.records

    def append(self, row: Mapping[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = _episode_for_json(row)
        key = (str(payload["question_id"]), int(payload["pass_index"]), int(payload["attempt_index"]))
        self.records[key] = payload
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
            handle.flush()

    def all_records(self) -> list[dict[str, Any]]:
        return [self.records[k] for k in sorted(self.records)]


async def run_self_bootstrap(
    tasks: Sequence[Mapping[str, Any]],
    sampler: Callable[[Mapping[str, Any], int, int], Awaitable[dict[str, Any]]] | None,
    *,
    checkpoint_path: Path,
    output_dir: Path,
    round_index: int = 0,
    first_pass_rollouts: int = 8,
    second_pass_rollouts: int = 8,
    max_per_question: int = 3,
    min_evidence_facts: int = 1,
    min_checks: int = 1,
    prior_references: Sequence[Mapping[str, Any]] = (),
    model_name: str | None = None,
    concurrency: int = 8,
    filter_only: bool = False,
) -> dict[str, Any]:
    """Execute resumable two-pass self-bootstrap sampling, 3-gate filtering, and archival."""
    store = BootstrapCheckpointStore(checkpoint_path)
    sem = asyncio.Semaphore(max(1, int(concurrency)))

    async def _run_pass(pass_tasks: Sequence[Mapping[str, Any]], pass_index: int, count: int) -> None:
        if filter_only or count <= 0:
            return
        if sampler is None:
            raise ValueError("sampler is required unless filter_only=True")

        async def _one(task: Mapping[str, Any], attempt_index: int) -> None:
            q_id = str(task.get("question_id") or task.get("id") or "")
            if store.has(q_id, pass_index, attempt_index):
                return
            async with sem:
                started = time.monotonic()
                episode = await sampler(task, pass_index, attempt_index)
                decision = evaluate_candidate_gates(
                    episode,
                    min_evidence_facts=min_evidence_facts,
                    min_checks=min_checks,
                    round_index=round_index,
                )
                store.append(
                    {
                        "question_id": q_id,
                        "pass_index": pass_index,
                        "attempt_index": attempt_index,
                        "elapsed_s": round(time.monotonic() - started, 3),
                        "gate_passed": decision.passed,
                        "gate_reasons": list(decision.reasons),
                        "gate_metrics": asdict(decision),
                        "episode": episode,
                    }
                )

        coros = [_one(task, idx) for task in pass_tasks for idx in range(count)]
        await asyncio.gather(*coros)

    # Pass 1 across all tasks.
    await _run_pass(tasks, pass_index=1, count=first_pass_rollouts)

    # Evaluate Pass 1 survival to identify 0/K hard tasks for automatic Pass 2.
    passed_in_pass1: set[str] = set()
    for row in store.all_records():
        if int(row.get("pass_index", 1)) != 1:
            continue
        ep = row.get("episode")
        if not isinstance(ep, Mapping):
            continue
        dec = evaluate_candidate_gates(
            ep,
            min_evidence_facts=min_evidence_facts,
            min_checks=min_checks,
            round_index=round_index,
        )
        if dec.passed:
            passed_in_pass1.add(str(row["question_id"]))

    hard_tasks = [t for t in tasks if str(t.get("question_id") or t.get("id") or "") not in passed_in_pass1]
    if hard_tasks and second_pass_rollouts > 0:
        await _run_pass(hard_tasks, pass_index=2, count=second_pass_rollouts)

    # Collect & gate all attempts (plus optional prior-round references for Round 1 merge).
    passing_by_q: dict[str, list[tuple[dict[str, Any], GateDecision]]] = defaultdict(list)
    normalized_attempts: list[dict[str, Any]] = []
    for row in store.all_records():
        q_id = str(row["question_id"])
        ep = row.get("episode")
        if not isinstance(ep, Mapping):
            continue
        dec = evaluate_candidate_gates(
            ep,
            min_evidence_facts=min_evidence_facts,
            min_checks=min_checks,
            round_index=round_index,
        )
        normalized_attempts.append(
            {
                "question_id": q_id,
                "pass_index": int(row.get("pass_index", 1)),
                "attempt_index": int(row.get("attempt_index", 0)),
                "gate_passed": dec.passed,
                "gate_reasons": list(dec.reasons),
            }
        )
        if dec.passed:
            passing_by_q[q_id].append((dict(ep), dec))

    for prior_ep in prior_references:
        if not isinstance(prior_ep, Mapping):
            continue
        ctx = prior_ep.get("context")
        q_id = str(prior_ep.get("question_id") or (ctx[1] if isinstance(ctx, (list, tuple)) and len(ctx) >= 2 else ""))
        if not q_id:
            continue
        dec = evaluate_candidate_gates(
            prior_ep,
            min_evidence_facts=min_evidence_facts,
            min_checks=min_checks,
            round_index=round_index,
        )
        if dec.passed:
            passing_by_q[q_id].append((dict(prior_ep), dec))

    selected_by_q: dict[str, list[tuple[dict[str, Any], GateDecision]]] = {}
    selected_flat: list[dict[str, Any]] = []
    for task in tasks:
        q_id = str(task.get("question_id") or task.get("id") or "")
        chosen = select_consensus_references(passing_by_q.get(q_id, ()), max_per_question=max_per_question)
        if chosen:
            selected_by_q[q_id] = chosen
            selected_flat.extend(ep for ep, _ in chosen)

    audit = build_coverage_audit(tasks, normalized_attempts, selected_by_q, round_index=round_index)
    bundle = write_reference_bundle(
        selected_flat,
        audit,
        output_dir=output_dir,
        round_index=round_index,
        model_name=model_name,
    )
    return {"audit": audit, "bundle": bundle}


def _load_tasks_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _make_benchmark_sampler(
    *,
    endpoints: Sequence[str],
    model_name: str,
    lora_adapter: str | None,
    temperature: float,
    top_p: float,
    round_index: int,
) -> Callable[[Mapping[str, Any], int, int], Awaitable[dict[str, Any]]]:
    """Build a live multi-role sampler calling StackPlanner benchmark_training.generate."""
    if not endpoints:
        raise ValueError("At least one --endpoints URL is required for live sampling")

    from slime_plugins.stackplanner.benchmark_training import generate as sp_generate

    counter = 0

    async def _sample(task: Mapping[str, Any], pass_index: int, attempt_index: int) -> dict[str, Any]:
        nonlocal counter
        endpoint = endpoints[counter % len(endpoints)]
        counter += 1
        q_id = str(task.get("question_id") or task.get("id") or "")
        ep_id = f"self-r{round_index}-{q_id}-p{pass_index}-a{attempt_index}"
        prompt_payload = {
            "prompt": task.get("prompt") or task.get("question") or "",
            "metadata": dict(task),
        }
        sampling_params = {
            "temperature": float(temperature),
            "top_p": float(top_p),
            "model": lora_adapter or model_name,
            "base_url": endpoint,
            "episode_id": ep_id,
            "record_dcc_trace": True,
        }
        result = await sp_generate(args=None, sample=prompt_payload, sampling_params=sampling_params)
        samples = result if isinstance(result, list) else [result]
        for s in samples:
            meta = getattr(s, "metadata", None) if not isinstance(s, Mapping) else s.get("metadata")
            if isinstance(meta, Mapping) and isinstance(meta.get("dcc_episode"), Mapping):
                ep = dict(meta["dcc_episode"])
                ep["id"] = ep_id
                ep["record_id"] = ep_id
                ep["production_episode_id"] = ep_id
                return ep
        raise RuntimeError(f"Sampler did not attach dcc_episode metadata for {ep_id}")

    return _sample


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Self-bootstrap reference sampler and quality gate for Potential-RL")
    parser.add_argument("--tasks-jsonl", type=Path, required=True, help="Training tasks JSONL file")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for output bundle and audit JSON")
    parser.add_argument("--checkpoint-jsonl", type=Path, default=None, help="Resumable JSONL attempt store")
    parser.add_argument("--round", type=int, default=0, help="Bootstrap round index (0 or 1)")
    parser.add_argument("--endpoints", type=str, default=os.environ.get("SP_BOOTSTRAP_ENDPOINTS", ""), help="Comma-separated inference base URLs")
    parser.add_argument("--model", type=str, default="Qwen3-30B-A3B", help="Base model identifier")
    parser.add_argument("--lora-adapter", type=str, default=None, help="Optional LoRA adapter alias for Round 1 refresh")
    parser.add_argument("--first-pass-rollouts", type=int, default=8, help="Rollouts per question in Pass 1")
    parser.add_argument("--second-pass-rollouts", type=int, default=8, help="Additional rollouts on 0/K questions in Pass 2")
    parser.add_argument("--max-per-question", type=int, default=3, help="Maximum high-consensus references kept per question")
    parser.add_argument("--min-evidence-facts", type=int, default=1, help="Minimum grounded non-claim facts required")
    parser.add_argument("--min-checks", type=int, default=1, help="Minimum dcc_replay checks required")
    parser.add_argument("--temperature", type=float, default=0.75, help="Sampling temperature")
    parser.add_argument("--top-p", type=float, default=1.0, help="Sampling top_p")
    parser.add_argument("--concurrency", type=int, default=8, help="Max concurrent rollout requests")
    parser.add_argument("--prior-archive", type=Path, default=None, help="Optional Round 0 bundle (.tar.zst or .json) to merge")
    parser.add_argument("--filter-only", action="store_true", help="Skip live sampling and only gate/bundle existing checkpoint JSONL")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    tasks = _load_tasks_jsonl(args.tasks_jsonl)
    checkpoint_path = args.checkpoint_jsonl or (args.output_dir / f"bootstrap_attempts_r{args.round}.jsonl")
    prior_refs = load_reference_bundle(args.prior_archive) if args.prior_archive else ()
    endpoints = [e.strip() for e in args.endpoints.split(",") if e.strip()]
    sampler = None
    if not args.filter_only:
        sampler = _make_benchmark_sampler(
            endpoints=endpoints,
            model_name=args.model,
            lora_adapter=args.lora_adapter,
            temperature=args.temperature,
            top_p=args.top_p,
            round_index=args.round,
        )
    summary = asyncio.run(
        run_self_bootstrap(
            tasks,
            sampler,
            checkpoint_path=checkpoint_path,
            output_dir=args.output_dir,
            round_index=args.round,
            first_pass_rollouts=args.first_pass_rollouts,
            second_pass_rollouts=args.second_pass_rollouts,
            max_per_question=args.max_per_question,
            min_evidence_facts=args.min_evidence_facts,
            min_checks=args.min_checks,
            prior_references=prior_refs,
            model_name=args.lora_adapter or args.model,
            concurrency=args.concurrency,
            filter_only=args.filter_only,
        )
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
