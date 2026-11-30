"""Read historical raw DCC rollouts for posterior reconstruction and reference induction."""

from __future__ import annotations

import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
_DATASETS = {"rulearena_nba", "finauditing_finre", "finauditing_finmr", "finauditing_finsm"}


def archive_paths(paths):
    return tuple(sorted({str((_ROOT / Path(path).expanduser()).resolve()) for path in paths}))


def _open(path):
    return (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8")


def _jsonl(path):
    with _open(path) as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def _archive_file(path):
    for candidate in (path, Path(str(path) + ".gz")):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(path)


def _score(prediction, score, dataset):
    task = prediction["task_id"]
    if (score["benchmark"], score["split"]) != (prediction["benchmark"], prediction["split"]):
        raise ValueError(f"Score and prediction use different settings for {task}")
    if score["status"] == "inference_failed" and prediction["status"] != "completed":
        return None
    metrics = score.get("metrics", {})
    if (score["status"] != "scored" or prediction["status"] != "completed"
            or metrics.get("dataset") != dataset or score["answer"]["text"] != prediction["delivery"]):
        raise ValueError(f"No matching archived terminal score for {task}")
    if dataset == "finauditing_finsm":
        gold = set(metrics["gold_items"])
        value = len(gold.intersection(metrics["predicted_items"][:20])) / len(gold) if gold else 0.0
    elif dataset == "finauditing_finmr":
        label = metrics["judge_label"]
        if label not in {"A", "C", "E", "S"}:
            raise ValueError(f"Unrecognized archived FinMR judge label for {task}")
        value = float(label == "A")
    else:
        value = metrics["accuracy"]
    if type(value) not in (float, int) or not 0 <= value <= 1:
        raise ValueError(f"Invalid archived terminal score for {task}")
    return value


def _message(raw):
    record = {key: raw[key] for key in ("type", "name", "id", "content", "tool_calls", "tool_call_id", "status")
              if key in raw}
    meta = raw.get("additional_kwargs") or {}
    # Older StackPlanner versions also emitted unflagged final display messages
    # and framework-authored AI messages after a failed Central request.
    control = meta.get("stackplanner") or {}
    rendered_final = control.get("action_id") and str(raw.get("id", "")).startswith("sp-final:")
    if (meta.get("hide_from_ui") or meta.get("stackplanner_generated") or rendered_final
            or meta.get("sp_central_timeout_recovery") or meta.get("deerflow_error_fallback")):
        record["framework_message"] = True
    if raw["type"] == "tool":
        body = str(raw.get("content") or "")
        record["truncated"] = any(marker in body for marker in ("...<truncated>", "[truncated:", "chars omitted from"))
        tool_meta = meta.get("deerflow_tool_meta") or {}
        if tool_meta.get("status"):
            record["status"] = tool_meta["status"]
        mark = meta.get("deerflow_read_mark") or {}
        record.update(source=mark.get("path"), version=mark.get("hash"))
        if meta.get("source_tool_call_id"):
            record["source_tool_call_id"] = meta["source_tool_call_id"]
    return record


def _child_event(data, children, events, versions):
    if not isinstance(data, dict):
        return
    task_id = data.get("task_id") or data.get("a2a_task_id")
    role = data.get("subagent_type") or data.get("a2a_receiver")
    if not task_id or not role:
        return
    kind = data.get("type")
    runs = children.setdefault((task_id, role), [])
    if kind == "task_started" or not runs:
        runs.append({"pending": [], "calls": {}, "seen": set()})
    child = runs[-1]
    scope = f"{task_id}:{role}:{len(runs)-1}"
    common = dict(scope=scope, role=role, task_id=task_id, parent_action_id=data.get("a2a_task_id"))
    if kind in {"task_completed", "task_failed"}:
        events.append(dict(common, kind="scope_end", status=kind, messages=child["pending"]))
        return
    if kind == "task_started":
        if isinstance(data.get("prompt"), str):
            child["pending"].append({"type": "human", "content": data["prompt"]})
        return
    raw = data.get("message")
    if not isinstance(raw, dict) or raw.get("type") not in {"ai", "tool"}:
        return
    msg = _message(raw)
    message_id = msg.get("id")
    if not message_id:
        message_id = f"archive-{msg['type']}-{data.get('message_index', len(child['seen']))}"
        msg["identity_estimated"] = True
    if message_id in child["seen"]:
        return
    child["seen"].add(message_id)
    if msg["type"] == "tool":
        if msg.get("source") and msg.get("version"):
            versions[msg["source"]].add(msg["version"])
        if str(msg.get("source") or "").endswith("/dcc-context.json"):
            try:
                manifest = json.loads(msg["content"])
            except (ValueError, TypeError):
                manifest = None
            if isinstance(manifest, dict):
                for item in [*(manifest.get("documents") or ()), *(manifest.get("rules") or ())]:
                    if isinstance(item, dict) and item.get("file") and item.get("sha256"):
                        versions["/mnt/user-data/uploads/" + item["file"]].add(item["sha256"])
        owner = child["calls"].get(msg.get("tool_call_id"))
        if owner:
            decision, call = owner
            events.append(dict(common, kind="tool_result", decision_id=decision, call=call, receipts=[msg]))
        child["pending"].append(msg)
    elif not msg.get("framework_message"):
        # The archive streams newly observed messages. Replay accumulates prior
        # receipts per child scope without materializing quadratic chat histories.
        decision = f"{scope}/{message_id}"
        events.append(dict(common, kind="model_request", decision_id=decision, visibility_estimated=True, messages=child["pending"]))
        events.append(dict(common, kind="model_response", decision_id=decision, messages=[msg]))
        child["pending"] = []
        for call in msg.get("tool_calls") or ():
            child["calls"][call["id"]] = decision, call


def _trace(path, prediction):
    events, seen, owners, versions = [], set(), {}, defaultdict(set)
    prompt = None
    uploads = {}
    children = {}
    messages = []
    for line, row in enumerate(_jsonl(path), 1):
        data = row["data"]
        if row["kind"] == "custom":
            start = len(events)
            _child_event(data, children, events, versions)
            for event in events[start:]:
                event.update(archive_row=line, archive_message_index=data.get("message_index"))
            continue
        if row["kind"] != "values" or not data.get("messages"):
            continue
        messages = data["messages"]
        if prompt is None:
            first = messages[0]
            if first["type"] != "human" or first["id"] != "input-" + prediction["thread_id"]:
                raise ValueError(f"Trace and prediction thread differ in {path}")
            prompt = first["content"]
            uploads = {item["name"]: item["size"] for item in data.get("uploaded_files", [])}
        for index, raw in enumerate(messages):
            if raw["type"] not in {"ai", "tool"}:
                continue
            message = _message(raw)
            identity = message.get("id")
            if not identity:
                identity = f"archive-{raw['type']}-{index}"
                message["identity_estimated"] = True
            if (raw["type"], identity) in seen:
                continue
            seen.add((raw["type"], identity))
            if raw["type"] == "ai" and not message.get("framework_message"):
                common = dict(scope="central", role="central", decision_id=identity, archive_row=line, archive_message_index=index)
                events.append(dict(common, kind="model_request", visibility_estimated=True, messages=[_message(m) for m in messages[:index]]))
                events.append(dict(common, kind="model_response", messages=[message]))
                for call in message.get("tool_calls") or ():
                    owners[call["id"]] = identity, call
            elif raw["type"] == "tool":
                if message.get("version"):
                    versions[message["source"]].add(message["version"])
                owner = owners.get(message.get("tool_call_id"))
                if owner:
                    decision, call = owner
                    events.append(dict(scope="central", kind="tool_result", decision_id=decision,
                                       call=call, receipts=[message]))
    if prompt is None:
        return None, events, uploads, versions
    events.append(dict(scope="central", kind="scope_end", messages=[_message(m) for m in messages]))
    return prompt, events, uploads, versions


def _sources(episode, prompt, uploads, versions, missing):
    public = episode.public_row
    if not public["question"].strip() or public["question"].strip() not in prompt:
        raise ValueError(f"Archived question differs from the public task {public['id']}")
    expected_rules = {f"dcc-rule-{i}.txt" for i in range(len(public["rules"]))}
    archived_rules = {name for name in uploads if name.startswith("dcc-rule-")}
    if archived_rules - expected_rules:
        raise ValueError(f"Archived rule set differs from the public task {public['id']}")
    sources = {}
    for kind in ("documents", "rules"):
        for index, item in enumerate(public[kind]):
            source = episode.sources[item["id"]]
            if kind == "rules":
                name = f"dcc-rule-{index}.txt"
            elif public["dataset"] == "rulearena_nba":
                name = "dcc-scenario.txt"
            else:
                name = f"dcc-document-{index}.txt"
            virtual = "/mnt/user-data/uploads/" + name
            marks = versions.get(virtual, set())
            if ((marks and marks != {source["version"]})
                    or (name in uploads and uploads[name] != len(source["text"].encode("utf-8")))):
                raise ValueError(f"Archived {name} differs from the public material for {public['id']}")
            inline = bool(source["text"].strip() and source["text"].strip() in prompt)
            identified = inline or source["version"] in prompt or bool(marks)
            if kind == "rules" and name not in uploads and not identified:
                missing.append(f"archived_rule_unavailable:{name}")
            if kind == "documents" and not identified:
                missing.append(f"archived_material_version_unavailable:{name}")
            # Old logs sometimes record only the size of an unread rule file.
            # It cannot ground a versioned citation until its content is identified.
            if identified:
                for alias in (source["source"], name, virtual):
                    sources[alias] = source
    return sources


def _benchmark_run(root, tasks, *, posterior_reference=True):
    inference = root / "inference"
    evaluation = root / "evaluation-accuracy"
    if not evaluation.is_dir():
        evaluation = root / "evaluation-completed-subset"
    model = None
    policy = f"archive/{root.name}"
    summary = root / "baseline-summary.json"
    if summary.is_file():
        with _open(summary) as stream:
            model = json.load(stream).get("model")
            policy = model or policy
    scores_path = _archive_file(evaluation / "scores.jsonl")
    scores = {}
    for row in _jsonl(scores_path):
        task = row["task_id"]
        if task in scores:
            raise ValueError(f"Duplicate score for {task} in {evaluation}")
        scores[task] = row
    seen = set()
    for index, pred in enumerate(_jsonl(_archive_file(inference / "predictions.jsonl"))):
        task = pred["task_id"]
        if task not in tasks:
            continue
        identity = pred["episode_id"]
        if identity in seen or len(tasks[task]) != 1:
            raise ValueError(f"Ambiguous task context or duplicate archived episode {identity!r} in {root}")
        seen.add(identity)
        episode, = tasks[task]
        if pred["split"] != episode.public_row["split"]:
            raise ValueError(f"Archived split differs from the bundle for {task}")
        reward = _score(pred, scores[task], episode.context[0]) if task in scores else None
        delivery = pred.get("delivery") or ""
        if pred.get("delivery_sha256") and hashlib.sha256(delivery.encode()).hexdigest() != pred["delivery_sha256"]:
            raise ValueError(f"Archived delivery checksum differs for {task}")
        path = inference / "attempts" / f"{index:04}" / "trace.jsonl"
        missing = [] if task in scores else ["archived_terminal_score_unavailable"]
        try:
            path = _archive_file(path)
        except FileNotFoundError:
            prompt, trace, sources = episode.prompt, [], {}
            missing.append("archived_model_trace_unavailable")
        else:
            prompt, trace, uploads, versions = _trace(path, pred)
            sources = _sources(episode, prompt, uploads, versions, missing) if prompt else {}
            if not prompt:
                missing.append("archived_central_request_unavailable")
        record = episode.manifest(policy=policy, reward=reward, delivery=delivery,
                                  delivery_path=pred.get("final_artifact"), termination=pred["status"],
                                  posterior_reference=posterior_reference)
        identity = pred["episode_id"]
        yield dict(record, id=identity, record_id=identity, model=model, task_text=episode.public_row["question"].strip(), prompt=prompt, trace=trace,
                   sources=sources, missing=missing, reference_source=str(path), reference_scores=str(scores_path),
                   reference_input_sha256=pred["input_sha256"])


def _tuple(value):
    return tuple(map(_tuple, value)) if isinstance(value, list) else value


def _exported(path, examples, *, reference_only=True):
    with _open(path) as stream:
        episodes = json.load(stream)
    if isinstance(episodes, dict) and {"id", "context", "trace"} <= episodes.keys():
        episodes = [episodes]
    if not isinstance(episodes, list):
        raise ValueError(f"Expected raw DCC episode object or array in {path}")
    for row in episodes:
        context = _tuple(row["context"])
        if context not in examples or (reference_only and row.get("posterior_reference") is not True):
            continue
        if not isinstance(row.get("trace"), list):
            raise ValueError(f"Expected original rollout trace in {path}")
        if reference_only and row.get("model_tier", "strong") != "strong":
            raise ValueError(f"Inconsistent strong episode metadata in {path}")
        score = row["terminal_score"]
        if score is not None and (type(score) not in (int, float) or not 0 <= score <= 1):
            raise ValueError(f"Invalid archived terminal score for {context[1]} in {path}")
        yield dict(row, context=context, id=row.get("production_episode_id", row["id"]),
                   posterior_reference=row.get("posterior_reference") is True, reference_source=str(path))


def load_references(inputs, examples, episode_ids=()):
    tasks = defaultdict(list)
    for context, episode in examples.items():
        if context[0] not in _DATASETS:
            raise ValueError(f"Archived DCC bootstrap supports only NBA and FinAuditing, got {context[0]}")
        tasks[context[1]].append(episode)
    records, wanted, found = {}, set(episode_ids), set()
    for name in inputs:
        path = Path(name)
        rows = _benchmark_run(path, tasks) if path.is_dir() else _exported(path, examples)
        for row in rows:
            identity = row.get("record_id", row["id"])
            selected = wanted.intersection((identity, row["id"]))
            if wanted and not selected:
                continue
            found.update(selected)
            if identity in records:
                raise ValueError(f"Duplicate archived reference {identity!r} in {name}")
            records[identity] = dict(row, reference_inputs=inputs)
    if wanted - found:
        raise ValueError(f"Requested strong episodes absent from the selected archives: {sorted(wanted - found)}")
    return list(records.values())


def load_rollouts(inputs, examples, *, reference_inputs=(), episode_ids=()):
    """Load raw test episodes, preserving exported reference labels.

    Directory inputs default to ordinary test rollouts. Explicit reference_inputs
    designate directory runs that may provide frozen checks. No sampled token,
    policy version, progress tag or new trace instrumentation is required to
    recover observations and topology. Existing exports retain their labels.
    """
    references = set(archive_paths(reference_inputs))
    tasks = defaultdict(list)
    for context, example in examples.items():
        tasks[context[1]].append(example)
    records, wanted, found = {}, set(episode_ids), set()
    for name in inputs:
        path = (_ROOT / Path(name).expanduser()).resolve()
        rows = (_benchmark_run(path, tasks, posterior_reference=str(path) in references)
                if path.is_dir() else _exported(path, examples, reference_only=False))
        for row in rows:
            identity = row.get("record_id", row["id"])
            selected = wanted.intersection((identity, row["id"]))
            if wanted and not selected:
                continue
            found.update(selected)
            if identity in records:
                raise ValueError(f"Duplicate archived episode {identity!r} in {name}")
            records[identity] = row
    if wanted - found:
        raise ValueError(f"Requested raw episodes absent from archives: {sorted(wanted - found)}")
    return list(records.values())
