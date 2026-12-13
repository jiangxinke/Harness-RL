"""Host-only native benchmark training data and scalar training rewards.

Private labels and benchmark_task metadata must never enter model messages.
Native SP imports are deferred until these entry points are invoked.
"""

from __future__ import annotations

import hashlib
import json
import os
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any

from .rewards import EpisodeOutcome, RewardResult


def prepare_training_rows(tasks, held_out=(), *, bundle=None) -> list[dict[str, Any]]:
    """Validate resolved native Tasks and embed portable file bytes as UTF-8 text."""
    tasks, held_out = list(tasks), list(held_out)
    if any(getattr(task, "benchmark", None) == "widesearch" for task in tasks):
        return _widesearch_training_rows(tasks, held_out, bundle)
    if bundle is not None or any(getattr(task, "benchmark", None) in _DCC_PLUGINS for task in tasks):
        return _dcc_training_rows(tasks, held_out, bundle)
    from dcc_harness.clause_metrics import CONFIG, protocol
    from dcc_harness.data import Task, validate_disjoint
    from dcc_harness.datasets.clause import create_plugin

    if not tasks:
        raise ValueError("training dataset must not be empty")
    if any(not isinstance(task, Task) for task in tasks + held_out):
        raise ValueError("expected resolved native Task values")
    if any(task.benchmark != "clause" or task.split != "train" for task in tasks):
        raise ValueError("only CLAUSE train tasks may enter training")
    if len({task.id for task in tasks}) != len(tasks):
        raise ValueError("duplicate training task id")
    if any(task.gold is None or not task.group_id for task in tasks):
        raise ValueError("training requires private gold and base-contract group_id")
    if any(task.public_metadata.get("prompt_variant") != "l1" for task in tasks):
        raise ValueError("training requires the pinned L1 prompt")
    ids = {task.id for task in held_out}
    groups = {task.group_id for task in held_out if task.group_id}
    if any(task.id in ids or task.group_id in groups for task in tasks):
        raise ValueError("training task identity or base group overlaps held-out tasks")
    validate_disjoint(tasks, held_out)
    plugin = create_plugin()
    plugin.validate_dataset(tasks)
    protocol_hash = hashlib.sha256((CONFIG / "protocol.json").read_bytes()).hexdigest()
    rows = []
    for task in tasks:
        serialized = task.to_dict()
        rows.append(
            {
                "prompt": plugin.prepare_task(task.public_input()),
                "label": json.dumps(task.gold, ensure_ascii=False, allow_nan=False),
                "metadata": {
                    "benchmark_task": serialized,
                    "input_sha256": task.input_sha256(),
                    "document_sha256": task.metadata["input_sha256"],
                    "source_task_sha256": hashlib.sha256(json.dumps(serialized, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest(),
                    "protocol": protocol()["protocol"],
                    "protocol_sha256": protocol_hash,
                    "reward_protocol": "custom-clause-alignment-f1-times-rouge-l-v1",
                },
            }
        )
    return rows


def task_from_sample(sample):
    """Reconstruct a private Task on the host and verify its native public hash."""
    from dcc_harness.data import Task

    metadata = sample.get("metadata", {}) if isinstance(sample, dict) else sample.metadata
    if not isinstance(metadata, dict) or not isinstance(metadata.get("benchmark_task"), dict):
        raise ValueError("sample is missing private benchmark_task metadata")
    task = Task.from_dict(metadata["benchmark_task"])
    if metadata.get("input_sha256") != task.input_sha256():
        raise ValueError("sample input_sha256 does not match resolved native inputs")
    bundle = metadata.get("dcc_bundle", {}).get("path") if task.benchmark != "clause" else None
    row = prepare_training_rows([task], bundle=bundle)[0]
    if task.benchmark == "widesearch":
        label = sample.get("label") if isinstance(sample, dict) else sample.label
        if label != row["label"]:
            raise ValueError("sample label does not match the verified curriculum")
    validated = row["metadata"]
    keys = ("source_task_sha256", "protocol", "protocol_sha256", "document_sha256") if task.benchmark == "clause" else ("source_task_sha256", "protocol", "reward_protocol", "dcc_bundle", "dataset_plugin")
    for key in keys:
        recorded, expected = metadata.get(key), validated[key]
        if key == "dcc_bundle":
            # Nodes may expose the same bundle through different symlink roots.
            # Only the path is normalized; every other identity field stays strict.
            recorded = {**recorded, "path": str(Path(recorded["path"]).expanduser().resolve())}
            expected = {**expected, "path": str(Path(expected["path"]).expanduser().resolve())}
        if recorded != expected:
            raise ValueError(f"sample {key} does not match private task/protocol")
    return task


_DCC_PLUGINS = {
    "dcc": "dcc_harness.preprocessing.native:make_plugin",
    "dcc_inline": "dcc_harness.preprocessing.native:make_inline_plugin",
    "dcc_files": "dcc_harness.preprocessing.native:make_file_plugin",
}
_DCC_REWARDS = {
    "finauditing_finre": ("dcc", "training-finre-accuracy-v1"),
    "finauditing_finsm": ("dcc", "training-finsm-macro-f1-at-5-v1"),
    "finauditing_finmr": ("dcc", "training-finmr-official-judge-A-v1"),
    "rulearena_nba": ("dcc_inline", "training-nba-answer-accuracy-v1"),
}


_WIDE_REWARD = "training-widesearch-literal-text-proxy-item-f1-v1"


@lru_cache(maxsize=16)
def _curriculum_tasks(builder, source, body):
    # Key the per-worker cache by source bytes so edits invalidate it immediately.
    tasks = builder(source, body.decode("utf-8-sig"))
    return {task.id: task for task in tasks}, hashlib.sha256(body).hexdigest()


def _verified_curriculum(task, bundle):
    """Rebuild only native train sources. Never trust a sample's path or split."""
    from dcc_harness.web_curriculum import PUBLIC_TABLES, REGISTRIES, public_table_tasks, registry_tasks

    if not bundle or task.benchmark != "widesearch" or task.split != "train" or task.metadata.get("source") != "independent_curriculum":
        raise ValueError("WideSearch requires an independent train curriculum and its source bundle")
    root = Path(bundle).expanduser().resolve()
    if "table" in task.metadata:
        key, sources, builder = task.metadata["table"], PUBLIC_TABLES, public_table_tasks
    else:
        key, sources, builder = task.metadata.get("registry"), REGISTRIES, registry_tasks
    source = next((item for item in sources if item.split == "train" and item.key == key), None)
    if source is None:
        raise ValueError("unknown or held-out curriculum source")
    suffix = "csv" if builder is registry_tasks or source.url.endswith("/CSV") else "json"
    path = root / "sources" / f"{source.key}.{suffix}"
    if not path.is_file() or not path.resolve().is_relative_to(root):
        raise ValueError("missing or external curriculum source")
    canonical, digest = _curriculum_tasks(builder, source, path.read_bytes())
    if canonical.get(task.id) != task:
        raise ValueError("task differs from the native curriculum")
    return {"path": str(root), "source_sha256": digest}


def _widesearch_training_rows(tasks, held_out, bundle):
    from dcc_harness.data import Task, validate_disjoint

    if any(not isinstance(task, Task) for task in tasks + held_out):
        raise ValueError("expected resolved native Task values")
    if len({task.id for task in tasks}) != len(tasks):
        raise ValueError("duplicate training task id")
    validate_disjoint(tasks, held_out)
    held_ids = {task.id for task in held_out}
    prompts = {task.prompt for task in held_out}
    families = {task.metadata.get("source_family") for task in held_out}
    rows = []
    for task in tasks:
        identity = _verified_curriculum(task, bundle)
        if task.id in held_ids or task.prompt in prompts or task.metadata["source_family"] in families:
            raise ValueError("WideSearch task or source family overlaps held-out data")
        serialized = task.to_dict()
        encoded = json.dumps(serialized, sort_keys=True, ensure_ascii=False, allow_nan=False)
        rows.append({
            "prompt": training_plugin(task).prepare_task(task.public_input()),
            "label": json.dumps(task.gold, ensure_ascii=False, allow_nan=False),
            "metadata": {
                "benchmark_task": serialized,
                "input_sha256": task.input_sha256(),
                "source_task_sha256": hashlib.sha256(encoded.encode()).hexdigest(),
                "protocol": task.metadata["curriculum_version"],
                "reward_protocol": _WIDE_REWARD,
                "dataset_plugin": task.benchmark,
                "dcc_bundle": identity,
            },
        })
    return rows


def training_plugin(task):
    """Register existing external plugins without changing native SP or its registry."""
    from dcc_harness.datasets.benchmark_plugins import resolve_dataset_plugin

    specs = (_DCC_PLUGINS[task.benchmark],) if task.benchmark in _DCC_PLUGINS else ()
    return resolve_dataset_plugin(task.benchmark, specs)


def _dcc_file_version(path):
    # DirEntry reuses a single stat result for all fields, including inode replacement and restored mtimes.
    info = path.stat()
    return os.fspath(path), info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _partition_versions(directory):
    with os.scandir(directory) as entries:
        for entry in entries:
            if entry.is_dir(follow_symlinks=False):
                yield from _partition_versions(entry.path)
            elif entry.is_file():
                yield _dcc_file_version(entry)


def _dcc_training_context(bundle, *, datasets=None):
    """Authenticate both partitions on any change, including additions and deletions."""
    from dcc_harness.evaluation.dcc.plugin import RESOURCES

    if not bundle:
        raise ValueError("DCC training requires an explicit exported train bundle")
    bundle = Path(bundle).expanduser().resolve()
    if bundle.name != "train":
        raise ValueError("DCC training requires the exported train partition")
    versions = [_dcc_file_version(path) for path in (bundle.parent / "split-definition.json", *RESOURCES)]
    for split in ("train", "test"):
        versions.extend(_partition_versions(bundle.parent / split))
    versions = tuple(sorted(versions))
    settings = json.dumps(datasets or {}, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return _load_dcc_training_context(str(bundle), versions, settings)


@lru_cache(maxsize=4)
def _load_dcc_training_context(bundle, _file_versions, settings):
    from dcc_harness.data import load_tasks, validate_disjoint
    from dcc_harness.evaluation.dcc.plugin import setup_evaluation
    from dcc_harness.evaluation.offline import EvaluationContext
    from dcc_harness.preprocessing.pipeline import digest, encoded
    from dcc_harness.preprocessing.releases import validate_ready_bundle

    bundle = Path(bundle)
    definition = json.loads((bundle.parent / "split-definition.json").read_text(encoding="utf-8"))
    if definition.get("official_split") is not False or set(definition["partitions"]) != {"train", "test"}:
        raise ValueError("DCC training requires an explicit internal train/test definition")
    split_hash = digest(encoded(definition))
    collections, evidence = [], []
    manifest = None
    for split in ("train", "test"):
        partition = bundle.parent / split
        current, samples = validate_ready_bundle(partition)
        if current.get("split_definition_sha256") != split_hash or current.get("source_bundle") != definition["source_bundle"]:
            raise ValueError("bundle differs from its recorded split definition")
        tasks = load_tasks(partition / "public/tasks.jsonl")
        ids = [task.id for task in tasks]
        if ids != definition["partitions"][split] or any(task.split != split or not task.group_id for task in tasks):
            raise ValueError("DCC partition task identities/groups differ from its definition")
        for task in tasks:
            dataset = task.metadata.get("dcc", {}).get("dataset")
            allowed = {"dcc", "dcc_files"} if dataset and dataset.startswith("finauditing_") else {"dcc_inline"}
            if dataset not in _DCC_REWARDS or task.benchmark not in allowed:
                raise ValueError("unsupported training dataset or native plugin mode")
        collections.append(tasks)
        evidence.append({asset["sha256"] for sample in samples for asset in sample["documents"]})
        if split == "train":
            manifest = current
    validate_disjoint(*collections)
    if evidence[0] & evidence[1]:
        raise ValueError("DCC evidence documents leak across training and test")
    context = EvaluationContext(options={"bundle": str(bundle), "datasets": json.loads(settings)}, diagnostic_partial=True)
    setup_evaluation(context)
    identity = {
        "path": str(bundle),
        "public_sha256": manifest["public_sha256"],
        "gold_sha256": manifest["gold_sha256"],
        "tasks_sha256": hashlib.sha256((bundle / "public/tasks.jsonl").read_bytes()).hexdigest(),
        "split_definition_sha256": split_hash,
    }
    return context, identity, collections[1]


def _dcc_training_rows(tasks, held_out, bundle):
    from dcc_harness.data import Task, validate_disjoint

    if not tasks or any(not isinstance(task, Task) for task in [*tasks, *held_out]):
        raise ValueError("expected nonempty native training Tasks")
    if len({task.id for task in tasks}) != len(tasks):
        raise ValueError("duplicate training task id")
    context, identity, test_tasks = _dcc_training_context(bundle)
    resource = context.resources["dcc"]
    # The cached context already authenticated every native context and checked
    # the complete train/test split. Only additional held-out tasks need another check.
    if held_out:
        validate_disjoint(tasks, held_out, test_tasks)
    rows = []
    for task in tasks:
        expected = resource["tasks"].get(task.id)
        if task.split != "train" or expected is None or task.to_dict() != expected.to_dict():
            raise ValueError("training task differs from the verified train bundle")
        name = task.metadata["dcc"]["dataset"]
        label = resource["labels"][task.id]["gold"]
        if label is None:
            raise ValueError("training requires a private label")
        serialized = task.to_dict()
        rows.append(
            {
                "prompt": training_plugin(task).prepare_task(task.public_input()),
                "label": json.dumps(label, ensure_ascii=False, allow_nan=False),
                "metadata": {
                    "benchmark_task": serialized,
                    "input_sha256": task.input_sha256(),
                    "source_task_sha256": hashlib.sha256(json.dumps(serialized, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest(),
                    "protocol": "dcc-training-bundle-v1",
                    "reward_protocol": _DCC_REWARDS[name][1],
                    "dataset_plugin": _DCC_PLUGINS[task.benchmark],
                    "dcc_bundle": identity,
                },
            }
        )
    return rows


@contextmanager
def training_bundle_scope(task, metadata, reward_config):
    """Bind the native plugin's existing bundle environment for this episode only."""
    if task.benchmark not in _DCC_PLUGINS and task.benchmark != "widesearch":
        yield
        return
    reference = metadata["dcc_bundle"]["path"]
    configured = reward_config.get("bundle")
    if not configured or Path(configured).expanduser().resolve() != Path(reference).expanduser().resolve():
        raise ValueError("reward bundle must match the verified training sample")
    if task.benchmark == "widesearch":
        if set(reward_config) != {"bundle"}:
            raise ValueError("WideSearch training supports only the independent bundle")
        from dcc_harness.evaluation.benchmark_tools import training_web_scope

        with training_web_scope():
            yield
        return
    previous = os.environ.get("DCC_BUNDLE")
    os.environ["DCC_BUNDLE"] = reference
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("DCC_BUNDLE", None)
        else:
            os.environ["DCC_BUNDLE"] = previous


def dcc_reward(outcome: EpisodeOutcome, config: dict[str, Any]) -> RewardResult:
    """Scalar mappings of pinned native DCC scorers; not a benchmark report."""
    if outcome.status in {"infrastructure-error", "infrastructure_error", "adapter-error", "oom", "timeout-startup"}:
        return RewardResult(0.0, {}, True, True, outcome.status)
    diagnostics = {
        "policy_completed": float(outcome.status == "completed"),
        "empty_prediction": float(not outcome.final_answer.strip()),
    }
    if outcome.status != "completed" or not outcome.final_answer.strip():
        return RewardResult(0.0, diagnostics, detail="unfinished or empty native delivery")
    try:
        from dcc_harness.data import Task

        if set(config) - {"bundle", "datasets"}:
            raise ValueError("unsupported DCC training reward options")
        task = outcome.verifier["benchmark_task"]
        if isinstance(task, dict):
            task = Task.from_dict(task)
        if task.benchmark == "widesearch":
            from dcc_harness.widesearch_metrics import evaluate_widesearch

            if set(config) != {"bundle"}:
                raise ValueError("WideSearch training supports only the independent bundle")
            _verified_curriculum(task, config["bundle"])
            metric = evaluate_widesearch(
                outcome.final_answer, task.gold, task.metadata["evaluation"], literal_cells=True
            )
            components = {key: float(metric[key]) for key in ("f1_by_item", "f1_by_row", "score")}
            detail = json.dumps({"training_reward_protocol": _WIDE_REWARD, "evaluation_protocol": metric["evaluation_protocol"]})
            return RewardResult(components["f1_by_item"], {**components, **diagnostics}, detail=detail)

        from dcc_harness.evaluation.dcc.plugin import score_task

        context, _, _ = _dcc_training_context(config.get("bundle"), datasets=config.get("datasets"))
        expected = context.resources["dcc"]["tasks"].get(task.id)
        if expected is None or task.to_dict() != expected.to_dict():
            raise ValueError("reward task differs from the train bundle")
        name = task.metadata["dcc"]["dataset"]
        options = context.resources["dcc"]["settings"].get(name, {})
        if name == "finauditing_finmr":
            judge = options.get("judge")
            if not isinstance(judge, dict) or not judge.get("model") or judge.get("api") != "chat":
                raise ValueError("FinMR training requires an explicit chat judge model")
        if name == "rulearena_nba" and options:
            raise ValueError("NBA training uses answer accuracy only; keep rule extraction in offline evaluation")
        metric = score_task(task, outcome.final_answer, context)
        if name in {"rulearena_nba", "finauditing_finre"}:
            value, components = metric["accuracy"], {"accuracy": metric["accuracy"]}
        elif name == "finauditing_finsm":
            from dcc_harness.evaluation.dcc_official.finsm import macro_f1_at_k

            value = macro_f1_at_k([metric["gold_items"]], [metric["predicted_items"]], 5)
            components = {"macro_f1_at_5": value}
        else:
            label = metric["judge_label"]
            if metric["gold_invalid"] or label not in {"A", "S", "E", "C"}:
                raise ValueError("FinMR gold or judge response is invalid")
            value = float(label == "A")
            components = {f"judge_{category}": float(label == category) for category in "ASEC"}
        detail = json.dumps({"training_reward_protocol": _DCC_REWARDS[name][1], "evaluation_version": metric["evaluation_version"], "models": context.provenance.get("models", {})}, ensure_ascii=False)
        return RewardResult(float(value), {**components, **diagnostics}, detail=detail)
    except Exception as exc:
        return RewardResult(0.0, {}, True, True, f"DCC training reward infrastructure error: {type(exc).__name__}")


def make_qwen_judge(config):
    """Qwen3 judge callback with an explicit optional reasoning/token budget.

    Select via the evaluator's existing trusted `use` extension. Credentials stay
    in environment/private files; no raw value enters the training configuration.
    """
    thinking = config.get("thinking", "disabled")
    if thinking not in {"enabled", "disabled"}:
        raise ValueError("Qwen judge thinking must be enabled or disabled")
    budget = config.get("max_tokens")
    if budget is not None and (not isinstance(budget, int) or isinstance(budget, bool) or budget < 1):
        raise ValueError("Qwen judge max_tokens must be a positive integer")
    if thinking == "enabled" and budget is None:
        raise ValueError("Qwen judge thinking requires an explicit max_tokens budget")

    def call(request):
        from openai import OpenAI, OpenAIError
        from dcc_harness.evaluation.dcc.models import ModelCallError

        if request["api"] != "chat":
            raise ModelCallError("Qwen judge requires chat completions")
        key_env = config.get("api_key_env", "DCC_JUDGE_API_KEY")
        key = os.environ.get(key_env, "").strip() if key_env else "EMPTY"
        key_file = config.get("api_key_file") or os.environ.get(config.get("api_key_file_env", "DCC_JUDGE_API_KEY_FILE"))
        if not key and key_file:
            key = Path(key_file).read_text().strip()
        if not key:
            raise ModelCallError("configure the Qwen judge key environment/private file")
        payload = dict(request["payload"])
        extra = dict(payload.get("extra_body") or {})
        template = dict(extra.get("chat_template_kwargs") or {})
        template["enable_thinking"] = thinking == "enabled"
        payload["extra_body"] = {**extra, "chat_template_kwargs": template}
        if budget is not None:
            payload["max_tokens"] = budget
        try:
            with OpenAI(api_key=key, base_url=config["base_url"], timeout=float(config.get("timeout", 120)), max_retries=0) as client:
                response = client.chat.completions.create(**payload)
            choice = response.choices[0]
            if choice.finish_reason != "stop" or not isinstance(choice.message.content, str):
                raise ModelCallError("Qwen judge response is incomplete or filtered")
            return choice.message.content
        except (OpenAIError, OSError) as exc:
            raise ModelCallError(f"Qwen judge request failed: {type(exc).__name__}") from None

    return call


@lru_cache(maxsize=4)
def _clause_training_context(options_json: str):
    # Each rollout process owns its scorer. Resource validation and WordNet
    # initialization happen once, while every prediction is still scored.
    from dcc_harness.datasets.clause import create_plugin
    from dcc_harness.evaluation.offline import EvaluationContext

    context = EvaluationContext(
        options={**json.loads(options_json), "without_bert": True},
        diagnostic_partial=True,
    )
    create_plugin().setup_evaluation(context)
    return context


def clause_reward(outcome: EpisodeOutcome, config: dict[str, Any]) -> RewardResult:
    """Custom alignment F1 × mean native matched-group ROUGE-L, never official scores.

    The caller supplies accepted native FINISH delivery in final_answer and the
    private Task in verifier['benchmark_task']. It must mark unfinished episodes
    with a status other than 'completed'. Gold/setup/scoring failures are infra;
    malformed policy JSON and valid empty predictions are ordinary zero rewards.
    """
    zero = {"custom_f1": 0.0, "rouge_l": 0.0}
    if outcome.status in {"infrastructure-error", "adapter-error", "oom", "timeout-startup"}:
        return RewardResult(0.0, zero, True, True, outcome.status)
    if outcome.status != "completed" or not outcome.final_answer.strip():
        return RewardResult(0.0, zero, detail="unfinished or empty native delivery")
    try:
        from dcc_harness.data import Task
        from dcc_harness.datasets.clause import create_plugin

        task = outcome.verifier["benchmark_task"]
        if isinstance(task, dict):
            task = Task.from_dict(task)
        prepare_training_rows([task])
        plugin = create_plugin()
    except Exception as exc:
        return RewardResult(0.0, zero, True, False, f"native task/config error: {exc}")
    try:
        prediction = plugin.parse_answer(task.public_input(), outcome.final_answer)
    except (ValueError, TypeError) as exc:
        return RewardResult(0.0, zero, detail=f"malformed policy delivery: {exc}")
    if not prediction:
        return RewardResult(0.0, zero, detail="empty policy prediction")
    try:
        options = {key: config[key] for key in ("resource_root", "device", "batch_size") if key in config}
        if options.get("resource_root"):
            from .config import _REPOSITORY_ROOT

            resource_root = Path(options["resource_root"])
            if not resource_root.is_absolute():
                resource_root = (_REPOSITORY_ROOT / resource_root).resolve()
            options["resource_root"] = str(resource_root)
        # This reward uses lexical scoring only. Official seven-metric evaluation
        # keeps its independent default and pinned BERT resource requirements.
        context = _clause_training_context(json.dumps(options, sort_keys=True))
        scores = plugin.score_task(task, outcome.final_answer, context)
        n, m = scores["n"], scores["m"]
        precision = (m - scores["FP"]) / m if m else 0.0
        recall = (n - scores["FN"]) / n if n else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rouge = scores["text_scores"]["rouge-l"] if scores["matched_groups"] else 0.0
        return RewardResult(
            f1 * rouge,
            {
                "custom_f1": f1,
                "precision": precision,
                "recall": recall,
                "rouge_l": rouge,
                "n": n,
                "m": m,
                "FN": scores["FN"],
                "FP": scores["FP"],
                "matched_groups": scores["matched_groups"],
            },
            detail="custom training reward; lexical diagnostic, not official CLAUSE metric",
        )
    except Exception as exc:
        return RewardResult(0.0, zero, True, True, f"native metric infrastructure error: {exc}")
