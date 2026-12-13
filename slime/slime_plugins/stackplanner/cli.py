"""Top-level command line and preflight for StackPlanner/slime training."""

from __future__ import annotations

import argparse
import ast
import dataclasses
import datetime as dt
import importlib.util
import importlib.metadata
import ipaddress
import json
import os
import re
import runpy
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from itertools import chain, islice
from pathlib import Path
from typing import Any
from collections.abc import Sequence

from slime.ray.node_probe import (
    CheckResult,
    PreflightError,
    file_manifest as _file_manifest,
    node_visibility as _node_visibility,
    port_check as _port_check,
    run_node_probe as _run_node_probe,
    sha256 as _sha256,
)

from .config import DecouplingScope, Experiment, TrainingConfig, TrainingMode
from .routing import Backend, RoleRouter

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SENSITIVE_OPTION_MARKERS = ("api-key", "password", "secret", "credential", "auth-token")
_SEARCH_R1_PROVIDER = "dcc_harness.search_r1:web_search_tool"


@dataclasses.dataclass(frozen=True, slots=True)
class LaunchPlan:
    config: TrainingConfig
    policy_roles: tuple[str, ...]
    route_table: tuple[dict[str, Any], ...]
    command: tuple[str, ...]
    environment: dict[str, str]
    checks: tuple[CheckResult, ...]

    @property
    def ok(self) -> bool:
        return all(check.ok for check in self.checks)


def _path(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (_REPO_ROOT / path).resolve()


def _read_mapping(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    # JSON is a YAML subset and gives the launcher a dependency-free config
    # format even when the filename uses the documented .yaml suffix.
    try:
        raw = json.loads(text)
    except json.JSONDecodeError:
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError(f"{path} is not JSON; install PyYAML to read YAML configuration") from exc
        raw = yaml.safe_load(text)
    if not isinstance(raw, dict):
        raise ValueError(f"configuration root in {path} must be an object")
    return raw


def _json_object(value: str) -> dict[str, Any]:
    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise argparse.ArgumentTypeError("expected a JSON object")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train StackPlanner 2.0 through a slime-managed SGLang actor.",
        allow_abbrev=False,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", help="JSON or YAML configuration; explicit CLI options win")
    parser.add_argument("--print-command", action="store_true", help="print the resolved slime command")

    groups: dict[str, argparse._ArgumentGroup] = {
        "mode": parser.add_argument_group("training mode and routing"),
        "paths": parser.add_argument_group("repositories and run paths"),
        "models": parser.add_argument_group("models"),
        "data": parser.add_argument_group("data"),
        "train": parser.add_argument_group("training"),
        "rollout": parser.add_argument_group("rollout"),
        "stackplanner": parser.add_argument_group("StackPlanner episode limits"),
        "services": parser.add_argument_group("adapter, SGLang, and Ray"),
        "hardware": parser.add_argument_group("distributed hardware"),
        "reward": parser.add_argument_group("reward and verifier"),
        "debug": parser.add_argument_group("debug, replay, and resume"),
    }

    def add(group: str, name: str, **kwargs: Any) -> None:
        kwargs.setdefault("default", argparse.SUPPRESS)
        groups[group].add_argument(name, **kwargs)

    add("mode", "--mode", choices=[mode.value for mode in TrainingMode])
    add("mode", "--experiment", choices=[item.value for item in Experiment])
    add("mode", "--capability-decoupling", action=argparse.BooleanOptionalAction)
    add(
        "mode",
        "--decoupling-scope",
        choices=[scope.value for scope in DecouplingScope],
    )
    add("mode", "--role-overrides", type=_json_object, metavar="JSON")
    add("paths", "--run-id")
    add("paths", "--stackplanner-path")
    add("paths", "--slime-path")
    add("paths", "--megatron-path")
    add("paths", "--deer-flow-config-path")
    add("paths", "--output-root")
    add("models", "--hf-checkpoint")
    add("models", "--reference-checkpoint")
    add("models", "--base-checkpoint-sha256")
    add("models", "--tokenizer")
    add("models", "--frozen-model")
    add("models", "--frozen-base-url")
    add("models", "--actor-model-name")
    add("models", "--actor-base-url")
    add("rollout", "--custom-generate-function")
    add("reward", "--reward-post-process-function")
    add("data", "--data-path")
    add("data", "--input-key")
    add("data", "--label-key")
    add("data", "--data-start", type=int)
    add("data", "--data-limit", type=int)
    add("data", "--seed", type=int)
    add("train", "--train-steps", type=int)
    add("train", "--algorithm", choices=["grpo", "gspo", "cispo", "ppo"])
    add("train", "--learning-rate", type=float)
    add("train", "--finetune-method", choices=["full", "lora"])
    add("train", "--lora-rank", type=int)
    add("train", "--lora-alpha", type=float)
    add("train", "--lora-type", choices=["canonical", "fused", "legacy"])
    add("train", "--lora-target-modules", nargs="+")
    add("train", "--lora-dropout", type=float)
    add("train", "--lora-sync", choices=["merged", "adapter"])
    add("train", "--lora-export-hf", action=argparse.BooleanOptionalAction)
    add("train", "--kl-coefficient", type=float)
    add("train", "--clip-epsilon", type=float)
    add("train", "--optimizer")
    add("train", "--save-interval", type=int)
    add(
        "train", "--export-hf-checkpoint", action=argparse.BooleanOptionalAction,
        help="Export an additional HF checkpoint alongside native checkpoints; disk weight publication is independent.",
    )
    add("train", "--checkpoint-save-mode", choices=("full", "weights_only"))
    add("train", "--eval-interval", type=int)
    add("train", "--ole-enabled", action=argparse.BooleanOptionalAction)
    add("train", "--ole-threshold-percent", type=float)
    add("train", "--ole-k", type=float)
    add("train", "--ole-init-threshold", type=float)
    add("rollout", "--samples-per-prompt", type=int)
    add("rollout", "--rollout-batch-size", type=int)
    add("rollout", "--temperature", type=float)
    add("rollout", "--top-p", type=float)
    add("rollout", "--frozen-use-eval-sampling", action=argparse.BooleanOptionalAction)
    add("rollout", "--max-context-tokens", type=int)
    add("rollout", "--max-response-tokens", type=int)
    add("rollout", "--episode-timeout-seconds", type=int)
    add("stackplanner", "--max-iterations", type=int)
    add("stackplanner", "--max-parallel-delegates", type=int)
    add("stackplanner", "--subagent-max-turns", type=int)
    add("stackplanner", "--subagent-timeout-seconds", type=int)
    add("stackplanner", "--isolate-benchmark-episodes", action=argparse.BooleanOptionalAction,
        help="Use one CPU Ray task per native episode on the manager node. Bound parallelism with SGLang concurrency.")
    add("services", "--adapter-host")
    add("services", "--adapter-port", type=int)
    add("services", "--actor-request-concurrency", type=int,
        help="In-flight generations per adapter process (0 = unlimited). "
             "Use --sglang-server-concurrency for episode admission per rollout engine.")
    add("services", "--sglang-router-host")
    add("services", "--sglang-router-port", type=int)
    add("services", "--sglang-engine-port-base", type=int)
    add("services", "--ray-address")
    add("services", "--cluster-preflight", action=argparse.BooleanOptionalAction)
    add("services", "--preflight-timeout-seconds", type=int)
    add("hardware", "--num-nodes", type=int)
    add("hardware", "--actor-node-ips", nargs="+")
    add("hardware", "--rollout-node-ips", nargs="+")
    add("hardware", "--rollout-num-nodes", type=int)
    add("hardware", "--rollout-gpus-per-node", type=int)
    add("hardware", "--rollout-tensor-parallel-size", type=int)
    add("hardware", "--gpus-per-node", type=int)
    add("hardware", "--tensor-parallel-size", type=int)
    add("hardware", "--pipeline-parallel-size", type=int)
    add("hardware", "--context-parallel-size", type=int)
    add("hardware", "--data-parallel-size", type=int)
    add("hardware", "--expert-parallel-size", type=int)
    add("hardware", "--rollout-num-gpus", type=int)
    add("hardware", "--colocate", action=argparse.BooleanOptionalAction)
    add("hardware", "--offload", action=argparse.BooleanOptionalAction)
    add("hardware", "--fully-async", action=argparse.BooleanOptionalAction)
    add("reward", "--reward-function")
    add("reward", "--reward-config", type=_json_object, metavar="JSON")
    add("reward", "--infrastructure-failure-policy", choices=["remove", "retry", "fail"])
    add("debug", "--dry-run", action=argparse.BooleanOptionalAction)
    add("debug", "--rollout-only", action=argparse.BooleanOptionalAction)
    add("debug", "--train-only", action=argparse.BooleanOptionalAction)
    add("debug", "--replay-path")
    add("debug", "--resume-from")
    add("debug", "--dump-trajectories", action=argparse.BooleanOptionalAction)
    add("debug", "--log-level")
    add("debug", "--capability-taxonomy-path")
    add("debug", "--capability-probe-manifest")
    add("debug", "--capability-layer-map")
    add("debug", "--capability-annotator-function")
    add("debug", "--capability-loss-function")
    add("debug", "--capability-gradient-router-function")
    add("debug", "--capability-probe-bootstrap", action=argparse.BooleanOptionalAction)
    add(
        "debug",
        "--extra-slime-arg",
        action="append",
        dest="extra_slime_args",
        help="one literal slime argument; repeat for flags and values",
    )
    return parser


def resolve_config(argv: Sequence[str] | None = None) -> tuple[TrainingConfig, list[str], bool]:
    parser = build_parser()
    namespace, forwarded = parser.parse_known_args(argv)
    explicit = vars(namespace)
    config_path = explicit.pop("config", None)
    print_command = bool(explicit.pop("print_command", False))
    base = _read_mapping(_path(config_path)) if config_path else {}
    # A repeated --extra-slime-arg is an explicit replacement. Unknown options
    # are appended and passed to slime, enabling its full native CLI surface.
    explicit_extra = explicit.pop("extra_slime_args", None)
    merged = {**base, **explicit}
    if "ray_address" not in explicit and merged.get("ray_address", "auto") == "auto" and os.environ.get("RAY_ADDRESS"):
        merged["ray_address"] = os.environ["RAY_ADDRESS"]
    extra = list(merged.get("extra_slime_args", []))
    if explicit_extra is not None:
        extra = list(explicit_extra)
    extra.extend(forwarded)
    merged["extra_slime_args"] = extra
    config = TrainingConfig.from_mapping(merged)
    return config, forwarded, print_command


def _discover_policy_roles(stackplanner: Path) -> tuple[str, ...]:
    runtime = stackplanner / "backend/packages/harness/deerflow/sp/runtime.py"
    tree = ast.parse(runtime.read_text(encoding="utf-8"), filename=str(runtime))
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(target, ast.Name) and target.id == "SP_SUBAGENT_REGISTRY_NAMES" for target in targets):
                value = ast.literal_eval(node.value)
                if isinstance(value, dict) and value:
                    return tuple(sorted(str(role) for role in value))
    raise ValueError(f"SP_SUBAGENT_REGISTRY_NAMES not found in {runtime}")


def _path_check(name: str, value: str, *, directory: bool = False) -> CheckResult:
    if not value:
        return CheckResult(name, False, "not configured")
    path = _path(value)
    ok = path.is_dir() if directory else path.exists()
    return CheckResult(name, ok, str(path) if ok else f"not found: {path}")


def _module_check(name: str, module: str, search_root: Path) -> CheckResult:
    old_path = list(sys.path)
    try:
        sys.path.insert(0, str(search_root))
        found = importlib.util.find_spec(module) is not None
    except (ImportError, AttributeError, ValueError) as exc:
        return CheckResult(name, False, str(exc))
    finally:
        sys.path[:] = old_path
    return CheckResult(name, found, f"{module} import spec {'found' if found else 'missing'}")


def _function_check(name: str, dotted_path: str, *search_roots: Path) -> CheckResult:
    normalized = dotted_path.replace(":", ".")
    if not normalized or "." not in normalized:
        return CheckResult(name, False, f"invalid import path: {dotted_path!r}")
    module_name, _, attribute = normalized.rpartition(".")
    old_path = list(sys.path)
    try:
        sys.path[:0] = [str(root) for root in search_roots]
        module = __import__(module_name, fromlist=[attribute])
        function = getattr(module, attribute)
    except (ImportError, AttributeError, RuntimeError) as exc:
        return CheckResult(name, False, str(exc))
    finally:
        sys.path[:] = old_path
    return CheckResult(name, callable(function), f"{dotted_path} is {'callable' if callable(function) else 'not callable'}")


def _training_preview(config: TrainingConfig) -> tuple[Any, tuple[str, ...]]:
    """Read the selected JSONL slice without retaining the corpus or importing scorers."""
    stop = config.data_start + config.data_limit if config.data_limit else None
    with _path(config.data_path).open(encoding="utf-8") as stream:
        lines = islice((line for line in stream if line.strip()), config.data_start, stop)
        rows = map(json.loads, lines)
        first = next(rows, None)
        if config.experiment is Experiment.BENCHMARK and not config.train_only:
            # The first date or geographic field may occur many episodes later.
            for row in chain((first,), rows):
                metadata = row.get("metadata") if isinstance(row, dict) else None
                if isinstance(metadata, dict) and metadata.get("dataset_plugin") == "widesearch":
                    return first, ("dateparser", "pycountry", "pandas")
    return first, ()


def _data_check(config: TrainingConfig) -> CheckResult:
    if not config.data_path:
        return CheckResult("training data", False, "data_path is not configured")
    path = _path(config.data_path)
    if not path.is_file():
        return CheckResult("training data", False, f"not found: {path}")
    try:
        row, imports = _training_preview(config)
    except (OSError, json.JSONDecodeError) as exc:
        return CheckResult("training data", False, str(exc))
    for module in imports:
        try:
            importlib.import_module(module)
        except Exception as exc:
            return CheckResult("WideSearch metrics", False, f"cannot import {module}: {exc}. Install configs/dcc/requirements.txt")
    missing = [key for key in (config.input_key, config.label_key) if key and (not isinstance(row, dict) or key not in row)]
    return CheckResult("training data", not missing, f"{path}; missing fields: {missing}" if missing else str(path))


def _search_r1_identity(config: TrainingConfig) -> dict[str, Any]:
    """Resolve the only retrieval backend accepted by training/evaluation."""

    path = _path(config.deer_flow_config_path)
    raw = _read_mapping(path)
    tools = raw.get("tools")
    if not isinstance(tools, list):
        raise ValueError("DeerFlow config must contain a tools list")
    web_tools = [tool for tool in tools if isinstance(tool, dict) and tool.get("name") == "web_search"]
    if len(web_tools) != 1 or len(tools) != 1:
        raise ValueError("training requires exactly one web_search tool and no fallback retrieval providers")
    tool = web_tools[0]
    if tool.get("use") != _SEARCH_R1_PROVIDER:
        raise ValueError(f"training requires Search-R1 provider {_SEARCH_R1_PROVIDER!r}")
    endpoint = str(tool.get("base_url") or "").rstrip("/")
    parsed = urllib.parse.urlparse(endpoint)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("training Search-R1 endpoint must be an HTTP(S) URL")
    digests: dict[str, str | None] = {}
    for name in ("index_sha256", "corpus_sha256"):
        digest = tool.get(name)
        if digest in (None, ""):
            digests[name] = None
        elif isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest):
            digests[name] = digest
        else:
            raise ValueError(f"training Search-R1 config has an invalid {name}")
    return {
        "config_path": str(path),
        "provider": _SEARCH_R1_PROVIDER,
        "endpoint": endpoint,
        **digests,
    }


def _search_r1_config_check(config: TrainingConfig) -> CheckResult:
    try:
        identity = _search_r1_identity(config)
    except (OSError, RuntimeError, ValueError) as exc:
        return CheckResult("Search-R1 configuration", False, str(exc))
    return CheckResult(
        "Search-R1 configuration",
        True,
        f"provider={identity['provider']}; endpoint={identity['endpoint']}; index_sha256={identity['index_sha256'] or 'not pinned'}; corpus_sha256={identity['corpus_sha256'] or 'not pinned'}",
    )


def _retrieval_identity(config: TrainingConfig, *, live: bool = False) -> dict[str, Any]:
    """Keep legacy retrieval gates; document benchmarks use native file tools."""
    if config.experiment != Experiment.BENCHMARK:
        return _search_r1_service_identity(config) if live else _search_r1_identity(config)
    path = _path(config.deer_flow_config_path)
    raw = _read_mapping(path)
    tools = raw.get("tools", [])
    names = {item.get("name") for item in tools if isinstance(item, dict)}
    if "read_file" not in names or names & {"web_search", "web_fetch"}:
        raise ValueError("CLAUSE benchmark requires native file tools, without Search-R1/web retrieval")
    return {"provider": "native-benchmark-files", "config_path": str(path), "config_sha256": _sha256(path), "tools": sorted(names)}


def _retrieval_config_check(config: TrainingConfig) -> CheckResult:
    if config.experiment != Experiment.BENCHMARK:
        return _search_r1_config_check(config)
    try:
        identity = _retrieval_identity(config)
    except (OSError, RuntimeError, ValueError) as exc:
        return CheckResult("benchmark file configuration", False, str(exc))
    return CheckResult("benchmark file configuration", True, str(identity))


def _search_r1_service_identity(config: TrainingConfig) -> dict[str, Any]:
    identity = _search_r1_identity(config)
    request_body = json.dumps(
        {
            "queries": ["StackPlanner Search-R1 preflight Ada Lovelace"],
            "topk": 1,
            "return_scores": True,
        }
    ).encode()
    request = urllib.request.Request(
        f"{identity['endpoint']}/retrieve",
        data=request_body,
        headers={"content-type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, urllib.error.URLError) as exc:
        raise RuntimeError(f"Search-R1 live retrieval failed: {exc}") from exc
    batches = payload.get("result") if isinstance(payload, dict) else None
    if not isinstance(batches, list) or len(batches) != 1 or not isinstance(batches[0], list) or not batches[0] or not isinstance(batches[0][0], dict) or not isinstance(batches[0][0].get("document"), dict):
        raise RuntimeError("Search-R1 live retrieval returned an invalid or empty result batch")
    return {
        **identity,
        "verified_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "health_query": "StackPlanner Search-R1 preflight Ada Lovelace",
        "health_result_count": len(batches[0]),
    }


def _model_check(name: str, value: str, *, require_hf_config: bool = True) -> CheckResult:
    if not value:
        return CheckResult(name, False, "not configured")
    path = _path(value)
    if path.exists():
        required = path / "config.json" if path.is_dir() and require_hf_config else path
        ok = required.exists()
        return CheckResult(name, ok, str(path) if ok else f"config.json missing in {path}")
    # A Hub identifier is configurable but is not proof that weights are locally
    # accessible. Fail before reserving GPUs and tell the operator what to stage.
    return CheckResult(name, False, f"local checkpoint not found: {path} (stage Hub id {value!r} first)")


def _tokenizer_check(config: TrainingConfig) -> CheckResult:
    value = config.tokenizer or config.hf_checkpoint
    if not value:
        return CheckResult("tokenizer/chat template", False, "tokenizer is not configured")
    path = _path(value)
    if not path.is_dir():
        return CheckResult("tokenizer/chat template", False, f"local tokenizer not found: {path}")
    tokenizer_files = [path / "tokenizer.json", path / "tokenizer_config.json", path / "tokenizer.model"]
    if not any(candidate.exists() for candidate in tokenizer_files):
        return CheckResult("tokenizer/chat template", False, f"tokenizer files missing in {path}")
    template = path / "chat_template.jinja"
    if template.exists():
        return CheckResult("tokenizer/chat template", True, str(template))
    config_file = path / "tokenizer_config.json"
    try:
        raw = json.loads(config_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        raw = {}
    ok = bool(raw.get("chat_template"))
    return CheckResult("tokenizer/chat template", ok, str(config_file) if ok else "chat template missing")


def _gpu_check(config: TrainingConfig) -> CheckResult:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return CheckResult("GPU topology", False, "nvidia-smi is unavailable")
    command = [
        executable,
        "--query-gpu=index,name,memory.total",
        "--format=csv,noheader,nounits",
    ]
    try:
        output = subprocess.run(command, check=True, capture_output=True, text=True, timeout=10).stdout
        rows = [line.strip() for line in output.splitlines() if line.strip()]
        local_required = config.gpus_per_node
        memory_mib = [int(row.rsplit(",", 1)[1].strip()) for row in rows]
        ok = len(rows) >= local_required
        detail = f"visible={len(rows)}, memory_mib={memory_mib}, required_on_this_node={local_required}"
        if config.num_nodes > 1:
            detail += f"; remaining {config.num_nodes - 1} node(s) must be registered with Ray"
        return CheckResult("GPU topology", ok, detail)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return CheckResult("GPU topology", False, str(exc))


def _output_check(config: TrainingConfig) -> CheckResult:
    run_dir = config.run_dir
    if run_dir.exists():
        return CheckResult("run output", False, f"refusing to overwrite existing run: {run_dir}")
    parent = run_dir.parent
    probe = parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    ok = probe.is_dir() and os.access(probe, os.W_OK | os.X_OK)
    return CheckResult("run output", ok, f"{run_dir}; writable ancestor={probe}")


def _benchmark_checkpoint_space_check(config: TrainingConfig) -> CheckResult:
    """Check a conservative floor, not a promise that optimizer state will fit."""
    model = _path(config.hf_checkpoint)
    try:
        index = model / "model.safetensors.index.json"
        weights = int(json.loads(index.read_text(encoding="utf-8"))["metadata"]["total_size"]) if index.exists() else sum(p.stat().st_size for p in model.glob("*.safetensors"))
        if weights <= 0:
            raise ValueError("cannot determine local safetensors weight bytes")
        # BF16 Adam saves model (2 bytes/parameter), FP32 master parameters and
        # two FP32 moments: seven HF-weight copies, plus one HF export. The
        # measured 8B checkpoint confirms this ratio. Other optimizers retain
        # the weight-only floor; custom state dtypes/temporary files may add more.
        if config.checkpoint_save_mode == "weights_only":
            minimum = 2 * weights + max(1024 ** 3, weights // 20)
        else:
            copies = 8 if config.optimizer == "adam" else 2
            minimum = weights * (copies + (not _path(config.reference_checkpoint).exists()))
        probe = config.run_dir.parent
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        free = shutil.disk_usage(probe).free
        return CheckResult("benchmark checkpoint disk floor", free >= minimum, f"mode={config.checkpoint_save_mode}; free={free}; checkpoint/export estimate={minimum} bytes; weights_only reserves two HF versions plus headroom; full Adam assumes BF16 weights and FP32 master/moments")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return CheckResult("benchmark checkpoint disk floor", False, str(exc))


def _topology_check(config: TrainingConfig) -> CheckResult:
    total = config.num_nodes * config.gpus_per_node
    model_parallel = config.tensor_parallel_size * config.pipeline_parallel_size * config.context_parallel_size
    divisible = model_parallel > 0 and total % model_parallel == 0
    expected_dp = total // model_parallel if divisible else None
    sizes_valid = all(1 <= size <= total for size in (model_parallel, config.data_parallel_size, config.expert_parallel_size))
    rollout_tp_valid = config.effective_rollout_gpus_per_node % config.effective_rollout_tp == 0
    rollout_tp_valid = rollout_tp_valid and config.effective_rollout_num_gpus % config.effective_rollout_tp == 0
    expert_valid = (total % (config.tensor_parallel_size * config.pipeline_parallel_size * config.expert_parallel_size) == 0)
    batch_valid = (config.rollout_batch_size * config.samples_per_prompt) % config.data_parallel_size == 0
    detail = f"total={total}, TPxPPxCP={model_parallel}, configured_DP={config.data_parallel_size}, expected_DP={expected_dp}, EP={config.expert_parallel_size}; rollout={config.effective_rollout_nodes}x{config.effective_rollout_gpus_per_node}, rollout_TP={config.effective_rollout_tp}; batch_divisible_by_DP={batch_valid}"
    return CheckResult(
        "parallel topology",
        sizes_valid and divisible and config.data_parallel_size == expected_dp and rollout_tp_valid and expert_valid and batch_valid,
        detail,
    )


def _is_routable(host: str) -> bool:
    try:
        address = ipaddress.ip_address(socket.gethostbyname(host))
        return not (address.is_loopback or address.is_unspecified or address.is_multicast)
    except (OSError, ValueError):
        return False


def _endpoint_check(config: TrainingConfig) -> CheckResult:
    if config.train_only:
        return CheckResult("adapter endpoint", True, "training replay does not start an adapter")
    multiple_hosts = _requires_cluster_launcher(config) and (
        config.num_nodes > 1 or config.effective_rollout_nodes > 1 or not config.colocate
    )
    if config.adapter_host in {"0.0.0.0", "::", ""}:
        return CheckResult("adapter endpoint", False, "adapter_host is also advertised as a URL and cannot be a wildcard")
    if multiple_hosts and not _is_routable(config.adapter_host):
        return CheckResult("adapter endpoint", False, "adapter_host must resolve to a routable address on the first rollout node; wildcard and loopback URLs cannot be advertised")
    if config.sglang_router_host != "auto" and multiple_hosts and not _is_routable(config.sglang_router_host):
        return CheckResult("adapter endpoint", False, "use sglang_router_host=auto for slime's managed router, or a routable existing router")
    if multiple_hosts:
        endpoints = [config.frozen_base_url] if config.mode is TrainingMode.CENTRAL_ONLY else []
        try:
            retrieval = _retrieval_identity(config)
            if retrieval.get("endpoint"):
                endpoints.append(retrieval["endpoint"])
        except (OSError, RuntimeError, ValueError) as exc:
            return CheckResult("adapter endpoint", False, str(exc))
        if any(not _is_routable(urllib.parse.urlparse(endpoint).hostname or "") for endpoint in endpoints):
            return CheckResult("adapter endpoint", False, "frozen and Search-R1 endpoints must be routable from the rollout manager")
    if not 0 <= config.adapter_port <= 65535 or not 1 <= config.sglang_router_port <= 65535:
        return CheckResult("adapter endpoint", False, "adapter/router port is outside the valid range")
    return CheckResult("adapter endpoint", True, f"adapter={config.adapter_host}:{config.adapter_port}; bind checked on rollout host at launch; router={config.sglang_router_host}:{config.sglang_router_port}")


def _node_resource_requirements(config: TrainingConfig, layout: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, int]]:
    requirements: dict[str, dict[str, int]] = {}
    roles = [(layout["actor"], config.gpus_per_node)]
    if config.rollout_only or (not config.colocate and not config.train_only):
        roles.append((layout["rollout"], config.effective_rollout_gpus_per_node))
    for selected, count in roles:
        for node in selected:
            required = requirements.setdefault(node["NodeID"], {"GPU": 0, "CPU": 0})
            required["GPU"] += count
            required["CPU"] += count + 1
    return requirements


def _select_cluster_nodes(config: TrainingConfig, nodes: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    if (not config.train_only and config.effective_rollout_num_gpus
            != config.effective_rollout_nodes * config.effective_rollout_gpus_per_node):
        raise PreflightError("constrained rollout placement requires equal per-node allocation; set rollout_num_nodes and rollout_gpus_per_node matching rollout_num_gpus")
    live = sorted((node for node in nodes if node.get("Alive")), key=lambda node: node["NodeManagerAddress"])

    def select(requested: list[str], count: int, gpus: int, excluded: set[str]) -> list[dict[str, Any]]:
        candidates = [node for node in live if node["NodeID"] not in excluded
                      and node.get("Resources", {}).get("GPU", 0) >= gpus
                      and node.get("Resources", {}).get("CPU", 0) >= gpus + 1]
        if requested:
            addresses = [socket.gethostbyname(host) for host in requested]
            if len(set(addresses)) != len(addresses):
                raise PreflightError("node names resolve to duplicate IPs")
            by_ip = {node["NodeManagerAddress"]: node for node in candidates}
            if any(address not in by_ip for address in addresses):
                raise PreflightError(f"requested nodes {requested} are dead, overlap roles, or lack {gpus} GPUs and {gpus + 1} CPUs each")
            return [by_ip[address] for address in addresses]
        if len(candidates) < count:
            raise PreflightError(f"need {count} distinct nodes with {gpus} GPUs and {gpus + 1} CPUs each; found {len(candidates)}")
        return candidates[:count]

    if config.rollout_only:
        requested = config.rollout_node_ips or (config.actor_node_ips if config.colocate else [])
        return {"actor": [], "rollout": select(requested,
                config.effective_rollout_nodes, config.effective_rollout_gpus_per_node, set())}
    explicit_overlap = bool(config.actor_node_ips and config.rollout_node_ips)
    rollout_addresses = {socket.gethostbyname(host) for host in config.rollout_node_ips} if not config.colocate and not config.train_only and not explicit_overlap else set()
    excluded = {node["NodeID"] for node in live if node["NodeManagerAddress"] in rollout_addresses}
    actor = select(config.actor_node_ips, config.num_nodes, config.gpus_per_node, excluded)
    rollout = actor if config.colocate or config.train_only else select(
        config.rollout_node_ips, config.effective_rollout_nodes, config.effective_rollout_gpus_per_node,
        set() if explicit_overlap else {node["NodeID"] for node in actor},
    )
    layout = {"actor": actor, "rollout": rollout}
    requirements = _node_resource_requirements(config, layout)
    for node in {node["NodeID"]: node for node in actor + rollout}.values():
        required = requirements[node["NodeID"]]
        resources = node.get("Resources", {})
        if any(resources.get(name, 0) < count for name, count in required.items()):
            raise PreflightError(f"combined actor/rollout placement needs {required['GPU']} GPUs and {required['CPU']} CPUs per selected host")
    return layout


def _visibility_spec(config: TrainingConfig) -> dict[str, Any]:
    paths = {
        str(_path(config.slime_path) / "slime"): True,
        str(_path(config.slime_path) / "slime_plugins"): True,
        str(_path(config.megatron_path) / "megatron"): True,
        str(_path(config.stackplanner_path) / "backend/packages/harness"): True,
        str(_path(config.deer_flow_config_path)): False,
        str(_path(config.data_path)): False,
        str(_path(config.hf_checkpoint)): False,
        str(_path(config.reference_checkpoint)): False,
        str(_path(config.tokenizer or config.hf_checkpoint)): False,
    }
    for value in (config.resume_from, config.replay_path, config.capability_layer_map,
                  config.capability_probe_manifest, config.capability_taxonomy_path):
        if value:
            paths[str(_path(value))] = False
    resolved = config.run_dir / "resolved_config.yaml"
    if resolved.exists():
        paths[str(resolved)] = False
    manifests = {path: {"code": code, "files": _file_manifest(Path(path), code=code)} for path, code in paths.items()}
    for value in (config.hf_checkpoint, config.reference_checkpoint, config.resume_from):
        if value:
            files = manifests[str(_path(value))]["files"]
            if not any(Path(name).suffix in {".safetensors", ".bin", ".pt", ".distcp"} and item["size"] > 0 for name, item in files.items()):
                raise PreflightError(f"checkpoint has no nonempty weight shards: {_path(value)}")
    try:
        versions = {name: importlib.metadata.version(name) for name in ("ray", "torch", "sglang", "transformer-engine")}
    except importlib.metadata.PackageNotFoundError as exc:
        raise PreflightError(f"training environment is incomplete: {exc}") from exc
    return {"paths": manifests, "versions": versions, "python": sys.version_info[:2], "executable": sys.executable}


def _harness_environment(config: TrainingConfig) -> dict[str, str]:
    """Declare this plugin's worker inputs without forwarding arbitrary driver variables."""
    settings = {
        "SP_TRAINING_MODE": config.mode.value,
        "SP_TRAINING_RUN_ID": config.run_id,
        "SP_TRAINING_RESOLVED_CONFIG": str(config.run_dir / "resolved_config.yaml"),
        "SP_TRAINING_REWARD_FUNCTION": config.reward_function,
        "SP_TRAINING_REWARD_CONFIG": json.dumps(config.reward_config, sort_keys=True),
        "SP_TRAINING_MAX_ITERATIONS": str(config.max_iterations),
        "SP_TRAINING_MAX_PARALLEL_DELEGATES": str(config.max_parallel_delegates),
        "SP_TRAINING_EPISODE_TIMEOUT_SECONDS": str(config.episode_timeout_seconds),
        "SP_CAPABILITY_LAYER_MAP": str(_path(config.capability_layer_map)) if config.capability_layer_map else "",
        "SP_DECOUPLING_SCOPE": config.decoupling_scope.value,
        "SP_BASE_CHECKPOINT_SHA256": config.base_checkpoint_sha256,
        "SP_METRICS_JSONL": str(config.run_dir / "metrics/metrics.jsonl"),
        "DEER_FLOW_CONFIG_PATH": str(_path(config.deer_flow_config_path)),
    }
    names = [*settings, "SP_TRAINING_TOOL_OBSERVATION_DIR"]
    if config.experiment is Experiment.BENCHMARK:
        names.extend(("DCC_CONFIG", "RAGFLOW_API_KEY_FILE", "DCC_JUDGE_API_KEY_FILE", "SP_EPISODE_STAGING_ROOT"))
    if extra := os.environ.get("SLIME_RAY_INHERITED_ENV_VARS"):
        names.append(extra)
    return {
        **settings,
        "SLIME_RAY_INHERITED_ENV_VARS": ",".join(names),
        "SLIME_METRICS_JSONL": settings["SP_METRICS_JSONL"],
        "SLIME_RUN_ID": config.run_id,
        "SLIME_PROTECTED_CUSTOM_CONFIG_KEYS": " ".join(sorted(config.protected_custom_config_keys)),
    }


def _worker_environment(environment: dict[str, str]) -> dict[str, str]:
    # Ray and torch are optional until an actual cluster check is requested.
    from slime.ray.utils import add_default_ray_env_vars

    names = {"HOME", "USER", "LANG", "TMPDIR", "CUDA_DEVICE_MAX_CONNECTIONS", "RAY_ADDRESS"}
    inherited = {
        name: value
        for name, value in os.environ.items()
        if name in names or name.startswith(("NCCL_", "GLOO_", "UCX_"))
    }
    return add_default_ray_env_vars(inherited | environment)


def _cluster_preflight(config: TrainingConfig, environment: dict[str, str]) -> dict[str, list[dict[str, Any]]]:
    try:
        import ray
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
    except ImportError as exc:
        raise PreflightError(f"Ray is missing from the training environment: {exc}") from exc

    if not _topology_check(config).ok or not _endpoint_check(config).ok:
        raise PreflightError("invalid parallel topology or unroutable adapter/router endpoint")
    worker_env = _worker_environment(environment)
    try:
        if not ray.is_initialized():
            ray.init(address=config.ray_address, runtime_env={"env_vars": worker_env})
    except Exception as exc:
        raise PreflightError(f"cannot attach to existing Ray cluster {config.ray_address!r}: {exc}") from exc
    layout = _select_cluster_nodes(config, ray.nodes())
    node_requirements = _node_resource_requirements(config, layout)
    required_gpus = sum(required["GPU"] for required in node_requirements.values())
    if ray.available_resources().get("GPU", 0) < required_gpus:
        raise PreflightError(f"existing Ray cluster has fewer than {required_gpus} free GPUs")
    spec = _visibility_spec(config)
    output_parent = config.run_dir.parent
    while not output_parent.exists():
        output_parent = output_parent.parent
    script = "import json,sys; from slime.ray.node_probe import node_visibility; print(json.dumps(node_visibility(json.loads(sys.stdin.read()))))"
    probe = ray.remote(_run_node_probe)
    with tempfile.NamedTemporaryFile(mode="w+", prefix=".sp-preflight-", dir=output_parent) as marker:
        token = os.urandom(24).hex()
        marker.write(token)
        marker.flush()
        spec.update(output_marker=marker.name, output_token=token,
                    imports=("torch", "ray", "sglang", "transformer_engine.pytorch", "megatron.training", "deerflow"),
                    multiple_hosts=len({node["NodeID"] for node in layout["actor"] + layout["rollout"]}) > 1)
        selected = {node["NodeID"]: node for node in layout["actor"] + layout["rollout"]}
        refs = []
        for node in selected.values():
            node_spec = dict(spec)
            node_spec["required_gpus"] = node_requirements[node["NodeID"]]["GPU"]
            if node["NodeID"] == layout["rollout"][0]["NodeID"] and not config.train_only:
                if config.experiment is Experiment.BENCHMARK:
                    node_spec["imports"] += _training_preview(config)[1]
                node_spec["adapter"] = (config.adapter_host, config.adapter_port)
                retrieval = _retrieval_identity(config)
                node_spec["endpoints"] = [retrieval["endpoint"]] if retrieval.get("endpoint") else []
                if config.mode is TrainingMode.CENTRAL_ONLY:
                    node_spec["endpoints"].append(config.frozen_base_url)
                if config.sglang_router_host not in {"auto", "localhost", "127.0.0.1"}:
                    node_spec["endpoints"].append(f"http://{config.sglang_router_host}:{config.sglang_router_port}")
            refs.append(probe.options(
                num_cpus=0.1, num_gpus=0,
                scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=node["NodeID"], soft=False),
            ).remote([sys.executable, "-c", script], input=json.dumps(node_spec), env=worker_env,
                     expected_python=sys.version_info[:2], text=True, stderr=subprocess.STDOUT,
                     timeout=config.preflight_timeout_seconds))
        try:
            results = ray.get(refs, timeout=config.preflight_timeout_seconds + 10)
            failures = []
            for node, result in zip(selected.values(), results, strict=True):
                report = json.loads(result.splitlines()[-1])
                node["gpu_memory_mib"] = report.get("gpu_memory_mib", [])
                errors = report["errors"]
                failures.extend(f"{node['NodeManagerAddress']}: {error}" for error in errors)
            if failures:
                raise PreflightError("; ".join(failures))
        except Exception as exc:
            for ref in refs:
                ray.cancel(ref)
            raise PreflightError(f"cluster visibility failed; stage code/environment/models/data at identical absolute paths and mount shared output: {exc}") from exc
    return layout


def _install_cluster_placement(config: TrainingConfig, layout: dict[str, list[dict[str, Any]]]) -> None:
    import ray
    from ray.util.placement_group import placement_group
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy, PlacementGroupSchedulingStrategy
    from slime.ray import placement_group as native

    def create(num_gpus: int):
        roles = [(layout["actor"], config.gpus_per_node)]
        if config.rollout_only:
            roles = [(layout["rollout"], config.effective_rollout_gpus_per_node)]
        elif not config.colocate and not config.train_only:
            roles.append((layout["rollout"], config.effective_rollout_gpus_per_node))
        bundles = []
        for nodes, count in roles:
            for node in nodes:
                resource = f"node:{node['NodeManagerAddress']}"
                if resource not in node["Resources"]:
                    raise PreflightError(f"Ray node affinity resource missing: {resource}")
                bundles.extend({"GPU": 1, "CPU": 1, resource: 0.001} for _ in range(count))
        if len(bundles) != num_gpus:
            raise PreflightError(f"trainer GPU layout changed: expected {len(bundles)}, received {num_gpus}")
        pg = placement_group(bundles, strategy="PACK")
        ray.get(pg.ready(), timeout=config.preflight_timeout_seconds)
        actors = [native.InfoActor.options(scheduling_strategy=PlacementGroupSchedulingStrategy(
            placement_group=pg, placement_group_bundle_index=index,
        )).remote() for index in range(num_gpus)]
        try:
            locations = ray.get([actor.get_ip_and_gpu_id.remote() for actor in actors], timeout=config.preflight_timeout_seconds)
        finally:
            for actor in actors:
                ray.kill(actor)
        order = []
        offset = 0
        for nodes, count in roles:
            for node in nodes:
                indices = list(range(offset, offset + count))
                if any(locations[index][0] != node["NodeManagerAddress"] for index in indices):
                    raise PreflightError("Ray placed a GPU bundle outside its configured node")
                order.extend(sorted(indices, key=lambda index: locations[index][1]))
                offset += count
        return pg, order, [locations[index][1] for index in order]

    native._create_placement_group = create
    original_create_manager = native.create_rollout_manager

    def create_manager(args: Any, pg: Any):
        from slime.ray import rollout

        manager = rollout.RolloutManager

        class PinnedManager:
            @staticmethod
            def options(**kwargs: Any):
                return manager.options(**kwargs, scheduling_strategy=NodeAffinitySchedulingStrategy(
                    node_id=layout["rollout"][0]["NodeID"], soft=False,
                ))

        rollout.RolloutManager = PinnedManager
        try:
            return original_create_manager(args, pg)
        finally:
            rollout.RolloutManager = manager

    native.create_rollout_manager = create_manager


def _run_trainer(entry: str, arguments: list[str]) -> int:
    config = TrainingConfig.load(os.environ["SP_TRAINING_RESOLVED_CONFIG"])
    expected = _path(config.slime_path) / ("train_async.py" if config.fully_async and not config.train_only else "train.py")
    if Path(entry).resolve() != expected.resolve():
        raise PreflightError("trainer entry does not match resolved configuration")
    # The child process already has the launch plan and its worker selector.
    layout = _cluster_preflight(config, {})
    _install_cluster_placement(config, layout)
    from slime.utils import arguments as native_arguments

    parse_args = native_arguments.parse_args

    def checked_parse_args(*args: Any, **kwargs: Any):
        resolved = parse_args(*args, **kwargs)
        _validate_trainer_args(config, resolved)
        return resolved

    native_arguments.parse_args = checked_parse_args
    sys.argv = [entry, *arguments]
    runpy.run_path(entry, run_name="__main__")
    return 0


def _validate_trainer_args(config: TrainingConfig, args: Any) -> None:
    expected = {
        "tensor_model_parallel_size": config.tensor_parallel_size,
        "pipeline_model_parallel_size": config.pipeline_parallel_size,
        "context_parallel_size": config.context_parallel_size,
        "expert_model_parallel_size": config.expert_parallel_size,
        "rollout_num_gpus": config.effective_rollout_num_gpus,
        "rollout_num_gpus_per_engine": config.effective_rollout_tp,
        "num_gpus_per_node": config.effective_rollout_gpus_per_node,
        "global_batch_size": config.rollout_batch_size * config.samples_per_prompt,
    }
    if not config.rollout_only:
        expected.update(actor_num_nodes=config.num_nodes, actor_num_gpus_per_node=config.gpus_per_node,
                        data_parallel_size=config.data_parallel_size, colocate=config.colocate)
    for name, value in expected.items():
        if getattr(args, name, None) != value:
            raise PreflightError(f"effective trainer {name}={getattr(args, name, None)!r}; preflight checked {value!r}")
    if args.global_batch_size % (config.data_parallel_size * args.micro_batch_size):
        raise PreflightError("global batch size must be divisible by DP * micro_batch_size")


def _routing_checks(config: TrainingConfig, router: RoleRouter) -> list[CheckResult]:
    routes = router.table()
    central = next(route for route in routes if route["role"] == "central")
    central_ok = central["backend"] is Backend.ACTOR and central["trainable"] is True
    checks = [CheckResult("Central route", central_ok, str(central))]
    subagents = [route for route in routes if route["role"] != "central"]
    if config.mode is TrainingMode.CENTRAL_ONLY:
        expected = all(route["backend"] is Backend.FROZEN and route["trainable"] is False for route in subagents)
        complete = bool(config.frozen_model and config.frozen_base_url)
        checks.append(CheckResult("Central-only subagent isolation", expected and complete, f"routes={subagents}; frozen backend configured={complete}"))
    else:
        expected = all(route["backend"] is Backend.ACTOR and route["trainable"] is True for route in subagents)
        configured_actor = config.actor_base_url.rstrip("/")
        expected_actor = f"http://{config.adapter_host}:{config.adapter_port}/v1"
        # With port zero each rollout worker allocates a collision-free local
        # adapter and EpisodeModelFactory rewrites actor calls to its actual
        # port. The static actor_base_url is then only documentary.
        same_actor = config.adapter_port == 0 or configured_actor == expected_actor
        checks.append(CheckResult("shared actor invariant", expected and same_actor, f"routes={subagents}; per-worker ephemeral adapter={config.adapter_port == 0}; static actor endpoint matches={configured_actor == expected_actor}"))
    return checks


def _requires_cluster_launcher(config: TrainingConfig) -> bool:
    return (
        config.cluster_preflight
        or config.num_nodes > 1
        or bool(config.actor_node_ips or config.rollout_node_ips)
        or (not config.train_only and config.rollout_num_nodes is not None and config.rollout_num_nodes > 1)
    )


def _launch_start(config: TrainingConfig) -> int:
    """Keep the recorded start and absolute rollout horizon aligned with native arguments."""
    extra = config.extra_slime_args
    options = [arg.partition("=")[0] for arg in extra if arg.startswith("--")]
    if config.resume_from:
        selectors = ("--ckpt-step", "--start-rollout-id", "--non-persistent-ckpt-type")
        if any(name.startswith(opt) for opt in options for name in selectors):
            raise ValueError("resume_from owns checkpoint and datasource selection; remove checkpoint/rollout selection overrides from extra_slime_args")
        checkpoint = _path(config.resume_from)
        start = _checkpoint_next_rollout_id(checkpoint)
        marker = checkpoint / f"iter_{start - 1:07d}" / "slime_bridge.json"
        if marker.is_file() and not config.bridge_lora:
            raise ValueError("A compact Bridge checkpoint cannot resume full or legacy training")
        # Finetuning and custom sources have their own cursor contracts.
        custom = ("--finetune", "--disable-rollout-global-dataset", "--data-source-path")
        if not any(name.startswith(opt) for opt in options for name in custom):
            cursor = checkpoint / "rollout" / f"global_dataset_state_dict_{start - 1}.pt"
            if not cursor.is_file():
                raise ValueError("resume_from is missing the matching global dataset checkpoint state")
        return start

    # Native argparse accepts both --option=value and --option value.
    # Retain its last-value precedence and leave other extras unchanged.
    start = 0
    for i, argument in enumerate(extra):
        option, equals, value = argument.partition("=")
        if not option.startswith("--") or not "--start-rollout-id".startswith(option):
            continue
        try:
            start = int(value if equals else extra[i + 1])
        except (ValueError, IndexError):
            raise ValueError("--start-rollout-id requires a nonnegative integer") from None
    if start < 0:
        raise ValueError("--start-rollout-id requires a nonnegative integer")
    return start


def build_slime_command(config: TrainingConfig) -> tuple[str, ...]:
    slime = _path(config.slime_path)
    entry = slime / ("train_async.py" if config.fully_async and not config.train_only else "train.py")
    run_dir = config.run_dir
    start_rollout_id = _launch_start(config)
    prompt_data = str(_path(config.data_path))
    if config.data_start or config.data_limit:
        end = config.data_start + config.data_limit if config.data_limit else ""
        prompt_data = f"{prompt_data}@[{config.data_start}:{end}]"
    # Group-relative estimators apply reference KL in the policy loss;
    # PPO consumes its KL coefficient when shaping token rewards.
    uses_kl_loss = config.algorithm in {"grpo", "gspo", "cispo"}
    launcher = ["-m", "slime_plugins.stackplanner.cli", "--run-trainer"] if _requires_cluster_launcher(config) else []
    args = [
        sys.executable,
        *launcher,
        str(entry),
        "--actor-num-nodes",
        str(config.num_nodes),
        "--actor-num-gpus-per-node",
        str(config.gpus_per_node),
        "--num-gpus-per-node",
        str(config.effective_rollout_gpus_per_node),
        "--rollout-num-gpus",
        str(config.effective_rollout_num_gpus),
        "--rollout-num-gpus-per-engine",
        str(config.effective_rollout_tp),
        "--sglang-router-port",
        str(config.sglang_router_port),
        "--sglang-engine-port-base",
        str(config.sglang_engine_port_base),
        "--hf-checkpoint",
        str(_path(config.hf_checkpoint)),
        "--tokenizer-model",
        str(_path(config.tokenizer or config.hf_checkpoint)),
        "--tokenizer-type",
        "HuggingFaceTokenizer",
        "--ref-load",
        str(_path(config.reference_checkpoint)),
        "--load",
        str(_path(config.resume_from or config.reference_checkpoint)),
        "--start-rollout-id",
        str(start_rollout_id),
        "--save",
        str(run_dir / "checkpoints"),
        "--save-interval",
        str(config.save_interval),
        "--checkpoint-save-mode",
        config.checkpoint_save_mode,
        "--prompt-data",
        prompt_data,
        "--custom-generate-function-path",
        config.custom_generate_function.replace(":", "."),
        "--custom-reward-post-process-path",
        config.reward_post_process_function.replace(":", "."),
        "--input-key",
        config.input_key,
        "--label-key",
        config.label_key,
        "--num-rollout",
        str(start_rollout_id + config.train_steps),
        "--rollout-batch-size",
        str(config.rollout_batch_size),
        "--n-samples-per-prompt",
        str(config.samples_per_prompt),
        "--num-steps-per-rollout",
        "1",
        "--global-batch-size",
        str(config.rollout_batch_size * config.samples_per_prompt),
        "--rollout-max-context-len",
        str(config.max_context_tokens),
        "--rollout-max-response-len",
        str(config.max_response_tokens),
        "--rollout-temperature",
        str(config.temperature),
        "--rollout-top-p",
        str(config.top_p),
        "--rollout-seed",
        str(config.seed),
        "--seed",
        str(config.seed),
        "--advantage-estimator",
        config.algorithm,
        "--lr",
        str(config.learning_rate),
        "--kl-coef",
        str(0.0 if uses_kl_loss else config.kl_coefficient),
        "--eps-clip",
        str(config.clip_epsilon),
        "--optimizer",
        config.optimizer,
        "--tensor-model-parallel-size",
        str(config.tensor_parallel_size),
        "--pipeline-model-parallel-size",
        str(config.pipeline_parallel_size),
        "--context-parallel-size",
        str(config.context_parallel_size),
        "--expert-model-parallel-size",
        str(config.expert_parallel_size),
        "--dump-details",
        str(run_dir / "rollouts"),
        "--save-debug-rollout-data",
        str(run_dir / "rollouts/{rollout_id}.pt"),
        "--use-tensorboard",
    ]
    if config.export_hf_checkpoint and (not config.bridge_lora or config.lora_export_hf):
        args.extend(("--save-hf", str(run_dir / "checkpoints/hf_step_{rollout_id}")))
    if config.finetune_method == "lora":
        from slime_plugins.peft.config import targets

        args.extend(("--actor-lora-rank", str(config.lora_rank), "--actor-lora-alpha", str(config.lora_alpha)))
        args.extend(("--actor-lora-type", config.lora_type, "--actor-lora-dropout", str(config.lora_dropout),
                     "--actor-lora-sync", config.lora_sync, "--actor-lora-targets",
                     *targets(config.lora_type, config.lora_target_modules)))
        if not config.resume_from:
            # The base checkpoint has no optimizer state for the new parameters.
            args.append("--finetune")
    if uses_kl_loss and config.kl_coefficient != 0:
        args.extend(("--use-kl-loss", "--kl-loss-coef", str(config.kl_coefficient)))
    if config.sglang_router_host not in {"auto", "127.0.0.1", "localhost"}:
        args.extend(("--sglang-router-ip", config.sglang_router_host))
    if config.eval_interval > 0:
        args.extend(("--eval-interval", str(config.eval_interval)))
    if config.ole_enabled:
        args.extend(
            (
                "--rollout-function-path",
                "slime_plugins.stackplanner.ole.generate_rollout",
                "--rollout-data-postprocess-path",
                "slime_plugins.stackplanner.ole.apply_selection_to_advantages",
            )
        )
    if config.capability_decoupling and not config.capability_probe_bootstrap:
        args.extend(
            (
                "--custom-train-sample-transform-path",
                config.capability_loss_function,
                "--custom-megatron-before-train-step-hook-path",
                config.capability_gradient_router_function,
                "--custom-megatron-train-batch-hook-path",
                "slime_plugins.stackplanner.capability.gradient_router.attach_microbatch_capability",
                "--no-gradient-accumulation-fusion",
            )
        )
    if config.colocate:
        args.append("--colocate")
    if config.offload:
        args.append("--offload")
    if config.rollout_only:
        args.append("--debug-rollout-only")
    if config.train_only:
        args.extend(("--debug-train-only", "--load-debug-rollout-data", str(_path(config.replay_path))))
    if config.resume_from:
        # A resumed invocation may request only the remaining updates, so its
        # derived ``num_rollout`` (and freshly constructed scheduler horizon)
        # can differ from the original run. Restore the checkpoint scheduler
        # contract and consumed-step counter rather than resetting either.
        args.append("--use-checkpoint-opt-param-scheduler")
        custom = ("--finetune", "--disable-rollout-global-dataset", "--data-source-path")
        options = [arg.partition("=")[0] for arg in config.extra_slime_args if arg.startswith("--")]
        if not any(name.startswith(option) for option in options for name in custom):
            args.extend(("--expected-checkpoint-iteration", str(start_rollout_id - 1)))
    args.extend(config.extra_slime_args)
    return tuple(args)


def _runtime_integration_check(config: TrainingConfig) -> CheckResult:
    if config.custom_generate_function.replace(":", ".") != "slime_plugins.stackplanner.benchmark_training.generate":
        return CheckResult("native training integration", False, "Legacy generation hooks require the retired SP runtime; use a BENCHMARK profile such as configs/clause_central.yaml")
    root = _path(config.stackplanner_path)
    ok = (root / "dcc_harness/datasets/benchmark_plugins.py").is_file()
    return CheckResult("native training integration", ok, f"native DCCv2 dataset plugin: {root}")


def build_plan(config: TrainingConfig) -> LaunchPlan:
    stackplanner = _path(config.stackplanner_path)
    slime = _path(config.slime_path)
    megatron = _path(config.megatron_path)
    checks = [
        _runtime_integration_check(config),
        _path_check("StackPlanner repository", config.stackplanner_path, directory=True),
        _path_check("slime repository", config.slime_path, directory=True),
        _path_check("Megatron repository", config.megatron_path, directory=True),
        _path_check("StackPlanner runtime config", config.deer_flow_config_path),
        _retrieval_config_check(config),
        _module_check("StackPlanner Python package", "deerflow", stackplanner / "backend/packages/harness"),
        _module_check("slime Python package", "slime", slime),
        _module_check("Megatron training package", "megatron.training", megatron),
        _function_check("StackPlanner custom-generate hook", config.custom_generate_function, slime),
        _function_check("StackPlanner reward function", config.reward_function, slime),
        _function_check("StackPlanner reward post-process hook", config.reward_post_process_function, slime),
        _data_check(config),
        _model_check("actor checkpoint", config.hf_checkpoint),
        CheckResult("reference checkpoint", True, "benchmark rollout-only loads HF weights without a Megatron reference")
        if config.experiment is Experiment.BENCHMARK and config.rollout_only and config.kl_coefficient == 0
        else _model_check("reference checkpoint", config.reference_checkpoint, require_hf_config=False),
        _tokenizer_check(config),
        _endpoint_check(config),
        CheckResult("GPU topology", True, "per-node live inventory runs with the cluster launcher or --cluster-preflight"),
        _topology_check(config),
        _output_check(config),
    ]
    if (config.experiment is Experiment.BENCHMARK or config.checkpoint_save_mode == "weights_only") and not config.rollout_only:
        checks.append(_benchmark_checkpoint_space_check(config))
    if config.bridge_lora:
        kind = "canonical_lora.CanonicalLoRA" if config.lora_type == "canonical" else "lora.LoRA"
        checks.append(_function_check("Megatron Bridge PEFT", "megatron.bridge.peft." + kind, megatron))
        if config.lora_sync == "adapter":
            checks.append(CheckResult("LoRA rollout base", _path(config.hf_checkpoint) == _path(config.reference_checkpoint),
                                      "Adapter sync requires identical HF checkpoint and reference paths"))
    if config.ole_enabled:
        for name in ("generate_rollout", "apply_selection_to_advantages"):
            checks.append(_function_check(f"OLE {name} hook", f"slime_plugins.stackplanner.ole.{name}", slime))
    try:
        roles = _discover_policy_roles(stackplanner)
        role_check = CheckResult("runtime policy registry", True, ", ".join(roles))
    except (OSError, SyntaxError, ValueError) as exc:
        roles = ()
        role_check = CheckResult("runtime policy registry", False, str(exc))
    checks.append(role_check)
    router = RoleRouter(config.mode, roles, config.role_overrides)
    checks.extend(_routing_checks(config, router))
    cuda_library_path = os.pathsep.join(
        (
            str(Path(os.environ.get("CUDA_HOME", sys.prefix)) / "lib"),
            str(Path(os.environ.get("CUDA_HOME", sys.prefix)) / "targets/x86_64-linux/lib"),
            str(Path(os.environ.get("CUDA_HOME", sys.prefix)) / "targets/x86_64-linux/lib/stubs"),
            os.environ.get("LIBRARY_PATH", ""),
        )
    )
    env = {
        **_harness_environment(config),
        "TENSORBOARD_DIR": str(config.run_dir / "metrics/tensorboard"),
        "RAY_ADDRESS": config.ray_address,
        # FlashInfer JIT invokes the host linker directly. LD_LIBRARY_PATH is
        # runtime-only; LIBRARY_PATH must name conda CUDA's libcudart/libcuda
        # directories for the link step, including inside Ray actors.
        "LIBRARY_PATH": cuda_library_path,
        "PYTHONPATH": os.pathsep.join(
            (
                str(megatron),
                str(_REPO_ROOT),
                str(slime),
                str(stackplanner / "backend/packages/harness"),
                *([str(stackplanner)] if config.experiment is Experiment.BENCHMARK else []),
                os.environ.get("PYTHONPATH", ""),
            )
        ),
    }
    env["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"
    if config.cluster_preflight:
        try:
            layout = _cluster_preflight(config, env)
            checks.append(CheckResult("Ray cluster visibility", True, json.dumps(layout)))
        except (OSError, RuntimeError, ValueError) as exc:
            checks.append(CheckResult("Ray cluster visibility", False, str(exc)))
    else:
        detail = (
            "deferred to trainer launch; --cluster-preflight probes existing cluster using CPU tasks"
            if _requires_cluster_launcher(config)
            else "not requested; native single-node launch (use --cluster-preflight for live checks)"
        )
        checks.append(CheckResult("Ray cluster visibility", True, detail))
    return LaunchPlan(config, roles, tuple(router.table()), build_slime_command(config), env, tuple(checks))


def _redacted_command(command: Sequence[str]) -> str:
    redacted: list[str] = []
    hide_next = False
    for part in command:
        if hide_next:
            redacted.append("<redacted>")
            hide_next = False
            continue
        redacted.append(part)
        option = part.lstrip("-").lower()
        if part.startswith("--") and any(marker in option for marker in _SENSITIVE_OPTION_MARKERS):
            hide_next = "=" not in part
            if "=" in part:
                redacted[-1] = part.split("=", 1)[0] + "=<redacted>"
    return shlex.join(redacted)


def _print_plan(plan: LaunchPlan) -> None:
    print(f"experiment: {plan.config.experiment.value}")
    print(f"mode: {plan.config.mode.value}")
    if plan.config.finetune_method == "lora":
        print(f"LoRA: {plan.config.lora_type}, rank={plan.config.lora_rank}, alpha={plan.config.lora_alpha}, sync={plan.config.lora_sync}")
    print(f"run directory: {plan.config.run_dir}")
    print(f"resources: {plan.config.num_nodes} node(s) x {plan.config.gpus_per_node} GPU(s)")
    print("routes:")
    for route in plan.route_table:
        backend = route["backend"].value if isinstance(route["backend"], Backend) else route["backend"]
        print(f"  {route['role']}: backend={backend}, trainable={route['trainable']}")
    print("preflight:")
    for check in plan.checks:
        print(f"  [{'OK' if check.ok else 'FAIL'}] {check.name}: {check.detail}")
    print("slime command:")
    print(f"  {_redacted_command(plan.command)}")


def _environment_record(plan: LaunchPlan, search_r1_identity: dict[str, Any]) -> dict[str, Any]:
    def git_head(path: Path) -> str | None:
        try:
            return subprocess.run(
                ["git", "-C", str(path), "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            ).stdout.strip()
        except subprocess.SubprocessError:
            return None

    return {
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "python": sys.version,
        "platform": sys.platform,
        "repository_head": git_head(_REPO_ROOT),
        "stackplanner_tree": git_head(_path(plan.config.stackplanner_path)),
        "slime_tree": git_head(_path(plan.config.slime_path)),
        "megatron_tree": git_head(_path(plan.config.megatron_path)),
        "container_image": os.environ.get("CONTAINER_IMAGE_NAME"),
        "policy_roles": list(plan.policy_roles),
        "route_table": [{**route, "backend": route["backend"].value if isinstance(route["backend"], Backend) else route["backend"]} for route in plan.route_table],
        "retrieval": search_r1_identity,
        **({"search_r1": search_r1_identity} if plan.config.experiment != Experiment.BENCHMARK else {}),
    }


def _checkpoint_identity(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"path": str(path), "exists": False}
    if path.is_file():
        return {
            "path": str(path),
            "exists": True,
            "kind": "file",
            "size": path.stat().st_size,
            "sha256": _sha256(path),
        }
    preferred = (
        "model.safetensors",
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "latest_checkpointed_iteration.txt",
    )
    files = []
    for name in preferred:
        candidate = path / name
        if candidate.is_file():
            files.append(
                {
                    "relative_path": name,
                    "size": candidate.stat().st_size,
                    "sha256": _sha256(candidate),
                }
            )
    return {
        "path": str(path),
        "exists": True,
        "kind": "directory",
        "identity_files": files,
    }


def _checkpoint_next_rollout_id(path: Path) -> int:
    tracker = path / "latest_checkpointed_iteration.txt"
    try:
        value = tracker.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise ValueError(f"resume checkpoint tracker is unreadable: {tracker}") from exc
    if value == "release":
        raise ValueError("resume_from must be a trained checkpoint, not a release checkpoint")
    try:
        iteration = int(value)
    except ValueError as exc:
        raise ValueError(f"invalid resume checkpoint iteration: {value!r}") from exc
    if iteration < 0:
        raise ValueError(f"invalid resume checkpoint iteration: {iteration}")
    return iteration + 1


def _prepare_run(plan: LaunchPlan) -> None:
    # This network gate runs before the output directory, GPU monitor, Ray
    # actors, or trainer process exists. A configured-but-dead retriever can
    # therefore never silently turn into a formal run.
    search_r1_identity = _retrieval_identity(plan.config, live=True)
    run_dir = plan.config.run_dir
    # Preflight has already established collision freedom; exist_ok=False also
    # closes the race between checking and creating the formal run directory.
    run_dir.mkdir(parents=True, exist_ok=False)
    for relative in ("logs", "rollouts", "checkpoints/start", "gpu", "metrics"):
        (run_dir / relative).mkdir(parents=True)
    (run_dir / "resolved_config.yaml").write_text(json.dumps(plan.config.as_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (run_dir / "command.txt").write_text(_redacted_command(plan.command) + "\n", encoding="utf-8")
    (run_dir / "environment.json").write_text(
        json.dumps(_environment_record(plan, search_r1_identity), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    start_checkpoint = _path(plan.config.resume_from or plan.config.reference_checkpoint)
    data_path = _path(plan.config.data_path)
    tokenizer_path = _path(plan.config.tokenizer or plan.config.hf_checkpoint)
    (run_dir / "checkpoints/start/source.json").write_text(
        json.dumps(
            {
                "hf_checkpoint": str(_path(plan.config.hf_checkpoint)),
                "reference_checkpoint": str(_path(plan.config.reference_checkpoint)),
                "base_checkpoint_sha256": plan.config.base_checkpoint_sha256,
                "resume_from": str(_path(plan.config.resume_from)) if plan.config.resume_from else None,
                "start_rollout_id": (
                    int(plan.command[plan.command.index("--start-rollout-id") + 1])
                    if "--start-rollout-id" in plan.command else None
                ),
                "start_checkpoint_identity": _checkpoint_identity(start_checkpoint),
                "tokenizer_identity": _checkpoint_identity(tokenizer_path),
                "training_data": {
                    "path": str(data_path),
                    "size": data_path.stat().st_size,
                    "sha256": _sha256(data_path),
                },
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def _gpu_monitor(path: Path, stop: threading.Event) -> None:
    fields = "timestamp,index,name,memory.total,memory.used,utilization.gpu,utilization.memory,power.draw"
    query = fields.removeprefix("timestamp,")
    with path.open("w", encoding="utf-8") as handle:
        handle.write(fields + "\n")
        while not stop.is_set():
            timestamp = dt.datetime.now(dt.timezone.utc).isoformat()
            try:
                result = subprocess.run(
                    ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
                for line in result.stdout.splitlines():
                    handle.write(f"{timestamp},{line}\n")
                handle.flush()
            except OSError as exc:
                handle.write(f"{timestamp},ERROR,{json.dumps(str(exc))}\n")
                handle.flush()
            stop.wait(15)


def execute(plan: LaunchPlan) -> int:
    if not plan.ok:
        failed = "; ".join(f"{item.name}: {item.detail}" for item in plan.checks if not item.ok)
        raise PreflightError(failed)
    _prepare_run(plan)
    run_dir = plan.config.run_dir
    stop = threading.Event()
    monitor = threading.Thread(target=_gpu_monitor, args=(run_dir / "gpu/nvidia-smi.csv", stop), daemon=True)
    monitor.start()
    env = os.environ.copy()
    env.update(plan.environment)
    log_path = run_dir / "logs/train.log"
    started = time.monotonic()
    child: subprocess.Popen[str] | None = None
    try:
        with log_path.open("w", encoding="utf-8") as log:
            child = subprocess.Popen(
                plan.command,
                cwd=_path(plan.config.slime_path),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert child.stdout is not None
            for line in child.stdout:
                sys.stdout.write(line)
                log.write(line)
                log.flush()
            return_code = child.wait()
    except KeyboardInterrupt:
        if child and child.poll() is None:
            child.send_signal(signal.SIGINT)
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.terminate()
        return_code = 130
    finally:
        stop.set()
        monitor.join(timeout=20)
    summary = {
        "run_id": plan.config.run_id,
        "mode": plan.config.mode.value,
        "requested_optimizer_steps": plan.config.train_steps,
        "process_return_code": return_code,
        "wall_time_seconds": round(time.monotonic() - started, 3),
        "completion_verified": False,
        "note": "Successful optimizer updates must be populated from slime metrics before formal acceptance.",
    }
    (run_dir / "metrics/summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if return_code == 0 and not (plan.config.rollout_only or plan.config.dry_run):
        from .audit import AuditError, audit_run

        try:
            audit = audit_run(run_dir, plan.config.train_steps)
        except AuditError as exc:
            summary["completion_audit_error"] = str(exc)
            summary["process_return_code"] = 3
            return_code = 3
        else:
            summary.update(
                {
                    "completion_verified": True,
                    "successful_optimizer_updates": audit["successful_optimizer_updates"],
                    "checkpoint_iteration": audit["checkpoint"]["iteration"],
                }
            )
            (run_dir / "metrics/completion_audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (run_dir / "metrics/summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return return_code


def main(argv: Sequence[str] | None = None) -> int:
    try:
        arguments = list(sys.argv[1:] if argv is None else argv)
        if arguments and arguments[0] == "--run-trainer":
            if len(arguments) < 2:
                raise ValueError("--run-trainer requires an entry path")
            return _run_trainer(arguments[1], arguments[2:])
        config, _forwarded, print_command = resolve_config(argv)
        plan = build_plan(config)
        _print_plan(plan)
        if config.dry_run or print_command:
            return 0 if plan.ok else 2
        return execute(plan)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
