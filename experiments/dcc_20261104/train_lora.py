"""Native StackPlanner GRPO with replicated FP32 LoRA and FSDP frozen weights.

Run with torchrun. Only rank zero owns the isolated CPU rollout process pool.
Each worker executes the existing benchmark_training.generate entry point;
native process globals are never shared between concurrent episodes.
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import hashlib
import json
import math
import multiprocessing
import os
import random
import shutil
import statistics
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

CLASSIFICATION_REWARD_FUNCTIONS = (
    "slime_plugins.stackplanner.classification_rewards:classification_reward",
    "slime_plugins.stackplanner.classification_rewards:classification_reward_v2",
)


def resolve_async_mode(config, override=None):
    enabled = config.get("fully_async", True) if override is None else override
    if not isinstance(enabled, bool):
        raise TypeError("fully_async must be a boolean")
    return enabled


class RolloutPrefetch:
    """One complete batch ahead, with immutable policy versions and bounded lag."""

    def __init__(self, enabled=True):
        self.enabled = enabled
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=1) if enabled else None
        self.pending = None

    def submit(self, step, policy_version, collect, *args, **kwargs):
        if not self.enabled:
            return
        if self.pending is not None:
            raise RuntimeError("only one prefetched batch may be in flight")
        if step - policy_version != 1:
            raise ValueError("prefetch must use the immediately preceding policy version")
        self.pending = (step, policy_version, self.executor.submit(collect, *args, **kwargs))

    def take(self, step):
        if self.pending is None:
            return None
        expected, policy_version, future = self.pending
        if step != expected or not 0 <= step - policy_version <= 1:
            raise ValueError("prefetched batch identity or policy staleness is invalid")
        # The caller publishes/unloads weights only AFTER this returns. Every
        # old-policy episode has then finished, including its native delegates.
        try:
            batch = future.result()
            if batch["policy_version"] != policy_version or batch["batch_step"] != step:
                raise ValueError("collector returned a different policy version or batch")
            return batch
        finally:
            self.pending = None

    def close(self):
        if self.executor is not None:
            self.executor.shutdown(wait=True, cancel_futures=True)


def group_advantages(rewards):
    if len(rewards) != 64:
        raise ValueError("a round must contain exactly 8 questions x 8 trajectories")
    result = []
    for offset in range(0, 64, 8):
        group = rewards[offset : offset + 8]
        mean = statistics.mean(group)
        std = statistics.pstdev(group)
        result.extend((value - mean) / (std + 1e-6) for value in group)
    return result


def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def zero_variance_sampling_policy(resample=False, max_attempts=8):
    if not isinstance(resample, bool):
        raise ValueError("resample_zero_variance must be a boolean")
    if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts < 1:
        raise ValueError("max_rollout_attempts must be a positive integer")
    return {"resample_zero_variance": resample, "max_rollout_attempts": max_attempts if resample else 1}


def validate_resume_sampling_policy(policy, recovery):
    # Historical runs always tried up to eight rounds. Keeping that sampling
    # distribution on resume now requires the same explicit opt-in as a new run.
    saved = recovery.get("zero_variance_sampling", zero_variance_sampling_policy(True, 8))
    if policy != saved:
        raise ValueError("cannot resume with a different zero-variance sampling policy; start an explicit new trial")


def validate_actor_sampling(config):
    from slime_plugins.stackplanner.sampling import validate_builtin_sampling

    top_p = config.get("top_p", 1.0) if isinstance(config, dict) else config.top_p
    validate_builtin_sampling(SimpleNamespace(rollout_top_p=top_p), {})


class ZeroVarianceExhausted(RuntimeError):
    pass


def collect_with_sampling_policy(collect, policy, on_zero_variance=None):
    """Consume one round by default; distribution-changing retries are explicit."""
    sampled_episodes = 0
    for attempt in range(policy["max_rollout_attempts"]):
        batch = collect(attempt)
        sampled_episodes += len(batch["episodes"])
        zero_variance = not any(abs(value) > 1e-8 for value in batch["advantages"])
        batch.update(zero_variance=zero_variance, skipped_update=zero_variance,
                     rollout_attempts=attempt + 1, sampled_episodes=sampled_episodes)
        if not zero_variance:
            return batch
        retry = policy["resample_zero_variance"] and attempt + 1 < policy["max_rollout_attempts"]
        if on_zero_variance is not None:
            on_zero_variance(batch, retry)
        if not policy["resample_zero_variance"]:
            return batch
    raise ZeroVarianceExhausted(
        f"{policy['max_rollout_attempts']} rounds without reward variance; diagnosis required, no update counted"
    )


def validate_resume_protocol(config, recovery):
    for key, default in (("question_sampling", "random"), ("advantage_protocol", "scalar-zscore-v1")):
        if config.get(key, default) != recovery.get(key, default):
            raise ValueError("cannot resume with a different " + key + " protocol; start an explicit new trial")
    # Historical checkpoints predate the versioned reward entry. They can keep
    # their original objective, but cannot silently adopt the v2 NBA guard.
    if "reward_function" in recovery:
        changed_reward = config.get("reward_function") != recovery["reward_function"]
    else:
        changed_reward = config.get("reward_function") == CLASSIFICATION_REWARD_FUNCTIONS[1]
    if changed_reward:
        raise ValueError("cannot resume with a different reward_function protocol; start an explicit new trial")


def validate_native_optimizer_config(config):
    epsilon = config.get("clip_epsilon", 0.2)
    if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)) or not math.isfinite(epsilon) or not 0 < epsilon < 1:
        raise ValueError("native clip_epsilon must be a finite fraction in (0, 1)")
    if config.get("kl_coefficient", 0) != 0:
        raise ValueError("native trainer records old/new KL only; reference KL regularization requires an explicit implementation")


def old_to_new_kl(log_ratio):
    # Samples come from the old rollout policy. E_old[exp(new-old)-1] = 0,
    # so this nonnegative estimator measures KL(old || new).
    difference = log_ratio.double()
    return difference.expm1() - difference


def logprob_outlier_record(sample, *, chunk_offset, bad_indices, tokens, old, current, context=None):
    """Identify a diagnostic chunk without copying its prompt or full token stream.

    Chunk offsets count *trainable* tokens, whereas response positions include
    masked tool/frozen tokens. Both positions are zero-based. The explicit
    offset also stays correct when checkpointing replays an earlier chunk.
    Hashes use SHA256 of compact JSON arrays, including their original order.
    """
    context = context or {}
    record = {key: context.get(key) for key in (
        "completed_updates", "batch_step", "policy_name", "policy_version", "rank",
        "scheduled_segment_index", "rank_segment_index", "padding",
    )}
    count = sample["response_length"]
    prefix = len(sample["tokens"]) - count
    trainable_positions = [index for index, value in enumerate(sample["loss_mask"]) if value]
    response_positions = [trainable_positions[chunk_offset + index] for index in bad_indices]

    def fingerprint(values):
        return hashlib.sha256(json.dumps(values, separators=(",", ":")).encode()).hexdigest()

    record.update({
        "sequence_sha256": fingerprint(sample["tokens"]),
        "response_sha256": fingerprint(sample["tokens"][prefix:]),
        "mask_sha256": fingerprint(sample["loss_mask"]),
        "sample_model_version": (sample.get("metadata") or {}).get("model_version"),
        "sequence_length": len(sample["tokens"]),
        "response_length": count,
        "chunk_trainable_offset": chunk_offset,
        "trainable_positions": [chunk_offset + index for index in bad_indices],
        "response_positions": response_positions,
        "sequence_positions": [prefix + index for index in response_positions],
        "tokens": tokens,
        "old": old,
        "current": current,
    })
    return record


def init_worker(config_path):
    os.environ["SP_TRAINING_RESOLVED_CONFIG"] = config_path
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    # Native helpers inherit this process's isolated sandbox root.
    os.environ["DEER_FLOW_HOME"] = str(
        Path(os.environ["SP_TRAINING_LOCAL_ROOT"]) / f"sandbox-{os.getpid()}"
    )
    os.environ["SP_EPISODE_STAGING_ROOT"] = str(
        Path(os.environ["SP_TRAINING_LOCAL_ROOT"]) / "episodes"
    )
    import torch

    torch.set_num_threads(1)


def episode(job):
    from mixing import dataset_configuration

    with dataset_configuration(job[0]):
        return _episode(job)


def _episode(job):
    row, index, step, server, adapter_name, model = job
    from slime_plugins.stackplanner.generate import (
        _adapter_service,
        _load_training_config,
    )

    config = _load_training_config()
    validate_actor_sampling(config)
    from slime.utils.types import Sample
    from slime_plugins.stackplanner.benchmark_training import generate

    args = SimpleNamespace(
        hf_checkpoint=model,
        rollout_top_p=config.top_p,
        sglang_router_ip=server.split(":")[0],
        sglang_router_port=int(server.split(":")[1]),
        sglang_tool_call_parser="qwen25",
        sglang_reasoning_parser="qwen3",
        generation_kwargs={"lora_path": adapter_name} if adapter_name else {},
        # A fleet entry is a complete episode replica. Keep frozen specialists
        # on that entry too; they use the base model without the actor adapter.
        stackplanner_frozen_base_url=f"http://{server}/v1",
    )
    service = _adapter_service(args, config)
    service.adapter.generation_kwargs = args.generation_kwargs
    base = Sample(
        prompt=row["prompt"],
        label=row.get("label"),
        metadata=row["metadata"],
        index=step * 64 + index,
        group_index=index // 8,
        rollout_id=step * 64 + index,
    )
    started = time.monotonic()
    samples = asyncio.run(generate(args, base, {}))
    if not samples or any(sample.remove_sample for sample in samples):
        reasons = [sample.metadata.get("infrastructure_failure") for sample in samples]
        raise RuntimeError(f"rollout infrastructure failure: {reasons}")
    rewards = {float(sample.reward) for sample in samples}
    if len(rewards) != 1:
        raise ValueError("segments of one episode have different rewards")
    for sample in samples:
        if sample.metadata.get("role") != "central":
            raise ValueError(
                "Central-only run received another role's trainable output"
            )
        if not any(sample.loss_mask or []):
            raise ValueError("episode contains no trainable actor tokens")
        # Record the actual rollout publication, rather than the tokenizer's
        # base-model directory, without adding host metadata to model messages.
        sample.metadata["model_version"] = adapter_name or model
    return {
        "reward": rewards.pop(),
        "samples": [sample.to_dict() for sample in samples],
        "index": index,
        "step": step,
        "dataset": row.get("_training_dataset", "single"),
        "server": server,
        "seconds": time.monotonic() - started,
    }


def post_json(server, path, body):
    import requests

    response = requests.post(f"http://{server}/{path}", json=body, timeout=180)
    if not response.ok:
        raise RuntimeError(f"{path} HTTP {response.status_code}: {response.text[:600]}")
    result = response.json()
    if result.get("success") is False:
        raise RuntimeError(f"{path} failed: {result}")
    return result


def reclaim_run_adapters(server, run_id, local_root):
    """Reclaim interrupted publications in this exclusively owned run namespace."""
    import requests

    response = requests.get(f"http://{server}/v1/models", timeout=30)
    response.raise_for_status()
    reclaimed = []
    for model in response.json()["data"]:
        name = model["id"]
        if (
            name.startswith(run_id + "-step")
            and Path(model.get("root") or "").parent == local_root
        ):
            post_json(server, "unload_lora_adapter", {"lora_name": name})
            reclaimed.append(name)
    return reclaimed


def collect_episode_jobs(pool, jobs, on_result, on_error, *, worker=None, max_retries=3):
    worker = worker or episode
    pending = {pool.submit(worker, job): (job, 0) for job in jobs}
    while pending:
        completed, _ = concurrent.futures.wait(
            pending, return_when=concurrent.futures.FIRST_COMPLETED
        )
        for future in completed:
            job, retries = pending.pop(future)
            try:
                result = future.result()
            except Exception as exc:
                on_error(job, exc, retries)
                if retries >= max_retries:
                    raise
                # Keep collecting successful episodes while this retry waits
                # for a worker. Never block all result processing on one retry.
                pending[pool.submit(worker, job)] = (job, retries + 1)
            else:
                on_result(result)


def save_adapter(model, path, adapter_parameters):
    # Supplying only replicated LoRA state prevents rank-zero checkpointing
    # from invoking collectives on the FSDP-wrapped frozen base model.
    state = {name: parameter.detach().cpu() for name, parameter in adapter_parameters}
    model.save_pretrained(
        path, state_dict=state, safe_serialization=True, save_embedding_layers=False
    )


def publish_adapter(
    model, local, persistent, server, name, previous, serving_node, adapter_parameters
):
    return publish_adapter_fleet(
        model, local, persistent, [{"server": server, "host": serving_node}],
        name, previous, adapter_parameters,
    )


def publish_adapter_fleet(model, local, persistent, endpoints, name, previous, adapter_parameters):
    temporary = local.with_name(local.name + ".publishing")
    temporary.mkdir(parents=True, exist_ok=True)
    save_adapter(model, temporary, adapter_parameters)
    if local.exists():
        raise FileExistsError(local)
    temporary.rename(local)
    # Persist adapters before exposing them to the rollout engine.
    shutil.copytree(local, persistent)

    def copy(host):
        import subprocess

        subprocess.run(["ssh", "-o", "BatchMode=yes", host, "mkdir", "-p", str(local.parent)], check=True)
        subprocess.run(["rsync", "-a", str(local), f"{host}:{local.parent}/"], check=True)

    def expose(endpoint):
        server = endpoint["server"]
        if previous:
            # Every prior episode is drained before replacing the policy.
            post_json(server, "unload_lora_adapter", {"lora_name": previous})
        post_json(server, "load_lora_adapter", {"lora_name": name, "lora_path": str(local)})

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(endpoints)) as pool:
        copies = [pool.submit(copy, host) for host in {e.get("host") for e in endpoints} if host]
        for future in copies:
            future.result()
        publications = [pool.submit(expose, endpoint) for endpoint in endpoints]
        for future in publications:
            future.result()


def read_rows(path):
    with open(path) as handle:
        return [json.loads(line) for line in handle if line.strip()]


def restore_rng_state(state):
    return tuple(restore_rng_state(value) if isinstance(value, list) else value for value in state)


def _check_legacy_scope(config):
    if config.get("mode", "central-only") != "central-only" or config.get("role_overrides"):
        raise ValueError("Use the StackPlanner training entry point for shared roles or routing overrides")
    if config.get("advantage_protocol") == "classification-components-v2":
        raise ValueError("Use the StackPlanner training entry point for classification-components-v2")


def validate_rollout_environment(config):
    _check_legacy_scope(config)
    with open(config["data_path"]) as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if not rows:
        raise ValueError("training data must not be empty")
    configurations = {None: config}
    for path in {row.get("_training_config") for row in rows}:
        if path not in configurations:
            configurations[path] = json.loads(Path(path).read_text())
        _check_legacy_scope(configurations[path])
        validate_actor_sampling(configurations[path])
    if config.get("advantage_protocol") == "classification-components-v1":
        from slime_plugins.stackplanner.classification_rewards import (
            classification_partial_weight,
        )

        checked = set()
        for row in rows:
            path = row.get("_training_config")
            dataset = row.get("metadata", {}).get("benchmark_task", {}).get("metadata", {}).get("dcc", {}).get("dataset")
            if (path, dataset) in checked:
                continue
            if path not in configurations:
                configurations[path] = json.loads(Path(path).read_text()) if path else config
            settings = configurations[path]
            expected_reward = config.get("reward_function", CLASSIFICATION_REWARD_FUNCTIONS[0])
            if expected_reward not in CLASSIFICATION_REWARD_FUNCTIONS or settings.get("reward_function") != expected_reward:
                raise ValueError("every classification row must use the same bounded classification reward_function protocol")
            shaping = settings.get("reward_config", {}).get("shaping", {})
            if not isinstance(shaping, dict) or set(shaping) - {"partial_weight"}:
                raise ValueError("unsupported classification shaping configuration")
            classification_partial_weight(dataset, shaping.get("partial_weight"))
            checked.add((path, dataset))
    benchmarks = {row.get("metadata", {}).get("benchmark_task", {}).get("benchmark") for row in rows}
    if "dcc" in benchmarks:
        path = os.environ.get("DCC_CONFIG")
        if not path or not Path(path).is_file():
            raise ValueError(
                "RAG-backed tasks require DCC_CONFIG before loading the model"
            )
        from dcc_harness.preprocessing.ragflow import RagflowClient

        client = RagflowClient(json.loads(Path(path).read_text())["ragflow"])
        client.session.close()


def validate_dcc_training_data(config):
    """Authenticate DCC rows in bundle batches without initializing the trainer."""
    from collections import Counter, defaultdict

    settings = {None: config}
    groups = defaultdict(list)
    for row in read_rows(config["data_path"]):
        metadata = row.get("metadata", {})
        if metadata.get("benchmark_task", {}).get("benchmark") not in {"dcc", "dcc_inline", "dcc_files"}:
            continue
        path = row.get("_training_config")
        if path not in settings:
            settings[path] = json.loads(Path(path).read_text())
        bundle = metadata.get("dcc_bundle", {}).get("path")
        reward_bundle = settings[path].get("reward_config", {}).get("bundle")
        resolved = Path(bundle).expanduser().resolve() if bundle else None
        if not reward_bundle or resolved != Path(reward_bundle).expanduser().resolve():
            raise ValueError("native training reward bundle differs from its data row")
        groups[resolved].append(row)

    datasets = Counter()
    for bundle, rows in groups.items():
        from dcc_harness.data import Task
        from slime_plugins.stackplanner.benchmark_data import prepare_training_rows

        tasks = [Task.from_dict(row["metadata"]["benchmark_task"]) for row in rows]
        expected_rows = prepare_training_rows(tasks, bundle=bundle)
        for row, task, expected in zip(rows, tasks, expected_rows, strict=True):
            metadata = row["metadata"]
            for key in ("input_sha256", "source_task_sha256", "protocol", "reward_protocol", "dataset_plugin", "dcc_bundle"):
                recorded = metadata.get(key)
                if key == "dcc_bundle":
                    recorded = {**recorded, "path": str(bundle)}
                if recorded != expected["metadata"][key]:
                    raise ValueError("native training metadata differs from verified task: " + key)
            if row.get("prompt") != expected["prompt"]:
                raise ValueError("native training prompt differs from verified public input")
            # JSON scalars must keep their types, including boolean versus numeric labels.
            try:
                actual = json.dumps(json.loads(row["label"]), sort_keys=True, allow_nan=False)
                gold = json.dumps(json.loads(expected["label"]), sort_keys=True, allow_nan=False)
            except (KeyError, TypeError, ValueError):
                raise ValueError("invalid native training label") from None
            if actual != gold:
                raise ValueError("native training label differs from verified private gold")
            datasets[task.metadata["dcc"]["dataset"]] += 1
    return {"verified_rows": sum(datasets.values()), "datasets": dict(datasets)}


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--server", required=True)
    parser.add_argument("--validate-data-only", action="store_true", help="Verify native DCC bundles and exit before model loading")
    parser.add_argument("--endpoints", type=Path, help="private JSON list of {server, host} replicas")
    parser.add_argument(
        "--serving-node", help="SSH host when inference runs on a different node"
    )
    parser.add_argument(
        "--local-root",
        type=Path,
        default=Path(tempfile.gettempdir()) / "stackplanner-lora",
    )
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--moe-expert-group-size", type=int, default=1)
    parser.add_argument("--steps", type=positive_int, default=50,
                        help="Rollout-round budget; a skipped zero-variance round still consumes one step")
    parser.add_argument("--resample-zero-variance", action="store_true",
                        help="Opt in to drawing another complete round after zero within-question variance")
    parser.add_argument("--max-rollout-attempts", type=positive_int, default=8,
                        help="Positive round limit per step, including the first; used only with --resample-zero-variance")
    parser.add_argument("--fully-async", action=argparse.BooleanOptionalAction, default=None,
                        help="Overlap the next complete rollout batch with the current update")
    parser.add_argument("--cosine-lr", action="store_true")
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--long-smoke", action="store_true")
    parser.add_argument("--tiny-smoke", action="store_true")
    parser.add_argument("--acceptance-file", type=Path)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_arguments(argv)
    from serving import load_endpoints, route_row

    endpoints = load_endpoints(args.endpoints, args.server, args.serving_node)
    cfg = json.loads(Path(args.config).read_text())
    validate_actor_sampling(cfg)
    sampling_policy = zero_variance_sampling_policy(args.resample_zero_variance, args.max_rollout_attempts)
    # Workers load this same schema. Detect incompatible runtime fields before
    # allocating GPUs or loading eight copies of the base model.
    from slime_plugins.stackplanner.config import TrainingConfig

    TrainingConfig.from_mapping(cfg)
    validate_native_optimizer_config(cfg)
    if cfg["samples_per_prompt"] != 8 or cfg["rollout_batch_size"] != 8:
        raise ValueError("native FSDP trainer requires 8 questions x 8 trajectories")
    if cfg.get("advantage_protocol") == "classification-components-v1" and cfg["reward_function"] not in CLASSIFICATION_REWARD_FUNCTIONS:
        raise ValueError("classification advantages require the bounded classification reward")
    recovery_info = json.loads((args.resume / "recovery.json").read_text()) if args.resume else {}
    if args.resume:
        validate_resume_protocol(cfg, recovery_info)
        validate_resume_sampling_policy(sampling_policy, recovery_info)
    fully_async = resolve_async_mode(cfg, args.fully_async)
    validate_rollout_environment(cfg)
    native_data = validate_dcc_training_data(cfg)
    if args.validate_data_only:
        print(json.dumps({"phase": "native_data_preflight", "native_data": native_data}), flush=True)
        return

    from functools import partial

    import torch
    import torch.distributed as dist
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from ppo_diagnostics import (
        PPO_SUM_FIELDS,
        ppo_diagnostic_sums,
        summarize_ppo_diagnostics,
    )
    from safetensors.torch import load_file
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp import ShardingStrategy
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
    from transformers import AutoModelForCausalLM
    from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeDecoderLayer

    root = Path(cfg["output_root"]) / cfg["run_id"]
    root.mkdir(parents=True, exist_ok=True)
    os.environ["SP_TRAINING_LOCAL_ROOT"] = str(args.local_root)
    local_root = args.local_root / "adapters" / cfg["run_id"]
    local_root.mkdir(parents=True, exist_ok=True)
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    device = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(device)
    from datetime import timedelta

    dist.init_process_group("nccl", timeout=timedelta(hours=3))
    # Rollouts can spend many minutes on remote services. Keep CPU coordination
    # off NCCL so idle ranks do not enqueue CUDA work for the whole episode.
    control_group = dist.new_group(backend="gloo", timeout=timedelta(hours=3))
    torch.set_num_threads(4)
    torch.manual_seed(cfg["seed"])
    if args.tiny_smoke:
        from transformers import Qwen3MoeConfig

        tiny = Qwen3MoeConfig(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            moe_intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            num_experts=4,
            num_experts_per_tok=2,
        )
        tiny._attn_implementation = "sdpa"
        model = AutoModelForCausalLM.from_config(tiny).to(torch.bfloat16)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            cfg["hf_checkpoint"],
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map=None,
        )
    from optimized_moe import install

    install(model, expert_group_size=args.moe_expert_group_size)
    model.config.use_cache = False
    model = get_peft_model(
        model,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    model.train()
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.enable_input_require_grads()
    adapter_parameters = [
        (n, p) for n, p in model.named_parameters() if p.requires_grad
    ]
    trainable = [p for _, p in adapter_parameters]
    if not trainable or any(
        "lora_" not in n for n, p in model.named_parameters() if p.requires_grad
    ):
        raise ValueError("unexpected trainable base parameter")
    for parameter in trainable:
        parameter.data = parameter.data.to(device=device, dtype=torch.float32)
    start_step = 0
    if args.resume:
        set_peft_model_state_dict(
            model, load_file(str(args.resume / "adapter_model.safetensors"))
        )
        start_step = int(recovery_info["step"])
    completed_updates = int(recovery_info.get("completed_updates", start_step))
    sampled_episodes = recovery_info.get("sampled_episodes", None if args.resume else 0)
    optimizer = torch.optim.AdamW(trainable, lr=cfg["learning_rate"], weight_decay=0)
    if args.resume:
        optimizer.load_state_dict(
            torch.load(
                args.resume / "optimizer.pt", weights_only=False, map_location="cuda"
            )
        )
    wrapped = FSDP(
        model,
        auto_wrap_policy=partial(
            transformer_auto_wrap_policy, transformer_layer_cls={Qwen3MoeDecoderLayer}
        ),
        ignored_states=trainable,
        device_id=device,
        use_orig_params=True,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        limit_all_gathers=True,
    )
    if rank == 0:
        print(
            json.dumps(
                {
                    "phase": "model_loaded",
                    "trainable": sum(p.numel() for p in trainable),
                    "world_size": world,
                    "context": model.config.max_position_embeddings,
                    "moe_expert_group_size": args.moe_expert_group_size,
                }
            ),
            flush=True,
        )

    def forward_loss(sample, advantage, denominator, scale=1.0, diagnostic_context=None,
                     return_ppo_statistics=False):
        ids = torch.tensor(sample["tokens"], device=device, dtype=torch.long)[None]
        count = sample["response_length"]
        mask = torch.tensor(sample["loss_mask"], device=device, dtype=torch.bool)
        prefix = ids.shape[1] - count
        positions = torch.arange(prefix - 1, ids.shape[1] - 1, device=device)[mask]
        labels = ids[0, prefix:][mask]
        old = torch.tensor(
            sample["rollout_log_probs"], device=device, dtype=torch.float32
        )[mask]
        # Select generated positions before the vocabulary projection. Avoid
        # allocating [72K, 152K] logits for the input or frozen/tool tokens.
        output = wrapped(input_ids=ids, logits_to_keep=positions, use_cache=False)
        from torch.utils.checkpoint import checkpoint

        def chunk_loss(logits, labels, old, chunk_offset):
            # SGLang returns probabilities after temperature scaling by default.
            logp = (
                (logits.float() / cfg["temperature"])
                .log_softmax(-1)
                .gather(-1, labels[:, None])
                .squeeze(-1)
            )
            log_ratio = logp - old
            ratio = log_ratio.clamp(-20, 20).exp()
            epsilon = cfg.get("clip_epsilon", 0.2)
            value = -torch.minimum(ratio * advantage, ratio.clamp(1 - epsilon, 1 + epsilon) * advantage)
            kl = old_to_new_kl(log_ratio)
            difference = (logp.detach() - old).abs()
            if bool((difference > 4).any()):
                # Preserve rare likelihood mismatches for diagnosis rather than
                # hiding them in a small mean. No private labels are recorded.
                bad = difference > 4
                record = logprob_outlier_record(
                    sample,
                    chunk_offset=chunk_offset,
                    bad_indices=bad.nonzero(as_tuple=True)[0].detach().cpu().tolist(),
                    tokens=labels[bad].detach().cpu().tolist(),
                    old=old[bad].detach().cpu().tolist(),
                    current=logp[bad].detach().cpu().tolist(),
                    context={"completed_updates": start_step, "rank": rank, **(diagnostic_context or {})},
                )
                with (args.local_root / f"{cfg['run_id']}-logprob-outliers-rank{rank}.jsonl").open("a") as handle:
                    handle.write(json.dumps(record) + "\n")
            diagnostics = ppo_diagnostic_sums(log_ratio, ratio, advantage, denominator, epsilon)
            return value.sum(), kl.detach().sum(), (logp.detach() - old).abs().sum(), diagnostics

        losses, kls, differences, diagnostics = [], [], [], []
        logits = output.logits[0]
        for offset in range(0, len(labels), 256):
            loss, kl, difference, diagnostic = checkpoint(
                chunk_loss,
                logits[offset : offset + 256],
                labels[offset : offset + 256],
                old[offset : offset + 256],
                offset,
                use_reentrant=False,
            )
            losses.append(loss)
            kls.append(kl)
            differences.append(difference)
            diagnostics.append(diagnostic)
        loss = torch.stack(losses).sum() * (scale / denominator)
        loss.backward()
        result = (
            float(loss.detach()),
            float(torch.stack(kls).sum()),
            float(torch.stack(differences).sum()),
            len(labels),
        )
        # Consume original forward returns once, outside checkpoint replay.
        if return_ppo_statistics:
            return result, torch.stack(diagnostics).sum(0)
        return result

    if args.long_smoke or args.tiny_smoke:
        length = 64 if args.tiny_smoke else 65537
        sample = {
            "tokens": [7] * length + [12],
            "response_length": 1,
            "loss_mask": [1],
            "rollout_log_probs": [0.0],
        }
        result = forward_loss(sample, 1.0, 1.0)
        if any(
            p.grad is not None and not torch.isfinite(p.grad).all() for p in trainable
        ):
            raise ValueError("long-context gradient is nonfinite")
        grad = torch.cat(
            [
                (p.grad if p.grad is not None else torch.zeros_like(p)).flatten()
                for p in trainable
            ]
        )
        dist.all_reduce(grad)
        if not grad.abs().sum() > 0:
            raise ValueError("backward produced no LoRA gradient")
        if args.tiny_smoke:
            optimizer.step()
            if rank == 0:
                save_adapter(model, root / "tiny-adapter", adapter_parameters)
                saved = load_file(str(root / "tiny-adapter/adapter_model.safetensors"))
                if not saved or any("lora_" not in key for key in saved):
                    raise ValueError("adapter checkpoint contains invalid state")
        if rank == 0:
            (
                root
                / (
                    "tiny-backward.json"
                    if args.tiny_smoke
                    else "long-context-backward.json"
                )
            ).write_text(
                json.dumps(
                    {
                        "tokens": length + 1,
                        "metrics": result,
                        "max_memory_gib": torch.cuda.max_memory_allocated() / 2**30,
                        "rope_scaling": model.config.rope_scaling,
                    },
                    indent=2,
                )
            )
            print(
                "TINY_FSDP_LORA_OK"
                if args.tiny_smoke
                else "REAL_LONG_CONTEXT_BACKWARD_OK",
                flush=True,
            )
        dist.destroy_process_group()
        return

    pool = None
    rows = None
    rng = random.Random(cfg["seed"])
    sampler_state = rng.getstate()
    coverage_sampling = cfg.get("question_sampling", "random") in {"coverage-stratified-v1", "coverage-stratified-v2"}
    progress_path = args.local_root / "progress" / (cfg["run_id"] + ".json")

    def progress(**fields):
        progress_path.parent.mkdir(exist_ok=True)
        temporary = progress_path.with_suffix(".tmp")
        payload = json.dumps({"updated_at": time.time(), "policy_name": previous_name,
                              "policy_root": str(local_root), **fields})
        temporary.write_text(payload)
        temporary.replace(progress_path)
        # Controllers and incremental persistence consume the run directory,
        # while the service watcher consumes the local policy publication path.
        temporary = root / "status.json.writing"
        temporary.write_text(payload)
        temporary.replace(root / "status.json")

    if rank == 0:
        if args.acceptance_file:
            deadline = time.monotonic() + 1800
            while not args.acceptance_file.is_file():
                if time.monotonic() > deadline:
                    raise TimeoutError("long-context acceptance did not complete")
                time.sleep(5)
        import requests

        deadline = time.monotonic() + 1800
        while True:
            try:
                for endpoint in endpoints:
                    requests.get(f"http://{endpoint['server']}/health", timeout=10).raise_for_status()
                break
            except requests.RequestException:
                if time.monotonic() > deadline:
                    raise TimeoutError("actor service did not become ready")
                time.sleep(5)
        rows = read_rows(cfg["data_path"])
        if coverage_sampling:
            from mixing import CoverageSampler

            sampler_state = CoverageSampler(rows, cfg["seed"], protocol=cfg["question_sampling"]).state_dict()
        pool = concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=init_worker,
            initargs=(args.config,),
        )
        if args.resume:
            recovery_info = json.loads((args.resume / "recovery.json").read_text())
            if coverage_sampling:
                sampler_state = CoverageSampler(rows, cfg["seed"], recovery_info["question_sampler_state"], protocol=cfg["question_sampling"]).state_dict()
            elif "rng_state" in recovery_info:
                rng.setstate(restore_rng_state(recovery_info["rng_state"]))
            else:
                for _ in range(start_step):
                    rng.sample(range(len(rows)), 8)
        if not coverage_sampling:
            sampler_state = rng.getstate()
    def collect_rollout(step, name, policy_version, rng_state, background=False):
        # Each batch owns its sampler. Prefetch cannot advance the state saved
        # with an earlier optimizer update or race with checkpoint serialization.
        rng = random.Random()
        if coverage_sampling:
            from mixing import CoverageSampler

            question_sampler = CoverageSampler(rows, cfg["seed"], rng_state, protocol=cfg["question_sampling"])
        else:
            rng.setstate(rng_state)
        begun = time.monotonic()
        status_path = (args.local_root / "progress" / (cfg["run_id"] + "-prefetch.json")) if background else root / "status.json"

        def report_progress(**fields):
            if not background:
                progress(**fields)
                return
            fields.pop("completed_updates", None)
            status_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = status_path.with_suffix(".tmp")
            temporary.write_text(json.dumps({
                **fields, "phase": "prefetch", "batch_step": step,
                "policy_name": name, "policy_version": policy_version,
                "updated_at": time.time(),
            }))
            temporary.replace(status_path)

        def collect_attempt(rollout_attempt):
            from mixing import dataset_metrics, sample_questions

            selected = question_sampler.sample(step) if coverage_sampling else sample_questions(rows, rng, step)
            jobs = [
                (
                    route_row(rows[selected[i // 8]], endpoints[(i + step) % len(endpoints)]["server"], args.local_root, args.config),
                    i,
                    step,
                    endpoints[(i + step) % len(endpoints)]["server"],
                    name,
                    cfg["hf_checkpoint"],
                )
                for i in range(64)
            ]
            episodes = [None] * 64

            def record_error(job, exc, retry, step=step):
                with (root / "infrastructure.jsonl").open("a") as handle:
                    handle.write(json.dumps({
                        "step": step, "index": job[1], "retry": retry,
                        "error": str(exc)[:1000], "time": time.time(),
                    }) + "\n")

            def record_result(value, episodes=episodes, step=step, rollout_attempt=rollout_attempt):
                episodes[value["index"]] = value
                collected = sum(x is not None for x in episodes)
                report_progress(phase="rollout", completed_updates=completed_updates,
                         completed_rounds=step, batch_step=step,
                         collected=collected,
                         rollout_attempt=rollout_attempt + 1,
                         latest_reward=value["reward"],
                         datasets=dataset_metrics([e for e in episodes if e is not None]))
                print(json.dumps({"phase": "rollout", "step": step,
                                  "complete": collected,
                                  "dataset": value["dataset"],
                                  "reward": value["reward"]}), flush=True)

            collect_episode_jobs(pool, jobs, record_result, record_error)
            advantage_components = {}
            if cfg.get("advantage_protocol") == "classification-components-v1":
                from advantages import classification_advantages

                advantages, advantage_components = classification_advantages(episodes)
            else:
                advantages = group_advantages([x["reward"] for x in episodes])
            segments = []
            for value, advantage in zip(episodes, advantages, strict=True):
                denominator = sum(sum(s["loss_mask"]) for s in value["samples"])
                for sample in value["samples"]:
                    segments.append((sample, advantage, denominator))
            all_segment_count = len(segments)
            max_sequence_tokens = max(
                len(item[0]["tokens"]) for item in segments
            )
            # Zero-advantage episodes contribute identically zero to GRPO.
            # Keep every rollout, but avoid full model passes for them.
            active_segments = [item for item in segments if abs(item[1]) > 1e-8]
            # All ranks enter the frozen-weight FSDP collectives in
            # lockstep. Put similar lengths in each group of ranks
            # so short sequences do not wait for unrelated long
            # ones. Keep each sample's advantage and full-episode
            # denominator attached; the objective is unchanged.
            ordered_segments = sorted(active_segments, key=lambda item: len(item[0]["tokens"]))
            zero_variance = not ordered_segments
            unscheduled_token_slots = sum(
                max(len(item[0]["tokens"]) for item in active_segments[offset:offset + world])
                for offset in range(0, len(active_segments), world)
            )
            scheduled_token_slots = sum(
                max(len(item[0]["tokens"]) for item in ordered_segments[offset:offset + world])
                for offset in range(0, len(ordered_segments), world)
            )
            rollout_file = f"rollout-{step:03d}-{publication_id}-attempt{rollout_attempt:02d}.pt"
            staged_rollout = local_root / rollout_file
            torch.save(
                {
                    "episodes": episodes,
                    "advantages": advantages,
                    "advantage_protocol": cfg.get("advantage_protocol", "scalar-zscore-v1"),
                    "clip_epsilon": cfg.get("clip_epsilon", 0.2),
                    "advantage_components": advantage_components,
                    "questions": selected,
                    "zero_variance": zero_variance,
                    "skipped_update": zero_variance,
                    "zero_variance_sampling": sampling_policy,
                    "rollout_attempt": rollout_attempt + 1,
                },
                staged_rollout,
            )
            shutil.copyfile(staged_rollout, root / rollout_file)
            staged_rollout.unlink()
            rewards = [x["reward"] for x in episodes]
            rollout_seconds = time.monotonic() - begun
            from mixing import rollout_quality_issues

            issues = rollout_quality_issues(episodes, cfg.get("rollout_quality_limits"))
            if issues:
                # The complete native batch above is durable before refusing
                # an update. Do not retry until a more convenient batch passes.
                status_path.write_text(json.dumps({
                    "phase": "needs_diagnosis", "batch_step": step,
                    **({} if background else {"completed_updates": completed_updates, "completed_rounds": step}),
                    "reason": "rollout quality gate", "issues": issues,
                    "rollout_file": rollout_file, "datasets": dataset_metrics(episodes),
                }))
                raise RuntimeError("rollout quality gate: " + "; ".join(issues))
            return {
                "episodes": episodes, "advantages": advantages, "segments": ordered_segments,
                "advantage_components": advantage_components,
                "all_segment_count": all_segment_count, "max_sequence_tokens": max_sequence_tokens,
                "scheduled_token_slots": scheduled_token_slots, "unscheduled_token_slots": unscheduled_token_slots,
                "rewards": rewards, "rollout_seconds": rollout_seconds,
                "sampler_state": question_sampler.state_dict() if coverage_sampling else rng.getstate(),
                "coverage": question_sampler.statistics() if coverage_sampling else {},
                "policy_name": name,
                "policy_version": policy_version, "batch_step": step,
                "rollout_file": rollout_file,
            }

        def record_zero_variance(batch, retry):
            report_progress(
                phase="resampling" if retry else "needs_diagnosis" if sampling_policy["resample_zero_variance"] else "skipped_update",
                completed_updates=completed_updates, completed_rounds=step, batch_step=step,
                reason="zero_variance", zero_variance=True, skipped_update=True,
                rollout_attempts=batch["rollout_attempts"], sampled_episodes=batch["sampled_episodes"],
                zero_variance_sampling=sampling_policy, rollout_file=batch["rollout_file"],
            )
            print(json.dumps({"phase": "zero_variance_round", "step": step,
                              "attempt": batch["rollout_attempts"], "skipped_update": True,
                              "resampling": retry, "reward_mean": statistics.mean(batch["rewards"])}), flush=True)

        return collect_with_sampling_policy(collect_attempt, sampling_policy, record_zero_variance)

    previous_name = None
    publication_id = uuid4().hex[:12]
    prefetch = RolloutPrefetch(fully_async) if rank == 0 else None
    if rank == 0:
        print(json.dumps({"phase": "execution_mode", "fully_async": fully_async,
                          "prefetch_batches": int(fully_async), "max_policy_lag": int(fully_async),
                          "zero_variance_sampling": sampling_policy}), flush=True)
    try:
        for step in range(start_step, args.steps):
            begun = time.monotonic()
            batch = None
            rollout_wait_seconds = 0.0
            if args.cosine_lr:
                from mixing import scheduled_learning_rate

                for group in optimizer.param_groups:
                    group["lr"] = scheduled_learning_rate(
                        cfg["learning_rate"], step, args.steps, args.warmup_steps
                    )
            name = f"{cfg['run_id']}-step{step:03d}-{publication_id}"
            if rank == 0:
                local = local_root / name
                persistent = root / "adapters" / name
                try:
                    # Drain the previous publication before unloading it. This
                    # wait overlaps the optimizer work from the preceding step.
                    wait_begun = time.monotonic()
                    batch = prefetch.take(step)
                    rollout_wait_seconds = time.monotonic() - wait_begun
                    if previous_name is None:
                        reclaimed = [adapter for endpoint in endpoints for adapter in
                                     reclaim_run_adapters(endpoint["server"], cfg["run_id"], local_root)]
                        print(json.dumps({"phase": "adapter_reclamation", "count": len(reclaimed)}), flush=True)
                    publish_adapter_fleet(
                        model,
                        local,
                        persistent,
                        endpoints,
                        name,
                        previous_name,
                        adapter_parameters,
                    )
                    publication = [None]
                except Exception as exc:  # noqa: BLE001 -- broadcast publication failure to all ranks.
                    if isinstance(exc, ZeroVarianceExhausted) or "rollout quality gate:" in str(exc):
                        (root / "status.json").write_text(json.dumps({
                            "phase": "needs_diagnosis", "completed_updates": completed_updates,
                            "completed_rounds": step, "zero_variance": isinstance(exc, ZeroVarianceExhausted),
                            "skipped_update": True,
                            "reason": str(exc),
                        }))
                    print(json.dumps({"phase": "rollout_preparation_error", "error": str(exc)[:1000]}), flush=True)
                    publication = [type(exc).__name__]
            else:
                publication = [None]
            dist.broadcast_object_list(publication, src=0, group=control_group)
            if publication[0]:
                raise RuntimeError("rollout preparation failed: " + publication[0])
            previous_name = name
            payload = [None, None]
            if rank == 0:
                try:
                    if batch is None:
                        wait_begun = time.monotonic()
                        batch = collect_rollout(step, name, step, sampler_state)
                        rollout_wait_seconds += time.monotonic() - wait_begun
                    episodes, advantages = batch["episodes"], batch["advantages"]
                    all_segment_count = batch["all_segment_count"]
                    max_sequence_tokens = batch["max_sequence_tokens"]
                    scheduled_token_slots = batch["scheduled_token_slots"]
                    unscheduled_token_slots = batch["unscheduled_token_slots"]
                    rewards, rollout_seconds = batch["rewards"], batch["rollout_seconds"]
                    sampler_state = batch["sampler_state"]
                    payload[0] = batch["segments"]
                    payload[1] = {key: batch.get(key) for key in (
                        "batch_step", "policy_name", "policy_version", "zero_variance", "skipped_update", "sampled_episodes",
                    )}
                except Exception as exc:  # noqa: BLE001 -- broadcast failure before all ranks unwind.
                    payload[0] = {"error": type(exc).__name__}
            dist.broadcast_object_list(payload, src=0, group=control_group)
            if isinstance(payload[0], dict) and "error" in payload[0]:
                raise RuntimeError("rollout collection failed: " + payload[0]["error"])
            segments = payload[0]
            skipped_update = payload[1]["skipped_update"]
            if sampled_episodes is not None:
                sampled_episodes += payload[1]["sampled_episodes"]
            if rank == 0:
                progress(phase="skipped_update" if skipped_update else "backward",
                         completed_updates=completed_updates, completed_rounds=step,
                         zero_variance=payload[1]["zero_variance"], skipped_update=skipped_update, segments=len(segments))
            backward_begun = time.monotonic()
            if rank == 0 and fully_async and step + 1 < args.steps:
                prefetch.submit(step + 1, step, collect_rollout,
                                step + 1, name, step, sampler_state, background=True)
            optimizer.zero_grad(set_to_none=True)
            local_segments = segments[rank::world]
            count = math.ceil(len(segments) / world)
            totals = [0.0, 0.0, 0.0, 0.0]
            ppo_totals = torch.zeros(len(PPO_SUM_FIELDS), device=device, dtype=torch.float64)
            for index in range(count):
                if rank == 0 and index % 8 == 0:
                    print(
                        json.dumps(
                            {
                                "phase": "backward",
                                "step": step,
                                "segment": index,
                                "segments_per_rank": count,
                            }
                        ),
                        flush=True,
                    )
                active = index < len(local_segments)
                sample, advantage, denominator = (
                    local_segments[index] if active else segments[0]
                )
                values, ppo_values = forward_loss(
                    sample, advantage if active else 0.0, denominator, scale=world / 64,
                    diagnostic_context={
                        **payload[1], "completed_updates": completed_updates, "rank": rank,
                        "scheduled_segment_index": index * world + rank if active else None,
                        "rank_segment_index": index, "padding": not active,
                    },
                    return_ppo_statistics=True,
                )
                if active:
                    totals = [a + b for a, b in zip(totals, values)]
                    ppo_totals += ppo_values
            # LoRA parameters are explicitly excluded from frozen-weight FSDP;
            # synchronize their FP32 gradients once per complete rollout round.
            flat = torch.cat(
                [
                    (p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1)
                    for p in trainable
                ]
            )
            dist.all_reduce(flat)
            flat.div_(world)
            if not torch.isfinite(flat).all():
                raise ValueError("nonfinite LoRA gradient")
            offset = 0
            for parameter in trainable:
                parameter.grad = flat[offset : offset + parameter.numel()].view_as(
                    parameter
                )
                offset += parameter.numel()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
            before = [p.detach().clone() for p in trainable]
            if not skipped_update:
                optimizer.step()
                completed_updates += 1
            delta = (
                sum(
                    float((p.detach() - old).square().sum())
                    for p, old in zip(trainable, before)
                )
                ** 0.5
            )
            stats = torch.cat((torch.tensor(totals, device=device, dtype=torch.float64), ppo_totals))
            dist.all_reduce(stats)
            outliers = args.local_root / f"{cfg['run_id']}-logprob-outliers-rank{rank}.jsonl"
            if outliers.exists():
                diagnostic = root / "likelihood-diagnostics"
                diagnostic.mkdir(exist_ok=True)
                shutil.copyfile(outliers, diagnostic / outliers.name)
            if rank == 0:
                metrics = {
                    "step": step + 1,
                    "completed_rounds": step + 1,
                    "completed_updates": completed_updates,
                    "zero_variance": batch["zero_variance"],
                    "skipped_update": skipped_update,
                    "rollout_attempts": batch["rollout_attempts"],
                    "sampled_episodes": batch["sampled_episodes"],
                    "sampled_episodes_total": sampled_episodes,
                    "zero_variance_sampling": sampling_policy,
                    "reward_mean": statistics.mean(rewards),
                    "reward_std": statistics.pstdev(rewards),
                    "reward_min": min(rewards),
                    "reward_max": max(rewards),
                    "zero_reward_rate": sum(x == 0 for x in rewards) / 64,
                    "nonzero_advantage_rate": sum(abs(x) > 1e-8 for x in advantages)
                    / 64,
                    "loss": float(stats[0]) / world,
                    "kl": float(stats[1] / stats[3]) if stats[3] else None,
                    "kl_estimator": "old-to-new-k3",
                    "logprob_difference": float(stats[2] / stats[3]) if stats[3] else None,
                    "ppo_diagnostics": summarize_ppo_diagnostics(stats[4:], cfg.get("clip_epsilon", 0.2)),
                    "grad_norm": grad_norm,
                    "adapter_delta_l2": delta,
                    "rollout_seconds": rollout_seconds,
                    "round_seconds": time.monotonic() - begun,
                    "backward_seconds": time.monotonic() - backward_begun,
                    "fully_async": fully_async,
                    "episode_deadline_policy": "keep-zero-without-resampling-v1",
                    "episode_timeout_seconds": cfg["episode_timeout_seconds"],
                    "reward_function": cfg["reward_function"],
                    "clip_epsilon": cfg.get("clip_epsilon", 0.2),
                    "advantage_protocol": cfg.get("advantage_protocol", "scalar-zscore-v1"),
                    "advantage_components": batch["advantage_components"],
                    "frozen_enable_thinking": cfg.get("frozen_enable_thinking"),
                    "frozen_use_eval_sampling": cfg.get("frozen_use_eval_sampling", False),
                    "frozen_repetition_penalty": cfg.get("frozen_repetition_penalty"),
                    "rollout_quality_limits": cfg.get("rollout_quality_limits"),
                    "harness_revision": os.environ.get("SP_HARNESS_REVISION"),
                    "clause_source_ready_no_reread": os.environ.get("SP_CLAUSE_SOURCE_READY_NO_REREAD") == "1",
                    "clause_compact_reporter": os.environ.get("SP_CLAUSE_COMPACT_REPORTER") == "1",
                    "rollout_wait_seconds": rollout_wait_seconds,
                    "rollout_overlap_seconds": max(0.0, rollout_seconds - rollout_wait_seconds),
                    "rollout_policy_version": batch["policy_version"],
                    "rollout_policy_name": batch["policy_name"],
                    "policy_lag": step - batch["policy_version"],
                    "scheduled_token_slots": scheduled_token_slots,
                    "unscheduled_token_slots": unscheduled_token_slots,
                    "peak_memory_gib": torch.cuda.max_memory_allocated() / 2**30,
                    "episodes": 64,
                    "central_segments": all_segment_count,
                    "optimized_segments": len(segments),
                    "max_sequence_tokens": max_sequence_tokens,
                }
                from mixing import dataset_metrics

                metrics["learning_rate"] = optimizer.param_groups[0]["lr"]
                metrics["datasets"] = dataset_metrics(episodes)
                metrics["question_coverage"] = batch["coverage"]
                metrics["rollout_replicas"] = len(endpoints)
                metrics["replica_episodes"] = {endpoint["server"]: sum(e["server"] == endpoint["server"] for e in episodes) for endpoint in endpoints}
                with (root / "metrics.jsonl").open("a") as handle:
                    handle.write(json.dumps(metrics, allow_nan=False) + "\n")
                with (args.local_root / "metrics.jsonl").open("a") as handle:
                    handle.write(json.dumps(metrics, allow_nan=False) + "\n")
                print(json.dumps(metrics), flush=True)
                recovery = root / "recovery" / f"step{step + 1:03d}"
                staged_recovery = local_root / f"recovery-{step + 1:03d}"
                staged_recovery.mkdir(parents=True, exist_ok=True)
                save_adapter(model, staged_recovery, adapter_parameters)
                torch.save(optimizer.state_dict(), staged_recovery / "optimizer.pt")
                (staged_recovery / "recovery.json").write_text(
                    json.dumps({"step": step + 1, "seed": cfg["seed"],
                                "completed_updates": completed_updates,
                                "sampled_episodes": sampled_episodes,
                                "zero_variance_sampling": sampling_policy,
                                "question_sampling": cfg.get("question_sampling", "random"),
                                "advantage_protocol": cfg.get("advantage_protocol", "scalar-zscore-v1"),
                                "reward_function": cfg["reward_function"],
                                ("question_sampler_state" if coverage_sampling else "rng_state"): sampler_state,
                                "fully_async": fully_async})
                )
                temporary_recovery = recovery.with_name(
                    recovery.name + ".writing-" + publication_id
                )
                shutil.copytree(staged_recovery, temporary_recovery)
                temporary_recovery.rename(recovery)
                shutil.rmtree(staged_recovery)
                (root / "status.json").write_text(
                    json.dumps(
                        {
                            "phase": "skipped_update" if skipped_update else "training",
                            "completed_updates": completed_updates,
                            "completed_rounds": step + 1,
                            "recovery": str(recovery),
                            "metrics": metrics,
                        },
                        indent=2,
                    )
                )
                progress(phase="checkpoint_saved", completed_updates=completed_updates,
                         completed_rounds=step + 1, zero_variance=batch["zero_variance"], skipped_update=skipped_update,
                         recovery=str(recovery))
            dist.barrier(group=control_group)
        if rank == 0:
            save_adapter(model, root / "final-adapter", adapter_parameters)
            (root / "TRAINING_COMPLETE").write_text(str(completed_updates) + "\n")
            progress(phase="sample_budget_exhausted", completed_updates=completed_updates,
                     completed_rounds=max(start_step, args.steps), sampled_episodes=sampled_episodes,
                     zero_variance=bool(args.steps > start_step and skipped_update),
                     skipped_update=bool(args.steps > start_step and skipped_update))
    finally:
        # Stop the collector before closing its process pool: retries may still
        # need to submit work while an exceptional exit drains the pending batch.
        if prefetch is not None:
            prefetch.close()
        if pool:
            pool.shutdown(wait=True, cancel_futures=True)
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
