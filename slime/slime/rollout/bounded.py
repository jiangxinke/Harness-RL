"""Publication barrier shared by a rollout manager and its local SP HTTP adapter."""

import asyncio
import math
import threading
import time
from collections import Counter

from slime.rollout.reward_normalization import excluded_from_actor_loss

SP_GENERATOR = "slime_plugins.stackplanner.generate.generate"
CONTINUOUS_ROLLOUT = "slime.rollout.fully_async_rollout.generate_rollout_fully_async"


def check_rollout_options(options):
    # Both launchers forward unknown options; never silently start a synchronous run.
    for option in options:
        name = option.partition("=")[0].replace("_", "-")
        if name in {"--bounded-partial-rollout", "--no-bounded-partial-rollout"}:
            raise ValueError(f"Unknown option {name}; use --partial-rollout to enable SP partial rollout")


def resolve_sp_rollout(args):
    """Native train.py and the SP launcher must select the same publication barrier."""
    if getattr(args, "custom_generate_function_path", None) != SP_GENERATOR:
        return
    if not getattr(args, "partial_rollout", False):
        if args.rollout_function_path == CONTINUOUS_ROLLOUT:
            raise ValueError("Use --partial-rollout for continuous SP training")
        return
    if args.rollout_function_path not in ("slime.rollout.sglang_rollout.generate_rollout", CONTINUOUS_ROLLOUT):
        raise ValueError("SP partial rollout cannot replace a custom rollout scheduler")
    if getattr(args, "use_tis", False):
        raise ValueError("SP partial rollout requires rollout logprobs and cannot use TIS")
    args.use_rollout_logprobs = True
    args.rollout_function_path = CONTINUOUS_ROLLOUT


def is_sp_partial_rollout(args):
    return getattr(args, "partial_rollout", False) and getattr(args, "custom_generate_function_path", None) == SP_GENERATOR


def validate_limits(grace, lag):
    if type(grace) not in (float, int) or not math.isfinite(grace) or grace < 0:
        raise ValueError("partial_rollout_grace_seconds must be finite and non-negative")
    if type(lag) is not int or lag < 0:
        raise ValueError("max_policy_lag must be a non-negative integer")


def validate_bounded(args):
    validate_limits(args.partial_rollout_grace_seconds, args.max_policy_lag)
    incompatible = (
        "colocate", "offload_train", "offload_rollout", "release_train", "use_critic",
        "debug_train_only", "debug_rollout_only", "rollout_external", "use_fault_tolerance",
        "eval_interval", "sglang_config", "mask_offpolicy_in_partial_rollout", "use_tis",
        "dynamic_sampling_filter_path", "rollout_data_postprocess_path", "custom_train_sample_transform_path",
        "custom_convert_samples_to_train_data_path", "prefill_num_servers", "load_debug_rollout_data",
    )
    for attr in incompatible:
        if getattr(args, attr, False):
            raise ValueError(f"bounded partial rollout is incompatible with {attr}")
    if (not args.partial_rollout or not args.rollout_global_dataset or not args.use_rollout_logprobs
            or args.advantage_estimator != "grpo" or args.n_samples_per_prompt < 2
            or args.global_batch_size != args.rollout_batch_size * args.n_samples_per_prompt
            or args.custom_generate_function_path != SP_GENERATOR
            or args.rollout_function_path != CONTINUOUS_ROLLOUT):
        raise ValueError("bounded mode requires continuous SP GRPO, one full GBS and rollout logprobs")
    if (args.update_weight_mode != "full" or args.update_weight_transport != "nccl"
            or getattr(args, "actor_lora_sync", None) == "adapter"):
        raise ValueError("bounded mode requires full NCCL publication (merged LoRA or full parameters)")
    capacity = args.sglang_server_concurrency * (args.rollout_num_gpus // args.rollout_num_gpus_per_engine)
    if capacity < 2 * args.n_samples_per_prompt:
        raise ValueError("Bounded rollout needs capacity for two groups; increase --sglang-server-concurrency")


def policy_version(value):
    if isinstance(value, str) and value.isdecimal():
        value = int(value)
    if type(value) is not int or value < 1:
        raise ValueError(f"Invalid policy version {value!r}")
    return value


class PolicyGate:
    """Never serialize this object into Ray args or a data checkpoint."""

    def __init__(self):
        self.cv = threading.Condition()
        self.active = set()
        self.interrupting = set()
        self.version = None
        self.closed_at = None
        self.paused_seconds = 0.0
        self.error = None
        self.stats = Counter()

    def check(self):
        if self.error:
            raise RuntimeError(self.error)

    async def enter(self, rid):
        # Adapter and worker run different event loops; never block either on a condition.
        while True:
            with self.cv:
                self.check()
                if self.closed_at is None and self.version is not None:
                    self.active.add(rid)
                    return self.version
            await asyncio.sleep(0.02)

    def leave(self, rid):
        with self.cv:
            self.active.remove(rid)
            interrupted = rid in self.interrupting
            self.interrupting.discard(rid)
            self.cv.notify_all()
            return interrupted

    def begin(self, grace):
        with self.cv:
            self.check()
            if self.closed_at is not None:
                raise RuntimeError("Overlapping weight publications")
            self.closed_at = time.monotonic()
            self.cv.wait_for(lambda: not self.active, timeout=grace)
            self.interrupting = self.active.copy()
            self.stats["grace_seconds"] += time.monotonic() - self.closed_at
            self.stats["interrupt_requests"] += len(self.active)
            return sorted(self.active)

    def remaining(self, timeout):
        with self.cv:
            self.cv.wait_for(lambda: not self.active, timeout=timeout)
            return sorted(self.active)

    def commit(self, version, acknowledgements):
        with self.cv:
            self.check()
            version = policy_version(version)
            if self.closed_at is None or self.active:
                raise RuntimeError("Cannot publish without an idle, closed request gate")
            if self.version is not None and version != self.version + 1:
                raise RuntimeError("Unexpected policy version transition")
            if not acknowledgements or any(policy_version(v) != version for v in acknowledgements):
                raise RuntimeError("SGLang engines disagree with actor publication")
            self.version = version
            elapsed = time.monotonic() - self.closed_at
            self.paused_seconds += elapsed
            self.stats["publication_seconds"] += elapsed
            self.closed_at = None

    def fail(self):
        with self.cv:
            self.error = "Weight publication failed; rollout admission remains closed"
            self.cv.notify_all()

    def record(self, key):
        with self.cv:
            self.stats[key] += 1

    def metrics(self):
        with self.cv:
            stats, self.stats = self.stats, Counter()
            return dict(stats, policy_version=self.version)

    def active_time(self):
        with self.cv:
            self.check()
            return (self.closed_at if self.closed_at is not None else time.monotonic()) - self.paused_seconds


async def wait_episode(coro, *, timeout, gate=None):
    if gate is None:
        return await asyncio.wait_for(coro, timeout)
    task = asyncio.create_task(coro)
    try:
        deadline = gate.active_time() + timeout
        while not task.done():
            left = deadline - gate.active_time()
            if left <= 0:
                raise asyncio.TimeoutError
            await asyncio.wait({task}, timeout=min(1.0, left))
        return task.result()
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


def filter_group(group, size, current, max_lag, stats):
    """Keep whole GRPO groups. Context may be old; loss-bearing tokens may not."""
    if len(group) != size:
        raise ValueError("Incomplete GRPO group")
    roots = set()
    groups = set()
    for root in group:
        segments = root if isinstance(root, list) else [root]
        if not segments or any(excluded_from_actor_loss(s) for s in segments):
            return False
        valid = 0
        for s in segments:
            groups.add(s.group_index)
            if s.rollout_id is None or s.rollout_id != segments[0].rollout_id:
                raise ValueError("Invalid segmented SP rollout lineage")
            versions = (s.train_metadata or {}).get("weight_version", [])
            if any(v is None or len(v) != s.response_length for v in (versions, s.loss_mask, s.rollout_log_probs)):
                raise ValueError("Unaligned policy versions, loss mask or behavior logprobs")
            for i, enabled in enumerate(s.loss_mask):
                if not enabled:
                    continue
                lag = current - policy_version(versions[i])
                if lag < 0:
                    raise ValueError("Token from an unpublished policy")
                if not math.isfinite(s.rollout_log_probs[i]):
                    raise ValueError("Missing finite behavior log probability")
                stats["max_lag"] = max(stats["max_lag"], lag)
                stats["candidate_tokens"] += 1
                if lag > max_lag:
                    s.loss_mask[i] = 0
                    stats["stale_tokens"] += 1
                else:
                    valid += 1
        if not valid:
            return False
        roots.add(segments[0].rollout_id)
    if len(roots) != size or len(groups) != 1 or None in groups:
        raise ValueError("Expected distinct rollouts from one GRPO group")
    return True
