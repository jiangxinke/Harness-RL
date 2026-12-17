"""Fully-async rollout for slime.

Decouples ``max_concurrent_tasks`` from ``rollout_batch_size``: a background
asyncio worker keeps a fixed pool of in-flight trajectories across rollout
boundaries, so the next training step doesn't have to wait for the slowest
in-flight sample to finish.

Use with ``--rollout-function-path slime.rollout.fully_async_rollout.generate_rollout_fully_async``.
Plug in per-sample logic via ``--custom-generate-function-path`` and
per-sample reward via ``--custom-rm-path`` — the worker calls slime's stock
:func:`generate_and_rm_group` which dispatches to those.

Concurrency is sourced from ``args.sglang_server_concurrency`` and scaled by
the number of sglang engines to match the per-sample semaphore cap in
:mod:`slime.rollout.sglang_rollout`.

The data source owns the worker and snapshots its completed queue after
pausing admission and draining live episodes. This retains tool state until
completion instead of reconstructing side-effecting Harness sessions.
Incomplete custom outputs require an explicit resume contract; request
cancellation alone never authorizes restarting an episode.
"""

from __future__ import annotations

import asyncio
import logging
import os
import queue
import threading
import time
from collections import Counter
from copy import copy

from slime.rollout.sglang_rollout import GenerateState, _is_finished, generate_and_rm_group, validate_resumable_group
from slime.rollout.base_types import RolloutFnTrainOutput, iter_samples
from slime.rollout.bounded import filter_group, is_sp_partial_rollout
from slime.rollout.filter_hub.base_types import call_dynamic_filter, should_drop_dynamic_filter_output
from slime.utils.async_utils import get_async_loop, run
from slime.utils.http_utils import get_rollout_num_engines
from slime.utils.local_metrics import append_local_metrics
from slime.utils.misc import load_function
from slime.utils.types import Sample

__all__ = [
    "AsyncRolloutWorker",
    "generate_rollout_fully_async",
]

logger = logging.getLogger("slime.rollout.fully_async")


_worker_lock = threading.Lock()


def _validate_continuous_placement(args) -> None:
    if getattr(args, "colocate", False):
        raise ValueError(
            "Continuous rollout cannot use --colocate: live episodes can remain active on shared GPUs "
            "when the trainer offloads overlapping rollout engines or starts training, before the weight-update drain. "
            "Use separate resident rollout GPUs; non-colocated offload flags and --release-train remain supported."
        )


def _group_limit(args, rollout_id):
    limit = None
    if getattr(args, "num_rollout", None) is not None:
        limit = (args.num_rollout - rollout_id) * args.rollout_batch_size
    ahead = getattr(args, "fully_async_max_ahead_groups", None)
    if ahead is not None:
        window = args.rollout_batch_size + ahead
        limit = window if limit is None else min(limit, window)
    return limit


def _get_global_worker(args, data_buffer, rollout_id: int = 0) -> AsyncRolloutWorker:
    """Keep the legacy helper name while ownership follows the data source."""
    _validate_continuous_placement(args)
    ahead = getattr(args, "fully_async_max_ahead_groups", None)
    if ahead is not None and ahead < 0:
        raise ValueError("--fully-async-max-ahead-groups must be non-negative")
    with _worker_lock:
        if not hasattr(data_buffer, "consumers"):
            data_buffer.consumers = {}
        worker = data_buffer.consumers.get("fully_async")
        first_request = worker is None
        if first_request:
            logger.info("starting fully-async rollout worker")
            worker = AsyncRolloutWorker(
                args, data_buffer, concurrency=args.sglang_server_concurrency * get_rollout_num_engines(args),
                generation_loop=get_async_loop().loop,
            )
            if hasattr(data_buffer, "register_consumer"):
                data_buffer.register_consumer("fully_async", worker)
            else:
                data_buffer.consumers["fully_async"] = worker
        # The driver may already be prefetching a batch during optimization.
        # Bound additional tool sessions without changing the sample semaphore.
        if first_request or ahead is not None:
            limit = _group_limit(args, rollout_id)
            if limit is not None:
                worker.set_group_limit(limit)
        if first_request:
            worker.start()
        return worker


class AsyncRolloutWorker:
    """Background thread + asyncio loop that continuously consumes groups
    from ``data_buffer`` and runs :func:`generate_and_rm_group` on each."""

    def __init__(self, args, data_buffer, concurrency: int = 10, *, generation_loop=None):
        _validate_continuous_placement(args)
        self.args = args
        self.data_buffer = data_buffer
        self.concurrency = max(1, concurrency // getattr(args, "n_samples_per_prompt", 1))
        self.concurrency *= getattr(args, "fully_async_group_prefetch_factor", 1)
        if is_sp_partial_rollout(args):
            self.args = copy(args)
            self.args._policy_gate = data_buffer.policy_gate
            self.concurrency = min(self.concurrency, 2 * args.rollout_batch_size)
            if self.concurrency < 2:
                raise ValueError("Bounded rollout needs capacity for two groups; increase --sglang-server-concurrency")
        self.running = True
        self.paused = False
        self.condition = threading.Condition()
        self._output_waiters = set()
        self.active = 0
        # Observation only: admission age includes semaphore, model and tool waits.
        self._active_started: dict[int, float] = {}
        self.admission_paused = False
        self.error: Exception | None = None
        self.next_group_id = 0
        self.remaining_groups: int | None = None
        self.output_queue: queue.Queue[tuple[int, list[Sample]]] = queue.Queue()
        self.poll_interval = 0.05  # Only retry sources that temporarily return no work.
        # Native evaluation owns the same GenerateState semaphore and request clients.
        # Keep blocking prompt admission on this worker, but run all requests on one loop.
        self._generation_loop = generation_loop
        self._wakeup = asyncio.Event()
        self._worker_loop: asyncio.AbstractEventLoop | None = None
        self.worker_thread: threading.Thread | None = None
        self.state = GenerateState(args)

    # -- public --------------------------------------------------------------

    def start(self) -> None:
        if self.worker_thread is None:
            self.worker_thread = threading.Thread(target=self._thread_main, name="fully-async-rollout", daemon=True)
            self.worker_thread.start()

    def _wake_worker(self):
        with self.condition:
            if self._worker_loop is not None:
                self._worker_loop.call_soon_threadsafe(self._wakeup.set)

    def set_group_limit(self, limit: int):
        with self.condition:
            # Ready groups include restored work. Active groups reserve their
            # own slots in the admission loop until the callback publishes.
            self.remaining_groups = max(0, limit - self.queue_size())
            self._wake_worker()

    def _check_blocking_wait(self):
        if self.worker_thread is None or not self.worker_thread.is_alive():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        if loop in (self._worker_loop, self._generation_loop):
            raise RuntimeError("Run blocking rollout pause/close outside the worker loops or via asyncio.to_thread")

    def pause(self, *, drain=True):
        self._check_blocking_wait()
        with self.condition:
            previous = self.paused
            self.paused = True
            if self.worker_thread is None:
                self.admission_paused = True
            self._wake_worker()
            while self.running and self.error is None and (not self.admission_paused or (drain and self.active)):
                self.condition.wait()
            if self.error is not None:
                raise self.error
            return previous

    def record_drain_state(self, rollout_id: int, boundary: str):
        """Record scalar work at the publication barrier; never consume it."""
        if not os.environ.get("SLIME_METRICS_JSONL"):
            return
        with self.condition:
            now = time.monotonic()
            oldest = min(self._active_started.values(), default=None)
            metrics = {
                "phase/generation_id": rollout_id,
                "async_drain/boundary": boundary,
                "async_drain/active_groups": len(self._active_started),
                "async_drain/ready_groups": self.queue_size(),
                "async_drain/next_group_id": self.next_group_id,
                "async_drain/remaining_groups": self.remaining_groups,
                "async_drain/capacity_groups": self.concurrency,
                "async_drain/oldest_active_age_seconds": None if oldest is None else now - oldest,
                "async_drain/admission_paused": self.admission_paused,
            }
        try:
            append_local_metrics(metrics, "phase/generation_id")
        except OSError:
            logger.warning("Could not append local rollout drain state")

    def resume(self):
        with self.condition:
            self.paused = False
            # A subsequent checkpoint must wait for a fresh acknowledgement,
            # even if the worker is still inside get_samples().
            self.admission_paused = False
            self._wake_worker()

    def state_dict(self):
        with self.condition:
            if not self.admission_paused or self.active:
                raise RuntimeError("Pause and drain generation before saving worker state")
            with self.output_queue.mutex:
                return {"ready": list(self.output_queue.queue), "next_group_id": self.next_group_id}

    def load_state_dict(self, state):
        if self.worker_thread is not None:
            raise RuntimeError("Restore worker state before starting generation")
        ready = state["ready"]
        if self.queue_size():
            raise RuntimeError("Restore worker state only into an empty worker")
        for result in ready:
            self.output_queue.put_nowait(result)
        self.next_group_id = max(state.get("next_group_id", 0), max((gid + 1 for gid, _ in ready), default=0))

    def _stop_admission(self, error=None):
        with self.condition:
            self.running = False
            if self.error is None:
                self.error = error
            self._wake_worker()
            self._notify_output_locked()

    def close(self):
        self._check_blocking_wait()
        self._stop_admission()
        if self.worker_thread is not None:
            self.worker_thread.join(timeout=35)
            if self.worker_thread.is_alive():
                raise TimeoutError("Live rollout episodes did not drain within 35 seconds")

    stop = close

    def get_completed_groups(self, limit: int | None = None) -> list[tuple[int, list[Sample]]]:
        """Consume at most limit groups, preserving surplus groups in FIFO order."""
        if limit is not None and limit < 0:
            raise ValueError("Completed-group limit must be non-negative")
        if self.error is not None:
            raise self.error
        completed: list[tuple[int, list[Sample]]] = []
        while limit is None or len(completed) < limit:
            try:
                completed.append(self.output_queue.get_nowait())
            except queue.Empty:
                break
        if completed:
            self._wake_worker()
        return completed

    def wait_for_output(self, timeout: float):
        with self.condition:
            self.condition.wait_for(lambda: self.queue_size() or self.error or not self.running, timeout)

    async def wait_for_output_async(self):
        # The default executor is also used by tools. Waiting for those tools
        # must not occupy a thread they need in order to finish.
        loop, ready = asyncio.get_running_loop(), asyncio.Event()
        with self.condition:
            if self.queue_size() or self.error or not self.running:
                return
            self._output_waiters.add((loop, ready))
        try:
            await ready.wait()
        finally:
            with self.condition:
                self._output_waiters.discard((loop, ready))

    def _notify_output_locked(self):
        self.condition.notify_all()
        while self._output_waiters:
            loop, ready = self._output_waiters.pop()
            loop.call_soon_threadsafe(ready.set)

    def queue_size(self) -> int:
        return self.output_queue.qsize()

    # -- internals -----------------------------------------------------------

    def _thread_main(self) -> None:
        try:
            asyncio.run(self._loop())
        except Exception as error:
            self.error = error
        finally:
            with self.condition:
                self.running = False
                self._notify_output_locked()

    async def _loop(self) -> None:
        active_tasks: set[asyncio.Future] = set()
        with self.condition:
            self._worker_loop = asyncio.get_running_loop()
        try:
            while True:
                self._wakeup.clear()
                if self.running and self.error is not None:
                    raise self.error
                retry_source = False
                # Each live group can finish once. Never launch speculative
                # tool sessions that the final weight barrier must drain.
                while (
                    self.running
                    and not self.paused
                    and self.error is None
                    and (self.remaining_groups is None or len(active_tasks) < self.remaining_groups)
                    and len(active_tasks) + self.queue_size() < self.concurrency
                ):
                    groups = self.data_buffer.get_samples(1)
                    if not groups:
                        retry_source = True
                        break
                    for group in groups:
                        gid = self.next_group_id
                        self.next_group_id += 1
                        if is_sp_partial_rollout(self.args) and any(
                            getattr(s, "generate_function_path", None) not in (None, self.args.custom_generate_function_path)
                            for s in iter_samples(group)
                        ):
                            raise ValueError("Bounded SP cannot use a per-sample generator outside the policy gate")
                        request = self._generate_group(group)
                        if self._generation_loop is None:
                            task = asyncio.create_task(request)
                        else:
                            future = asyncio.run_coroutine_threadsafe(request, self._generation_loop)
                            task = asyncio.wrap_future(future)
                        with self.condition:
                            self._active_started[gid] = time.monotonic()
                        task.add_done_callback(self._make_done_cb(gid))
                        task.add_done_callback(active_tasks.remove)
                        active_tasks.add(task)

                with self.condition:
                    self.active = len(active_tasks)
                    self.admission_paused = self.paused
                    self.condition.notify_all()
                if not self.running and not active_tasks:
                    break
                if retry_source:
                    try:
                        await asyncio.wait_for(self._wakeup.wait(), timeout=self.poll_interval)
                    except asyncio.TimeoutError:
                        pass
                else:
                    await self._wakeup.wait()
        except Exception as error:
            # A source or sibling failure must not orphan live tools on the persistent loop.
            self._stop_admission(error)
            if self._generation_loop is not None:
                await asyncio.gather(*active_tasks, return_exceptions=True)
            raise
        finally:
            with self.condition:
                self._worker_loop = None

    async def _generate_group(self, group):
        # An interrupted prefix still owns its slot. Keep it visible to drain
        # until completion so its next token cannot cross a weight update.
        previous = None
        stalls = 0
        while True:
            group = await generate_and_rm_group(
                self.args,
                group,
                sampling_params=self.state.sampling_params.copy(),
                evaluation=False,
                # A retry in this task cannot cross the weight publication barrier.
                same_policy_retry=previous is not None,
            )
            if not isinstance(group, list) or not group:
                raise TypeError("Generation must return a non-empty group of Samples")
            if _is_finished(group):
                return group
            unfinished = validate_resumable_group(self.args, group)
            progress = tuple((s.index, s.response_length, len(s.tokens)) for s in unfinished)
            if progress == previous:
                stalls += 1
                if stalls >= 3:
                    raise RuntimeError("Repeated rollout interruption without token or sample progress")
                await asyncio.sleep(0.05 * stalls)
            else:
                stalls = 0
            previous = progress

    def _make_done_cb(self, gid: int):
        def _cb(done_task: asyncio.Future) -> None:
            try:
                result = done_task.result()
                with self.condition:
                    self._active_started.pop(gid, None)
                    if self.remaining_groups is not None:
                        self.remaining_groups -= 1
                    self.output_queue.put_nowait((gid, result))
                    self._notify_output_locked()
            except asyncio.CancelledError:
                self.error = RuntimeError("Live rollout was cancelled before it could be checkpointed")
            except Exception as error:
                self.error = error
            finally:
                with self.condition:
                    self._active_started.pop(gid, None)
                self._wakeup.set()

        return _cb


async def _generate_rollout_async(args, rollout_id: int, data_buffer) -> list[list[Sample]] | RolloutFnTrainOutput:
    assert args.rollout_global_dataset
    if getattr(args, "num_rollout", None) is not None and rollout_id >= args.num_rollout:
        raise ValueError("Rollout index exceeds the configured training horizon")
    if getattr(args, "rollout_all_samples_process_path", None):
        raise ValueError("--rollout-all-samples-process-path cannot access a live continuous rollout data source")
    dynamic_path = getattr(args, "dynamic_sampling_filter_path", None)
    sample_path = getattr(args, "rollout_sample_filter_path", None)
    dynamic_filter = load_function(dynamic_path) if dynamic_path else None
    sample_filter = load_function(sample_path) if sample_path else None
    worker = _get_global_worker(args, data_buffer, rollout_id)

    try:
        return await _collect(args, rollout_id, worker, dynamic_filter, sample_filter,
                              gate=getattr(data_buffer, "policy_gate", None))
    except asyncio.CancelledError:
        worker._stop_admission(RuntimeError("Continuous rollout collection was cancelled"))
        raise
    except Exception as error:
        # Even without filters, a failed collection may have consumed groups.
        # Stop admission and let live tools drain without replay.
        worker._stop_admission(error)
        raise


async def _collect(args, rollout_id, worker, dynamic_filter, sample_filter, *, gate=None):
    target = args.rollout_batch_size
    stats = Counter()
    logger.info(
        "fully-async rollout %d: target=%d queue_warm=%d",
        rollout_id,
        target,
        worker.queue_size(),
    )

    collected: dict[int, list[Sample]] = {}
    candidates = None
    started = time.monotonic()
    last_log = started
    LOG_EVERY = 30.0

    while len(collected) < target:
        if gate is not None:
            gate.check()
        if worker.error is not None:
            raise worker.error
        if not worker.running:
            raise RuntimeError("Fully-async worker stopped before completing the rollout batch")
        ready = worker.get_completed_groups(limit=target - len(collected))
        if dynamic_filter is not None and ready and candidates is None:
            # Optional drops can use ready surplus, never a moving target
            # replenished by the worker while the consumer runs the hook.
            candidates = max(target, len(ready) + worker.queue_size())
        dropped = False
        for gid, group in ready:
            if dynamic_filter is not None and should_drop_dynamic_filter_output(
                call_dynamic_filter(dynamic_filter, args, group),
                remaining_batch_size=candidates,
                target_data_size=target,
            ):
                candidates -= 1
                dropped = True
                continue
            if gate is not None:
                if not filter_group(group, args.n_samples_per_prompt, gate.version, args.max_policy_lag, stats):
                    stats["dropped_groups"] += 1
                    if stats["dropped_groups"] >= max(8, 4 * target):
                        raise RuntimeError("Unable to refill GRPO batch: excessive stale or invalid groups")
                    dropped = True
                    continue
            collected[gid] = group
        if dropped:
            # Recompute from accepted demand. Restored ready groups may
            # already exceed the horizon, so blindly adding a slot overfills.
            limit = _group_limit(args, rollout_id)
            if limit is not None:
                worker.set_group_limit(limit - len(collected))

        if not ready:
            # Wake for a progress report even if all outstanding tools are slow.
            try:
                await asyncio.wait_for(worker.wait_for_output_async(), timeout=LOG_EVERY)
            except asyncio.TimeoutError:
                pass

        now = time.monotonic()
        if now - last_log > LOG_EVERY:
            logger.info(
                "fully-async rollout %d: collected %d/%d, queue=%d, elapsed=%.1fs",
                rollout_id,
                len(collected),
                target,
                worker.queue_size(),
                now - started,
            )
            last_log = now

    # Order by sample.index for determinism (slime convention).
    def _key(group: list[Sample]) -> int:
        for s in iter_samples(group):
            idx = getattr(s, "index", None)
            if idx is not None:
                return int(idx)
        return 0

    out = sorted(collected.values(), key=_key)
    if sample_filter is not None:
        sample_filter(args, out)
    logger.info(
        "fully-async rollout %d: done in %.1fs, queue_left=%d",
        rollout_id,
        time.monotonic() - started,
        worker.queue_size(),
    )
    if gate is not None:
        # The worker's admission limit already accounts for the final batch.
        stats.update(gate.metrics())
        stats["stale_fraction"] = stats["stale_tokens"] / max(stats["candidate_tokens"], 1)
        return RolloutFnTrainOutput(samples=out, metrics={f"bounded/{k}": v for k, v in stats.items()})
    return out


def generate_rollout_fully_async(args, rollout_id, data_buffer, evaluation: bool = False):
    """Slime ``--rollout-function-path`` entrypoint."""

    if evaluation:
        raise ValueError("fully-async rollout doesn't support evaluation mode")
    return run(_generate_rollout_async(args, rollout_id, data_buffer))
