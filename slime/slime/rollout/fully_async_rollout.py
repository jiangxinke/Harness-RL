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
import queue
import threading
import time

from slime.rollout.sglang_rollout import GenerateState, _is_finished, generate_and_rm_group
from slime.rollout.base_types import iter_samples
from slime.utils.async_utils import run
from slime.utils.http_utils import get_rollout_num_engines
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


def _get_global_worker(args, data_buffer) -> AsyncRolloutWorker:
    """Keep the legacy helper name while ownership follows the data source."""
    _validate_continuous_placement(args)
    with _worker_lock:
        if not hasattr(data_buffer, "consumers"):
            data_buffer.consumers = {}
        worker = data_buffer.consumers.get("fully_async")
        if worker is None:
            logger.info("starting fully-async rollout worker")
            worker = AsyncRolloutWorker(
                args, data_buffer, concurrency=args.sglang_server_concurrency * get_rollout_num_engines(args)
            )
            if hasattr(data_buffer, "register_consumer"):
                data_buffer.register_consumer("fully_async", worker)
            else:
                data_buffer.consumers["fully_async"] = worker
            worker.start()
        return worker


class AsyncRolloutWorker:
    """Background thread + asyncio loop that continuously consumes groups
    from ``data_buffer`` and runs :func:`generate_and_rm_group` on each."""

    def __init__(self, args, data_buffer, concurrency: int = 10):
        _validate_continuous_placement(args)
        self.args = args
        self.data_buffer = data_buffer
        self.concurrency = max(1, concurrency // getattr(args, "n_samples_per_prompt", 1))
        self.concurrency *= getattr(args, "fully_async_group_prefetch_factor", 1)
        self.running = True
        self.paused = False
        self.condition = threading.Condition()
        self.active = 0
        self.admission_paused = False
        self.error: Exception | None = None
        self.next_group_id = 0
        self.output_queue: queue.Queue[tuple[int, list[Sample]]] = queue.Queue()
        self.poll_interval = 0.05
        self.worker_thread: threading.Thread | None = None
        self.state = GenerateState(args)

    # -- public --------------------------------------------------------------

    def start(self) -> None:
        if self.worker_thread is None:
            self.worker_thread = threading.Thread(target=self._thread_main, name="fully-async-rollout", daemon=True)
            self.worker_thread.start()

    def pause(self, *, drain=True):
        with self.condition:
            previous = self.paused
            self.paused = True
            if self.worker_thread is None:
                self.admission_paused = True
            while self.running and self.error is None and (not self.admission_paused or (drain and self.active)):
                self.condition.wait()
            if self.error is not None:
                raise self.error
            return previous

    def resume(self):
        with self.condition:
            self.paused = False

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

    def close(self):
        self.running = False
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
        return completed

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
                self.condition.notify_all()

    async def _loop(self) -> None:
        active_tasks: set[asyncio.Task] = set()
        max_concurrent = self.concurrency
        while self.running or active_tasks:
            try:
                # Reap done tasks
                if active_tasks:
                    done = {t for t in active_tasks if t.done()}
                    for t in done:
                        t.result()  # Results are published by the done callback.
                    active_tasks -= done
                    if done:
                        await asyncio.sleep(0)

                # Top up.
                while (
                    len(active_tasks) + self.output_queue.qsize() < max_concurrent and self.running and not self.paused
                ):
                    groups = self.data_buffer.get_samples(1)
                    if not groups:
                        break
                    for group in groups:
                        gid = self.next_group_id
                        self.next_group_id += 1
                        task = asyncio.create_task(
                            generate_and_rm_group(
                                self.args,
                                group,
                                sampling_params=self.state.sampling_params.copy(),
                                evaluation=False,
                            )
                        )
                        task.add_done_callback(self._make_done_cb(gid))
                        active_tasks.add(task)

                with self.condition:
                    self.active = len(active_tasks)
                    self.admission_paused = self.paused
                    self.condition.notify_all()
                if self.error is not None:
                    raise self.error
                await asyncio.sleep(self.poll_interval)
            except Exception as error:
                self.error = error
                raise

    def _make_done_cb(self, gid: int):
        def _cb(done_task: asyncio.Task) -> None:
            try:
                result = done_task.result()
                if not isinstance(result, list) or not result:
                    raise TypeError("Generation must return a non-empty group of Samples")
                samples = list(iter_samples(result))
                if not samples:
                    raise ValueError("Generation returned an empty segmented group")
                unfinished = [
                    s for s in samples if not _is_finished(s) and s.status in (Sample.Status.ABORTED, Sample.Status.PENDING)
                ]
                if unfinished:
                    # Tokens cannot reconstruct a closed sandbox or undo tools.
                    if any(isinstance(sample, list) for sample in result):
                        raise RuntimeError("Segmented Harness output needs a live-session resume contract")
                    for sample in unfinished:
                        path = getattr(sample, "generate_function_path", None) or getattr(
                            self.args, "custom_generate_function_path", None
                        )
                        if path and getattr(load_function(path), "resume_mode", None) not in (
                            "token_prefix",
                            "turn_boundary",
                        ):
                            raise RuntimeError("Custom Harness must declare a safe resume_mode for interrupted output")
                    self.data_buffer.add_samples([result])
                    return
                self.output_queue.put_nowait((gid, result))
            except asyncio.CancelledError:
                self.error = RuntimeError("Live rollout was cancelled before it could be checkpointed")
            except Exception as error:
                self.error = error

        return _cb


async def _generate_rollout_async(args, rollout_id: int, data_buffer) -> list[list[Sample]]:
    assert args.rollout_global_dataset
    worker = _get_global_worker(args, data_buffer)

    target = args.rollout_batch_size
    logger.info(
        "fully-async rollout %d: target=%d queue_warm=%d",
        rollout_id,
        target,
        worker.queue_size(),
    )

    collected: dict[int, list[Sample]] = {}
    started = time.time()
    last_log = started
    LOG_EVERY = 30.0

    while len(collected) < target:
        if worker.error is not None:
            raise worker.error
        if not worker.running:
            raise RuntimeError("Fully-async worker stopped before completing the rollout batch")
        # Pull whatever's done.
        drained = 0
        for gid, group in worker.get_completed_groups(limit=target - len(collected)):
            collected[gid] = group
            drained += 1

        if not drained:
            await asyncio.sleep(0.05)

        now = time.time()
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
    logger.info(
        "fully-async rollout %d: done in %.1fs, queue_left=%d",
        rollout_id,
        time.time() - started,
        worker.queue_size(),
    )
    return out


def generate_rollout_fully_async(args, rollout_id, data_buffer, evaluation: bool = False):
    """Slime ``--rollout-function-path`` entrypoint."""

    if evaluation:
        raise ValueError("fully-async rollout doesn't support evaluation mode")
    return run(_generate_rollout_async(args, rollout_id, data_buffer))
