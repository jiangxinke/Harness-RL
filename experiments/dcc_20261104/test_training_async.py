"""CPU checks for real overlap, policy lifetime, and checkpoint sampler state."""

import importlib.util
import random
from pathlib import Path
from threading import Event

import pytest

SPEC = importlib.util.spec_from_file_location(
    "dcc_async_training", Path(__file__).with_name("train_lora.py")
)
training = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(training)


def test_next_rollout_runs_while_current_update_is_in_progress():
    started, update_finished = Event(), Event()

    def collect():
        started.set()
        assert update_finished.wait(2)
        return {"batch_step": 1, "policy_version": 0}

    pipeline = training.RolloutPrefetch()
    try:
        pipeline.submit(1, 0, collect)
        assert started.wait(2), "next rollout did not start before the update"
        with pytest.raises(RuntimeError, match="one prefetched"):
            pipeline.submit(2, 1, collect)
        update_finished.set()
        assert pipeline.take(1)["policy_version"] == 0
        assert pipeline.take(2) is None
    finally:
        update_finished.set()
        pipeline.close()


def test_old_policy_is_drained_before_publication_can_continue():
    from concurrent.futures import ThreadPoolExecutor

    started, release = Event(), Event()
    publication_started = Event()

    def collect():
        started.set()
        assert release.wait(2)
        return {"batch_step": 1, "policy_version": 0}

    pipeline = training.RolloutPrefetch()
    try:
        pipeline.submit(1, 0, collect)
        assert started.wait(2)

        def publish_after_drain():
            batch = pipeline.take(1)
            publication_started.set()
            return batch

        with ThreadPoolExecutor(1) as control:
            publication = control.submit(publish_after_drain)
            assert not publication_started.wait(.05)
            release.set()
            assert publication.result(timeout=2)["batch_step"] == 1
    finally:
        release.set()
        pipeline.close()


def test_stale_misidentified_and_failed_batches_are_rejected():
    pipeline = training.RolloutPrefetch()
    try:
        with pytest.raises(ValueError, match="preceding"):
            pipeline.submit(3, 0, lambda: None)
        pipeline.submit(1, 0, lambda: {"batch_step": 1, "policy_version": 1})
        with pytest.raises(ValueError, match="staleness"):
            pipeline.take(2)
        with pytest.raises(ValueError, match="different policy"):
            pipeline.take(1)

        def fail():
            raise RuntimeError("collector failed")

        pipeline.submit(2, 1, fail)
        with pytest.raises(RuntimeError, match="collector failed"):
            pipeline.take(2)
    finally:
        pipeline.close()


def test_prefetch_does_not_skip_the_next_batch_when_resuming():
    sampler = random.Random(42)
    sampler.sample(range(900), 8)  # Consumed by the current update.
    checkpoint_state = sampler.getstate()

    def collect():
        future_sampler = random.Random()
        future_sampler.setstate(checkpoint_state)
        return {"batch_step": 1, "policy_version": 0,
                "questions": future_sampler.sample(range(900), 8)}

    pipeline = training.RolloutPrefetch()
    try:
        pipeline.submit(1, 0, collect)
        pending = pipeline.take(1)
        restored = random.Random()
        restored.setstate(checkpoint_state)
        assert restored.sample(range(900), 8) == pending["questions"]
        assert sampler.getstate() == checkpoint_state
    finally:
        pipeline.close()


def test_explicit_sync_mode_does_not_start_a_prefetch_worker():
    assert training.resolve_async_mode({}) is True
    assert training.resolve_async_mode({"fully_async": False}) is False
    assert training.resolve_async_mode({"fully_async": False}, True) is True
    assert training.resolve_async_mode({}, False) is False
    with pytest.raises(TypeError, match="boolean"):
        training.resolve_async_mode({"fully_async": "false"})
    pipeline = training.RolloutPrefetch(False)
    pipeline.submit(1, 0, lambda: pytest.fail("sync mode started a background job"))
    assert pipeline.take(1) is None
    assert pipeline.executor is None
    pipeline.close()
