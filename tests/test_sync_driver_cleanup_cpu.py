"""Run the production synchronous driver through failed CPU RPC boundaries."""

import pytest
import test_async_checkpoint_cpu as checkpoint_cases

from test_async_checkpoint_cpu import ROOT, Runtime, load_module

NUM_GPUS = 0


@pytest.fixture
def modules(monkeypatch):
    return checkpoint_cases.modules.__wrapped__(monkeypatch)


def synchronous_runtime(modules, tmp_path, **options):
    _, source = modules
    driver = load_module("sync_cleanup_driver", ROOT / "slime/train.py")
    runtime = Runtime(
        (driver, source),
        tmp_path,
        num_rollout=2,
        save_interval=1,
        offload_train=False,
        offload_rollout=False,
        skip_eval_before_train=True,
        **options,
    )
    runtime.actor.clear_memory = lambda: None
    return runtime


@pytest.mark.parametrize(
    "stage",
    [
        "model_setup",
        "initial_publish",
        "generate",
        "optimizer",
        "checkpoint",
        "evaluation",
    ],
)
@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_sync_failure_disposes_and_finishes_without_masking_original(
    modules, monkeypatch, tmp_path, stage, cleanup_fails
):
    runtime = synchronous_runtime(modules, tmp_path, eval_interval=1)
    original = RuntimeError("synthetic training failure")

    def fail(*args, **kwargs):
        raise original

    if stage == "model_setup":
        runtime.args.load = "synthetic-checkpoint"
        monkeypatch.setattr(runtime.source, "load", fail)
    elif stage == "initial_publish":
        monkeypatch.setattr(runtime.actor, "update_weights", fail)
    elif stage == "generate":
        monkeypatch.setattr(runtime, "generate", fail)
    elif stage == "optimizer":
        monkeypatch.setattr(runtime.actor, "async_train", fail)
    elif stage == "checkpoint":
        monkeypatch.setattr(runtime.actor, "save_model", fail)
    else:
        monkeypatch.setattr(runtime, "eval", fail)
    dispose = runtime.dispose

    def cleanup():
        dispose()
        if cleanup_fails:
            raise TimeoutError("synthetic drain timeout")

    monkeypatch.setattr(runtime, "dispose", cleanup)
    monkeypatch.setattr(
        runtime.driver,
        "finish_tracking",
        lambda args: runtime.events.append(("finish",)),
    )
    with pytest.raises(RuntimeError) as caught:
        runtime.run(monkeypatch)
    assert caught.value is original
    assert runtime.events[-2:] == [("dispose",), ("finish",)]
    assert sum(e == ("dispose",) for e in runtime.events) == 1
    assert any(
        event[0] == "bounded_wait" and 0 < event[1] < 60 for event in runtime.events
    )
    assert all(future.done for future in runtime.generations)


def test_sync_manager_setup_failure_still_finishes_tracking(
    modules, monkeypatch, tmp_path
):
    runtime = synchronous_runtime(modules, tmp_path)
    original = RuntimeError("synthetic manager setup failure")

    def fail(*args, **kwargs):
        raise original

    monkeypatch.setattr(
        runtime.driver, "create_placement_groups", lambda args: {"rollout": None}
    )
    monkeypatch.setattr(runtime.driver, "create_rollout_manager", fail)
    monkeypatch.setattr(
        runtime.driver,
        "finish_tracking",
        lambda args: runtime.events.append(("finish",)),
    )
    with pytest.raises(RuntimeError) as caught:
        runtime.driver.train(runtime.args)
    assert caught.value is original
    assert runtime.events == [("finish",)]


def test_sync_success_reports_dispose_failure_and_finishes(
    modules, monkeypatch, tmp_path
):
    runtime = synchronous_runtime(modules, tmp_path)

    def fail():
        raise TimeoutError("synthetic dispose failure")

    monkeypatch.setattr(runtime, "dispose", fail)
    monkeypatch.setattr(
        runtime.driver,
        "finish_tracking",
        lambda args: runtime.events.append(("finish",)),
    )
    with pytest.raises(TimeoutError, match="synthetic dispose failure"):
        runtime.run(monkeypatch)
    assert runtime.events[-1] == ("finish",)
    assert len(runtime.actor.trained) == 2


def test_sync_keyboard_interrupt_keeps_its_identity_after_cleanup(
    modules, monkeypatch, tmp_path
):
    runtime = synchronous_runtime(modules, tmp_path)
    original = KeyboardInterrupt("synthetic interruption")

    def fail(*args, **kwargs):
        raise original

    monkeypatch.setattr(runtime.actor, "async_train", fail)
    monkeypatch.setattr(
        runtime.driver,
        "finish_tracking",
        lambda args: runtime.events.append(("finish",)),
    )
    with pytest.raises(KeyboardInterrupt) as caught:
        runtime.run(monkeypatch)
    assert caught.value is original
    assert runtime.events[-2:] == [("dispose",), ("finish",)]
