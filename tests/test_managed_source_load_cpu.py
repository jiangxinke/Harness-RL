"""Managed resume must fail if the required source disappears after planning."""

from pathlib import Path

import pytest

from test_async_checkpoint_cpu import Runtime, load_module
from test_async_checkpoint_cpu import modules as _driver_modules
from test_resume_checkpoint_selection import _config

from slime_plugins.stackplanner import cli

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def modules(monkeypatch):
    return _driver_modules.__wrapped__(monkeypatch)


def _source_checkpoint(modules, directory):
    runtime = Runtime(modules, directory)
    runtime.source.get_samples(6)
    runtime.source.save(2)
    return directory / "rollout/global_dataset_state_dict_2.pt"


@pytest.mark.parametrize("entry", ["train.py", "train_async.py"])
def test_managed_driver_rejects_source_removed_after_command_build(
    modules, monkeypatch, tmp_path, entry
):
    config = _config(tmp_path, [])
    checkpoint = Path(config.resume_from)
    state = _source_checkpoint(modules, checkpoint)
    command = cli.build_slime_command(config)
    assert command[command.index("--start-rollout-id") + 1] == "3"
    assert state.is_file()
    state.unlink()

    async_driver, source = modules
    driver = (
        async_driver
        if entry == "train_async.py"
        else load_module("managed_missing_source_sync_driver", ROOT / "slime/train.py")
    )
    runtime = Runtime(
        (driver, source),
        checkpoint,
        start_rollout_id=3,
        num_rollout=5,
        offload_rollout=False,
        offload_train=False,
        skip_eval_before_train=True,
        expected_checkpoint_iteration=2,
    )
    runtime.args.load = str(checkpoint)
    runtime.actor.clear_memory = lambda: None
    with pytest.raises(
        FileNotFoundError, match="matching global dataset checkpoint state"
    ):
        runtime.run(monkeypatch)
    assert runtime.actor.trained == []
    assert runtime.publications == 0
    assert ("dispose",) in runtime.events
    assert runtime.source.sample_offset == runtime.source.sample_index == 0


@pytest.mark.parametrize("expected", [0, 2])
def test_required_source_must_exist_at_actual_load(modules, tmp_path, expected):
    runtime = Runtime(modules, tmp_path, expected_checkpoint_iteration=expected)
    runtime.args.load = str(tmp_path)
    with pytest.raises(
        FileNotFoundError, match="matching global dataset checkpoint state"
    ):
        runtime.source.load(expected)
    assert runtime.source.sample_offset == 0


@pytest.mark.parametrize("expected", [0, 2])
def test_required_source_restores_the_original_cursor(modules, tmp_path, expected):
    source = Runtime(modules, tmp_path)
    source.source.get_samples(6)
    source.source.save(expected)
    restored = Runtime(modules, tmp_path, expected_checkpoint_iteration=expected)
    restored.args.load = str(tmp_path)
    restored.source.load(expected)
    assert restored.source.sample_offset == 6
    assert restored.source.sample_index == 12
    assert [
        sample.index for group in restored.source.get_samples(1) for sample in group
    ] == [12, 13]


@pytest.mark.parametrize("expected", ["absent", None])
def test_native_missing_source_keeps_previous_optional_load_behavior(
    modules, tmp_path, expected
):
    runtime = Runtime(modules, tmp_path)
    if expected != "absent":
        runtime.args.expected_checkpoint_iteration = expected
    runtime.args.load = str(tmp_path)
    runtime.source.load(2)
    assert runtime.source.sample_offset == runtime.source.sample_index == 0
