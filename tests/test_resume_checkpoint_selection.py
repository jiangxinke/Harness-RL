"""Managed resume must select the same checkpoint for models and datasource."""

import json
from pathlib import Path

import pytest

from slime_plugins.stackplanner.cli import (
    _read_mapping,
    build_slime_command,
    resolve_config,
)

ROOT = Path(__file__).resolve().parents[1]


def _config(tmp_path, extra, *, resume=True, source_state=True):
    raw = _read_mapping(ROOT / "configs/experiment_a_central.yaml")
    raw.update(
        run_id="resume-selection", output_root=str(tmp_path), extra_slime_args=extra
    )
    if resume:
        checkpoint = tmp_path / "checkpoint"
        checkpoint.mkdir()
        (checkpoint / "latest_checkpointed_iteration.txt").write_text("2\n")
        if source_state:
            state = checkpoint / "rollout/global_dataset_state_dict_2.pt"
            state.parent.mkdir()
            state.touch()  # Command construction checks presence, not payload validity.
        raw["resume_from"] = str(checkpoint)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw))
    return resolve_config(["--config", str(path)])[0]


@pytest.mark.parametrize(
    "extra",
    [
        ["--ckpt-step", "1"],
        ["--ckpt-step=1"],
        ["--ckpt-step", "0"],
        ["--ckpt-step=0"],
        ["--ckpt-s", "1"],
        ["--ckpt-s=1"],
        ["--non-persistent-ckpt-type", "global"],
        ["--non-persistent-ckpt-type=global"],
        ["--non-persistent-ckpt-t", "global"],
        ["--non-persistent-ckpt-type", "local"],
        ["--start-rollout-id", "1"],
        ["--start-rollout-id=1"],
    ],
)
def test_managed_resume_rejects_checkpoint_and_cursor_selection_overrides(
    tmp_path, extra
):
    with pytest.raises(ValueError, match="resume_from.*selection"):
        build_slime_command(_config(tmp_path, extra))


@pytest.mark.parametrize("extra", [[], ["--finetune"]])
def test_resume_without_selection_override_keeps_existing_load_semantics(
    tmp_path, extra
):
    config = _config(tmp_path, extra)
    command = build_slime_command(config)
    assert command[command.index("--start-rollout-id") + 1] == "3"
    assert command[command.index("--load") + 1] == config.resume_from
    assert ("--finetune" in command) == bool(extra)


@pytest.mark.parametrize(
    "extra",
    [
        ["--ckpt-step", "0"],
        ["--ckpt-step=1"],
        ["--start-rollout-id", "4"],
        ["--start-rollout-id=4"],
        ["--ckpt-step", "1", "--finetune"],
        ["--non-persistent-ckpt-type", "global"],
        ["--non-persistent-ckpt-type=local"],
    ],
)
def test_no_resume_path_preserves_native_extra_arguments(tmp_path, extra):
    command = build_slime_command(_config(tmp_path, extra, resume=False))
    assert list(command[-len(extra) :]) == extra


@pytest.mark.parametrize("extra", [["--load", "other"], ["--load=other"]])
def test_existing_managed_model_path_override_guard_remains(tmp_path, extra):
    with pytest.raises(ValueError, match="managed"):
        _config(tmp_path, extra)


def test_managed_resume_requires_matching_global_dataset_state(tmp_path):
    config = _config(tmp_path, [], source_state=False)
    with pytest.raises(ValueError, match="matching global dataset checkpoint state"):
        build_slime_command(config)


def test_older_source_state_does_not_cover_selected_model_checkpoint(tmp_path):
    config = _config(tmp_path, [], source_state=False)
    older = Path(config.resume_from) / "rollout/global_dataset_state_dict_1.pt"
    older.parent.mkdir()
    older.touch()
    with pytest.raises(ValueError, match="matching global dataset checkpoint state"):
        build_slime_command(config)


@pytest.mark.parametrize(
    "extra",
    [
        ["--finetune"],
        ["--finetun"],
        ["--disable-rollout-global-dataset"],
        ["--disable-rollout-global-d"],
        ["--data-source-path", "custom_source.Source"],
        ["--data-source-path=custom_source.Source"],
        ["--data-source-p", "custom_source.Source"],
    ],
)
def test_explicit_custom_source_semantics_do_not_require_default_state(tmp_path, extra):
    config = _config(tmp_path, extra, source_state=False)
    command = build_slime_command(config)
    assert list(command[-len(extra) :]) == extra
    assert command[command.index("--start-rollout-id") + 1] == "3"


@pytest.mark.parametrize("extra", [["--num-rollout", "5"], ["--num-rollout=5"], ["--num-roll=5"]])
def test_managed_update_count_follows_train_steps(tmp_path, extra):
    with pytest.raises(ValueError, match="managed"):
        _config(tmp_path, extra)
