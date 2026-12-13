"""Checkpoint exports are optional; full saves and disk publication are not."""

import argparse
import ast
import dataclasses
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_megatron_initial_weight_sync import compile_type

from slime_plugins.stackplanner import cli
from slime_plugins.stackplanner.config import TrainingConfig

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def native_argument_helpers(monkeypatch):
    # Support running this module on its own or alongside the native suite.
    monkeypatch.syspath_prepend(str(ROOT / "slime/tests"))


def _native_save_hf(command):
    tree = ast.parse((ROOT / "slime/slime/utils/arguments.py").read_text())
    declaration = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == "--save-hf"
    )
    parser = argparse.ArgumentParser(allow_abbrev=False)
    code = ast.fix_missing_locations(
        ast.Module(body=[ast.Expr(declaration)], type_ignores=[])
    )
    exec(compile(code, "native-save-hf-argument", "exec"), {"parser": parser})
    return parser.parse_known_args(command)[0].save_hf


def _without_export(command):
    index = command.index("--save-hf")
    return command[:index] + command[index + 2 :]


def test_default_preserves_checkpoint_export():
    config = TrainingConfig.from_mapping({"run_id": "checkpoint-export"})
    assert config.export_hf_checkpoint is True
    assert config.as_dict()["export_hf_checkpoint"] is True
    assert _native_save_hf(cli.build_slime_command(config)) == str(
        config.run_dir / "checkpoints/hf_step_{rollout_id}"
    )


@pytest.mark.parametrize("enabled", [False, True])
def test_cli_overrides_json_config_with_a_real_boolean(tmp_path, enabled):
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps({"run_id": "checkpoint-export", "export_hf_checkpoint": not enabled})
    )
    flag = "--export-hf-checkpoint" if enabled else "--no-export-hf-checkpoint"
    config, forwarded, _ = cli.resolve_config(["--config", str(path), flag])
    assert config.export_hf_checkpoint is enabled
    assert forwarded == []
    assert ("--save-hf" in cli.build_slime_command(config)) is enabled


def test_yaml_false_disables_only_the_checkpoint_export(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("run_id: checkpoint-export\nexport_hf_checkpoint: false\n")
    config, forwarded, _ = cli.resolve_config(["--config", str(path)])
    assert config.export_hf_checkpoint is False
    assert forwarded == []
    assert _native_save_hf(cli.build_slime_command(config)) is None


@pytest.mark.parametrize("value", ["false", "true", "", 0, 1, None])
def test_config_rejects_nonboolean_export_setting(value):
    with pytest.raises(ValueError, match="export_hf_checkpoint must be a boolean"):
        TrainingConfig.from_mapping(
            {"run_id": "checkpoint-export", "export_hf_checkpoint": value}
        )


@pytest.mark.parametrize("fully_async", [False, True])
@pytest.mark.parametrize("resume", [False, True])
def test_disabling_export_changes_only_the_optional_hf_argument(
    tmp_path, fully_async, resume
):
    config = TrainingConfig.from_mapping(
        {
            "run_id": "checkpoint-export",
            "fully_async": fully_async,
            "colocate": not fully_async,
            "data_path": "fixtures/smoke_tasks.jsonl",
            "output_root": str(tmp_path),
        }
    )
    if resume:
        checkpoint = tmp_path / "checkpoint"
        checkpoint.mkdir()
        (checkpoint / "latest_checkpointed_iteration.txt").write_text("2\n")
        state = checkpoint / "rollout/global_dataset_state_dict_2.pt"
        state.parent.mkdir()
        state.touch()  # Command construction checks presence, not the payload.
        config = dataclasses.replace(config, resume_from=str(checkpoint))
    original = cli.build_slime_command(config)
    disabled = dataclasses.replace(config, export_hf_checkpoint=False)
    disabled.validate()
    actual = cli.build_slime_command(disabled)
    assert actual == _without_export(original)
    assert _native_save_hf(actual) is None
    assert actual[actual.index("--save") + 1] == str(config.run_dir / "checkpoints")
    if resume:
        assert actual[actual.index("--load") + 1] == str(checkpoint)
        assert actual[actual.index("--start-rollout-id") + 1] == "3"
        state.unlink()
        with pytest.raises(
            ValueError, match="matching global dataset checkpoint state"
        ):
            cli.build_slime_command(disabled)


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("replacement", [None, "other-export"])
def test_managed_yaml_cannot_change_effective_export_path(
    tmp_path, monkeypatch, enabled, replacement
):
    from test_megatron_argument_validation import (
        load_slime_arguments_module,
        make_slime_validate_args,
    )

    config = TrainingConfig.from_mapping(
        {"run_id": "checkpoint-export", "export_hf_checkpoint": enabled}
    )
    env = cli._harness_environment(config)
    monkeypatch.setenv(
        "SLIME_PROTECTED_CUSTOM_CONFIG_KEYS", env["SLIME_PROTECTED_CUSTOM_CONFIG_KEYS"]
    )
    native = load_slime_arguments_module(monkeypatch)
    path = tmp_path / "custom.yaml"
    path.write_text(json.dumps({"save_hf": replacement}))
    expected = _native_save_hf(cli.build_slime_command(config))
    args = make_slime_validate_args(custom_config_path=str(path), save_hf=expected)
    with pytest.raises(ValueError, match="managed argument keys: save_hf$"):
        native.slime_validate_args(args)
    assert args.save_hf == expected


@pytest.mark.parametrize("enabled", [False, True])
def test_managed_yaml_cannot_relabel_the_owned_export_setting(
    tmp_path, monkeypatch, enabled
):
    from test_megatron_argument_validation import (
        load_slime_arguments_module,
        make_slime_validate_args,
    )

    config = TrainingConfig.from_mapping(
        {"run_id": "checkpoint-export", "export_hf_checkpoint": enabled}
    )
    env = cli._harness_environment(config)
    monkeypatch.setenv(
        "SLIME_PROTECTED_CUSTOM_CONFIG_KEYS", env["SLIME_PROTECTED_CUSTOM_CONFIG_KEYS"]
    )
    native = load_slime_arguments_module(monkeypatch)
    path = tmp_path / "custom.yaml"
    path.write_text(json.dumps({"export_hf_checkpoint": not enabled}))
    args = make_slime_validate_args(custom_config_path=str(path))
    with pytest.raises(
        ValueError, match="managed argument keys: export_hf_checkpoint$"
    ):
        native.slime_validate_args(args)
    assert not hasattr(args, "export_hf_checkpoint")


@pytest.mark.parametrize(
    "option", ["--save-hf=other", "--export-hf-checkpoint", "--no-export-hf-checkpoint"]
)
def test_extra_arguments_cannot_override_owned_export_setting(option):
    with pytest.raises(ValueError, match="managed"):
        TrainingConfig.from_mapping(
            {"run_id": "checkpoint-export", "extra_slime_args": [option]}
        )


@pytest.mark.parametrize("enabled", [False, True])
def test_real_save_model_body_keeps_full_save_before_optional_export(enabled):
    trace = []

    def native_save(*args):
        trace.append("full-save")

    namespace = {
        "save": native_save,
        "Path": Path,
        "save_hf_model_to_path": lambda *args: trace.append("hf-export"),
    }
    actor_type = compile_type(
        (ROOT / "slime/slime/backends/megatron_utils/actor.py").read_text(),
        "MegatronTrainRayActor",
        {"save_model"},
        "Actor",
        namespace,
    )
    actor = actor_type()
    actor.args = SimpleNamespace(
        debug_rollout_only=False,
        offload_train=False,
        async_save=False,
        save_hf="hf_step_{rollout_id}" if enabled else None,
    )
    actor.role = "actor"
    actor.model, actor.optimizer, actor.opt_param_scheduler = (
        object(),
        object(),
        object(),
    )
    actor.save_model(2)
    assert trace == (["full-save", "hf-export"] if enabled else ["full-save"])


def test_disk_publication_still_exports_when_checkpoint_export_is_disabled(tmp_path):
    exports = []
    namespace = {
        "Path": Path,
        "shutil": shutil,
        "get_gloo_group": lambda: None,
        "dist": SimpleNamespace(get_rank=lambda: 0, barrier=lambda **kwargs: None),
        "save_hf_model_to_path": lambda args, path, model, **kwargs: exports.append(
            (args.save_hf, path, model)
        ),
    }
    updater_type = compile_type(
        (
            ROOT
            / "slime/slime/backends/megatron_utils/update_weight/update_weight_from_disk.py"
        ).read_text(),
        "UpdateWeightFromDisk",
        {"__init__", "update_weights"},
        "Updater",
        namespace,
    )
    args = SimpleNamespace(
        save_hf=None,
        update_weight_disk_dir=str(tmp_path / "publication"),
        custom_update_weight_post_write_path=None,
    )
    model = object()
    updater = updater_type(
        args, model, lambda: {}, model_name="synthetic", quantization_config=None
    )
    updater.update_weights()
    assert exports == [(None, tmp_path / "publication/weight_v000001", model)]
    assert updater.weight_version == 1


@pytest.mark.parametrize("enabled", [False, True])
def test_weights_only_requires_hf_checkpoint_export(enabled):
    raw = {
        "run_id": "checkpoint-export",
        "checkpoint_save_mode": "weights_only",
        "export_hf_checkpoint": enabled,
    }
    if enabled:
        config = TrainingConfig.from_mapping(raw)
        assert _native_save_hf(cli.build_slime_command(config)) is not None
    else:
        with pytest.raises(
            ValueError, match="weights_only requires export_hf_checkpoint"
        ):
            TrainingConfig.from_mapping(raw)


@pytest.mark.parametrize("enabled", [False, True])
def test_managed_yaml_cannot_change_owned_checkpoint_save_mode(
    tmp_path, monkeypatch, enabled
):
    from test_megatron_argument_validation import (
        load_slime_arguments_module,
        make_slime_validate_args,
    )

    config = TrainingConfig.from_mapping(
        {"run_id": "checkpoint-export", "export_hf_checkpoint": enabled}
    )
    env = cli._harness_environment(config)
    monkeypatch.setenv(
        "SLIME_PROTECTED_CUSTOM_CONFIG_KEYS", env["SLIME_PROTECTED_CUSTOM_CONFIG_KEYS"]
    )
    native = load_slime_arguments_module(monkeypatch)
    path = tmp_path / "custom.yaml"
    path.write_text(json.dumps({"checkpoint_save_mode": "weights_only"}))
    args = make_slime_validate_args(
        custom_config_path=str(path), checkpoint_save_mode="full"
    )
    with pytest.raises(
        ValueError, match="managed argument keys: checkpoint_save_mode$"
    ):
        native.slime_validate_args(args)
    assert args.checkpoint_save_mode == "full"
