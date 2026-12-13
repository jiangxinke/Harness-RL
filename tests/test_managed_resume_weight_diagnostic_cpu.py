"""Check the initial-HF diagnostic against the final native resume contract."""

import argparse
import importlib.util
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = "slime.rollout.data_source.RolloutDataSourceWithBuffer"


@pytest.fixture
def native_arguments(monkeypatch):
    path = ROOT / "slime/tests/test_megatron_argument_validation.py"
    spec = importlib.util.spec_from_file_location("resume_weight_validation_helper", path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    monkeypatch.delenv("SLIME_PROTECTED_CUSTOM_CONFIG_KEYS", raising=False)
    return helper, helper.load_slime_arguments_module(monkeypatch)


def make_args(tmp_path, native_arguments, expected, enabled, custom=None):
    helper, _ = native_arguments
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "latest_checkpointed_iteration.txt").write_text(f"{expected or 0}\n")
    args = helper.make_slime_validate_args(
        load=str(checkpoint), expected_checkpoint_iteration=expected,
        check_weight_update_equal=enabled, rollout_global_dataset=True,
        data_source_path=DEFAULT_SOURCE,
    )
    if custom is not None:
        path = tmp_path / "custom.yaml"
        path.write_text(yaml.safe_dump(custom))
        args.custom_config_path = str(path)
    return args


@pytest.mark.parametrize("expected", [0, 2])
@pytest.mark.parametrize("flag", ["--check-weight-update-equal", "--check-weight-update-equ"])
def test_native_cli_rejects_diagnostic_with_expected_iteration(tmp_path, native_arguments, expected, flag):
    _, module = native_arguments
    parser = module.get_slime_extra_args_provider()(argparse.ArgumentParser())
    parsed = parser.parse_known_args(["--rollout-batch-size", "1", "--expected-checkpoint-iteration", str(expected), flag])[0]
    args = make_args(tmp_path, native_arguments, parsed.expected_checkpoint_iteration, parsed.check_weight_update_equal)
    with pytest.raises(ValueError, match="Managed.*resume.*check-weight-update-equal.*initial HF"):
        module.slime_validate_args(args)


@pytest.mark.parametrize("expected", [None, 0, 2])
@pytest.mark.parametrize("initial_enabled,yaml_enabled", [(False, True), (True, False)])
def test_final_yaml_diagnostic_value_controls_conflict(tmp_path, native_arguments, expected, initial_enabled, yaml_enabled):
    _, module = native_arguments
    args = make_args(tmp_path, native_arguments, expected, initial_enabled,
                     {"check_weight_update_equal": yaml_enabled})
    if expected is not None and yaml_enabled:
        with pytest.raises(ValueError, match="Managed.*resume.*check-weight-update-equal.*initial HF"):
            module.slime_validate_args(args)
    else:
        module.slime_validate_args(args)
        assert args.expected_checkpoint_iteration == expected
        assert args.check_weight_update_equal is yaml_enabled


@pytest.mark.parametrize("expected", [None, 0, 2])
def test_native_disabled_diagnostic_keeps_resume_contract(tmp_path, native_arguments, expected):
    _, module = native_arguments
    args = make_args(tmp_path, native_arguments, expected, False)
    module.slime_validate_args(args)
    assert args.expected_checkpoint_iteration == expected
    assert args.check_weight_update_equal is False


def test_native_direct_diagnostic_without_expected_iteration_remains_compatible(tmp_path, native_arguments):
    _, module = native_arguments
    args = make_args(tmp_path, native_arguments, None, True)
    module.slime_validate_args(args)
    assert args.expected_checkpoint_iteration is None
    assert args.check_weight_update_equal is True


@pytest.mark.parametrize("expected", [0, 2])
@pytest.mark.parametrize("custom", [
    {"finetune": True},
    {"rollout_global_dataset": False},
    {"data_source_path": "synthetic.Source"},
])
def test_final_partial_contracts_keep_native_diagnostic_behavior(tmp_path, native_arguments, expected, custom):
    _, module = native_arguments
    args = make_args(tmp_path, native_arguments, expected, True, custom)
    module.slime_validate_args(args)
    assert args.expected_checkpoint_iteration is None
    assert args.check_weight_update_equal is True


@pytest.mark.parametrize("expected", [0, 2])
@pytest.mark.parametrize("custom", [{"no_load_optim": True}, {"no_load_rng": True}])
def test_optimizer_or_rng_skip_does_not_remove_weight_identity_conflict(tmp_path, native_arguments, expected, custom):
    _, module = native_arguments
    args = make_args(tmp_path, native_arguments, expected, True, custom)
    with pytest.raises(ValueError, match="Managed.*resume.*check-weight-update-equal.*initial HF"):
        module.slime_validate_args(args)
    assert args.expected_checkpoint_iteration == expected
