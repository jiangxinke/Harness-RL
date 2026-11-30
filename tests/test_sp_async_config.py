from pathlib import Path

import pytest
from slime_plugins.stackplanner.cli import build_slime_command, resolve_config
from slime_plugins.stackplanner.config import TrainingConfig

ROOT = Path(__file__).resolve().parent.parent


def test_default_launch_uses_async_driver_and_separate_rollout_gpus():
    config = TrainingConfig.from_mapping({"run_id": "async-check"})
    command = build_slime_command(config)
    assert Path(command[1]).name == "train_async.py"
    assert "--colocate" not in command
    assert command[command.index("--rollout-num-gpus") + 1] == "8"


def test_public_preset_supports_explicit_async_gpu_allocation_and_sync_override():
    config, _, _ = resolve_config([
        "--config", str(ROOT / "configs/experiment_a_central.yaml"),
        "--gpus-per-node", "8", "--data-parallel-size", "8",
        "--rollout-num-gpus", "24",
    ])
    command = build_slime_command(config)
    assert config.fully_async and not config.colocate
    assert command[command.index("--rollout-num-gpus") + 1] == "24"
    config, _, _ = resolve_config([
        "--config", str(ROOT / "configs/experiment_a_central.yaml"),
        "--no-fully-async", "--colocate",
    ])
    assert Path(build_slime_command(config)[1]).name == "train.py"


def test_async_colocation_and_invalid_rollout_gpu_counts_fail_before_launch():
    with pytest.raises(ValueError, match="separate GPUs"):
        TrainingConfig.from_mapping({"run_id": "invalid", "colocate": True})
    for count in (0, -1, True):
        with pytest.raises(ValueError, match="rollout_num_gpus"):
            TrainingConfig.from_mapping({"run_id": "invalid", "rollout_num_gpus": count})


def test_native_rollout_gate_config_survives_worker_schema_and_roundtrip():
    limits = {"minimum_completion_rate": .95, "maximum_empty_prediction_rate": 0,
              "minimum_active_question_group_rate": .5}
    config = TrainingConfig.from_mapping({"run_id": "quality-gate", "rollout_quality_limits": limits})
    assert TrainingConfig.from_mapping(config.as_dict()).rollout_quality_limits == limits
    assert TrainingConfig.from_mapping({"run_id": "legacy-no-gate"}).rollout_quality_limits == {}


@pytest.mark.parametrize("limits", [{"unsupported": .5}, {"minimum_completion_rate": True},
                                   {"minimum_completion_rate": float("nan")}, {"maximum_empty_prediction_rate": -1}])
def test_invalid_native_rollout_gates_fail_config_validation(limits):
    with pytest.raises(ValueError, match="rollout_quality_limits"):
        TrainingConfig.from_mapping({"run_id": "invalid-gate", "rollout_quality_limits": limits})
