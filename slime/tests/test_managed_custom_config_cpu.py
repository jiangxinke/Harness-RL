"""Managed YAML protections are checked at the native parser's single read."""

import pytest
import yaml
from test_megatron_argument_validation import load_slime_arguments_module, make_slime_validate_args

from slime_plugins.stackplanner import cli
from slime_plugins.stackplanner.config import TrainingConfig

NUM_GPUS = 0
GUARD = "SLIME_PROTECTED_CUSTOM_CONFIG_KEYS"


@pytest.fixture
def validate(tmp_path, monkeypatch):
    native = load_slime_arguments_module(monkeypatch)
    path = tmp_path / "custom.yaml"

    def run(args, data, *, managed=True, **options):
        monkeypatch.delenv(GUARD, raising=False)
        if managed:
            config = TrainingConfig.from_mapping({"run_id": "test", **options})
            env = cli._harness_environment(config)
            assert GUARD not in env["SLIME_RAY_INHERITED_ENV_VARS"].split(",")
            monkeypatch.setenv(GUARD, env[GUARD])
        args.custom_config_path = str(path)
        path.write_text(yaml.safe_dump(data, sort_keys=False))
        native.slime_validate_args(args)

    return run


@pytest.mark.parametrize("key", [
    "actor_num_nodes", "data_parallel_size", "sglang_router_port", "tokenizer_model",
    "load", "save", "prompt_data", "num_rollout", "global_batch_size", "start_rollout_id", "__dict__",
])
def test_managed_keys_rejected_before_applying_any_extension(validate, key):
    args = make_slime_validate_args()
    with pytest.raises(ValueError, match=f"managed argument keys: {key}$"):
        validate(args, {"max_turns": 8, key: {"private": "value"}})
    assert not hasattr(args, "max_turns")


@pytest.mark.parametrize("options, data", [
    ({"resume_from": "checkpoint"}, {"non_persistent_ckpt_type": "global", "ckpt_step": 1}),
    ({"ole_enabled": True}, {"rollout_global_dataset": False, "data_source_path": "custom.Source"}),
])
def test_resume_and_ole_own_their_keys_only_when_enabled(validate, options, data):
    args = make_slime_validate_args()
    with pytest.raises(ValueError) as error:
        validate(args, data, **options)
    assert str(error.value).endswith(", ".join(sorted(data)))
    args = make_slime_validate_args()
    validate(args, data)
    assert all(getattr(args, key) == value for key, value in data.items())


@pytest.mark.parametrize("managed", [True, False])
def test_extensions_and_native_overrides_are_preserved(validate, managed):
    args = make_slime_validate_args()
    data = {"use_tis": True, "max_turns": 8, "extra": {"ok": True}, "finetune": True}
    if not managed:
        data.update(num_rollout=99, start_rollout_id=3)
    validate(args, data, managed=managed)
    assert all(getattr(args, key) == value for key, value in data.items())


@pytest.mark.parametrize("value", [None, False, 0])
def test_managed_loaded_iteration_cannot_be_cleared_by_yaml(validate, value):
    args = make_slime_validate_args(expected_checkpoint_iteration=2)
    with pytest.raises(ValueError, match="managed argument keys: expected_checkpoint_iteration$"):
        validate(args, {"max_turns": 8, "expected_checkpoint_iteration": value})
    assert args.expected_checkpoint_iteration == 2
    assert not hasattr(args, "max_turns")
