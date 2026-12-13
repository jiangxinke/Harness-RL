"""CPU regressions ported from THUDM/slime PR #2236."""

import argparse
import os
import sys
import types

import pytest
from test_megatron_argument_validation import load_slime_arguments_module, make_slime_validate_args

NUM_GPUS = 0


@pytest.mark.parametrize("megatron_to_hf_mode", ["raw", "bridge"])
@pytest.mark.parametrize("checkpoint", ["none", "missing", "hf", "unsupported_hf", "megatron"])
@pytest.mark.parametrize("start_rollout_id", [None, 0, 100])
def test_validation_preserves_explicit_start_and_only_defaults_fresh_runs(
    monkeypatch, megatron_to_hf_mode, checkpoint, start_rollout_id
):
    module = load_slime_arguments_module(monkeypatch)
    load = None if checkpoint == "none" else "/checkpoints/load"
    args = make_slime_validate_args(
        load=load,
        ref_load="/checkpoints/reference",
        ref_ckpt_step=7,
        start_rollout_id=start_rollout_id,
        megatron_to_hf_mode=megatron_to_hf_mode,
    )
    existing = set()
    if checkpoint in {"hf", "unsupported_hf", "megatron"}:
        existing.add(load)
        filename = "latest_checkpointed_iteration.txt" if checkpoint == "megatron" else "config.json"
        existing.add(os.path.join(load, filename))
    monkeypatch.setattr(module.os.path, "exists", lambda path: path in existing)
    monkeypatch.setattr(module.os.path, "isdir", lambda path: path in existing)
    hf_module = types.ModuleType("slime.backends.megatron_utils.hf_to_megatron")
    hf_module.supports_hf_weight_loading = lambda path: checkpoint == "hf"
    monkeypatch.setitem(sys.modules, hf_module.__name__, hf_module)

    module.slime_validate_args(args)

    expected_start = 0 if start_rollout_id is None and checkpoint != "megatron" else start_rollout_id
    assert args.start_rollout_id == expected_start
    fresh_run = checkpoint != "megatron"
    assert args.no_load_optim is fresh_run
    assert args.no_load_rng is fresh_run
    assert args.finetune is fresh_run
    assert args.ckpt_step == (7 if fresh_run else None)
    assert args.load == (load if checkpoint in {"hf", "megatron"} else args.ref_load)


@pytest.mark.parametrize("value", [None, 1, 3])
def test_fully_async_group_prefetch_factor_parser_matches_upstream(monkeypatch, value):
    module = load_slime_arguments_module(monkeypatch)
    parser = module.get_slime_extra_args_provider()(argparse.ArgumentParser())
    argv = ["--rollout-batch-size", "1"]
    if value is not None:
        argv.extend(["--fully-async-group-prefetch-factor", str(value)])

    args = parser.parse_args(argv)

    assert args.fully_async_group_prefetch_factor == (1 if value is None else value)
    assert isinstance(args.fully_async_group_prefetch_factor, int)


@pytest.mark.parametrize("value", [0, -1, -3])
def test_fully_async_group_prefetch_factor_must_be_positive(monkeypatch, value):
    module = load_slime_arguments_module(monkeypatch)
    args = make_slime_validate_args(fully_async_group_prefetch_factor=value)

    with pytest.raises(ValueError, match="--fully-async-group-prefetch-factor must be positive"):
        module.slime_validate_args(args)


@pytest.mark.parametrize("value", [1, 3])
def test_fully_async_group_prefetch_factor_validation_accepts_positive_integers(monkeypatch, value):
    module = load_slime_arguments_module(monkeypatch)
    args = make_slime_validate_args(fully_async_group_prefetch_factor=value)

    module.slime_validate_args(args)

    assert args.fully_async_group_prefetch_factor == value


def test_fully_async_group_prefetch_factor_rejects_non_integer_cli_value(monkeypatch):
    module = load_slime_arguments_module(monkeypatch)
    parser = module.get_slime_extra_args_provider()(argparse.ArgumentParser())

    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["--rollout-batch-size", "1", "--fully-async-group-prefetch-factor", "1.5"])

    assert exc_info.value.code == 2


@pytest.mark.parametrize("value", [None, 0, 2, -1])
def test_fully_async_optional_lookahead(monkeypatch, value):
    module = load_slime_arguments_module(monkeypatch)
    parser = module.get_slime_extra_args_provider()(argparse.ArgumentParser())
    argv = ["--rollout-batch-size", "1"]
    if value is not None:
        argv.extend(["--fully-async-max-ahead-groups", str(value)])
    assert parser.parse_args(argv).fully_async_max_ahead_groups == value
    args = make_slime_validate_args(fully_async_max_ahead_groups=value)
    if value == -1:
        with pytest.raises(ValueError, match="--fully-async-max-ahead-groups"):
            module.slime_validate_args(args)
    else:
        module.slime_validate_args(args)


@pytest.mark.parametrize("custom", [False, True])
@pytest.mark.parametrize("explicit", [None, "custom.evaluate"])
def test_continuous_training_defaults_to_native_eval(monkeypatch, custom, explicit):
    module = load_slime_arguments_module(monkeypatch)
    rollout = "custom.train" if custom else "slime.rollout.fully_async_rollout.generate_rollout_fully_async"
    args = make_slime_validate_args(rollout_function_path=rollout, eval_function_path=explicit)
    module.slime_validate_args(args)
    expected = rollout if custom else "slime.rollout.sglang_rollout.generate_rollout"
    assert args.eval_function_path == (explicit or expected)
    assert args.rollout_function_path == rollout


@pytest.mark.parametrize("kind", ["canonical", "fused"])
def test_native_bridge_rejects_weights_only_save(monkeypatch, kind):
    module = load_slime_arguments_module(monkeypatch)
    args = make_slime_validate_args(checkpoint_save_mode="weights_only", actor_lora_rank=4, actor_lora_type=kind)
    with pytest.raises(ValueError, match="checkpoint-save-mode full"):
        module.slime_validate_args(args)
