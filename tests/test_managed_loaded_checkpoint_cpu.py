"""Validate loaded role identities before a managed datasource is restored."""

import argparse
import ast
import copy
import json
import logging
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from slime_plugins.stackplanner import cli
from test_resume_checkpoint_selection import _config

ROOT = Path(__file__).resolve().parents[1]


def _functions(relative, names, namespace):
    path = ROOT / relative
    nodes = [
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    assert len(nodes) == len(names)
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])),
            str(path),
            "exec",
        ),
        namespace,
    )
    return namespace


def _parse(command):
    namespace = _functions(
        "slime/slime/utils/arguments.py",
        {"reset_arg", "get_slime_extra_args_provider"},
        dict(
            argparse=argparse,
            json=json,
            os=os,
            yaml=yaml,
            logger=logging.getLogger(__name__),
        ),
    )
    parser = argparse.ArgumentParser()
    namespace["get_slime_extra_args_provider"]()(parser)
    return parser.parse_known_args(command)[0]


@pytest.mark.parametrize("iteration", [0, 2])
def test_managed_default_resume_records_expected_loaded_iteration(tmp_path, iteration):
    config = _config(tmp_path, [])
    checkpoint = Path(config.resume_from)
    (checkpoint / "latest_checkpointed_iteration.txt").write_text(f"{iteration}\n")
    (checkpoint / "rollout" / f"global_dataset_state_dict_{iteration}.pt").touch()
    command = cli.build_slime_command(config)
    assert "--ckpt-step" not in command
    assert _parse(command).expected_checkpoint_iteration == iteration


@pytest.mark.parametrize(
    "extra",
    [
        ["--finetune"],
        ["--finetun"],
        ["--disable-rollout-global-d"],
        ["--data-source-p=synthetic.Source"],
    ],
)
def test_custom_resume_contracts_do_not_opt_in(tmp_path, extra):
    command = cli.build_slime_command(_config(tmp_path, extra, source_state=False))
    assert "--expected-checkpoint-iteration" not in command
    assert _parse(command).expected_checkpoint_iteration is None
    assert list(command[-len(extra) :]) == extra


@pytest.mark.parametrize(
    "extra", [[], ["--finetune"], ["--ckpt-step=0"], ["--start-rollout-id=4"]]
)
def test_noresume_command_unchanged_by_expected_identity(tmp_path, extra):
    config = _config(tmp_path, extra, resume=False)
    command = cli.build_slime_command(config)
    assert "--expected-checkpoint-iteration" not in command
    assert _parse(command).expected_checkpoint_iteration is None
    assert (not extra) or list(command[-len(extra) :]) == extra


@pytest.mark.parametrize(
    "extra",
    [
        ["--expected-checkpoint-iteration", "0"],
        ["--expected-checkpoint-iteration=2"],
        ["--expected-checkpoint-i=2"],
    ],
)
def test_managed_expected_identity_cannot_be_overridden(tmp_path, extra):
    with pytest.raises(ValueError, match="managed"):
        _config(tmp_path, extra)


@pytest.mark.parametrize(
    "expected,actor_starts,critic_starts,warmup,passes",
    [
        (0, [1, 1], None, 0, True),
        (0, [2, 2], None, 0, False),
        (2, [3, 3], None, 0, True),
        (2, [4, 4], None, 0, False),
        (2, [3, 4], None, 0, False),
        (0, [7, 7], [1, 1], 5, True),
        (0, [1, 1], [2, 2], 5, False),
        (5, [6, 6], [6, 6], 5, True),
        (5, [7, 7], [6, 6], 5, False),
        (5, [6, 6], [7, 7], 5, False),
        (None, [4, 4], None, 0, True),
    ],
)
def test_actual_loaded_identity_checked_before_source_load(
    monkeypatch, expected, actor_starts, critic_starts, warmup, passes
):
    arguments = types.ModuleType("slime.utils.arguments")
    arguments.parse_megatron_role_args = None
    monkeypatch.setitem(sys.modules, "slime.utils.arguments", arguments)
    args = SimpleNamespace(
        expected_checkpoint_iteration=expected,
        use_critic=critic_starts is not None,
        num_critic_only_steps=warmup,
        megatron_config_path=None,
        critic_num_nodes=1,
        critic_num_gpus_per_node=1,
        start_rollout_id=1 if expected is None else expected + 1,
        rollout_global_dataset=True,
    )
    loads = []
    namespace = _functions(
        "slime/slime/ray/placement_group.py",
        {"_training_model_args", "create_training_models"},
        dict(
            copy=copy,
            create_actor_model=lambda *a, **kw: (object(), actor_starts),
            allocate_train_group=lambda **kw: SimpleNamespace(
                create=lambda **kw: critic_starts
            ),
            ray=SimpleNamespace(get=lambda value: value),
        ),
    )
    manager = SimpleNamespace(load=SimpleNamespace(remote=loads.append))
    if passes:
        namespace["create_training_models"](args, {"critic": None}, manager)
        assert loads == [args.start_rollout_id - 1]
    else:
        # The existing per-role rank agreement check can reject before the
        # managed identity check. Both must fail before loading a cursor.
        if len(set(critic_starts or actor_starts)) > 1:
            with pytest.raises(AssertionError):
                namespace["create_training_models"](args, {"critic": None}, manager)
        else:
            with pytest.raises(ValueError, match="Managed resume expected"):
                namespace["create_training_models"](args, {"critic": None}, manager)
        assert loads == []


def _validation_args(**overrides):
    import importlib.util

    path = ROOT / "slime/tests/test_megatron_argument_validation.py"
    spec = importlib.util.spec_from_file_location(
        "managed_loaded_checkpoint_validation_fixture", path
    )
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    values = dict(
        expected_checkpoint_iteration=2,
        finetune=False,
        rollout_global_dataset=True,
        data_source_path="slime.rollout.data_source.RolloutDataSourceWithBuffer",
    )
    values.update(overrides)
    return helper.make_slime_validate_args(**values)


@pytest.mark.parametrize(
    "overrides,expected",
    [
        ({"finetune": True}, None),
        ({"rollout_global_dataset": False}, None),
        ({"data_source_path": "synthetic.Source"}, None),
        ({"no_load_optim": True}, 2),
        ({"no_load_rng": True}, 2),
        ({}, 2),
    ],
)
def test_final_yaml_contract_controls_expected_identity(tmp_path, overrides, expected):
    args = _validation_args()
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "latest_checkpointed_iteration.txt").write_text("2\n")
    args.load = str(checkpoint)
    path = tmp_path / "custom.yaml"
    path.write_text(yaml.safe_dump(overrides))
    args.custom_config_path = str(path)
    namespace = _functions(
        "slime/slime/utils/arguments.py",
        {"slime_validate_args"},
        dict(
            logger=logging.getLogger(__name__),
            os=os,
            yaml=yaml,
            _resolve_eval_datasets=lambda args: [],
        ),
    )
    namespace["slime_validate_args"](args)
    assert args.expected_checkpoint_iteration == expected


def test_role_override_does_not_clear_base_expected_identity():
    base = _validation_args()
    namespace = _functions(
        "slime/slime/utils/arguments.py",
        {"_apply_megatron_role_overrides"},
        dict(copy=copy, logger=logging.getLogger(__name__)),
    )
    actor = namespace["_apply_megatron_role_overrides"](
        base, {"finetune": True}, "actor"
    )
    assert actor.finetune and actor.expected_checkpoint_iteration == 2
    assert not base.finetune and base.expected_checkpoint_iteration == 2


def test_expected_identity_rejects_a_different_explicit_cursor_start():
    args = SimpleNamespace(
        expected_checkpoint_iteration=2,
        use_critic=False,
        megatron_config_path=None,
        num_critic_only_steps=0,
        start_rollout_id=99,
        rollout_global_dataset=True,
    )
    loads = []
    namespace = _functions(
        "slime/slime/ray/placement_group.py",
        {"_training_model_args", "create_training_models"},
        dict(
            create_actor_model=lambda *a, **kw: (object(), [3]),
            ray=SimpleNamespace(get=lambda value: value),
        ),
    )
    with pytest.raises(ValueError, match="expected rollout start"):
        namespace["create_training_models"](
            args, {}, SimpleNamespace(load=SimpleNamespace(remote=loads.append))
        )
    assert loads == []


@pytest.mark.parametrize("iteration", [0, 2])
@pytest.mark.parametrize(
    "overrides,accepts_fallback",
    [
        ({}, False),
        ({"no_load_optim": True}, False),
        ({"no_load_rng": True}, False),
        ({"finetune": True}, True),
        ({"rollout_global_dataset": False}, True),
        ({"data_source_path": "synthetic.Source"}, True),
    ],
)
def test_missing_selected_tracker_requires_an_explicit_partial_contract(
    tmp_path, iteration, overrides, accepts_fallback
):
    args = _validation_args(expected_checkpoint_iteration=iteration)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    args.load = str(checkpoint)  # The selected native tracker has disappeared.
    path = tmp_path / "custom.yaml"
    path.write_text(yaml.safe_dump(overrides))
    args.custom_config_path = str(path)
    namespace = _functions(
        "slime/slime/utils/arguments.py",
        {"slime_validate_args"},
        dict(
            logger=logging.getLogger(__name__),
            os=os,
            yaml=yaml,
            _resolve_eval_datasets=lambda args: [],
        ),
    )
    if accepts_fallback:
        namespace["slime_validate_args"](args)
        assert args.expected_checkpoint_iteration is None
    else:
        with pytest.raises(
            ValueError, match="Managed resume.*automatic finetune fallback"
        ):
            namespace["slime_validate_args"](args)


@pytest.mark.parametrize("iteration", [0, 2])
def test_explicit_native_finetune_keeps_its_fallback_contract(iteration):
    args = _validation_args(expected_checkpoint_iteration=iteration, finetune=True)
    namespace = _functions(
        "slime/slime/utils/arguments.py",
        {"slime_validate_args"},
        dict(
            logger=logging.getLogger(__name__),
            os=os,
            yaml=yaml,
            _resolve_eval_datasets=lambda args: [],
        ),
    )
    namespace["slime_validate_args"](args)
    assert args.expected_checkpoint_iteration is None


def test_native_default_still_allows_automatic_finetune_fallback():
    args = _validation_args(expected_checkpoint_iteration=None)
    namespace = _functions(
        "slime/slime/utils/arguments.py",
        {"slime_validate_args"},
        dict(
            logger=logging.getLogger(__name__),
            os=os,
            yaml=yaml,
            _resolve_eval_datasets=lambda args: [],
        ),
    )
    namespace["slime_validate_args"](args)
    assert args.finetune and args.expected_checkpoint_iteration is None
