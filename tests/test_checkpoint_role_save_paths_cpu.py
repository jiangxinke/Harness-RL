"""Checkpoint writers must not share a role-blind native save directory."""

from __future__ import annotations

import ast
import copy
import logging
import sys
import types
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def functions(relative, names, namespace):
    nodes = [
        node
        for node in ast.parse((ROOT / relative).read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    assert len(nodes) == len(names)
    code = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            *nodes,
        ],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(code), relative, "exec"), namespace)
    return namespace


@pytest.fixture
def runtime(monkeypatch, tmp_path):
    calls = []
    parsed = []
    role_functions = functions(
        "slime/slime/utils/arguments.py",
        {"_apply_megatron_role_overrides", "parse_megatron_role_args"},
        dict(copy=copy, yaml=yaml, logger=logging.getLogger(__name__)),
    )

    def parse(args, path, role):
        parsed.append(role)
        return role_functions["parse_megatron_role_args"](args, path, role)

    arguments = types.ModuleType("slime.utils.arguments")
    arguments.parse_megatron_role_args = parse
    monkeypatch.setitem(sys.modules, "slime.utils.arguments", arguments)

    def allocate(**kwargs):
        role = kwargs.get("role", "actor")
        calls.append(("allocate", role, kwargs["args"]))

        def create(**kwargs):
            calls.append(("create", role))
            return [0]

        return NS(args=kwargs["args"], create=create)

    namespace = dict(
        copy=copy,
        Path=Path,
        allocate_train_group=allocate,
        ray=NS(get=lambda value: value),
    )
    source = ast.parse((ROOT / "slime/slime/ray/placement_group.py").read_text())
    # The baseline has no role-argument helper; its original public functions
    # still execute for the before comparison.
    names = {"create_actor_model", "create_training_models"}
    if any(
        isinstance(node, ast.FunctionDef) and node.name == "_training_model_args"
        for node in source.body
    ):
        names.add("_training_model_args")
    functions("slime/slime/ray/placement_group.py", names, namespace)
    args = NS(
        use_critic=True,
        megatron_config_path=None,
        kl_coef=0,
        use_kl_loss=False,
        use_opd=False,
        actor_num_nodes=1,
        actor_num_gpus_per_node=1,
        critic_num_nodes=1,
        critic_num_gpus_per_node=1,
        save=str(tmp_path / "checkpoints"),
        save_interval=1,
        release_train=False,
        load="shared-initial-model",
        rollout_global_dataset=False,
        expected_checkpoint_iteration=None,
        start_rollout_id=0,
        num_critic_only_steps=0,
        disable_param_buffers_cpu_backup=True,
    )

    def invoke():
        return namespace["create_training_models"](
            args, {"actor": None, "critic": None}, object()
        )

    def roles(actor=None, critic=None):
        path = tmp_path / "roles.yaml"
        path.write_text(
            yaml.safe_dump(
                {
                    "megatron": [
                        {"role": "actor", "overrides": actor or {}},
                        {"role": "critic", "overrides": critic or {}},
                    ]
                }
            )
        )
        args.megatron_config_path = str(path)

    return NS(
        args=args,
        calls=calls,
        parsed=parsed,
        invoke=invoke,
        roles=roles,
        namespace=namespace,
    )


@pytest.mark.parametrize("alias", ["same", "absolute", "parent", "symlink"])
@pytest.mark.parametrize("warmup", [0, 4])
def test_shared_save_is_rejected_before_any_model_allocation(
    runtime, monkeypatch, tmp_path, alias, warmup
):
    monkeypatch.chdir(tmp_path)
    runtime.args.save = "checkpoints"
    runtime.args.num_critic_only_steps = warmup
    target = tmp_path / "checkpoints"
    target.mkdir()
    if alias == "same":
        critic = "checkpoints"
    elif alias == "absolute":
        critic = str(target)
    elif alias == "parent":
        critic = "nested/../checkpoints"
    else:
        (tmp_path / "checkpoint-link").symlink_to(target, target_is_directory=True)
        critic = "checkpoint-link"
    runtime.roles(critic={"save": critic})
    with pytest.raises(ValueError, match="role-specific.*save"):
        runtime.invoke()
    assert runtime.calls == []


@pytest.mark.parametrize("interval", [1, 0, False])
def test_inherited_default_save_is_rejected_before_actor_creation(runtime, interval):
    runtime.args.save_interval = interval
    with pytest.raises(ValueError, match="role-specific.*save"):
        runtime.invoke()
    assert runtime.calls == []


def test_effective_actor_override_is_compared_to_critic_override(runtime):
    runtime.roles(
        actor={"save": "effective-role-save"}, critic={"save": "effective-role-save"}
    )
    with pytest.raises(ValueError, match="role-specific.*save"):
        runtime.invoke()
    assert runtime.calls == []
    assert runtime.parsed == ["actor", "critic"]


def test_role_save_interval_does_not_override_driver_save_cadence(runtime):
    runtime.roles(actor={"save_interval": None}, critic={"save_interval": None})
    with pytest.raises(ValueError, match="role-specific.*save"):
        runtime.invoke()
    assert runtime.calls == []


def test_role_save_interval_does_not_enable_driver_saving(runtime):
    runtime.args.save_interval = None
    runtime.roles(actor={"save_interval": 1}, critic={"save_interval": 1})
    runtime.invoke()
    assert len(runtime.calls) == 4


@pytest.mark.parametrize(
    "mode", ["no-save", "no-interval", "actor-no-save", "critic-no-save", "separate"]
)
def test_noncolliding_and_disabled_save_contracts_are_preserved(runtime, mode):
    if mode == "no-save":
        runtime.args.save = None
    elif mode == "no-interval":
        runtime.args.save_interval = None
    elif mode == "actor-no-save":
        runtime.roles(actor={"save": None})
    elif mode == "critic-no-save":
        runtime.roles(critic={"save": None})
    else:
        runtime.roles(critic={"save": "critic-checkpoints"})
    actor, critic = runtime.invoke()
    assert [event[:2] for event in runtime.calls] == [
        ("allocate", "actor"),
        ("create", "actor"),
        ("allocate", "critic"),
        ("create", "critic"),
    ]
    assert actor.args.load == critic.args.load == "shared-initial-model"
    assert critic.args.disable_param_buffers_cpu_backup is False


def test_effective_actor_path_does_not_false_match_base_save(runtime):
    runtime.roles(actor={"save": "separate-actor-checkpoints"})
    actor, critic = runtime.invoke()
    assert actor.args.save != critic.args.save
    assert runtime.parsed == ["actor", "critic"]


def test_role_yaml_is_parsed_once_per_role_and_reused(runtime):
    runtime.roles(critic={"save": "separate-critic-checkpoints"})
    actor, critic = runtime.invoke()
    assert runtime.parsed == ["actor", "critic"]
    assert runtime.calls[0][2] is actor.args
    assert runtime.calls[2][2] is critic.args


def test_noncritic_single_save_directory_is_unchanged(runtime):
    runtime.args.use_critic = False
    actor, critic = runtime.invoke()
    assert critic is None and actor.args is runtime.args
    assert [event[:2] for event in runtime.calls] == [
        ("allocate", "actor"),
        ("create", "actor"),
    ]


def test_direct_actor_factory_retains_role_override(runtime):
    runtime.roles(actor={"save": "direct-actor-checkpoints"})
    actor, starts = runtime.namespace["create_actor_model"](
        runtime.args, {"actor": None}, object()
    )
    assert starts == [0] and actor.args.save == "direct-actor-checkpoints"
    assert runtime.parsed == ["actor"]
