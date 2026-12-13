"""Epoch budgets retain complete batches that span dataset boundaries."""

import ast
import copy
import importlib.util
import logging
import sys
import types
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
NUM_GPUS = 0


def load_helper(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def native_functions(path, names, namespace):
    tree = ast.parse(path.read_text())
    nodes = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(nodes) == len(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def resolve_budget(monkeypatch, args, data_source):
    # Ray owns a distinct Namespace. Execute the actual manager and factory
    # functions, replacing only RPC delivery and actor allocation.
    owned = NS(args=copy.deepcopy(args), data_source=data_source)
    method = native_functions(
        ROOT / "slime/slime/ray/rollout.py", {"get_num_rollout_per_epoch"}, {}
    )["get_num_rollout_per_epoch"]
    calls = []

    def get_budget(**kwargs):
        calls.append("budget")
        return method(owned, **kwargs)

    manager = NS(
        get_num_rollout_per_epoch=NS(remote=get_budget),
        dispose=NS(remote=lambda: calls.append("dispose")),
    )
    module = types.ModuleType("slime.ray.rollout")
    module.RolloutManager = NS(options=lambda **kwargs: NS(remote=lambda *args: manager))
    monkeypatch.setitem(sys.modules, "slime.ray.rollout", module)
    create = native_functions(
        ROOT / "slime/slime/ray/placement_group.py", {"create_rollout_manager"},
        dict(__package__="slime.ray", ray=NS(get=lambda value, **kwargs: value),
             add_default_ray_env_vars=lambda: {}, logger=logging.getLogger(__name__)),
    )["create_rollout_manager"]
    result, cadence = create(args, None)
    assert result is manager
    return cadence, owned, calls


def arguments(size, batch, epochs, *, total=None):
    return NS(rollout_global_dataset=True, rollout_batch_size=batch,
              num_epoch=epochs, num_rollout=total, check_weight_update_equal=False,
              offload_rollout=False)


@pytest.mark.parametrize("size,batch,epochs,total,cadence", [
    (5, 3, 2, 3, 1), (1, 2, 2, 1, None), (1, 2, 6, 3, None),
    (5, 3, 1, 1, 1), (6, 3, 2, 4, 2),
])
def test_real_manager_and_factory_share_complete_epoch_budget(
    monkeypatch, size, batch, epochs, total, cadence
):
    args = arguments(size, batch, epochs)
    actual_cadence, owned, calls = resolve_budget(monkeypatch, args, range(size))
    assert actual_cadence == cadence
    assert args.num_rollout == owned.args.num_rollout == total
    assert calls == ["budget"]
    group_limit = native_functions(
        ROOT / "slime/slime/rollout/fully_async_rollout.py", {"_group_limit"}, {}
    )["_group_limit"]
    assert group_limit(owned.args, total - 1) == batch


def test_default_manager_rpc_keeps_integer_cadence_contract():
    method = native_functions(
        ROOT / "slime/slime/ray/rollout.py", {"get_num_rollout_per_epoch"}, {}
    )["get_num_rollout_per_epoch"]
    owned = NS(args=arguments(5, 3, 2), data_source=range(5))
    assert method(owned) == 1
    assert owned.args.num_rollout == 3


def test_explicit_native_total_still_wins(monkeypatch):
    args = arguments(5, 3, 2, total=7)
    cadence, owned, calls = resolve_budget(monkeypatch, args, range(5))
    assert args.num_rollout == owned.args.num_rollout == 7
    assert cadence is None and calls == []


def test_short_dataset_periodic_checks_avoid_zero_and_keep_final_save(monkeypatch):
    args = arguments(1, 2, 6)
    cadence, _, _ = resolve_budget(monkeypatch, args, range(1))
    should_run = native_functions(
        ROOT / "slime/slime/utils/misc.py", {"should_run_periodic_action"}, {}
    )["should_run_periodic_action"]
    assert cadence is None
    assert not should_run(0, 7, cadence, args.num_rollout)
    assert not should_run(0, 7, cadence)
    assert should_run(2, 7, cadence, args.num_rollout)


@pytest.mark.parametrize("entry", ["train.py", "train_async.py"])
@pytest.mark.parametrize("size,batch,epochs,expected", [(5, 3, 2, 9), (1, 2, 6, 6)])
def test_real_source_and_driver_resume_reach_last_complete_batch(
    monkeypatch, tmp_path, entry, size, batch, epochs, expected
):
    helper = load_helper("epoch_driver_helper", ROOT / "tests/test_async_checkpoint_cpu.py")
    driver, source = helper.modules.__wrapped__(monkeypatch)
    if entry == "train.py":
        driver = helper.load_module("epoch_sync_driver", ROOT / "slime/train.py")

    def runtime(directory, *, resume=None, stop=None):
        result = helper.Runtime(
            (driver, source), directory, resume=resume, stop=stop,
            num_rollout=None, num_epoch=epochs, rollout_batch_size=batch,
            n_samples_per_prompt=1, offload_rollout=False, offload_train=False,
            skip_eval_before_train=True, save_interval=7, eval_interval=7,
        )
        result.source.dataset.samples = result.source.dataset.samples[:size]
        result.actor.clear_memory = lambda: None

        def fresh_group():
            return [sample for group in result.source.get_samples(batch) for sample in group]

        result.fresh_group = fresh_group
        return result

    def run(result):
        cadence, owned, _ = resolve_budget(monkeypatch, result.args, result.source)
        monkeypatch.setattr(driver.ray, "get", lambda value, **kwargs: helper.resolve(value))

        def create_models(args, pgs, manager):
            if args.load is not None:
                result.source.load(args.start_rollout_id - 1)
            return result.actor, None

        monkeypatch.setattr(driver, "create_training_models", create_models)
        driver._train(result.args, {"rollout": None}, result.manager, cadence)
        assert result.args.num_rollout == owned.args.num_rollout

    reference = runtime(tmp_path / "reference")
    run(reference)
    assert [rollout for rollout, _ in reference.actor.trained] == [0, 1, 2]
    assert helper.trained_indices(reference) == list(range(expected))
    final = torch.load(reference.directory / "rollout/global_dataset_state_dict_2.pt", weights_only=False)
    assert final["sample_index"] == expected
    assert final["sample_group_index"] == expected
    assert (final["epoch_id"], final["sample_offset"]) == ((expected - 1) // size, (expected - 1) % size + 1)
    assert ("save_source", 2) in reference.events
    if size < batch:
        assert ("eval", 2) not in reference.events

    # Stop only at an already-completed source/model save, then restore the
    # real source file. This is a driver/cursor fixture, not GPU fullstate.
    prefix = runtime(tmp_path / "resumed", stop=0)
    prefix.args.save_interval = 1
    with pytest.raises(helper.StopAfterCheckpoint):
        run(prefix)
    saved = torch.load(prefix.directory / "rollout/global_dataset_state_dict_0.pt", weights_only=False)
    assert saved["sample_index"] == batch
    resumed = runtime(prefix.directory, resume=0)
    run(resumed)
    assert [rollout for rollout, _ in resumed.actor.trained] == [1, 2]
    assert helper.trained_indices(prefix) + helper.trained_indices(resumed) == list(range(expected))
    assert resumed.source.state_dict() == reference.source.state_dict()
