"""CPU ownership checks for failures after a rollout manager handle is created."""

from __future__ import annotations

import ast
import logging
import sys
import types
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[1]
PLACEMENT = ROOT / "slime/slime/ray/placement_group.py"


def functions(path, names, namespace):
    nodes = [
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    assert len(nodes) == len(names)
    code = ast.Module(body=nodes, type_ignores=[])
    exec(compile(ast.fix_missing_locations(code), str(path), "exec"), namespace)
    return namespace


@pytest.fixture
def setup(monkeypatch):
    calls = []
    state = NS(
        fail=None,
        cleanup_fail=None,
        original=RuntimeError("synthetic manager setup failure"),
        epoch_groups=2,
    )
    args = NS(
        num_rollout=None,
        num_epoch=2,
        check_weight_update_equal=False,
        offload_rollout=False,
    )
    manager = NS()

    def submit(name):
        def remote(*a, **kwargs):
            action = kwargs.get("action")
            key = action or name
            calls.append(("submit", key))
            if key == "dispose" and state.cleanup_fail == "submit":
                raise TimeoutError("synthetic cleanup submission failure")
            return key

        return remote

    for name in ("get_num_rollout_per_epoch", "check_weights", "offload", "dispose"):
        setattr(manager, name, NS(remote=submit(name)))

    def get(key, *, timeout=None):
        calls.append(("get", key, timeout))
        if key == state.fail:
            raise state.original
        if key == "dispose" and state.cleanup_fail == "get":
            raise TimeoutError("synthetic cleanup wait failure")
        return (state.epoch_groups, state.epoch_groups * args.num_epoch) if key == "get_num_rollout_per_epoch" else None

    def create(*a, **kwargs):
        calls.append(("created",))
        return manager

    module = types.ModuleType("slime.ray.rollout")
    module.RolloutManager = NS(options=lambda **kwargs: NS(remote=create))
    monkeypatch.setitem(sys.modules, "slime.ray.rollout", module)
    ray = NS(get=get)
    namespace = functions(
        PLACEMENT,
        {"create_rollout_manager"},
        dict(
            __package__="slime.ray",
            ray=ray,
            add_default_ray_env_vars=lambda: {},
            logger=logging.getLogger(__name__),
        ),
    )
    return args, state, calls, manager, ray, namespace["create_rollout_manager"]


@pytest.mark.parametrize(
    "stage", ["get_num_rollout_per_epoch", "snapshot", "reset_tensors", "offload"]
)
@pytest.mark.parametrize("cleanup_fail", [None, "submit", "get"])
def test_factory_disposes_its_handle_and_preserves_setup_error(
    setup, stage, cleanup_fail
):
    args, state, calls, _, _, create = setup
    state.fail, state.cleanup_fail = stage, cleanup_fail
    if stage != "get_num_rollout_per_epoch":
        args.num_rollout = 4
    args.check_weight_update_equal = stage in ("snapshot", "reset_tensors")
    args.offload_rollout = stage == "offload"
    with pytest.raises(RuntimeError) as caught:
        create(args, None)
    assert caught.value is state.original
    assert calls.count(("submit", "dispose")) == 1
    if cleanup_fail != "submit":
        assert ("get", "dispose", 40) in calls


def test_factory_empty_epoch_releases_a_successfully_created_handle(setup):
    args, state, calls, _, _, create = setup
    state.epoch_groups = 0
    with pytest.raises(AssertionError):
        create(args, None)
    assert calls[-2:] == [("submit", "dispose"), ("get", "dispose", 40)]


def test_factory_interruption_preserves_its_identity_after_cleanup(setup):
    args, state, calls, _, _, create = setup
    state.fail = "get_num_rollout_per_epoch"
    state.original = KeyboardInterrupt("synthetic interruption")
    with pytest.raises(KeyboardInterrupt) as caught:
        create(args, None)
    assert caught.value is state.original
    assert calls[-2:] == [("submit", "dispose"), ("get", "dispose", 40)]


@pytest.mark.parametrize("epoch_based", [False, True])
def test_success_keeps_setup_order_and_transfers_ownership_without_disposal(
    setup, epoch_based
):
    args, _, calls, manager, _, create = setup
    args.num_rollout = None if epoch_based else 4
    args.check_weight_update_equal = args.offload_rollout = True
    result, per_epoch = create(args, None)
    assert result is manager and args.num_rollout == 4
    assert per_epoch == (2 if epoch_based else None)
    expected = [("created",)]
    if epoch_based:
        expected.extend(
            [
                ("submit", "get_num_rollout_per_epoch"),
                ("get", "get_num_rollout_per_epoch", None),
            ]
        )
    for key in ("snapshot", "reset_tensors", "offload"):
        expected.extend([("submit", key), ("get", key, None)])
    assert calls == expected


@pytest.mark.parametrize("entry", ["train.py", "train_async.py"])
@pytest.mark.parametrize("cleanup_fail", [None, "get"])
def test_driver_does_not_double_dispose_a_handle_not_yet_returned_by_factory(
    setup, entry, cleanup_fail
):
    args, state, calls, _, ray, create = setup
    state.fail, state.cleanup_fail = "get_num_rollout_per_epoch", cleanup_fail
    args.colocate = False
    ns = dict(
        logging=logging,
        ray=ray,
        configure_logger=lambda: None,
        create_placement_groups=lambda args: {"rollout": None},
        init_tracking=lambda args: calls.append(("tracking",)),
        create_rollout_manager=create,
        _train=lambda *a: pytest.fail("model creation must not start"),
        finish_tracking=lambda args: calls.append(("finish",)),
    )
    if entry == "train_async.py":
        functions(ROOT / "slime/slime/rollout/bounded.py", {"is_sp_partial_rollout"}, ns)
    functions(ROOT / "slime" / entry, {"train", "_finish"}, ns)
    with pytest.raises(RuntimeError) as caught:
        ns["train"](args)
    assert caught.value is state.original
    assert calls.count(("submit", "dispose")) == 1
    assert calls[-1] == ("finish",)
