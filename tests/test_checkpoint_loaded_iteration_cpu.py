"""CPU checks for the native loaded-iteration boundary of managed resume.

Execute the production wrapper and initialization bodies while replacing the
Megatron runtime boundary. These unit tests do not certify checkpoint payloads.
"""

from __future__ import annotations

import ast
import logging
import os
import re
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "slime/slime/backends/megatron_utils/checkpoint.py"
MODEL = ROOT / "slime/slime/backends/megatron_utils/model.py"


def _functions(path, names, namespace):
    nodes = [
        node
        for node in ast.parse(path.read_text()).body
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
    exec(compile(ast.fix_missing_locations(code), str(path), "exec"), namespace)
    return namespace


@pytest.fixture
def boundary(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "latest_checkpointed_iteration.txt").write_text("0\n")
    args = NS(load=str(checkpoint), finetune=False, expected_checkpoint_iteration=99)
    state = NS(
        marker=0,
        selected=checkpoint / "iter_0000000",
        native_calls=0,
        hf_calls=0,
        observed_marker=None,
    )
    namespace = dict(
        Path=Path,
        os=os,
        re=re,
        logger=logging.getLogger(__name__),
        get_args=lambda: args,
    )

    def set_marker(value):
        state.marker = value

    def native(**kwargs):
        state.native_calls += 1
        state.observed_marker = state.marker
        state.marker = 0
        return 0, 0

    def hf(**kwargs):
        state.hf_calls += 1
        return 0, 0

    namespace.update(
        get_loaded_iteration=lambda: state.marker,
        set_loaded_iteration=set_marker,
        get_load_checkpoint_path_by_args=lambda args: state.selected,
        _load_checkpoint_megatron=native,
        _load_checkpoint_hf=hf,
        _read_publication_state=lambda *args: None,
    )
    _functions(
        CHECKPOINT,
        {"load_checkpoint", "_is_megatron_checkpoint", "_is_dir_nonempty"},
        namespace,
    )
    return args, state, namespace


def _load(namespace, **kwargs):
    return namespace["load_checkpoint"](
        [NS(role="actor")], None, None, {}, False, **kwargs
    )


def test_strict_native_zero_requires_a_fresh_loaded_marker(boundary):
    _, state, ns = boundary
    assert _load(ns, expected_iteration=0) == (0, 0)
    assert state.observed_marker is None
    assert state.native_calls == 1 and state.hf_calls == 0


@pytest.mark.parametrize("marker,returned", [(-1, 0), (None, 0), (2, 0), (0, 2)])
def test_strict_zero_rejects_missing_or_mismatched_native_load(
    boundary, marker, returned
):
    _, state, ns = boundary

    def native(**kwargs):
        state.marker = marker
        return returned, 0

    ns["_load_checkpoint_megatron"] = native
    with pytest.raises(ValueError, match="Managed resume"):
        _load(ns, expected_iteration=0)


def test_strict_zero_cannot_reuse_a_previous_loaded_marker(boundary):
    _, state, ns = boundary
    state.marker = 0
    ns["_load_checkpoint_megatron"] = lambda **kwargs: (0, 0)
    with pytest.raises(ValueError, match="Managed resume"):
        _load(ns, expected_iteration=0)
    assert state.marker is None


@pytest.mark.parametrize(
    "api",
    [
        "get_loaded_iteration",
        "set_loaded_iteration",
        "get_load_checkpoint_path_by_args",
    ],
)
def test_strict_mode_requires_native_verification_apis(boundary, api):
    _, state, ns = boundary
    ns[api] = None
    with pytest.raises(ValueError, match="Managed resume"):
        _load(ns, expected_iteration=0)
    assert state.native_calls == state.hf_calls == 0


@pytest.mark.parametrize("selection", ["release", "iter_0000002"])
def test_strict_zero_rejects_a_different_selection_before_loading(boundary, selection):
    _, state, ns = boundary
    state.selected = state.selected.parent / selection
    with pytest.raises(ValueError, match="Managed resume"):
        _load(ns, expected_iteration=0)
    assert state.native_calls == state.hf_calls == 0


def test_strict_mode_rejects_hf_routing(boundary):
    args, state, ns = boundary
    (Path(args.load) / "latest_checkpointed_iteration.txt").unlink()
    (Path(args.load) / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="Managed resume"):
        _load(ns, expected_iteration=0)
    assert state.native_calls == state.hf_calls == 0


def test_strict_mode_rejects_finetuning_before_loading(boundary):
    args, state, ns = boundary
    args.finetune = True
    with pytest.raises(ValueError, match="Managed resume"):
        _load(ns, expected_iteration=0)
    assert state.native_calls == state.hf_calls == 0


def test_strict_mode_rejects_skip_load_before_loading(boundary):
    _, state, ns = boundary
    with pytest.raises(ValueError, match="Managed resume"):
        ns["load_checkpoint"](
            [NS(role="actor")], None, None, {}, True, expected_iteration=0
        )
    assert state.native_calls == state.hf_calls == 0


@pytest.mark.parametrize("mutation", ["finetune", "release", "other_root"])
def test_strict_zero_rejects_fallback_or_changed_selection_after_loading(
    boundary, mutation
):
    args, state, ns = boundary
    original = ns["_load_checkpoint_megatron"]

    def native(**kwargs):
        result = original(**kwargs)
        if mutation == "finetune":
            args.finetune = True
        elif mutation == "release":
            state.selected = state.selected.parent / "release"
        else:
            state.selected = state.selected.parent / "other" / state.selected.name
        return result

    ns["_load_checkpoint_megatron"] = native
    with pytest.raises(ValueError, match="Managed resume"):
        _load(ns, expected_iteration=0)
    assert state.native_calls == 1


@pytest.mark.parametrize("native", [False, True])
def test_default_call_does_not_consume_global_expected_or_require_new_apis(
    boundary, native
):
    args, state, ns = boundary
    if not native:
        (Path(args.load) / "latest_checkpointed_iteration.txt").unlink()
        (Path(args.load) / "config.json").write_text("{}")
    for api in (
        "get_loaded_iteration",
        "set_loaded_iteration",
        "get_load_checkpoint_path_by_args",
    ):
        ns[api] = None
    assert _load(ns) == (0, 0)
    assert state.native_calls == int(native) and state.hf_calls == int(not native)


@pytest.mark.parametrize(
    "role,use_critic,warmup,expected,forwarded",
    [
        ("actor", False, 0, 0, 0),
        ("actor", False, 0, 2, 2),
        ("critic", True, 5, 0, 0),
        ("actor", True, 5, 0, None),
        ("actor", True, 5, 4, None),
        ("actor", True, 5, 5, 5),
        ("actor", True, 5, 6, 6),
        ("ref", False, 0, 0, None),
        ("teacher", False, 0, 0, None),
        ("actor", False, 0, None, None),
    ],
)
def test_initialization_only_opts_in_required_training_roles(
    role, use_critic, warmup, expected, forwarded
):
    model = NS()
    args = NS(
        expected_checkpoint_iteration=expected,
        use_critic=use_critic,
        num_critic_only_steps=warmup,
    )
    calls = []

    def load(*a, **kwargs):
        calls.append(kwargs)
        return 0, 0

    ns = dict(
        torch=NS(version=NS(hip=False)),
        setup_model_and_optimizer=lambda *a: ([model], None, None),
        _critic_output_layer_needs_reinit=lambda *a: False,
        clear_memory=lambda: None,
        load_checkpoint=load,
    )
    _functions(MODEL, {"initialize_model_and_optimizer"}, ns)
    ns["initialize_model_and_optimizer"](args, role)
    assert calls[0].get("expected_iteration") == forwarded
    assert model.role == role
