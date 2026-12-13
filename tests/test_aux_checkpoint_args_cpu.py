"""Auxiliary checkpoint selection must not leak into later loads.

Run the production method body with an in-memory loader and backuper. This
isolates argument lifetime; it does not claim rollback of partially read weights.
"""
from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest


ACTOR = Path(__file__).resolve().parents[1] / "slime/slime/backends/megatron_utils/actor.py"
FIELDS = ("load", "no_load_optim", "no_load_rng", "finetune", "ckpt_step")


def _arguments(step=None):
    return SimpleNamespace(
        load="actor-checkpoint", no_load_optim=False, no_load_rng=False,
        finetune=False, ckpt_step=step, ref_ckpt_step=7, opd_teacher_ckpt_step=9,
    )


def _snapshot(args):
    return tuple(getattr(args, field) for field in FIELDS)


def _actor(args, loader, backup=None):
    tree = ast.parse(ACTOR.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef)
               and node.name == "MegatronTrainRayActor")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef)
                  and node.name == "load_other_checkpoint")
    namespace = {"load_checkpoint": loader}
    # Keep the actual function body, including its exception behavior.
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
                 str(ACTOR), "exec"), namespace)
    backups = []
    actor = SimpleNamespace(
        args=args, model=object(), weights_backuper=SimpleNamespace(
            backup=backup if backup is not None else backups.append),
        _active_model_tag="actor",
    )
    actor.load = namespace["load_other_checkpoint"].__get__(actor)
    return actor, backups


@pytest.mark.parametrize("tag,selected", [("ref", 7), ("teacher", 9)])
@pytest.mark.parametrize("original", [None, 0, 3])
def test_success_restores_actor_selection(tag, selected, original):
    args = _arguments(original)
    before = _snapshot(args)
    seen = []

    def loader(model, optimizer, scheduler, **kwargs):
        seen.append((_snapshot(args), kwargs))
        assert optimizer is scheduler is None
        return selected, 0

    actor, backups = _actor(args, loader)
    actor.load(tag, "aux-checkpoint")
    assert _snapshot(args) == before
    assert seen == [(("aux-checkpoint", True, True, True, selected), {
        "checkpointing_context": {}, "skip_load_to_model_and_opt": False,
    })]
    assert backups == [tag]
    assert actor._active_model_tag == tag


@pytest.mark.parametrize("tag", ["ref", "teacher"])
@pytest.mark.parametrize("original", [None, 0, 3])
@pytest.mark.parametrize("error_type", [RuntimeError, KeyboardInterrupt])
def test_failed_load_restores_arguments_without_publishing_backup(tag, original, error_type):
    args = _arguments(original)
    # Preserve pre-existing flags as well as the usual managed defaults.
    args.no_load_rng = args.finetune = True
    before = _snapshot(args)
    failure = error_type("synthetic loader failure")

    def loader(*unused, **kwargs):
        raise failure

    actor, backups = _actor(args, loader)
    with pytest.raises(error_type) as caught:
        actor.load(tag, "aux-checkpoint")
    assert caught.value is failure
    assert _snapshot(args) == before
    assert backups == []
    assert actor._active_model_tag == "actor"


@pytest.mark.parametrize("original", [None, 0, 3])
def test_reference_override_does_not_change_teacher_default(original):
    args = _arguments(original)
    args.opd_teacher_ckpt_step = None
    seen = []

    def loader(*unused, **kwargs):
        seen.append((args.load, args.ckpt_step))
        return 0, 0

    actor, backups = _actor(args, loader)
    actor.load("ref", "reference-checkpoint")
    actor.load("teacher", "teacher-checkpoint")
    assert seen == [("reference-checkpoint", 7), ("teacher-checkpoint", None)]
    assert _snapshot(args) == _snapshot(_arguments(original))
    assert backups == ["ref", "teacher"]


@pytest.mark.parametrize("tag,field", [("ref", "ref_ckpt_step"),
                                       ("teacher", "opd_teacher_ckpt_step")])
def test_unset_auxiliary_step_uses_its_own_latest_tracker(tag, field):
    args = _arguments(3)
    setattr(args, field, None)
    before = _snapshot(args)
    seen = []

    def loader(*unused, **kwargs):
        seen.append(args.ckpt_step)
        return 12, 0

    actor, backups = _actor(args, loader)
    actor.load(tag, "aux-checkpoint")
    assert seen == [None]
    assert _snapshot(args) == before
    assert backups == [tag]


def test_backup_failure_sees_restored_arguments_and_keeps_active_tag():
    args = _arguments()
    before = _snapshot(args)
    failure = RuntimeError("synthetic backup failure")

    def backup(tag):
        assert _snapshot(args) == before
        raise failure

    actor, _ = _actor(args, lambda *a, **kw: (7, 0), backup)
    with pytest.raises(RuntimeError) as caught:
        actor.load("ref", "reference-checkpoint")
    assert caught.value is failure
    assert _snapshot(args) == before
    assert actor._active_model_tag == "actor"
