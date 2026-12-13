"""Update identities use production train/save bodies with CPU optimizer boundaries."""

from __future__ import annotations

import ast
import copy
import json
import logging
import math
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

from slime_plugins.stackplanner.audit import AuditError, audit_run

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "slime/slime/backends/megatron_utils/model.py"
IDENTITY_KEYS = ("train/rollout_id", "train/step_in_rollout", "train/steps_in_rollout")


def _native_run(schedule, *, start=0, role="actor", successful=True, consumed=0):
    args = NS(
        overlap_grad_reduce=False,
        overlap_param_gather=False,
        reset_optimizer_states=False,
        manual_gc=False,
        enable_mtp_training=False,
        ci_test=False,
        ci_save_grad_norm=None,
        ci_load_grad_norm=None,
    )
    model = torch.nn.Linear(1, 1, bias=False)
    model.weight.data.fill_(1.0)
    model.role = role
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    optimizer.scale_loss = lambda value: value
    scheduler = NS(num_steps=consumed, get_lr=lambda group: group["lr"])
    records = []

    def cpu_step(
        args, rollout, step, iterators, models, opt, sched, nmb, gbs, **kwargs
    ):
        opt.zero_grad()
        loss = model.weight.square().sum()
        loss.backward()
        grad_norm = float(model.weight.grad.norm())
        if successful:
            opt.step()
            sched.num_steps += gbs
        return {"loss": loss.detach()}, grad_norm, successful

    namespace = dict(
        get_args=lambda: args,
        DDP=type("DDPBoundary", (), {}),
        get_model_config=lambda model: NS(),
        finalize_model_grads=lambda *args: None,
        should_disable_forward_pre_hook=lambda args: False,
        tqdm=lambda **kwargs: NS(close=lambda: None),
        _disable_tqdm_for_non_main_rank=lambda: False,
        train_one_step=cpu_step,
        torch=torch,
        math=math,
        logging_utils=NS(
            log=lambda args, row, **kwargs: records.append({"metrics": row})
        ),
        logger=logging.getLogger(__name__),
        mpu=NS(
            get_data_parallel_rank=lambda **kwargs: 0,
            get_tensor_model_parallel_rank=lambda: 0,
            get_pipeline_model_parallel_rank=lambda: 0,
            get_pipeline_model_parallel_world_size=lambda: 1,
        ),
    )
    nodes = [
        node
        for node in ast.parse(MODEL.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name in {"train", "save"}
    ]
    assert len(nodes) == 2
    # Preserve both production function bodies; only defer external type annotations.
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            *nodes,
        ],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(MODEL), "exec"), namespace)
    for rollout, steps in enumerate(schedule, start):
        namespace["train"](
            rollout,
            [model],
            optimizer,
            scheduler,
            [NS(reset=lambda: None)],
            [1] * steps,
            [8] * steps,
        )
    return NS(
        records=records,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        namespace=namespace,
        iteration=start + len(schedule) - 1,
    )


def _persist(
    tmp_path, runtime, records=None, *, expected=None, iteration=None, samples=None
):
    records = runtime.records if records is None else records
    iteration = runtime.iteration if iteration is None else iteration
    (tmp_path / "metrics").mkdir()
    (tmp_path / "metrics/metrics.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in records)
    )
    (tmp_path / "resolved_config.yaml").write_text(
        json.dumps({"train_steps": expected or len(runtime.records)})
    )

    def save_checkpoint(saved_iteration, *args, **kwargs):
        directory = tmp_path / "checkpoints" / f"iter_{saved_iteration:07d}"
        directory.mkdir(parents=True)
        (directory.parent / "latest_checkpointed_iteration.txt").write_text(
            str(saved_iteration)
        )
        torch.save(
            dict(
                iteration=saved_iteration,
                optimizer=runtime.optimizer.state_dict(),
                opt_param_scheduler=dict(
                    num_steps=runtime.scheduler.num_steps
                    if samples is None
                    else samples
                ),
            ),
            directory / "common.pt",
        )

    runtime.namespace["save_checkpoint"] = save_checkpoint
    runtime.namespace["save"](
        iteration, [runtime.model], runtime.optimizer, runtime.scheduler
    )
    return tmp_path


def _row(rollout, step=0, steps=1, *, batch=8):
    return {
        "metrics": dict(zip(IDENTITY_KEYS, (rollout, step, steps)))
        | {
            "train/step": rollout * steps + step,
            "train/optimizer_update_successful": 1,
            "train/global_batch_size": batch,
        }
    }


@pytest.mark.parametrize(
    "start,schedule,consumed",
    [
        (0, [1, 1, 1], 0),
        (2, [1], 16),
        (0, [2, 2], 0),
        (2, [2], 32),
        (0, [2, 1], 0),
        (0, [1, 2], 0),
        (0, [2, 3, 1], 0),
    ],
)
def test_native_identity_audits_actual_rollout_updates(
    tmp_path, start, schedule, consumed
):
    runtime = _native_run(schedule, start=start, consumed=consumed)
    expected = [
        (rollout, step, steps)
        for rollout, steps in enumerate(schedule, start)
        for step in range(steps)
    ]
    assert [
        tuple(row["metrics"][key] for key in IDENTITY_KEYS) for row in runtime.records
    ] == expected
    assert [row["metrics"]["train/step"] for row in runtime.records] == [
        r * n + s for r, s, n in expected
    ]
    report = audit_run(_persist(tmp_path, runtime))
    assert report["successful_optimizer_updates"] == sum(schedule)
    assert report["checkpoint"]["iteration"] == runtime.iteration
    assert report["completion_verified"] and report["deduplicated_metric_records"] == 0
    assert float(runtime.model.weight.detach().item()) == pytest.approx(
        0.8 ** sum(schedule)
    )


@pytest.mark.parametrize("role", ["actor", "critic"])
def test_native_identity_and_success_metrics_are_scoped_by_role(role):
    runtime = _native_run([2], role=role)
    metrics = runtime.records[0]["metrics"]
    tag = "" if role == "actor" else "critic-"
    assert metrics[f"train/{tag}optimizer_update_successful"] == 1
    assert tuple(
        metrics[f"train/{tag}{key}"]
        for key in ("rollout_id", "step_in_rollout", "steps_in_rollout")
    ) == (0, 0, 2)
    if role == "critic":
        assert "train/optimizer_update_successful" not in metrics
        assert not set(IDENTITY_KEYS) & metrics.keys()
    assert metrics[f"train/{tag}loss"] == 1.0
    assert metrics[f"train/{tag}grad_norm"] == 2.0


def test_audit_counts_distinct_updates_with_repeated_legacy_step(tmp_path):
    runtime = _native_run([2, 1])
    records = [_row(0, 0, 2), _row(0, 1, 2), _row(1)]
    assert [row["metrics"]["train/step"] for row in records] == [0, 1, 1]
    report = audit_run(_persist(tmp_path, runtime, records))
    assert report["successful_optimizer_updates"] == 3
    assert report["deduplicated_metric_records"] == 0
    with pytest.raises(AuditError, match="exactly 2"):
        audit_run(tmp_path, expected_updates=2)


def test_duplicate_native_identity_counts_samples_once(tmp_path):
    runtime = _native_run([2])
    records = [_row(0, 0, 2), _row(0, 1, 2), _row(0, 1, 2)]
    report = audit_run(_persist(tmp_path, runtime, records))
    assert report["successful_optimizer_updates"] == 2
    assert report["deduplicated_metric_records"] == 1


@pytest.mark.parametrize("legacy_first", [False, True])
def test_legacy_and_native_single_step_history_remains_compatible(
    tmp_path, legacy_first
):
    runtime = _native_run([1, 1, 1])
    records = [_row(0), _row(1), _row(2), _row(1)]
    target = records[1 if legacy_first else 3]["metrics"]
    for key in IDENTITY_KEYS:
        target.pop(key)
    report = audit_run(_persist(tmp_path, runtime, records))
    assert report["successful_optimizer_updates"] == 3
    assert report["deduplicated_metric_records"] == 1


@pytest.mark.parametrize("legacy_first", [False, True])
def test_mixed_legacy_and_native_multistep_history_is_ambiguous(tmp_path, legacy_first):
    runtime = _native_run([2, 1])
    records = [_row(0, 0, 2), _row(0, 1, 2), _row(1)]
    for key in IDENTITY_KEYS:
        records[2 if legacy_first else 0]["metrics"].pop(key)
    if legacy_first:
        records.reverse()
    with pytest.raises(AuditError, match="ambiguous"):
        audit_run(_persist(tmp_path, runtime, records))


@pytest.mark.parametrize(
    "changes",
    [
        {"train/rollout_id": None},
        {"train/rollout_id": True},
        {"train/rollout_id": -1},
        {"train/rollout_id": "0"},
        {"train/rollout_id": 0.0},
        {"train/step_in_rollout": True},
        {"train/step_in_rollout": -1},
        {"train/step_in_rollout": "0"},
        {"train/step_in_rollout": 0.0},
        {"train/steps_in_rollout": True},
        {"train/steps_in_rollout": 0},
        {"train/steps_in_rollout": "1"},
        {"train/steps_in_rollout": 1.0},
        {"train/step_in_rollout": 1, "train/steps_in_rollout": 1},
    ],
)
def test_invalid_native_identity_is_rejected(tmp_path, changes):
    runtime = _native_run([1])
    record = _row(0)
    record["metrics"].update(changes)
    with pytest.raises(AuditError, match="identity"):
        audit_run(_persist(tmp_path, runtime, [record]))


@pytest.mark.parametrize("missing", IDENTITY_KEYS)
def test_partial_native_identity_is_not_treated_as_legacy(tmp_path, missing):
    runtime = _native_run([1])
    record = _row(0)
    record["metrics"].pop(missing)
    with pytest.raises(AuditError, match="identity"):
        audit_run(_persist(tmp_path, runtime, [record]))


@pytest.mark.parametrize("conflict", ["batch_size", "steps_in_rollout", "rollout_size"])
def test_same_identity_or_rollout_with_conflicting_metadata_is_rejected(
    tmp_path, conflict
):
    runtime = _native_run([2])
    records = [_row(0, 0, 2), _row(0, 1, 2)]
    duplicate = copy.deepcopy(records[1])
    if conflict == "batch_size":
        duplicate["metrics"]["train/global_batch_size"] = 4
    else:
        duplicate["metrics"]["train/steps_in_rollout"] = 3
        if conflict == "rollout_size":
            duplicate["metrics"]["train/step_in_rollout"] = 2
    records.append(duplicate)
    with pytest.raises(AuditError, match="conflicting"):
        audit_run(_persist(tmp_path, runtime, records))


def test_native_sample_counts_cover_every_distinct_identity(tmp_path):
    runtime = _native_run([2, 1])
    records = [_row(0, 0, 2), _row(0, 1, 2), _row(1)]
    with pytest.raises(AuditError, match="scheduler"):
        audit_run(_persist(tmp_path, runtime, records, samples=16))


def test_native_checkpoint_matches_rollout_not_metric_axis(tmp_path):
    runtime = _native_run([2, 2])
    records = [_row(0, 0, 2), _row(0, 1, 2), _row(1, 0, 2), _row(1, 1, 2)]
    with pytest.raises(AuditError, match="checkpoint iteration"):
        audit_run(_persist(tmp_path, runtime, records, iteration=3))


@pytest.mark.parametrize("legacy_critic", [False, True])
def test_critic_success_cannot_complete_failed_actor_update(tmp_path, legacy_critic):
    actor = _native_run([1], successful=False)
    critic = _native_run([1], role="critic")
    records = actor.records + critic.records
    if legacy_critic:
        row = records[1]["metrics"]
        row["train/optimizer_update_successful"] = 1
        for key in list(row):
            if key.startswith("train/critic-") and key != "train/critic-grad_norm":
                row.pop(key)
    with pytest.raises(AuditError, match="found 0"):
        audit_run(_persist(tmp_path, actor, records, expected=1))


@pytest.mark.parametrize(
    "records",
    [
        [_row(0), _row(1, 0, 2), _row(2)],
        [_row(0), _row(2, 0, 2), _row(2, 1, 2)],
    ],
)
def test_audit_rejects_gaps_even_when_count_and_last_rollout_match(tmp_path, records):
    with pytest.raises(AuditError, match="missing rollout"):
        audit_run(_persist(tmp_path, _native_run([1, 1, 1]), records))


@pytest.mark.parametrize("prior,saved", [(8, 32), (8, 31), (0, 24)])
def test_resume_checks_first_rollout_and_scheduler_progress(tmp_path, prior, saved):
    runtime = _native_run([2, 1], start=1, consumed=prior)
    run = _persist(tmp_path, runtime, samples=saved)
    source = run / "checkpoints/start/source.json"
    source.parent.mkdir()
    source.write_text(json.dumps({"start_rollout_id": 0}))
    with pytest.raises(AuditError, match="launch boundary"):
        audit_run(run)
    source.write_text(json.dumps({"start_rollout_id": 1}))
    if saved == 32:
        assert audit_run(run)["completion_verified"]
    else:
        with pytest.raises(AuditError, match="scheduler"):
            audit_run(run)
