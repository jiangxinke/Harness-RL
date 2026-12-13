"""CPU contracts for native training batch observations; no model/collective claim."""

import ast
import copy
import importlib.util
import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SLIME = ROOT / "slime/slime"


def functions(relative, names, namespace):
    path = SLIME / relative
    tree = ast.parse(path.read_text())
    nodes = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    assert {node.name for node in nodes} == set(names)
    future = ast.parse("from __future__ import annotations").body
    exec(compile(ast.Module(body=future + nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


@pytest.fixture
def metrics():
    path = SLIME / "utils/local_metrics.py"
    spec = importlib.util.spec_from_file_location("slot_test_local_metrics", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def topology(dp=0, tp=0, cp=0, pp=0):
    return SimpleNamespace(
        get_data_parallel_rank=lambda **kwargs: dp,
        get_tensor_model_parallel_rank=lambda: tp,
        get_context_parallel_rank=lambda: cp,
        get_pipeline_model_parallel_rank=lambda: pp,
        get_tensor_model_parallel_world_size=lambda: 1,
        get_context_parallel_world_size=lambda: 1,
        is_pipeline_last_stage=lambda **kwargs: True,
        get_data_parallel_group=lambda **kwargs: None,
    )


def records(path):
    return [json.loads(line)["metrics"] for line in path.read_text().splitlines()] if path.exists() else []


class MetadataOnlyMask:
    def numel(self):
        return 7

    def item(self):
        raise AssertionError("observer read tensor values")

    def sum(self):
        raise AssertionError("observer reduced tensor values")


def observe(metrics, batch, state, **overrides):
    kwargs = dict(rollout_id=4, step_id=1, microbatch_ordinal=0, first_model_chunk=True,
                  schedule_plan=False, parallel_state=state)
    kwargs.update(overrides)
    metrics.record_train_batch_materialized(batch, **kwargs)


def test_observer_uses_only_metadata_and_allowlisted_fields(metrics, monkeypatch, tmp_path):
    path = tmp_path / "metrics.jsonl"
    monkeypatch.setenv("SLIME_METRICS_JSONL", str(path))
    batch = dict(total_lengths=[9, 5], response_lengths=[4, 3], loss_masks=[MetadataOnlyMask()],
                 metadata={"secret": "synthetic-private-payload"}, prompt="synthetic-private-prompt")
    before = copy.copy(batch)
    observe(metrics, batch, topology(dp=3))
    row, = records(path)
    assert row["train_batch/real_samples"] == 2
    assert row["train_batch/real_tokens"] == 14
    assert row["train_batch/real_response_tokens"] == 7
    assert row["train_batch/real_loss_mask_numel"] == 7
    assert row["train_batch/active_mask_tokens_known"] == 0
    assert row["train_batch/dp_rank"] == 3
    assert row["train_batch/real_slots"] == 1 and row["train_batch/padding_slots"] == 0
    assert "synthetic-private" not in path.read_text()
    assert all(isinstance(value, (str, int)) for value in row.values())
    assert batch == before


def test_disabled_observer_does_not_inspect_batch_or_topology(metrics, monkeypatch):
    monkeypatch.delenv("SLIME_METRICS_JSONL", raising=False)
    observe(metrics, None, None)


@pytest.mark.parametrize("ranks,first_chunk", [((1, 0, 0), True), ((0, 1, 0), True), ((0, 0, 1), True), ((0, 0, 0), False)])
def test_replica_and_other_chunk_observations_are_excluded(metrics, monkeypatch, tmp_path, ranks, first_chunk):
    path = tmp_path / "metrics.jsonl"
    monkeypatch.setenv("SLIME_METRICS_JSONL", str(path))
    observe(metrics, None, topology(tp=ranks[0], cp=ranks[1], pp=ranks[2]), first_model_chunk=first_chunk)
    assert not path.exists()


def test_padding_excludes_dummy_tokens_and_masks(metrics, monkeypatch, tmp_path):
    path = tmp_path / "metrics.jsonl"
    monkeypatch.setenv("SLIME_METRICS_JSONL", str(path))
    observe(metrics, {"dp_padding": True}, topology())
    row, = records(path)
    assert row["train_batch/padding_slots"] == 1
    assert row["train_batch/real_slots"] == 0
    assert all(row["train_batch/" + key] == 0 for key in (
        "real_samples", "real_tokens", "real_response_tokens", "real_loss_mask_numel"))


def test_unknown_role_is_not_copied_into_records(metrics, monkeypatch, tmp_path):
    path = tmp_path / "metrics.jsonl"
    monkeypatch.setenv("SLIME_METRICS_JSONL", str(path))
    observe(metrics, {"dp_padding": True}, topology(), role="synthetic-private-role")
    row, = records(path)
    assert row["train_batch/role"] == "other"
    assert "synthetic-private-role" not in path.read_text()


def test_metric_write_failure_preserves_workload(metrics, monkeypatch, tmp_path):
    monkeypatch.setenv("SLIME_METRICS_JSONL", str(tmp_path / "metrics.jsonl"))
    monkeypatch.setattr(metrics, "append_local_metrics", lambda *args: (_ for _ in ()).throw(OSError("synthetic")))
    observe(metrics, {"dp_padding": True}, topology())


def native_step(metrics, monkeypatch, path, *, enabled=True, plan=False, fail_forward=False, chunks=1, offset=0,
                role="actor", unwrapped_plan=False):
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
    if enabled:
        monkeypatch.setenv("SLIME_METRICS_JSONL", str(path))
    else:
        monkeypatch.delenv("SLIME_METRICS_JSONL", raising=False)
    state = topology(dp=1)
    data_ns = dict(torch=torch, F=torch.nn.functional, mpu=state, PackedSeqParams=SimpleNamespace,
                   slice_with_cp=lambda tensor, pad: tensor)
    functions("backends/megatron_utils/data.py", {"get_batch", "DataIterator"}, data_ns)
    data = dict(tokens=[torch.arange(5)], loss_masks=[torch.tensor([1, 0, 1])],
                total_lengths=[5], response_lengths=[3])
    iterators = [data_ns["DataIterator"](data, [[0]] * offset + [[0], []]) for _ in range(chunks)]
    for iterator in iterators:
        iterator.offset = offset

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.25))

        def zero_grad_buffer(self):
            pass

        def forward(self, input_ids, **kwargs):
            if fail_forward:
                raise RuntimeError("synthetic forward failure")
            return self.weight * input_ids.float()

        def build_schedule_plan(self, input_ids, **kwargs):
            return self.weight * input_ids.float()

    models = [Model() for _ in range(chunks)]
    models[0].role = role
    raw_optimizer = torch.optim.SGD([parameter for model in models for parameter in model.parameters()], lr=0.1)
    updates = []

    def update():
        norm = sum(float(model.weight.grad.abs()) for model in models)
        raw_optimizer.step()
        updates.append(norm)
        return True, norm, 0

    optimizer = SimpleNamespace(zero_grad=raw_optimizer.zero_grad, step=update)
    scheduler = SimpleNamespace(num_steps=0)

    def schedule_step(increment):
        scheduler.num_steps += increment

    scheduler.step = schedule_step
    args = SimpleNamespace(custom_megatron_before_train_step_hook_path=None, rollout_top_p=1.0,
                           data_pad_size_multiplier=1, allgather_cp=False,
                           custom_megatron_train_batch_hook_path=None, enable_mtp_training=False,
                           seq_length=8, micro_batch_size=1, decoder_seq_length=None,
                           check_for_nan_in_loss_and_grad=True, ci_test=False,
                           calculate_per_token_loss=False)
    seen = []

    def run_schedule(**kwargs):
        for model, iterator in zip(kwargs["model"], kwargs["data_iterator"], strict=True):
            for _ in range(kwargs["num_microbatches"]):
                inner_model = SimpleNamespace(build_schedule_plan=model.build_schedule_plan) if unwrapped_plan else model
                output, loss_fn = kwargs["forward_step_func"](iterator, inner_model, return_schedule_plan=plan)
                loss, _, _ = loss_fn(output)
                loss.backward()
                seen.append(float(output.detach().sum()))
        return []

    def simple_loss(args, batch, count, size, output):
        return output.sum() * int(not batch.get("dp_padding", False)), 1, {}

    namespace = dict(get_args=lambda: args, load_function=None, mpu=state, os=__import__("os"),
                     _with_rollout_top_p_token_keys=lambda args, keys: keys, get_batch=data_ns["get_batch"],
                     partial=partial, loss_function=simple_loss, get_forward_backward_func=lambda: run_schedule,
                     _wrap_forward_step_with_microbatch_pbar=lambda function, pbar: function,
                     reduce_train_step_metrics=lambda *args, **kwargs: {}, math=__import__("math"))
    if hasattr(metrics, "record_train_batch_materialized"):
        namespace["record_train_batch_materialized"] = metrics.record_train_batch_materialized
    functions("backends/megatron_utils/model.py", {"train_one_step"}, namespace)
    namespace["train_one_step"](args, 4, 1, iterators, models, optimizer, scheduler, 2, 1)
    return ([float(model.weight.detach()) for model in models], seen, updates, scheduler.num_steps)


def test_native_train_step_records_padding_without_changing_training(metrics, monkeypatch, tmp_path):
    enabled = native_step(metrics, monkeypatch, tmp_path / "enabled.jsonl")
    rows = records(tmp_path / "enabled.jsonl")
    assert [row["train_batch/padding_slots"] for row in rows] == [0, 1]
    assert [row["train_batch/microbatch_ordinal"] for row in rows] == [0, 1]
    assert [row["train_batch/real_samples"] for row in rows] == [1, 0]
    assert [row["train_batch/real_tokens"] for row in rows] == [5, 0]
    assert [row["train_batch/real_response_tokens"] for row in rows] == [3, 0]
    assert [row["train_batch/real_loss_mask_numel"] for row in rows] == [3, 0]
    disabled = native_step(metrics, monkeypatch, tmp_path / "disabled.jsonl", enabled=False)
    assert enabled == disabled
    assert not (tmp_path / "disabled.jsonl").exists()


def test_native_multiple_chunks_emit_only_first_iterator_with_step_local_ordinal(metrics, monkeypatch, tmp_path):
    path = tmp_path / "metrics.jsonl"
    native_step(metrics, monkeypatch, path, chunks=2, offset=3)
    assert [row["train_batch/microbatch_ordinal"] for row in records(path)] == [0, 1]
    assert all(row["train_batch/model_chunk"] == 0 for row in records(path))


def test_native_schedule_plan_events_do_not_claim_forward_completion(metrics, monkeypatch, tmp_path):
    path = tmp_path / "metrics.jsonl"
    native_step(metrics, monkeypatch, path, plan=True)
    assert [row["train_batch/event"] for row in records(path)] == ["plan_batch_materialized"] * 2


def test_unwrapped_critic_plan_keeps_outer_training_role(metrics, monkeypatch, tmp_path):
    path = tmp_path / "metrics.jsonl"
    native_step(metrics, monkeypatch, path, plan=True, role="critic", unwrapped_plan=True)
    rows = records(path)
    assert len(rows) == 2
    assert all(row["train_batch/event"] == "plan_batch_materialized" for row in rows)
    assert all(row["train_batch/role"] == "critic" for row in rows)


def test_materialization_is_recorded_even_if_model_forward_raises(metrics, monkeypatch, tmp_path):
    path = tmp_path / "metrics.jsonl"
    with pytest.raises(RuntimeError, match="synthetic forward failure"):
        native_step(metrics, monkeypatch, path, fail_forward=True)
    row, = records(path)
    assert row["train_batch/event"] == "batch_materialized"
    assert "train_batch/forward_completed" not in row
