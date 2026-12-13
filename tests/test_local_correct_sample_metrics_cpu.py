"""Correct-only diagnostics follow DP rows without changing global pass rates."""

import ast
import copy
import logging
from argparse import Namespace
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
NUM_GPUS = 0


def functions(path, names, namespace):
    nodes = [node for node in ast.parse(path.read_text()).body
             if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(nodes) == len(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


@pytest.fixture
def native():
    captures = []
    mpu = SimpleNamespace(
        cp_size=1,
        cp_rank=0,
        get_tensor_model_parallel_rank=lambda: 0,
        is_pipeline_last_stage=lambda: True,
        get_context_parallel_world_size=lambda: mpu.cp_size,
        get_context_parallel_rank=lambda: mpu.cp_rank,
        get_data_parallel_world_size=lambda **kwargs: 2,
    )
    cp = functions(
        ROOT / "slime/slime/backends/megatron_utils/cp_utils.py",
        {"get_sum_of_sample_mean", "rollout_log_metric_contribution",
         "get_logits_and_tokens_offset_with_cp", "slice_log_prob_with_cp"},
        dict(torch=torch, mpu=mpu, Callable=Callable),
    )
    from slime.utils.metric_utils import compute_pass_rate

    ns = dict(
        Namespace=Namespace, RolloutBatch=dict, torch=torch, np=np, mpu=mpu,
        get_sum_of_sample_mean=cp["get_sum_of_sample_mean"],
        rollout_log_metric_contribution=cp["rollout_log_metric_contribution"],
        compute_pass_rate=compute_pass_rate,
        gather_log_data=lambda name, args, rollout, metrics: captures.append((name, copy.deepcopy(metrics))),
        logger=logging.getLogger(__name__),
    )
    functions(
        ROOT / "slime/slime/backends/megatron_utils/data.py",
        {"log_rollout_data", "log_multi_turn_data", "log_passrate"}, ns,
    )
    timer = SimpleNamespace()
    process = functions(
        ROOT / "slime/slime/utils/data.py", {"process_rollout_data"},
        dict(ray=SimpleNamespace(get=lambda value: value), Timer=lambda: timer),
    )["process_rollout_data"]
    return SimpleNamespace(**ns, process=process, captures=captures, timer=timer,
                           slice_log_prob_with_cp=cp["slice_log_prob_with_cp"])


def args():
    return Namespace(ci_test=False, log_multi_turn=False, log_passrate=True,
                     log_correct_samples=True, rollout_max_response_len=8,
                     n_samples_per_prompt=2, rollout_batch_size=2)


def payload(partition, raw):
    response_lengths = [1, 2, 3, 4]
    return dict(
        partition=partition.copy(), raw_reward=raw.copy(), total_lengths=[2, 3, 4, 5],
        response_lengths=[response_lengths[i] for i in partition],
        tokens=[torch.arange(response_lengths[i] + 1) for i in partition],
        loss_masks=[torch.ones(response_lengths[i]) for i in partition],
        log_probs=[torch.full((response_lengths[i],), -(i + 1.0)) for i in partition],
        rewards=[0.0] * len(partition), global_batch_sizes=[4],
    )


@pytest.mark.parametrize("partition,raw,correct", [
    ([2, 0], [1, 0, 0, 0], [1]),
    ([0, 2], [0, 1, 0, 1], []),
    ([3, 1], [0, 1, 0, 0], [2]),
])
def test_actual_process_and_correct_metrics_use_partition(native, partition, raw, correct):
    data = payload(partition, raw)
    local = native.process(args(), [SimpleNamespace(inner=data)] * 2, 0, 2)
    before_masks = [mask.clone() for mask in local["loss_masks"]]
    before_rewards = local["rewards"].copy()
    native.log_rollout_data(0, args(), local)

    assert local["correct_response_lengths"] == correct
    assert local["raw_reward"] == raw
    assert local["rewards"] == before_rewards
    assert all(torch.equal(a, b) for a, b in zip(before_masks, local["loss_masks"], strict=True))
    assert native.timer.seq_lens == [2, 3, 4, 5]
    assert local["total_lengths"] == [i + 2 for i in partition]
    first = next(metrics for name, metrics in native.captures if name == "rollout")
    assert "partition" not in first
    passrate = next(metrics for name, metrics in native.captures if name == "passrate")
    assert passrate == native.compute_pass_rate(flat_rewards=raw, group_size=2, num_groups=2)
    expected_entropy = [float(partition[local["response_lengths"].index(length)] + 1) for length in correct]
    assert local["correct_entropy"] == expected_entropy


def test_global_passrate_unchanged_when_dp_rows_are_uneven(native):
    raw = [1, 0, 0, 1]
    results = []
    for partition in [[3], [2, 0, 1]]:
        local = native.process(args(), [SimpleNamespace(inner=payload(partition, raw))] * 2, 0, 2)
        native.log_rollout_data(0, args(), local)
        results.append(native.captures[-1][1])
    assert results[0] == results[1]
    assert results[0]["pass@1"] == 0.5


@pytest.mark.parametrize("rows", [1, 8, 64])
def test_mask_length_summary_avoids_per_row_scalar_reads(native, monkeypatch, rows):
    masks = [torch.tensor([1.0, 0.0, 1.0, float(i % 2)]) for i in range(rows)]
    original_item = torch.Tensor.item
    scalar_reads = []

    def item(tensor, *args, **kwargs):
        scalar_reads.append(tensor.numel())
        return original_item(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "item", item)
    native.log_multi_turn_data(0, args(), {"loss_masks": masks})
    observed = native.captures[-1][1]
    assert len(scalar_reads) == 7
    lengths = [2.0 + i % 2 for i in range(rows)]
    assert observed["wo_obs_response_length/response_length_mean"] == pytest.approx(sum(lengths) / rows)
    assert observed["wo_obs_response_length/response_length_min"] == min(lengths)
    assert observed["wo_obs_response_length/response_length_max"] == max(lengths)


def test_full_local_payload_without_partition_keeps_single_rank_contract(native):
    data = payload([0, 1, 2, 3], [1, 0, 0, 0])
    data.pop("partition")
    data["total_lengths"] = [2, 3, 4, 5]
    native.log_rollout_data(0, args(), data)
    assert data["correct_response_lengths"] == [1]


def test_correct_metrics_join_existing_rollout_emit(native):
    data = payload([2, 0], [1, 0, 1, 0])
    data["total_lengths"] = [4, 2]
    native.log_rollout_data(0, args(), data)
    assert [name for name, _ in native.captures] == ["rollout", "passrate"]
    emitted = native.captures[0][1]
    assert emitted["correct_response_lengths"] == (4, 2)
    assert emitted["correct_entropy"] == (4.0, 2)
    assert emitted["correct_entropy_available"] == (2, 2)
    assert data["correct_entropy"] == [2.0, 2.0]
    assert data["raw_reward"] == [1, 0, 1, 0]


@pytest.mark.parametrize("behavior_logprobs", [False, True])
def test_correct_metrics_without_recomputed_logprobs(native, behavior_logprobs):
    data = payload([2, 0], [1, 0, 1, 0])
    data["total_lengths"] = [4, 2]
    log_probs = data.pop("log_probs")
    if behavior_logprobs:
        data["rollout_log_probs"] = log_probs
    native.log_rollout_data(0, args(), data)
    emitted = native.captures[0][1]
    assert emitted["correct_response_lengths"] == (4, 2)
    assert emitted["correct_entropy"] == (0.0, 0)
    assert emitted["correct_entropy_available"] == (0, 2)
    assert "correct_entropy" not in data
    assert "log_probs" not in data


@pytest.mark.parametrize("cp_size", [1, 2])
@pytest.mark.parametrize("raw", [[1, 0, 1, 1], [1, 0, 1, 0], [0, 0, 0, 0]])
def test_correct_subset_reduces_over_uneven_dp_and_cp(native, cp_size, raw):
    gathered = []
    native.mpu.cp_size = cp_size
    for cp_rank in range(cp_size):
        native.mpu.cp_rank = cp_rank
        for partition in [[2, 0, 1], [3]]:
            data = payload(partition, raw)
            local = native.process(args(), [SimpleNamespace(inner=data)] * 2, 0, 2)
            if cp_size > 1:
                local["log_probs"] = [
                    native.slice_log_prob_with_cp(logprob, total, response)
                    for logprob, total, response in zip(local["log_probs"], local["total_lengths"],
                                                        local["response_lengths"], strict=True)
                ]
            native.log_rollout_data(0, args(), local)
            gathered.append(native.captures[-2][1])

    def gather_object(local, output, **kwargs):
        output[:] = gathered

    reduce = functions(
        ROOT / "slime/slime/backends/megatron_utils/cp_utils.py",
        {"gather_and_reduce_log_dict"},
        dict(dist=SimpleNamespace(get_rank=lambda: 0, gather_object=gather_object)),
    )["gather_and_reduce_log_dict"]
    result = reduce(gathered[0], dp_size=len(gathered), dp_src_rank=0, dp_group=None)
    correct = [i + 1 for i, reward in enumerate(raw) if reward == 1]
    expected = sum(correct) / len(correct) if correct else 0.0
    assert result["correct_response_lengths"] == pytest.approx(expected)
    assert result["correct_entropy"] == pytest.approx(expected)
    assert result["correct_entropy_available"] == (1.0 if correct else 0.0)
    assert result["correct_length/p25"] == pytest.approx(
        sum(length <= 2 for length in correct) / len(correct) if correct else 0.0
    )
