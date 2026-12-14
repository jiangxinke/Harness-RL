"""Training pass rates count explicit episodes before DP partitions are made."""

import ast
import copy
import logging
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from slime.rollout.reward_normalization import (
    excluded_from_actor_loss,
    post_process_rewards,
)
from slime.rollout.sample_metrics import project_eval_rewards
from slime.utils.dp_schedule import build_dp_schedule
from slime.utils.metric_utils import compute_pass_rate
from slime.utils.misc import Box
from slime.utils.types import Sample

ROOT = Path(__file__).resolve().parents[1]


def functions(path, names, namespace):
    nodes = [
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    assert len(nodes) == len(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


@pytest.fixture
def native():
    source = ROOT / "slime/slime/ray/rollout.py"
    tree = ast.parse(source.read_text())
    definition = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "RolloutManager"
    )
    names = {
        "_post_process_rewards",
        "_convert_samples_to_train_data",
        "_split_train_data_by_dp",
    }
    definition.body = [
        node
        for node in definition.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    assert len(definition.body) == len(names)
    definition.bases = []
    definition.decorator_list = []
    helpers = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"_cpu_tensor", "_tensorize_rollout_data_for_training"}
        or isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "_ROLLOUT_DATA_TENSOR_DTYPES"
            for target in node.targets
        )
    ]
    ns = dict(
        Sample=Sample,
        torch=torch,
        np=np,
        Any=object,
        build_dp_schedule=build_dp_schedule,
        excluded_from_actor_loss=excluded_from_actor_loss,
        post_process_rewards=post_process_rewards,
        project_eval_rewards=project_eval_rewards,
        get_source=lambda sample: "fixture",
        Box=Box,
        ray=SimpleNamespace(put=copy.deepcopy),
    )
    exec(
        compile(
            ast.fix_missing_locations(
                ast.Module(body=helpers + [definition], type_ignores=[])
            ),
            str(source),
            "exec",
        ),
        ns,
    )
    manager = ns["RolloutManager"]()
    manager.args = Namespace(
        reward_key=None,
        advantage_estimator="grpo",
        rewards_normalization=False,
        rollout_top_p=1.0,
        log_passrate=True,
        n_samples_per_prompt=8,
        rollout_batch_size=1,
        global_batch_size=8,
        micro_batch_size=1,
        use_dynamic_batch_size=True,
        max_tokens_per_gpu=3,
        balance_data=False,
        balance_by_flops=False,
        pad_dp_microbatches=True,
        ci_test=False,
        log_multi_turn=False,
        log_correct_samples=False,
    )
    manager.custom_train_sample_transform_func = None
    manager.custom_convert_samples_to_train_data_func = None
    manager.custom_reward_post_process_func = None
    manager.train_parallel_config = dict(
        dp_size=2, cp_size=1, vpp_size=1, microbatch_group_size_per_vp_stage=1
    )
    captures = []
    mpu = SimpleNamespace(
        tp_rank=0,
        last_stage=True,
        get_tensor_model_parallel_rank=lambda: mpu.tp_rank,
        is_pipeline_last_stage=lambda: mpu.last_stage,
        get_context_parallel_world_size=lambda: 1,
        get_data_parallel_world_size=lambda **kwargs: 2,
    )
    logs = dict(
        Namespace=Namespace,
        RolloutBatch=dict,
        torch=torch,
        np=np,
        mpu=mpu,
        compute_pass_rate=compute_pass_rate,
        logger=logging.getLogger(__name__),
        gather_log_data=lambda name, args, rollout, metrics: captures.append(
            (name, copy.deepcopy(metrics))
        ),
    )
    functions(
        ROOT / "slime/slime/backends/megatron_utils/data.py",
        {"log_passrate", "log_rollout_data"},
        logs,
    )
    process = functions(
        ROOT / "slime/slime/utils/data.py",
        {"process_rollout_data"},
        {"ray": SimpleNamespace(get=lambda value: value), "Timer": SimpleNamespace},
    )["process_rollout_data"]
    return SimpleNamespace(manager=manager, captures=captures, process=process, **logs)


def rows(*, count=17, groups=1):
    result = []
    for group in range(groups):
        for episode, segments in enumerate([count - 14] + [2] * 7):
            for _ in range(segments):
                result.append(
                    Sample(
                        group_index=group,
                        rollout_id=group * 8 + episode,
                        index=len(result),
                        tokens=[1, 2, 3],
                        response_length=2,
                        loss_mask=[1, 1],
                        reward=float(episode < (2 if group == 0 else 0)),
                        status=Sample.Status.COMPLETED,
                    )
                )
    return result


def converted_log(native, samples):
    manager = native.manager
    converted = manager._convert_samples_to_train_data(samples)
    native.log_passrate(0, manager.args, converted)
    return converted, native.captures[-1][1]


@pytest.mark.parametrize("count", [17, 18])
def test_unequal_segment_fanout_counts_eight_episodes(native, count):
    samples = rows(count=count)
    raw = [sample.reward for sample in samples]
    converted, metrics = converted_log(native, samples)
    assert len(raw) == count
    assert converted["raw_reward"] == raw
    assert converted["passrate_rewards"] == [1, 1, 0, 0, 0, 0, 0, 0]
    assert metrics == compute_pass_rate([1, 1, 0, 0, 0, 0, 0, 0], 8, 1)
    assert metrics["pass@1"] == 0.25


def test_duplicate_segments_cannot_change_episode_weight(native):
    samples = rows()
    _, expected = converted_log(native, samples)
    samples.extend(copy.deepcopy(samples[:1]) * 13)
    converted, actual = converted_log(native, samples)
    assert len(converted["raw_reward"]) == 30
    assert len(converted["passrate_rewards"]) == 8
    assert actual == expected


def test_multiple_explicit_prompts_and_reordered_siblings(native):
    native.manager.args.rollout_batch_size = 2
    samples = rows(groups=2)
    _, expected = converted_log(native, samples)
    # Interleave the prompt groups and reverse sibling encounter order.
    samples = samples[1::2][::-1] + samples[::2][::-1]
    converted, actual = converted_log(native, samples)
    assert len(converted["passrate_rewards"]) == 16
    assert actual == expected
    assert actual["pass@1"] == 0.125
    assert actual["pass@8"] == 0.5


def test_prompt_local_episode_ids_keep_separate_loss_denominators_and_steps(native):
    manager = native.manager
    manager.args.rollout_batch_size = 2
    manager.args.rewards_normalization = True
    manager.args.grpo_std_normalization = False
    samples = rows(groups=2)
    for sample in samples:
        # Every prompt numbers its own episodes from zero. Each episode has
        # several segments, with a different number of trained tokens per prompt.
        sample.rollout_id %= 8
        if sample.group_index:
            sample.loss_mask = [0, 1]
    original = [sample.rollout_id for sample in samples]
    converted = manager._convert_samples_to_train_data(samples)
    assert [sample.rollout_id for sample in samples] == original
    assert len(set(converted["rollout_ids"])) == 16
    assert converted["rollout_ids"][:17] == original[:17]
    assert converted["rollout_mask_sums"] == [6] * 3 + [4] * 14 + [3] * 3 + [2] * 14
    assert converted["rewards"] == [0.75] * 5 + [-0.25] * 12 + [0.0] * 17
    refs = manager._split_train_data_by_dp(converted)
    local = [native.process(manager.args, refs, rank, 2) for rank in range(2)]
    assert all(rank["global_batch_sizes"] == [8, 8] for rank in local)
    assert sorted(index for rank in local for index in rank["partition"]) == list(range(len(samples)))


@pytest.mark.parametrize("reverse", [False, True])
def test_interleaved_retained_segments_keep_prompt_and_mask_ownership(native, reverse):
    manager = native.manager
    manager.args.log_passrate = False
    samples = rows()[:8]
    identities = [(9, 0), (2, 0), (2, None), (4, 1), (9, 0), (2, 0), (2, None), (2, 0)]
    for sample, (group, episode) in zip(samples, identities, strict=True):
        sample.group_index, sample.rollout_id = group, episode
    samples[1].metadata = {"infrastructure_failure": {"kind": "fixture"}}
    samples[5].remove_sample = True
    samples[7].loss_mask = [0, 1]
    converted = manager._convert_samples_to_train_data(samples[::-1] if reverse else samples)
    direction = -1 if reverse else 1
    ids = converted["rollout_ids"][::direction]
    assert ids[0] == ids[4] and ids[1] == ids[5] == ids[7]
    assert len(set(ids)) == 5 and ids[3] == 1
    assert converted["rollout_mask_sums"][::direction] == [4, 1, 2, 2, 4, 1, 2, 1]
    assert [(s.group_index, s.rollout_id) for s in samples] == identities


def test_zero_mask_failed_and_removed_outcomes_remain_in_denominator(native):
    samples = rows()
    for sample in samples:
        if sample.rollout_id >= 2:
            sample.loss_mask = [0, 0]
            sample.remove_sample = True
            sample.metadata = {"infrastructure_failure": {"kind": "fixture"}}
    converted, metrics = converted_log(native, samples)
    assert metrics["pass@1"] == 0.25
    assert len(converted["passrate_rewards"]) == 8
    assert all(
        mask == [0, 0]
        for sample, mask in zip(samples, converted["loss_masks"], strict=True)
        if sample.rollout_id >= 2
    )


def test_projection_uses_final_raw_reward_override(native):
    samples = rows()
    for sample in samples:
        sample.metadata = {"raw_reward": float(sample.rollout_id == 7)}
    converted, metrics = converted_log(native, samples)
    assert converted["raw_reward"] == [
        sample.metadata["raw_reward"] for sample in samples
    ]
    assert converted["passrate_rewards"] == [0, 0, 0, 0, 0, 0, 0, 1]
    assert metrics["pass@1"] == 0.125
    assert converted["rewards"] == [sample.reward for sample in samples]


@pytest.mark.parametrize(
    "relation", ["mixed_group", "no_group", "mixed_episode", "no_identity"]
)
def test_unknown_segment_relations_are_rejected_instead_of_guessed(native, relation):
    samples = rows()
    if relation == "mixed_group":
        samples[0].group_index = None
    elif relation == "no_group":
        for sample in samples:
            sample.group_index = None
    elif relation == "mixed_episode":
        samples[0].rollout_id = None
    else:
        for sample in samples:
            sample.group_index = sample.rollout_id = None
    with pytest.raises(ValueError, match="pass rate"):
        native.manager._convert_samples_to_train_data(samples)
    assert not native.captures


@pytest.mark.parametrize(
    "change", ["missing_episode", "wrong_group_count", "inconsistent_reward"]
)
def test_incomplete_or_conflicting_groups_fail_before_logging(native, change):
    samples = rows()
    if change == "missing_episode":
        samples = [sample for sample in samples if sample.rollout_id != 7]
    elif change == "wrong_group_count":
        native.manager.args.rollout_batch_size = 2
    else:
        samples[1].reward = 0
    with pytest.raises(ValueError, match="pass rate|inconsistent episode rewards"):
        native.manager._convert_samples_to_train_data(samples)
    assert not native.captures


@pytest.mark.parametrize("explicit_groups", [False, True])
def test_ordinary_single_sample_path_preserves_legacy_results(native, explicit_groups):
    native.manager.args.n_samples_per_prompt = 2
    native.manager.args.rollout_batch_size = 2
    samples = [
        Sample(
            index=i,
            group_index=i // 2 if explicit_groups else None,
            tokens=[1, 2],
            response_length=1,
            reward=reward,
        )
        for i, reward in enumerate([1, 0, 0, 0])
    ]
    converted, metrics = converted_log(native, samples)
    assert converted["raw_reward"] == converted["passrate_rewards"] == [1, 0, 0, 0]
    assert metrics == compute_pass_rate([1, 0, 0, 0], 2, 2)


def test_disabled_diagnostic_does_not_add_projection_or_new_validation(native):
    native.manager.args.log_passrate = False
    samples = rows()
    samples[0].group_index = None
    converted = native.manager._convert_samples_to_train_data(samples)
    assert "passrate_rewards" not in converted
    assert converted["raw_reward"] == [sample.reward for sample in samples]


def test_group_size_one_preserves_empty_passrate_contract(native):
    native.manager.args.n_samples_per_prompt = 1
    converted, metrics = converted_log(native, [rows()[0]])
    assert "passrate_rewards" not in converted
    assert metrics == {}


def test_global_projection_survives_real_uneven_dp_packaging_and_cp_mean(native):
    manager = native.manager
    samples = rows()
    converted = manager._convert_samples_to_train_data(samples)
    refs = manager._split_train_data_by_dp(converted)
    local_rows = [native.process(manager.args, refs, rank, 2) for rank in range(2)]
    assert sorted(len(local["partition"]) for local in local_rows) == [8, 9]
    assert sorted(
        index for local in local_rows for index in local["partition"]
    ) == list(range(17))
    gathered = []
    for _cp_rank in range(2):
        for local in local_rows:
            assert local["raw_reward"] == converted["raw_reward"]
            assert local["passrate_rewards"] == converted["passrate_rewards"]
            assert local["rewards"] == [
                converted["rewards"][i] for i in local["partition"]
            ]
            native.log_passrate(0, manager.args, local)
            gathered.append(native.captures[-1][1])
    reduced = functions(
        ROOT / "slime/slime/backends/megatron_utils/cp_utils.py",
        {"gather_and_reduce_log_dict"},
        {
            "dist": SimpleNamespace(
                get_rank=lambda: 0,
                gather_object=lambda local, out, **kw: out.__setitem__(
                    slice(None), gathered
                ),
            )
        },
    )["gather_and_reduce_log_dict"](
        gathered[0], dp_size=4, dp_src_rank=0, dp_group=None
    )
    assert reduced == compute_pass_rate([1, 1, 0, 0, 0, 0, 0, 0], 8, 1)


def test_projection_is_not_logged_as_segment_metric(native):
    manager = native.manager
    converted = manager._convert_samples_to_train_data(rows(count=18))
    converted["global_batch_sizes"] = [8]
    converted["total_lengths"] = [3] * 18
    native.log_rollout_data(0, manager.args, converted)
    assert [name for name, _ in native.captures] == ["rollout", "passrate"]
    assert "passrate_rewards" not in native.captures[0][1]
    assert native.captures[1][1]["pass@1"] == 0.25


@pytest.mark.parametrize(
    "tp,last,expected", [(0, True, 1), (1, True, 0), (0, False, 0)]
)
def test_existing_tp_pp_logging_gate_is_preserved(native, tp, last, expected):
    native.mpu.tp_rank = tp
    native.mpu.last_stage = last
    native.log_passrate(
        0, native.manager.args, {"raw_reward": [1, 1, 0, 0, 0, 0, 0, 0]}
    )
    assert len(native.captures) == expected


def test_legacy_custom_payload_keeps_strict_raw_reward_contract(native):
    native.log_passrate(
        0, native.manager.args, {"raw_reward": [1, 1, 0, 0, 0, 0, 0, 0]}
    )
    assert native.captures[-1][1] == compute_pass_rate([1, 1, 0, 0, 0, 0, 0, 0], 8, 1)
    with pytest.raises(AssertionError, match="len\\(flat_rewards\\)"):
        native.log_passrate(0, native.manager.args, {"raw_reward": [1] * 17})


def test_missing_episode_ids_never_merge_by_sample_index(native):
    native.manager.args.n_samples_per_prompt = 2
    samples = [
        Sample(index=0, group_index=0, tokens=[1, 2], response_length=1, reward=reward)
        for reward in [1, 0]
    ]
    converted, metrics = converted_log(native, samples)
    assert converted["passrate_rewards"] == [1, 0]
    assert metrics["pass@1"] == 0.5


def test_cpu_projection_does_not_read_tensor_scalars(native, monkeypatch):
    def no_scalar_reads(*args, **kwargs):
        raise AssertionError("Reward projection must not read device tensor scalars")

    monkeypatch.setattr(torch.Tensor, "item", no_scalar_reads)
    _, metrics = converted_log(native, rows())
    assert metrics["pass@1"] == 0.25
