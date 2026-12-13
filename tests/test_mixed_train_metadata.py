"""Execute production conversion and DP packaging bodies with CPU-only Ray transport doubles."""

import ast
import copy
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from slime.rollout.reward_normalization import excluded_from_actor_loss, post_process_rewards
from slime.utils import data as data_module
from slime.utils.dp_schedule import build_dp_schedule
from slime.utils.local_metrics import measure_phase
from slime.utils.misc import Box
from slime.utils.types import Sample

ROOT = Path(__file__).resolve().parents[1]
ROLLOUT = ROOT / "slime/slime/ray/rollout.py"


@pytest.fixture
def manager():
    tree = ast.parse(ROLLOUT.read_text())
    definition = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "RolloutManager")
    names = {
        "generate",
        "_save_debug_rollout_data",
        "_post_process_rewards",
        "_convert_samples_to_train_data",
        "_split_train_data_by_dp",
    }
    definition.body = [node for node in definition.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(definition.body) == len(names)
    definition.bases = []
    definition.decorator_list = []
    helpers = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"_cpu_tensor", "_tensorize_rollout_data_for_training"}
        or isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "_ROLLOUT_DATA_TENSOR_DTYPES" for target in node.targets)
    ]
    namespace = dict(
        Sample=Sample,
        torch=torch,
        np=np,
        time=time,
        measure_phase=measure_phase,
        Path=Path,
        Any=object,
        build_dp_schedule=build_dp_schedule,
        get_source=data_module.get_source,
        excluded_from_actor_loss=excluded_from_actor_loss,
        post_process_rewards=post_process_rewards,
        Box=Box,
        ray=SimpleNamespace(put=copy.deepcopy),
        set_current_rollout_id=lambda rollout_id: None,
        _log_rollout_data=lambda *args: None,
        logger=SimpleNamespace(info=lambda *args: None),
    )
    module = ast.fix_missing_locations(ast.Module(body=helpers + [definition], type_ignores=[]))
    exec(compile(module, str(ROLLOUT), "exec"), namespace)
    result = namespace["RolloutManager"]()
    result.args = SimpleNamespace(
        reward_key=None,
        advantage_estimator="grpo",
        rewards_normalization=False,
        rollout_top_p=1.0,
        global_batch_size=4,
        micro_batch_size=1,
        use_dynamic_batch_size=False,
        max_tokens_per_gpu=12,
        balance_data=False,
        balance_by_flops=False,
    )
    result.custom_train_sample_transform_func = None
    result.custom_convert_samples_to_train_data_func = None
    result.custom_reward_post_process_func = None
    return result


def sample(index, metadata):
    return Sample(
        index=index,
        rollout_id=index // 2,
        group_index=index // 4,
        tokens=list(range([5, 9, 3, 7, 12, 4, 8, 6][index])),
        response_length=2,
        reward=float(index),
        train_metadata=metadata,
        status=Sample.Status.COMPLETED,
    )


@pytest.mark.parametrize(
    "metadata",
    [
        [None, {"request_ids": [None, "fixture-rid"], "weight_versions": [None, "fixture-v7"]}, None],
        [None, {}, None],
        [{"existing": [None, "kept"]}, None, {}],
    ],
)
def test_conversion_preserves_mixed_metadata_order_and_unknown_entries(manager, metadata):
    samples = [sample(index, value) for index, value in enumerate(metadata)]
    original = copy.deepcopy(metadata)

    converted = manager._convert_samples_to_train_data(samples)

    assert converted["metadata"] == original
    assert all(value is samples[index].train_metadata for index, value in enumerate(converted["metadata"]))
    assert [row.train_metadata for row in samples] == original
    assert converted["sample_indices"] == list(range(len(samples)))
    assert converted["tokens"] == [row.tokens for row in samples]
    assert converted["rewards"] == converted["raw_reward"] == [row.reward for row in samples]
    assert converted["loss_masks"] == [[1, 1]] * len(samples)


def test_failure_metadata_alone_excludes_segment_from_loss_and_episode_denominator(manager):
    manager.args.rewards_normalization = True
    manager.args.grpo_std_normalization = False
    manager.args.n_samples_per_prompt = 2
    samples = [sample(index, None) for index in range(3)]
    samples[1].metadata = {"infrastructure_failure": {"kind": "timeout"}}
    assert not samples[1].remove_sample

    converted = manager._convert_samples_to_train_data(samples)

    assert converted["loss_masks"] == [[1, 1], [0, 0], [1, 1]]
    assert converted["rollout_mask_sums"] == [2, 2, 2]
    assert converted["rewards"] == [-1.0, 0.0, 1.0]
    assert converted["raw_reward"] == [0.0, 1.0, 2.0]


def test_r3_missing_first_sample_cannot_discard_other_routes(manager):
    manager.args.use_rollout_routing_replay = True
    samples = [sample(i, None) for i in range(2)]
    samples[1].rollout_routed_experts = torch.ones((8, 1, 2), dtype=torch.int32)
    with pytest.raises(ValueError, match="routed_experts"):
        manager._convert_samples_to_train_data(samples)
    samples[0].remove_sample = True
    data = manager._convert_samples_to_train_data(samples)
    assert data["loss_masks"][0] == [0, 0]
    assert data["rollout_routed_experts"][0].shape == (4, 1, 2)
    assert data["rollout_routed_experts"][1] is samples[1].rollout_routed_experts


def test_all_unknown_metadata_retains_omitted_field_behavior(manager):
    converted = manager._convert_samples_to_train_data([sample(index, None) for index in range(4)])
    assert "metadata" not in converted


@pytest.mark.parametrize("dp_size", [1, 2, 4])
@pytest.mark.parametrize("dynamic", [False, True])
def test_actual_dp_partition_preserves_every_sample_metadata_and_token_annotation(
    manager, monkeypatch, dp_size, dynamic
):
    metadata = [
        None
        if index % 2 == 0
        else {
            "microbatch_group": "observed",
            "request_ids": [None, f"fixture-rid-{index}"],
            "weight_versions": [None, f"fixture-v-{index}"],
        }
        for index in range(8)
    ]
    samples = [sample(index, value) for index, value in enumerate(metadata)]
    manager.args.use_dynamic_batch_size = dynamic
    manager.train_parallel_config = dict(
        dp_size=dp_size,
        cp_size=1,
        vpp_size=1,
        microbatch_group_size_per_vp_stage=1,
    )
    monkeypatch.setattr(data_module.ray, "get", lambda value: value)
    seen = {}

    converted = manager._convert_samples_to_train_data(samples)
    references = manager._split_train_data_by_dp(converted)

    assert len(references) == dp_size
    for rank, reference in enumerate(references):
        payload = reference.inner
        partition = payload["partition"].copy()
        assert payload["metadata"] == [metadata[index] for index in partition]
        assert payload["sample_indices"] == partition
        for microbatch in payload["micro_batch_indices"]:
            keys = {
                payload["metadata"][i].get("microbatch_group") if payload["metadata"][i] is not None else None
                for i in microbatch
            }
            assert len(keys) == 1
        received = data_module.process_rollout_data(manager.args, references, rank, dp_size)
        for position, index in enumerate(received["sample_indices"]):
            assert index not in seen
            seen[index] = received["metadata"][position]
            assert received["tokens"][position].device.type == "cpu"
            assert received["tokens"][position].tolist() == samples[index].tokens
            assert received["total_lengths"][position] == len(samples[index].tokens)
            assert received["loss_masks"][position].tolist() == [1, 1]

    assert sorted(seen) == list(range(8))
    assert [seen[index] for index in range(8)] == metadata
    assert [row.train_metadata for row in samples] == metadata


@pytest.mark.parametrize("transport", ["object-store", "nixl"])
@pytest.mark.parametrize(
    "removed,step",
    [([True] * 4, 0), ([False] * 4 + [True] * 4, 1), ([True] * 4 + [False], 0)],
)
def test_manager_rejects_empty_step_before_ray_put_and_retains_raw_dump(manager, tmp_path, removed, step, transport):
    """Block training publication after generation has already consumed source output."""
    samples = [sample(index, None) for index in range(len(removed))]
    for index, (item, remove) in enumerate(zip(samples, removed, strict=True)):
        item.rollout_id = index
        item.remove_sample = remove
        item.status = Sample.Status.ABORTED if remove else Sample.Status.COMPLETED
    manager.train_parallel_config = dict(dp_size=2, cp_size=2, vpp_size=1, microbatch_group_size_per_vp_stage=1)
    manager.args.ci_test = False
    manager.args.debug_rollout_only = False
    manager.args.save_debug_rollout_data = str(tmp_path / "raw-{rollout_id}.pt")
    manager.args.rollout_data_transport = transport
    manager.health_monitoring_resume = lambda: None
    pending_rollouts = [samples]
    manager._get_rollout_data = lambda *, rollout_id: (pending_rollouts.pop(0), None)

    def forbidden(*args, **kwargs):
        pytest.fail("an empty planned step must fail before any Ray object is published")

    manager._split_train_data_by_dp.__func__.__globals__["ray"].put = forbidden

    with pytest.raises(ValueError, match=f"step {step}:.*no valid loss tokens"):
        manager.generate(3)

    assert pending_rollouts == []
    dump = torch.load(tmp_path / "raw-3.pt", weights_only=False)
    assert dump["rollout_id"] == 3
    assert [item["remove_sample"] for item in dump["samples"]] == removed
    assert all(item["loss_mask"] is None for item in dump["samples"])
    assert [item.loss_mask for item in samples] == [[0, 0] if remove else [1, 1] for remove in removed]


@pytest.mark.parametrize("option", ["use_rollout_logprobs", "use_tis", "get_mismatch_metrics"])
def test_behavior_probs_reject_missing_or_incomplete_action_rows(manager, option):
    setattr(manager.args, option, True)
    rows = [sample(i, None) for i in range(2)]
    rows[0].remove_sample = True
    for invalid in (None, [-1.0]):
        rows[1].rollout_log_probs = invalid
        with pytest.raises(ValueError, match="rollout_log_probs"):
            manager._convert_samples_to_train_data(rows)


@pytest.mark.parametrize("missing_active", [False, True])
def test_behavior_coverage_is_uniform_before_dp_split(manager, monkeypatch, missing_active):
    manager.train_parallel_config = dict(dp_size=2, cp_size=1, vpp_size=1, microbatch_group_size_per_vp_stage=1)
    monkeypatch.setattr(data_module.ray, "get", lambda value: value)
    rows = [sample(i, None) for i in range(4)]
    for i, row in enumerate(rows):
        row.rollout_id = i
        row.remove_sample = i % 2 == 0
        if not row.remove_sample:
            row.rollout_log_probs = [-float(i), -0.5]
    if missing_active:
        rows[-1].rollout_log_probs = None
    else:
        manager.args.use_rollout_logprobs = True
    refs = manager._split_train_data_by_dp(manager._convert_samples_to_train_data(rows))
    assert [ref.inner["partition"] for ref in refs] == [[0, 2], [1, 3]]
    for rank in range(2):
        data = data_module.process_rollout_data(manager.args, refs, rank, 2)
        assert ("rollout_log_probs" in data) is not missing_active
        if not missing_active:
            for pos, idx in enumerate(data["sample_indices"]):
                assert data["loss_masks"][pos].tolist() == [rank, rank]
                assert data["rollout_log_probs"][pos].tolist() == (rows[idx].rollout_log_probs or [0.0, 0.0])
    assert rows[0].rollout_log_probs is None


def test_manager_keeps_equal_reward_valid_tokens_with_masked_other_rank(manager):
    samples = [sample(index, None) for index in range(4)]
    for index, item in enumerate(samples):
        item.rollout_id = index
        item.group_index = 0
        item.remove_sample = index % 2 == 0
        item.reward = 0.0 if item.remove_sample else 1.0
    manager.args.rewards_normalization = True
    manager.args.n_samples_per_prompt = 4
    manager.args.grpo_std_normalization = True
    manager.train_parallel_config = dict(dp_size=2, cp_size=1, vpp_size=1, microbatch_group_size_per_vp_stage=1)

    converted = manager._convert_samples_to_train_data(samples)
    references = manager._split_train_data_by_dp(converted)

    assert converted["rewards"] == [0.0] * 4
    assert [reference.inner["partition"] for reference in references] == [[0, 2], [1, 3]]
    assert all(not mask.any() for mask in references[0].inner["loss_masks"])
    assert all(mask.any() for mask in references[1].inner["loss_masks"])
    assert all(reference.inner["global_batch_sizes"] == [4] for reference in references)


@pytest.mark.parametrize("missing", [0, 1, None])
def test_round_metrics_require_complete_metadata(manager, missing):
    rows = [sample(i, None) for i in range(2)]
    for i, row in enumerate(rows):
        row.metadata = None if i == missing else {"round_number": i}
    data = manager._convert_samples_to_train_data(rows)
    if missing is None:
        assert data["round_number"] == [0, 1]
    else:
        assert "round_number" not in data


def test_mixed_raw_reward_uses_the_selected_scalar_for_unannotated_rows(manager):
    manager.args.reward_key = "score"
    rows = [sample(i, None) for i in range(2)]
    for row in rows:
        row.reward = {"score": 0.5}
    rows[0].metadata = {"raw_reward": 1.0}
    data = manager._convert_samples_to_train_data(rows)
    assert data["raw_reward"] == [1.0, 0.5]
