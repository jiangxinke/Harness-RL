"""Execute production conversion and DP packaging bodies with CPU-only Ray transport doubles."""

import ast
import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from slime.rollout.reward_normalization import normalize_group_rewards_by_rollout
from slime.utils import data as data_module
from slime.utils.dp_schedule import build_dp_schedule
from slime.utils.misc import Box
from slime.utils.types import Sample

ROOT = Path(__file__).resolve().parents[1]
ROLLOUT = ROOT / "slime/slime/ray/rollout.py"


@pytest.fixture
def manager():
    tree = ast.parse(ROLLOUT.read_text())
    definition = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "RolloutManager")
    names = {"_post_process_rewards", "_convert_samples_to_train_data", "_split_train_data_by_dp"}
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
        Any=object,
        build_dp_schedule=build_dp_schedule,
        get_source=data_module.get_source,
        normalize_group_rewards_by_rollout=normalize_group_rewards_by_rollout,
        Box=Box,
        ray=SimpleNamespace(put=copy.deepcopy),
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
