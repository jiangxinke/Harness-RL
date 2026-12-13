"""CPU unit tests for slime.utils.dp_schedule.build_dp_schedule.

The tests assert the invariants documented at the top of dp_schedule.py against
a range of static / dynamic / VPP / oversize / balance / uneven scenarios.
"""

from types import SimpleNamespace

import pytest

from slime.utils.dp_schedule import build_dp_schedule


NUM_GPUS = 0


def make_args(
    *,
    micro_batch_size=1,
    use_dynamic_batch_size=False,
    max_tokens_per_gpu=None,
    balance_data=False,
    balance_by_flops=False,
):
    return SimpleNamespace(
        micro_batch_size=micro_batch_size,
        use_dynamic_batch_size=use_dynamic_batch_size,
        max_tokens_per_gpu=max_tokens_per_gpu,
        balance_data=balance_data,
        balance_by_flops=balance_by_flops,
        hidden_size=16,
        num_attention_heads=2,
        num_query_groups=2,
        vocab_size=32,
        ffn_hidden_size=64,
        num_experts=None,
        num_layers=2,
        kv_channels=8,
    )


def make_tp(dp_size=1, cp_size=1, vpp_size=1, microbatch_group_size_per_vp_stage=1):
    return {
        "dp_size": dp_size,
        "cp_size": cp_size,
        "vpp_size": vpp_size,
        "microbatch_group_size_per_vp_stage": microbatch_group_size_per_vp_stage,
    }


def assert_invariants(
    partitions,
    micro_batch_indices,
    num_microbatches,
    *,
    dp_size,
    expected_global_sample_indices,
    total_lengths,
    max_per_bin=None,
):
    """Check the invariants documented at the top of dp_schedule.py.

    ``expected_global_sample_indices`` is the set of global sample indices
    that should end up covered (after trim). Trailing rollouts that don't
    fit are excluded.
    """
    seen_global: set[int] = set()
    for r in range(dp_size):
        partition = partitions[r]
        mbi = micro_batch_indices[r]

        # Same num_mbs per rank (PP sync).
        assert len(mbi) == sum(num_microbatches), f"rank {r}: mbs count mismatch"

        # Flattened micro_batch_indices == range(len(partition)).
        flat = [i for mbs in mbi for i in mbs]
        assert flat == list(range(len(partition))), f"rank {r}: micro_batch_indices don't tile [0, n)"

        # Disjoint partitions whose union covers every kept sample.
        assert seen_global.isdisjoint(partition), f"rank {r}: overlap with other ranks"
        seen_global.update(partition)
    assert seen_global == set(expected_global_sample_indices), "covered sample set mismatch"

    if max_per_bin is None:
        return

    # Every mbs <= max_per_bin tokens, EXCEPT a singleton bin holding an oversized sample.
    for r in range(dp_size):
        partition = partitions[r]
        for mbs in micro_batch_indices[r]:
            bin_total = sum(total_lengths[partition[i]] for i in mbs)
            if bin_total > max_per_bin:
                assert len(mbs) == 1, f"rank {r}: mbs sum {bin_total} > {max_per_bin} but contains {len(mbs)} samples"


@pytest.mark.unit
def test_static_stride_single_step():
    """Static + strided DP split, single step (1 rollout = 1 sample)."""
    total_lengths = [10] * 16
    rollout_indices = list(range(16))
    args = make_args(micro_batch_size=2)
    tp = make_tp(dp_size=4)

    partitions, mbi, nmb, gbs_per_step = build_dp_schedule(
        args, tp, total_lengths, global_batch_size=16, rollout_indices=rollout_indices
    )

    assert nmb == [2]
    assert gbs_per_step == [16]
    assert_invariants(
        partitions,
        mbi,
        nmb,
        dp_size=4,
        expected_global_sample_indices=range(16),
        total_lengths=total_lengths,
    )


@pytest.mark.unit
def test_static_balance_multi_step():
    """Static + balance_data + 2 training steps."""
    total_lengths = [1, 2, 3, 4, 5, 6, 7, 8, 8, 7, 6, 5, 4, 3, 2, 1]
    rollout_indices = list(range(16))
    args = make_args(micro_batch_size=2, balance_data=True)
    tp = make_tp(dp_size=2)

    partitions, mbi, nmb, gbs_per_step = build_dp_schedule(
        args, tp, total_lengths, global_batch_size=8, rollout_indices=rollout_indices
    )

    assert nmb == [2, 2]
    assert gbs_per_step == [8, 8]
    assert_invariants(
        partitions,
        mbi,
        nmb,
        dp_size=2,
        expected_global_sample_indices=range(16),
        total_lengths=total_lengths,
    )


@pytest.mark.unit
def test_balance_data_distributes_by_flops():
    """balance_data uses FLOPs weights for rank assignment, not raw token sums."""
    total_lengths = [1, 2, 3, 4, 5, 7, 9, 10]
    rollout_indices = list(range(8))
    args = make_args(micro_batch_size=1, balance_data=True)
    tp = make_tp(dp_size=2)

    partitions, mbi, nmb, gbs_per_step = build_dp_schedule(
        args, tp, total_lengths, global_batch_size=8, rollout_indices=rollout_indices
    )

    assert partitions == [[1, 2, 5, 6], [0, 3, 4, 7]]
    assert nmb == [4]
    assert gbs_per_step == [8]
    assert_invariants(
        partitions,
        mbi,
        nmb,
        dp_size=2,
        expected_global_sample_indices=range(8),
        total_lengths=total_lengths,
    )


@pytest.mark.unit
def test_dynamic_uniform():
    """Dynamic mbs on uniform-length samples."""
    total_lengths = [5] * 8
    rollout_indices = list(range(8))
    args = make_args(use_dynamic_batch_size=True, max_tokens_per_gpu=10)
    tp = make_tp(dp_size=2)

    partitions, mbi, nmb, gbs_per_step = build_dp_schedule(
        args, tp, total_lengths, global_batch_size=8, rollout_indices=rollout_indices
    )

    assert gbs_per_step == [8]
    assert_invariants(
        partitions,
        mbi,
        nmb,
        dp_size=2,
        expected_global_sample_indices=range(8),
        total_lengths=total_lengths,
        max_per_bin=10,
    )


@pytest.mark.unit
def test_dynamic_oversized_sample_lands_alone():
    """A sample larger than max_per_bin must end up alone in its mbs."""
    total_lengths = [15, 3, 3, 3, 3, 3, 3, 3]
    rollout_indices = list(range(8))
    args = make_args(use_dynamic_batch_size=True, max_tokens_per_gpu=10)
    tp = make_tp(dp_size=2)

    partitions, mbi, nmb, gbs_per_step = build_dp_schedule(
        args, tp, total_lengths, global_batch_size=8, rollout_indices=rollout_indices
    )

    assert_invariants(
        partitions,
        mbi,
        nmb,
        dp_size=2,
        expected_global_sample_indices=range(8),
        total_lengths=total_lengths,
        max_per_bin=10,
    )
    oversize_idx = total_lengths.index(15)
    found = False
    for r in range(2):
        if oversize_idx not in partitions[r]:
            continue
        local = partitions[r].index(oversize_idx)
        for mbs in mbi[r]:
            if local in mbs:
                assert mbs == [local], f"oversized sample shares an mbs: {mbs}"
                found = True
    assert found


@pytest.mark.unit
def test_dynamic_with_vpp_rounds_to_mb_group():
    """num_microbatches per rank should be a multiple of mb_group when vpp_size > 1."""
    total_lengths = [4] * 32
    rollout_indices = list(range(32))
    args = make_args(use_dynamic_batch_size=True, max_tokens_per_gpu=8)
    tp = make_tp(dp_size=2, vpp_size=2, microbatch_group_size_per_vp_stage=2)

    partitions, mbi, nmb, gbs_per_step = build_dp_schedule(
        args, tp, total_lengths, global_batch_size=16, rollout_indices=rollout_indices
    )

    for n in nmb:
        assert n % 2 == 0, f"num_microbatches {n} is not a multiple of mb_group=2"
    assert_invariants(
        partitions,
        mbi,
        nmb,
        dp_size=2,
        expected_global_sample_indices=range(32),
        total_lengths=total_lengths,
        max_per_bin=8,
    )


@pytest.mark.unit
def test_rollout_grouping_keeps_samples_together():
    """compact / subagent simulation: rollout 0 emits 3 samples, rollout 1 emits 2,
    rollout 2 emits 4. Splitter keeps every rollout's samples in a single step."""
    rollout_indices = [0, 0, 0, 1, 1, 2, 2, 2, 2]
    total_lengths = [3] * 9
    args = make_args(use_dynamic_batch_size=True, max_tokens_per_gpu=12)
    tp = make_tp(dp_size=1)

    partitions, mbi, nmb, gbs_per_step = build_dp_schedule(
        args, tp, total_lengths, global_batch_size=1, rollout_indices=rollout_indices
    )

    # 3 rollouts / 1 per step → 3 steps, gbs constant.
    assert gbs_per_step == [1, 1, 1]
    # For each step, collect the samples (global indices) that landed in that step's mbs
    # on rank 0, then verify they exactly equal the rollout's sample positions.
    expected_per_step = [[0, 1, 2], [3, 4], [5, 6, 7, 8]]
    rank0_partition = partitions[0]
    mbs_cursor = 0
    for step_i, n_mbs in enumerate(nmb):
        step_locals = sorted(j for mbs in mbi[0][mbs_cursor : mbs_cursor + n_mbs] for j in mbs)
        step_globals = [rank0_partition[j] for j in step_locals]
        assert sorted(step_globals) == expected_per_step[step_i], (
            f"step {step_i} samples = {step_globals}, expected {expected_per_step[step_i]}"
        )
        mbs_cursor += n_mbs
    assert_invariants(
        partitions,
        mbi,
        nmb,
        dp_size=1,
        expected_global_sample_indices=range(9),
        total_lengths=total_lengths,
        max_per_bin=12,
    )


@pytest.mark.unit
def test_optional_sample_group_keys_keep_microbatches_homogeneous():
    rollout_indices = [0, 0, 0, 0, 1, 1, 1, 1]
    group_keys = ["action", "execution", "action", "execution"] * 2
    total_lengths = [3] * 8
    args = make_args(use_dynamic_batch_size=True, max_tokens_per_gpu=12)
    tp = make_tp(dp_size=2)

    partitions, mbi, nmb, _ = build_dp_schedule(
        args,
        tp,
        total_lengths,
        global_batch_size=2,
        rollout_indices=rollout_indices,
        sample_group_keys=group_keys,
    )

    assert nmb == [2]
    for rank, microbatches in enumerate(mbi):
        for microbatch in microbatches:
            keys = {group_keys[partitions[rank][local]] for local in microbatch}
            assert len(keys) == 1
    assert_invariants(
        partitions,
        mbi,
        nmb,
        dp_size=2,
        expected_global_sample_indices=range(8),
        total_lengths=total_lengths,
        max_per_bin=12,
    )


@pytest.mark.unit
def test_trims_trailing_rollouts_that_dont_fill_a_step():
    """5 rollouts, gbs=2 → 2 steps × 2 rollouts; trailing rollout 4 (sample positions 6, 7)
    is dropped."""
    rollout_indices = [0, 0, 1, 2, 2, 3, 4, 4]
    total_lengths = [3] * 8
    args = make_args(use_dynamic_batch_size=True, max_tokens_per_gpu=12)
    tp = make_tp(dp_size=1)

    partitions, mbi, nmb, gbs_per_step = build_dp_schedule(
        args, tp, total_lengths, global_batch_size=2, rollout_indices=rollout_indices
    )

    assert gbs_per_step == [2, 2]
    # Sample positions 6 and 7 belong to the trimmed rollout 4 and must be absent.
    assert_invariants(
        partitions,
        mbi,
        nmb,
        dp_size=1,
        expected_global_sample_indices=range(6),
        total_lengths=total_lengths,
        max_per_bin=12,
    )


@pytest.mark.unit
def test_rejects_when_fewer_rollouts_than_gbs():
    """gbs=4 with only 3 distinct rollouts → cannot form one step."""
    args = make_args(use_dynamic_batch_size=True, max_tokens_per_gpu=12)
    tp = make_tp(dp_size=1)
    with pytest.raises(AssertionError, match="num_rollouts"):
        build_dp_schedule(args, tp, [3] * 6, global_batch_size=4, rollout_indices=[0, 0, 1, 1, 2, 2])


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("dp_size", [1, 2, 4])
@pytest.mark.parametrize(
    "masks,step",
    [
        ([[0]] * 8, 0),
        ([[1]] * 4 + [[0]] * 4, 1),
        ([[0]] * 4 + [[1]] * 4, 0),
        ([[0]] * 4 + [[1]], 0),
        ([[]] * 4, 0),
    ],
)
def test_rejects_each_planned_global_step_without_loss_tokens(dynamic, dp_size, masks, step):
    args = make_args(use_dynamic_batch_size=dynamic, max_tokens_per_gpu=12)
    with pytest.raises(ValueError, match=f"step {step}:.*no valid loss tokens"):
        build_dp_schedule(
            args,
            make_tp(dp_size=dp_size),
            [3] * len(masks),
            global_batch_size=4,
            rollout_indices=list(range(len(masks))),
            loss_masks=masks,
        )


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("cp_size", [1, 2])
def test_valid_tokens_on_another_dp_rank_preserve_legacy_schedule(dynamic, cp_size):
    args = make_args(use_dynamic_batch_size=dynamic, max_tokens_per_gpu=1)
    config = make_tp(dp_size=2, cp_size=cp_size)
    options = dict(global_batch_size=4, rollout_indices=list(range(4)))
    legacy = build_dp_schedule(args, config, [3] * 4, **options)
    masks = [[0], [1], [0], [1]]

    actual = build_dp_schedule(args, config, [3] * 4, loss_masks=masks, **options)

    assert actual == legacy
    assert not any(any(masks[index]) for index in actual[0][0])
    assert any(any(masks[index]) for index in actual[0][1])


def test_step_mask_check_uses_all_fanout_siblings_and_ignores_trimmed_empty_tail():
    args = make_args()
    options = dict(global_batch_size=2, rollout_indices=[7, 9, 7, 11])
    legacy = build_dp_schedule(args, make_tp(), [3] * 4, **options)

    actual = build_dp_schedule(args, make_tp(), [3] * 4, loss_masks=[[0], [0], [1], []], **options)

    assert actual == legacy
    assert actual[0] == [[0, 2, 1]]


def test_optional_loss_masks_must_align_with_samples():
    with pytest.raises(ValueError, match="loss_masks.*length"):
        build_dp_schedule(
            make_args(), make_tp(), [3] * 4, global_batch_size=4, rollout_indices=list(range(4)), loss_masks=[[1]]
        )


@pytest.mark.parametrize("cp_size,cap", [(1, 8), (2, 4)])
def test_singletons_report_why_the_step_cannot_align(cp_size, cap):
    args = make_args(use_dynamic_batch_size=True, max_tokens_per_gpu=cap)
    with pytest.raises(ValueError, match=r"step 0.*samples=3.*bins=3.*alignment=2.*target=4.*10.*cap=8"):
        build_dp_schedule(
            args, make_tp(dp_size=2, cp_size=cp_size), [5, 5, 5], global_batch_size=2, rollout_indices=[0, 0, 1]
        )


def test_odd_fanout_can_align_without_extra_tokens():
    args = make_args(use_dynamic_batch_size=True, max_tokens_per_gpu=10)
    partitions, mbi, nmb, gbs = build_dp_schedule(
        args, make_tp(dp_size=2), [5, 5, 5], global_batch_size=2, rollout_indices=[0, 0, 1]
    )
    assert (partitions, mbi, nmb, gbs) == ([[0, 1], [2]], [[[0, 1]], [[0]]], [1], [2])


@pytest.mark.parametrize("balance", [False, True])
def test_repack_only_the_blocked_group_preserves_real_indices(balance):
    # First-fit groups the two short samples and needs five bins; VPP would
    # require eight. Pairing each short sample with a long one needs only four.
    lengths = [1, 4, 1, 4, 3, 4, 3, 4, 3, 3]
    keys = ["a" if length != 4 else "b" for length in lengths]
    args = make_args(use_dynamic_batch_size=True, max_tokens_per_gpu=4, balance_data=balance)
    tp = make_tp(dp_size=2, vpp_size=2, microbatch_group_size_per_vp_stage=2)
    partitions, mbi, nmb, gbs = build_dp_schedule(
        args, tp, lengths, global_batch_size=2, rollout_indices=[0] * 5 + [1] * 5, sample_group_keys=keys
    )
    assert (nmb, gbs) == ([4], [2])
    assert sorted(i for rank in partitions for i in rank) == list(range(len(lengths)))
    for partition, batches in zip(partitions, mbi, strict=True):
        assert [{keys[partition[i]] for i in batch} for batch in batches] == [{"a"}, {"a"}, {"b"}, {"b"}]
        assert all(0 < sum(lengths[partition[i]] for i in batch) <= 4 for batch in batches)


def test_small_plugin_group_cannot_borrow_from_another_route():
    args = make_args(use_dynamic_batch_size=True, max_tokens_per_gpu=16)
    with pytest.raises(ValueError, match=r"group 'a'.*samples=1.*alignment=2"):
        build_dp_schedule(
            args, make_tp(dp_size=2), [1] * 4, global_batch_size=4,
            rollout_indices=list(range(4)), sample_group_keys=["a", "b", "b", "b"],
        )


def test_workload_balancing_does_not_assign_a_whole_route_to_one_rank():
    partitions, _, _, _ = build_dp_schedule(
        make_args(balance_data=True), make_tp(dp_size=2), [1, 4, 2, 3],
        global_batch_size=4, rollout_indices=list(range(4)), sample_group_keys=["a", "a", "b", "b"],
    )
    assert all([i // 2 for i in rank] == [0, 1] for rank in partitions)


@pytest.mark.parametrize("key", ["rollout_indices", "sample_group_keys"])
def test_reject_incomplete_sample_columns_before_partitioning(key):
    options = dict(rollout_indices=[0, 1], sample_group_keys=[None, None])
    options[key] = options[key][:1]
    with pytest.raises(ValueError, match=key):
        build_dp_schedule(make_args(), make_tp(), [5, 5], global_batch_size=1, **options)


@pytest.mark.parametrize("cap", [None, 0, -1])
def test_dynamic_budget_must_be_positive(cap):
    with pytest.raises(ValueError, match="max_tokens_per_gpu"):
        build_dp_schedule(
            make_args(use_dynamic_batch_size=True, max_tokens_per_gpu=cap),
            make_tp(),
            [3],
            global_batch_size=1,
            rollout_indices=[0],
        )


def test_invalid_pipeline_alignment_has_actionable_error():
    with pytest.raises(ValueError, match="pipeline group size"):
        build_dp_schedule(
            make_args(),
            make_tp(vpp_size=2, microbatch_group_size_per_vp_stage=0),
            [3],
            global_batch_size=1,
            rollout_indices=[0],
        )


@pytest.mark.parametrize("dp_size", [2, 3, 4])
@pytest.mark.parametrize("balance", [False, True])
def test_dense_padding_only_adds_missing_sync_slots(dp_size, balance):
    args = make_args(use_dynamic_batch_size=True, max_tokens_per_gpu=8, balance_data=balance)
    args.pad_dp_microbatches = True
    count = 2 * dp_size + 1
    lengths = [9 + i for i in range(count)] + [7] * dp_size
    rollout_ids = [0] * (count - 1) + [1, 2] + [3] * (dp_size - 1)
    parts, batches, counts, sizes = build_dp_schedule(
        args, make_tp(dp_size), lengths, global_batch_size=2, rollout_indices=rollout_ids
    )
    assert counts == [3, 1] and sizes == [2, 2]
    assert_invariants(parts, batches, counts, dp_size=dp_size,
                      expected_global_sample_indices=range(len(lengths)), total_lengths=lengths)
    assert sum(not mb for rank in batches for mb in rank) == dp_size - 1
    for part, rank in zip(parts, batches, strict=True):
        assert rank[0] and rank[1] and rank[3]
        assert all(part[i] < count for mb in rank[:3] for i in mb)
        assert all(part[i] >= count for i in rank[3])


@pytest.mark.parametrize("extra", [
    {"num_experts": 4}, {"enable_mtp_training": True}, {"use_critic": True},
    {"custom_megatron_train_batch_hook_path": "plugin.transform"}, {"pipeline_model_parallel_size": 2},
])
def test_padding_excludes_auxiliary_losses_and_routing_hooks(extra):
    args = make_args(use_dynamic_batch_size=True, max_tokens_per_gpu=8)
    args.pad_dp_microbatches = True
    vars(args).update(extra)
    with pytest.raises(ValueError, match="two shortest"):
        build_dp_schedule(args, make_tp(2), [6] * 3, global_batch_size=2, rollout_indices=[0, 0, 1])


def test_custom_loss_must_explicitly_allow_skipping_dp_slots(monkeypatch):
    import sys

    def plugin():
        pass

    args = make_args(use_dynamic_batch_size=True, max_tokens_per_gpu=8)
    args.pad_dp_microbatches = True
    args.loss_type = "custom_loss"
    args.custom_loss_function_path = "plugin.loss"
    loader = SimpleNamespace(load_function={"plugin.loss": plugin}.__getitem__)
    monkeypatch.setitem(sys.modules, "slime.utils.misc", loader)

    def schedule():
        return build_dp_schedule(args, make_tp(2), [6] * 3, global_batch_size=2, rollout_indices=[0, 0, 1])

    for flag in (None, False, "true"):
        plugin.supports_dp_padding = flag
        with pytest.raises(ValueError, match="two shortest"):
            schedule()
    plugin.supports_dp_padding = True
    assert schedule()[2] == [2]
    args.num_experts = 4
    with pytest.raises(ValueError, match="two shortest"):
        schedule()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
