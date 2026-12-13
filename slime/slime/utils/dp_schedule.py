"""Per-rollout DP/microbatch scheduling.

Pure-Python logic that decides, for one rollout's worth of sample lengths,
how to group samples into micro-batches and which DP rank owns each mbs.
Lives outside the ray/sglang-importing modules so it can be unit-tested
under CPU-only CI.

The scheduling philosophy is **pack first, distribute second**:

  1. Group samples by rollout id (``rollout_indices[i]`` =
     ``samples[i].index``) and split rollouts into steps of
     ``global_batch_size`` rollouts each. In the common case one rollout
     emits one training sample so this is the same as a contiguous chunk;
     under compact / subagent one rollout may emit multiple training
     samples, in which case all of those samples stay in the same step.
  2. For each step, pack its samples into ``K`` micro-batches with a
     single first-fit pass (dynamic batch) or fixed-size chunking
     (static batch).
  3. Adjust ``K`` to a multiple of ``dp_size * (mb_group if vpp>1 else 1)``
     by splitting the largest multi-sample bins (dynamic only). If that
     would require more bins than samples, retry first-fit in decreasing
     length order within the affected group, keeping the same token cap.
     With explicit dense DP padding, an empty index list can fill the last
     scheduling slot on a rank. It never creates a sample in the partition.
  4. Distribute the ``K`` mbs across ``dp_size`` ranks, ``K / dp_size``
     each, with either a strided round-robin or a Karmarkar-Karp pass on
     estimated mbs FLOPs. Each homogeneous group contributes equally many
     micro-batches to every rank.

Invariants guaranteed by :func:`build_dp_schedule` (asserted by the tests):
  - every DP rank runs the **same** ``num_microbatches`` per training step
    (required for PP sync);
  - every mbs (dynamic path without ``balance_by_flops``) holds
    ``<= max_tokens_per_gpu * cp_size`` tokens, with one exception — an
    individual sample larger than that cap lands alone in its own mbs (and
    that mbs is the only one allowed to exceed the cap);
  - the union of per-rank sample indices equals the set of samples kept
    after trimming trailing rollouts (every kept sample placed exactly
    once);
  - flattening ``micro_batch_indices`` for a rank yields
    ``range(num_samples_rank)`` (each rank's samples are tiled exactly
    once by its mbs schedule).
"""

from __future__ import annotations

import logging
from typing import Any

from slime.utils.flops_utils import calculate_fwd_flops
from slime.utils.seqlen_balancing import expand_bins_by_splitting, first_fit_pack, get_seqlen_balanced_partitions

logger = logging.getLogger(__name__)


def _loss_allows_dp_padding(args):
    kind = getattr(args, "loss_type", "policy_loss")
    if kind == "policy_loss":
        return True
    path = getattr(args, "custom_loss_function_path", None)
    if kind != "custom_loss" or not path:
        return False

    # Padding bypasses the loss entirely. Custom losses must explicitly
    # guarantee that a skipped call cannot strand collectives or change metrics.
    from slime.utils.misc import load_function

    return getattr(load_function(path), "supports_dp_padding", False) is True


def _calculate_workloads(step_lengths, args):
    return [calculate_fwd_flops([sl], args) for sl in step_lengths]


def _pack_step_into_mbs(
    step_lengths: list[int],
    *,
    args: Any,
    use_dynamic_batch_size: bool,
    max_per_bin: int | None,
    micro_batch_size: int | None,
    balance_by_flops: bool = False,
) -> list[list[int]]:
    """Group a step's samples into mbs. Returns ``mbs[k]`` = local indices into ``step_lengths``."""
    if use_dynamic_batch_size:
        assert max_per_bin is not None
        if balance_by_flops:
            total_tokens = sum(step_lengths)
            num_mbs = max(1, (total_tokens + max_per_bin - 1) // max_per_bin)
            if num_mbs >= len(step_lengths):
                return [[i] for i in range(len(step_lengths))]
            workloads = _calculate_workloads(step_lengths, args)
            # FLOPs balancing does not enforce the token cap per mbs. A
            # partition can exceed max_per_bin and may OOM if the cap is tight.
            return get_seqlen_balanced_partitions(workloads, num_mbs, equal_size=False)
        return first_fit_pack(step_lengths, max_per_bin)
    assert micro_batch_size is not None
    n = len(step_lengths)
    return [list(range(i, min(i + micro_batch_size, n))) for i in range(0, n, micro_batch_size)]


def _align_dynamic_bins(
    bins: list[list[int]], lengths: list[int], alignment: int, cap: int, *, step: int, key: object, pad: bool = False
) -> list[list[int]]:
    """Only retry a packing when splitting cannot reach an aligned count."""
    target = ((len(bins) + alignment - 1) // alignment) * alignment
    if target > len(lengths):
        detail = (
            f"step {step}, group {key!r}: samples={len(lengths)}, bins={len(bins)}, "
            f"alignment={alignment}, target={target}. "
        )
        if len(lengths) < alignment:
            raise ValueError(detail + "Too few samples in this group for one aligned block.")
        order = sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True)
        shortest_pair = lengths[order[-1]] + lengths[order[-2]]
        if shortest_pair > cap and not pad:
            raise ValueError(
                detail + f"The two shortest segments need {shortest_pair} tokens together (cap={cap}). "
                "Check memory before increasing the token budget, or change the group size or parallel layout."
            )
        # Reuse first-fit. Map the bins back to the original sample positions
        # before splitting so masks, logprobs and routing metadata stay aligned.
        retry = first_fit_pack([lengths[i] for i in order], cap) if shortest_pair <= cap else bins
        target = ((len(retry) + alignment - 1) // alignment) * alignment
        if target > len(lengths):
            if pad:
                # Never duplicate a segment or alter rollout/advantage denominators.
                return bins + [[] for _ in range(-len(bins) % alignment)]
            raise ValueError(detail + f"Decreasing first-fit also needs {len(retry)} bins (cap={cap}).")
        bins = [[order[i] for i in batch] for batch in retry]

    expand_bins_by_splitting(bins, target, lengths)
    if len(bins) != target:
        raise RuntimeError(f"step {step}, group {key!r}: failed to construct {target} nonempty micro-batches")
    return bins


def build_dp_schedule(
    args: Any,
    train_parallel_config: dict,
    total_lengths: list[int],
    *,
    global_batch_size: int,
    rollout_indices: list[int],
    sample_group_keys: list[object] | None = None,
    loss_masks: list[list[int]] | None = None,
) -> tuple[list[list[int]], list[list[list[int]]], list[int], list[int]]:
    """Compute the per-rank DP partition and micro-batch schedule.

    See module docstring for the pack-first-distribute-second strategy.

    Args:
        args: Namespace with ``micro_batch_size``, ``use_dynamic_batch_size``,
            ``max_tokens_per_gpu``, ``balance_data``.
        train_parallel_config: ``{"dp_size", "cp_size", "vpp_size",
            "microbatch_group_size_per_vp_stage"}``.
        total_lengths: token count per sample, indexed globally.
        global_batch_size: number of rollouts (NOT training samples) per
            training step. Number of training steps =
            ``num_rollouts // global_batch_size``; trailing rollouts whose
            samples don't fit are dropped.
        rollout_indices: rollout id for each sample, falling back to its index.
            Samples sharing the same id are kept together in one step.
        sample_group_keys: optional per-sample routing keys. Each rank runs
            the same number of micro-batches for each key, in the same order.
        loss_masks: optional response masks, one per sample. Reject planned
            global steps without any loss-contributing tokens when provided.

    Returns:
        ``(partitions, micro_batch_indices, num_microbatches, global_batch_sizes)``.
        ``global_batch_sizes[s]`` = rollout count for step s (constant
        ``global_batch_size`` for every step).
    """
    dp_size = train_parallel_config["dp_size"]
    cp_size = train_parallel_config["cp_size"]
    vpp_size = train_parallel_config["vpp_size"]
    mb_group = train_parallel_config["microbatch_group_size_per_vp_stage"]
    if min(dp_size, cp_size, vpp_size, global_batch_size) < 1 or (vpp_size > 1 and mb_group < 1):
        raise ValueError("Parallel sizes, active pipeline group size and global batch size must be positive")
    if len(rollout_indices) != len(total_lengths):
        raise ValueError("rollout_indices length must match the sample lengths")
    if sample_group_keys is not None and len(sample_group_keys) != len(total_lengths):
        raise ValueError("sample_group_keys length must match the sample lengths")
    if loss_masks is not None and len(loss_masks) != len(total_lengths):
        raise ValueError("loss_masks length must match the sample lengths")

    max_per_bin = None
    if args.use_dynamic_batch_size:
        if args.max_tokens_per_gpu is None or args.max_tokens_per_gpu <= 0:
            raise ValueError("Dynamic batching requires a positive max_tokens_per_gpu")
        max_per_bin = args.max_tokens_per_gpu * cp_size

    # mbs count per step must be divisible by (dp_size * mb_group_for_vpp) so
    # every rank ends up with the same num_mbs and (for VPP) the per-rank mbs
    # count is a multiple of mb_group.
    align_to = dp_size * (mb_group if vpp_size > 1 else 1)

    # Group samples by rollout id (preserve first-occurrence order). All
    # samples from one rollout stay in a single step so the per-rollout loss
    # reducer is well-defined.
    rollout_id_to_samples: dict[int, list[int]] = {}
    for sample_pos, rid in enumerate(rollout_indices):
        rollout_id_to_samples.setdefault(rid, []).append(sample_pos)
    rollout_ids = list(rollout_id_to_samples.keys())

    num_steps = len(rollout_ids) // global_batch_size
    assert num_steps >= 1, (
        f"num_rollouts ({len(rollout_ids)}) < global_batch_size ({global_batch_size}); "
        f"need at least one rollout per step."
    )

    partitions: list[list[int]] = [[] for _ in range(dp_size)]
    micro_batch_indices: list[list[list[int]]] = [[] for _ in range(dp_size)]
    num_microbatches: list[int] = []
    global_batch_sizes: list[int] = []

    for step_i in range(num_steps):
        step_rollouts = rollout_ids[step_i * global_batch_size : (step_i + 1) * global_batch_size]
        sample_indices = [pos for rid in step_rollouts for pos in rollout_id_to_samples[rid]]
        if loss_masks is not None and not any(any(loss_masks[index]) for index in sample_indices):
            raise ValueError(f"step {step_i}: no valid loss tokens in planned global step (all loss masks are zero)")
        step_lengths = [total_lengths[i] for i in sample_indices]
        global_batch_sizes.append(global_batch_size)
        assert len(sample_indices) >= dp_size, (
            f"step {step_i}: {len(sample_indices)} samples < dp_size {dp_size}; "
            f"each step needs at least one sample per rank."
        )

        # 1. Pack samples with one pass per optional group key. Plugins that
        # require homogeneous micro-batches (for example a capability-specific
        # gradient route) can provide keys without replacing slime's schedule.
        grouped_locals: dict[object, list[int]] = {}
        for local_index, global_index in enumerate(sample_indices):
            key = sample_group_keys[global_index] if sample_group_keys is not None else None
            grouped_locals.setdefault(key, []).append(local_index)

        rank_loads = [0] * dp_size
        step_count = 0
        for key, group_locals in grouped_locals.items():
            group_lengths = [step_lengths[index] for index in group_locals]
            group_mbs = _pack_step_into_mbs(
                group_lengths,
                args=args,
                use_dynamic_batch_size=args.use_dynamic_batch_size,
                max_per_bin=max_per_bin,
                micro_batch_size=getattr(args, "micro_batch_size", None),
                balance_by_flops=args.balance_by_flops,
            )

            # 2. Align each route independently without adding synthetic samples.
            if len(group_mbs) % align_to:
                if not args.use_dynamic_batch_size:
                    raise AssertionError(
                        f"static path: group {key!r} has num_mbs ({len(group_mbs)}) not divisible by "
                        f"dp_size * mb_group ({align_to}); group_size={len(group_locals)}, "
                        f"micro_batch_size={args.micro_batch_size}."
                    )
                # A zero output gradient cannot cancel model-internal auxiliary
                # losses or satisfy arbitrary plugin and routing collectives.
                pad = (
                    getattr(args, "pad_dp_microbatches", False)
                    and cp_size == vpp_size == getattr(args, "pipeline_model_parallel_size", 1) == 1
                    and len(grouped_locals) == 1 and key is None
                    and getattr(args, "train_backend", "megatron") == "megatron"
                    and not any(getattr(args, name, None) for name in (
                        "num_experts", "enable_mtp_training", "use_critic", "multimodal_keys",
                        "use_routing_replay", "use_rollout_routing_replay", "custom_megatron_train_batch_hook_path",
                        "custom_tis_function_path", "custom_pg_loss_reducer_function_path",
                    ))
                    and _loss_allows_dp_padding(args)
                )
                group_mbs = _align_dynamic_bins(
                    group_mbs, group_lengths, align_to, max_per_bin, step=step_i, key=key, pad=pad
                )
            step_count += len(group_mbs) // dp_size

            # 3. Balancing across routes can give one rank every micro-batch
            # of a particular route. Balance within a route, then give its
            # heaviest partition to the least loaded rank from earlier routes.
            ranks = list(range(dp_size))
            if args.balance_data:
                workloads = _calculate_workloads(group_lengths, args)
                weights = [sum(workloads[i] for i in batch) for batch in group_mbs]
                assignments = get_seqlen_balanced_partitions(weights, dp_size, equal_size=True)
                ranks.sort(key=rank_loads.__getitem__)
                for rank, indices in zip(ranks, assignments, strict=True):
                    rank_loads[rank] += sum(weights[i] for i in indices)
            else:
                assignments = [range(r, len(group_mbs), dp_size) for r in ranks]

            # 4. Resolve group-local positions only once, at the rank boundary.
            for rank, indices in zip(ranks, assignments, strict=True):
                # Finish real work first, including with FLOPs balancing.
                if not group_mbs[-1]:
                    indices = sorted(indices, key=lambda i: not group_mbs[i])
                    if not group_mbs[indices[0]]:
                        raise RuntimeError("DP padding requires a real micro-batch on every rank")
                for mb in indices:
                    start = len(partitions[rank])
                    partitions[rank].extend(sample_indices[group_locals[i]] for i in group_mbs[mb])
                    micro_batch_indices[rank].append(list(range(start, len(partitions[rank]))))
        num_microbatches.append(step_count)

    return partitions, micro_batch_indices, num_microbatches, global_batch_sizes
