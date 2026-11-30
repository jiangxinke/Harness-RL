"""Additive PPO counters over active, already masked response tokens.

No state is mutated here: checkpoint replay may recompute these tensors, while
the caller accumulates only the values returned by the original forward call.
"""

from __future__ import annotations

import math

import torch

LOGRATIO_EDGES = (-4.0, -1.0, -0.25, 0.0, 0.25, 1.0, 4.0)
PPO_SUM_FIELDS = (
    "tokens", "positive_tokens", "negative_tokens", "ratio_lower", "ratio_upper",
    "clipped_positive", "clipped_negative", "clamp_lower", "clamp_upper",
    "nonfinite", "objective_clipped_mass", "objective_active_mass",
) + tuple(f"histogram_{index}" for index in range(len(LOGRATIO_EDGES) + 1))


def ppo_diagnostic_sums(log_ratio, ratio, advantage, denominator, clip_epsilon):
    """Return a fixed vector for SUM reduction, using the actual loss ratio.

    ``denominator`` is the complete episode's masked token count, even when
    this invocation contains only one segment or one 256-token loss chunk.
    Zero/tiny advantages use the trainer's scheduling threshold and contribute
    no diagnostic mass; this also excludes its duplicate FSDP padding passes.
    """
    if not math.isfinite(clip_epsilon) or not 0 < clip_epsilon < 1:
        raise ValueError("clip_epsilon must be finite and in (0, 1)")
    if not math.isfinite(advantage):
        raise ValueError("advantage must be finite")
    if log_ratio.ndim != 1 or ratio.shape != log_ratio.shape:
        raise ValueError("expected equally shaped one-dimensional token ratios")
    if abs(advantage) <= 1e-8:
        return log_ratio.new_zeros(len(PPO_SUM_FIELDS), dtype=torch.float64)
    if not math.isfinite(denominator) or denominator <= 0:
        raise ValueError("complete episode token denominator must be positive")
    values, actual_ratio = log_ratio.detach(), ratio.detach()
    finite = torch.isfinite(values) & torch.isfinite(actual_ratio)
    count = finite.sum(dtype=torch.float64)
    lower = (finite & (actual_ratio < 1 - clip_epsilon)).sum(dtype=torch.float64)
    upper = (finite & (actual_ratio > 1 + clip_epsilon)).sum(dtype=torch.float64)
    zero = count.new_zeros(())
    clipped_positive = upper if advantage > 0 else zero
    clipped_negative = lower if advantage < 0 else zero
    # Half-open bins: [-inf, edge0), [edge0, edge1), ..., [edgeN, inf].
    edges = values.new_tensor(LOGRATIO_EDGES)
    cumulative = (finite[:, None] & (values[:, None] < edges)).sum(0, dtype=torch.float64)
    histogram = torch.diff(torch.cat((zero[None], cumulative, count[None])))
    sums = torch.stack((
        count,
        count if advantage > 0 else zero,
        count if advantage < 0 else zero,
        lower, upper, clipped_positive, clipped_negative,
        (finite & (values < -20)).sum(dtype=torch.float64),
        (finite & (values > 20)).sum(dtype=torch.float64),
        (~finite).sum(dtype=torch.float64),
        (clipped_positive + clipped_negative) / denominator,
        count / denominator,
    ))
    return torch.cat((sums, histogram))


def summarize_ppo_diagnostics(sums, clip_epsilon):
    """Format globally SUM-reduced counters; never average rank fractions."""
    values = sums.detach().cpu().tolist() if isinstance(sums, torch.Tensor) else list(sums)
    if len(values) != len(PPO_SUM_FIELDS) or any(not math.isfinite(x) or x < 0 for x in values):
        raise ValueError("invalid reduced PPO diagnostic sums")
    total = dict(zip(PPO_SUM_FIELDS, values, strict=True))
    if total["nonfinite"]:
        raise ValueError("nonfinite token log ratios in PPO diagnostics")

    def fraction(numerator, denominator):
        return {"numerator": numerator, "denominator": denominator,
                "fraction": numerator / denominator if denominator else None}

    tokens = int(total["tokens"])
    clipped = int(total["clipped_positive"] + total["clipped_negative"])
    return {
        "scope": "active_masked_response_tokens",
        "excluded_abs_advantage_at_most": 1e-8,
        "padding_excluded": True,
        "clip_epsilon": clip_epsilon,
        "optimized_response_tokens": tokens,
        "ratio_below_lower": fraction(int(total["ratio_lower"]), tokens),
        "ratio_above_upper": fraction(int(total["ratio_upper"]), tokens),
        "surrogate_clipped": fraction(clipped, tokens),
        "surrogate_clipped_positive": fraction(int(total["clipped_positive"]), int(total["positive_tokens"])),
        "surrogate_clipped_negative": fraction(int(total["clipped_negative"]), int(total["negative_tokens"])),
        "logratio_clamp_changed": {
            **fraction(int(total["clamp_lower"] + total["clamp_upper"]), tokens),
            "below_minus20": int(total["clamp_lower"]),
            "above_plus20": int(total["clamp_upper"]),
        },
        "objective_weighted_clip": {
            **fraction(total["objective_clipped_mass"], total["objective_active_mass"]),
            "weight": "1/complete_episode_masked_token_count",
            "denominator_meaning": "active_episode_mass",
        },
        "raw_logratio_histogram": {
            "finite_edges": list(LOGRATIO_EDGES),
            "intervals": "left-inclusive, right-exclusive; outer bins unbounded",
            "counts": [int(total[f"histogram_{index}"]) for index in range(len(LOGRATIO_EDGES) + 1)],
            "denominator": tokens,
        },
    }
