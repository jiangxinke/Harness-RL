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


def ppo_diagnostic_sums(log_ratio, ratio, advantage, denominator, clip_epsilon, *, token_weight=None):
    """Return a fixed vector for SUM reduction, using the actual loss ratio.

    ``advantage`` may be a scalar float (episode-uniform GRPO) or a 1-D tensor
    aligned with ``log_ratio`` (per-decision / per-token credit assignment).
    ``denominator`` is the complete episode's masked token count (or role-weighted
    effective denominator when ``token_weight`` is omitted). When ``token_weight``
    is supplied, objective mass uses ``token_weight`` per active token instead of
    ``1.0 / denominator``.
    Zero/tiny advantages (``abs(adv) <= 1e-8``) contribute no diagnostic mass;
    this also excludes duplicate FSDP padding passes.
    """
    if not math.isfinite(clip_epsilon) or not 0 < clip_epsilon < 1:
        raise ValueError("clip_epsilon must be finite and in (0, 1)")
    if log_ratio.ndim != 1 or ratio.shape != log_ratio.shape:
        raise ValueError("expected equally shaped one-dimensional token ratios")

    values, actual_ratio = log_ratio.detach(), ratio.detach()
    if isinstance(advantage, torch.Tensor):
        adv_tensor = advantage.detach().to(device=values.device, dtype=torch.float64)
        if adv_tensor.ndim == 0:
            adv_val = float(adv_tensor.item())
            if not math.isfinite(adv_val):
                raise ValueError("advantage must be finite")
            if abs(adv_val) <= 1e-8:
                return log_ratio.new_zeros(len(PPO_SUM_FIELDS), dtype=torch.float64)
            adv_tensor = torch.full_like(values, adv_val, dtype=torch.float64)
        elif adv_tensor.shape != values.shape:
            raise ValueError("per-token advantage shape must match log_ratio")
        else:
            if not bool(torch.isfinite(adv_tensor).all()):
                raise ValueError("advantage must be finite")
            if not bool((adv_tensor.abs() > 1e-8).any()):
                return log_ratio.new_zeros(len(PPO_SUM_FIELDS), dtype=torch.float64)
    else:
        if not math.isfinite(advantage):
            raise ValueError("advantage must be finite")
        if abs(advantage) <= 1e-8:
            return log_ratio.new_zeros(len(PPO_SUM_FIELDS), dtype=torch.float64)
        adv_tensor = torch.full_like(values, float(advantage), dtype=torch.float64)

    if token_weight is None:
        if not math.isfinite(denominator) or denominator <= 0:
            raise ValueError("complete episode token denominator must be positive")
        weight_per_token = 1.0 / float(denominator)
    else:
        if not math.isfinite(token_weight) or token_weight <= 0:
            raise ValueError("token_weight must be positive and finite")
        weight_per_token = float(token_weight)

    active = adv_tensor.abs() > 1e-8
    finite = active & torch.isfinite(values) & torch.isfinite(actual_ratio)
    nonfinite = (active & ~(torch.isfinite(values) & torch.isfinite(actual_ratio))).sum(dtype=torch.float64)
    count = finite.sum(dtype=torch.float64)
    pos_mask = finite & (adv_tensor > 0)
    neg_mask = finite & (adv_tensor < 0)
    lower = (finite & (actual_ratio < 1 - clip_epsilon)).sum(dtype=torch.float64)
    upper = (finite & (actual_ratio > 1 + clip_epsilon)).sum(dtype=torch.float64)
    zero = count.new_zeros(())
    clipped_positive = (pos_mask & (actual_ratio > 1 + clip_epsilon)).sum(dtype=torch.float64)
    clipped_negative = (neg_mask & (actual_ratio < 1 - clip_epsilon)).sum(dtype=torch.float64)
    # Half-open bins: [-inf, edge0), [edge0, edge1), ..., [edgeN, inf].
    edges = values.new_tensor(LOGRATIO_EDGES)
    cumulative = (finite[:, None] & (values[:, None] < edges)).sum(0, dtype=torch.float64)
    histogram = torch.diff(torch.cat((zero[None], cumulative, count[None])))
    sums = torch.stack((
        count,
        pos_mask.sum(dtype=torch.float64),
        neg_mask.sum(dtype=torch.float64),
        lower, upper, clipped_positive, clipped_negative,
        (finite & (values < -20)).sum(dtype=torch.float64),
        (finite & (values > 20)).sum(dtype=torch.float64),
        nonfinite,
        (clipped_positive + clipped_negative) * weight_per_token,
        count * weight_per_token,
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
