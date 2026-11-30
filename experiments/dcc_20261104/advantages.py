"""Classification GRPO: normalized strict correctness plus small progress.

A scalar reward cap alone does not cap influence after per-question standard
deviation normalization. Keep the primary binary advantage normalized, while
centering the already bounded partial credit without rescaling it.
"""

from __future__ import annotations

import collections
import math
import statistics


def classification_advantages(episodes):
    if len(episodes) != 64:
        raise ValueError("a round must contain exactly 8 questions x 8 trajectories")
    result, audit = [], collections.defaultdict(lambda: collections.defaultdict(list))
    for offset in range(0, 64, 8):
        group = episodes[offset : offset + 8]
        names = {episode.get("dataset") for episode in group}
        if len(names) != 1 or not names <= {"nba", "finre"}:
            raise ValueError(
                "classification question groups must belong to NBA or FinRE"
            )
        name = next(iter(names))
        indices = [episode["index"] for episode in group]
        if len({index // 8 for index in indices}) != 1 or {
            index % 8 for index in indices
        } != set(range(8)):
            raise ValueError(
                "classification trajectories are not one complete native question group"
            )
        full, partial = [], []
        for episode in group:
            reward = episode["reward"]
            metadata = (episode.get("samples") or [{}])[-1].get("metadata") or {}
            components = metadata.get("reward_components") or {}
            credit = components.get("partial_credit", 0.0)
            cap = 0.3 if name == "nba" else 0.1
            if (
                any(
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    for value in (reward, credit)
                )
                or not 0 <= reward <= 1
                or not 0 <= credit <= cap
            ):
                raise ValueError(
                    "classification rewards and partial credit must be finite and bounded"
                )
            success = float(reward == 1)
            if not math.isclose(reward, success + credit, abs_tol=1e-9):
                raise ValueError(
                    "classification reward must decompose into strict success plus partial credit"
                )
            if success and components.get("accuracy") != 1:
                raise ValueError("strict success requires native official correctness")
            if credit and components.get("accuracy") != 0:
                raise ValueError(
                    "partial credit requires native official incorrectness"
                )
            if (
                "strict_success" in components
                and components["strict_success"] != success
            ):
                raise ValueError(
                    "strict-success diagnostic differs from the training scalar"
                )
            full.append(success)
            partial.append(float(credit))
        mean, std = statistics.mean(full), statistics.pstdev(full)
        progress_mean = statistics.mean(partial)
        primary = [(value - mean) / (std + 1e-6) for value in full]
        progress = [value - progress_mean for value in partial]
        values = [left + right for left, right in zip(primary, progress, strict=True)]
        result.extend(values)
        item = audit[name]
        item["strict_success"].extend(full)
        item["primary_abs"].extend(abs(value) for value in primary)
        item["partial_abs"].extend(abs(value) for value in progress)
        item["groups_with_strict_success"].append(int(any(full)))
        item["partial_only_active_groups"].append(
            int(not any(full) and statistics.pstdev(partial) > 1e-8)
        )
        item["incorrect_positive_with_correct_peer"].append(
            sum(
                value > 1e-8 and not success
                for value, success in zip(values, full, strict=True)
            )
            if any(full)
            else 0
        )
    diagnostics = {
        name: {
            "episodes": len(item["strict_success"]),
            "strict_success_rate": statistics.mean(item["strict_success"]),
            "question_groups": len(item["groups_with_strict_success"]),
            "groups_with_strict_success": sum(item["groups_with_strict_success"]),
            "partial_only_active_groups": sum(item["partial_only_active_groups"]),
            "mean_abs_primary_advantage": statistics.mean(item["primary_abs"]),
            "mean_abs_partial_advantage": statistics.mean(item["partial_abs"]),
            "maximum_abs_partial_advantage": max(item["partial_abs"]),
            "incorrect_positive_with_correct_peer": sum(
                item["incorrect_positive_with_correct_peer"]
            ),
        }
        for name, item in audit.items()
    }
    return result, diagnostics
