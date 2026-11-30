"""Host-side dataset routing for a single Central-only mixed GRPO policy."""

from __future__ import annotations

import collections
import hashlib
import json
import math
import os
import random
import statistics
from contextlib import contextmanager
from pathlib import Path


class CoverageSampler:
    """Dataset-balanced, stratified epochs; state belongs to one consumed batch.

    A dataset is traversed without replacement before its next epoch. Strata
    interleave while nonempty; minority strata are not silently oversampled.
    Any epoch-boundary duplicate within the current question batch is deferred.
    """

    def __init__(self, rows, seed, state=None, *, protocol="coverage-stratified-v2"):
        if protocol not in {"coverage-stratified-v1", "coverage-stratified-v2"}:
            raise ValueError("unsupported coverage sampling protocol")
        self.version = 1 if protocol.endswith("-v1") else 2
        self.rows = rows
        self.buckets = collections.defaultdict(list)
        identities = []
        configs = {}
        for index, row in enumerate(rows):
            name = row.get("_training_dataset")
            task = row.get("metadata", {}).get("benchmark_task", {})
            if not name or not row.get("_training_config") or not task.get("id"):
                raise ValueError("coverage sampler requires tagged native task identities")
            stratum = str(row.get("_training_stratum", "all"))
            path = Path(row["_training_config"])
            if str(path) not in configs:
                configs[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
            identities.append((name, task["id"], stratum,
                               hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
                               configs[str(path)]))
            self.buckets[name].append(index)
        if not identities or len(identities) != len({(item[0], item[1]) for item in identities}):
            raise ValueError("coverage sampler requires nonempty unique dataset/task IDs")
        self.fingerprint = hashlib.sha256(json.dumps(identities).encode()).hexdigest()
        self.rng = random.Random(seed)
        self.pending = {name: [] for name in self.buckets}
        self.epochs = {name: 0 for name in self.buckets}
        self.exposures = {name: 0 for name in self.buckets}
        if state is not None:
            if state.get("version") != self.version or state.get("fingerprint") != self.fingerprint:
                raise ValueError("question sampler state does not match the data inventory")
            def tuples(value):
                return tuple(tuples(item) for item in value) if isinstance(value, list) else value
            self.rng.setstate(tuples(state["rng_state"]))
            for name in self.buckets:
                queue = state["pending"][name]
                if len(queue) != len(set(queue)) or set(queue) - set(self.buckets[name]):
                    raise ValueError("question sampler queue contains foreign or duplicate rows")
                self.pending[name] = list(queue)
                self.epochs[name] = state["epochs"][name]
                self.exposures[name] = state["exposures"][name]

    def _refill(self, name):
        strata = collections.defaultdict(list)
        for index in self.buckets[name]:
            strata[str(self.rows[index].get("_training_stratum", "all"))].append(index)
        names = sorted(strata)
        self.rng.shuffle(names)
        for values in strata.values():
            self.rng.shuffle(values)
        if self.version == 2:
            # Spread every stratum across the whole epoch at its true share.
            # Equal round-robin exhausts small strata near the beginning and
            # creates a majority-only curriculum at the end of each epoch.
            positions = []
            for key in names:
                values = strata[key]
                positions.extend(((offset + self.rng.random()) / len(values), index)
                                 for offset, index in enumerate(values))
            self.pending[name].extend(index for _, index in sorted(positions))
            self.epochs[name] += 1
            return
        while any(strata.values()):
            for key in names:
                if strata[key]:
                    self.pending[name].append(strata[key].pop())
        self.epochs[name] += 1

    def sample(self, step, count=8):
        names = sorted(self.buckets)
        if len(names) > count:
            raise ValueError("question batch must cover every dataset")
        minimum, extra = divmod(count, len(names))
        names = names[step % len(names):] + names[:step % len(names)]
        selected = []
        for offset, name in enumerate(names):
            quota = minimum + (offset < extra)
            if len(self.buckets[name]) < quota:
                raise ValueError("dataset has fewer unique questions than its batch quota")
            for _ in range(quota):
                if not self.pending[name]:
                    self._refill(name)
                queue = self.pending[name]
                while queue[0] in selected:
                    queue.append(queue.pop(0))
                selected.append(queue.pop(0))
                self.exposures[name] += 1
        self.rng.shuffle(selected)
        return selected

    def state_dict(self):
        # Deep copy: a prefetched sampler must not mutate a consumed checkpoint.
        return json.loads(json.dumps({
            "version": self.version, "fingerprint": self.fingerprint,
            "rng_state": self.rng.getstate(), "pending": self.pending,
            "epochs": self.epochs, "exposures": self.exposures,
        }))

    def statistics(self):
        return {name: {"question_exposures": self.exposures[name],
                       "question_epochs": self.exposures[name] / len(self.buckets[name]),
                       "rows": len(self.buckets[name])} for name in self.buckets}


def scheduled_learning_rate(base, step, total, warmup=5):
    if base <= 0 or total < 1 or not 0 <= step < total or warmup < 0:
        raise ValueError("invalid learning-rate schedule")
    warmup = min(warmup, total)
    if step < warmup:
        return base * (step + 1) / warmup
    progress = (step - warmup) / max(total - warmup - 1, 1)
    return base * (0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2)


def sample_questions(rows, rng, step, count=8):
    """Rotate the extra slots: 3/3/2 becomes exactly balanced every 3 rounds."""
    names = {row.get("_training_dataset") for row in rows}
    if names == {None}:
        return rng.sample(range(len(rows)), count)
    if None in names or "" in names:
        raise ValueError("mixed rows must all declare a dataset")
    names = sorted(names)
    if len(names) > count:
        raise ValueError("question batch must cover every dataset")
    buckets = {name: [] for name in names}
    for index, row in enumerate(rows):
        if not row.get("_training_config"):
            raise ValueError("mixed row requires an explicit dataset configuration")
        buckets[row["_training_dataset"]].append(index)
    minimum, extra = divmod(count, len(names))
    rotation = names[step % len(names) :] + names[: step % len(names)]
    selected = []
    for offset, name in enumerate(rotation):
        quota = minimum + (offset < extra)
        if len(buckets[name]) < quota:
            raise ValueError(f"not enough unique questions in {name}")
        selected.extend(rng.sample(buckets[name], quota))
    rng.shuffle(selected)
    return selected


@contextmanager
def dataset_configuration(row):
    """A process worker owns one entire native episode; restore its config after it."""
    path = row.get("_training_config")
    if not path:
        yield
        return
    if not Path(path).is_file():
        raise ValueError("dataset training configuration does not exist")
    previous = os.environ.get("SP_TRAINING_RESOLVED_CONFIG")
    os.environ["SP_TRAINING_RESOLVED_CONFIG"] = str(path)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("SP_TRAINING_RESOLVED_CONFIG", None)
        else:
            os.environ["SP_TRAINING_RESOLVED_CONFIG"] = previous


def dataset_metrics(episodes):
    groups = collections.defaultdict(list)
    for episode in episodes:
        groups[episode.get("dataset", "single")].append(episode)
    result = {}
    for name, items in sorted(groups.items()):
        rewards = [e["reward"] for e in items]
        terminations = collections.Counter(
            (e["samples"][-1].get("metadata") or {}).get("termination", "unknown")
            if e["samples"]
            else "no_segments"
            for e in items
        )
        question_groups = collections.defaultdict(list)
        components = collections.defaultdict(list)
        for ordinal, item in enumerate(items):
            question_groups[item.get("index", ordinal * 8) // 8].append(item["reward"])
            metadata = (item["samples"][-1].get("metadata") or {}) if item["samples"] else {}
            for key, value in metadata.get("reward_components", {}).items():
                if isinstance(value, (int, float)) and math.isfinite(value):
                    components[key].append(value)
        deviations = [statistics.pstdev(values) for values in question_groups.values()]
        result[name] = {
            "episodes": len(items),
            "reward_mean": statistics.mean(rewards),
            "reward_std": statistics.pstdev(rewards),
            "zero_reward_rate": sum(r == 0 for r in rewards) / len(rewards),
            "termination_counts": dict(terminations),
            "central_segments": sum(len(e["samples"]) for e in items),
            "completion_rate": terminations.get("completed", 0) / len(items),
            "question_groups": len(question_groups),
            "active_question_group_rate": sum(x > 1e-8 for x in deviations) / len(deviations),
            "within_question_reward_std": statistics.mean(deviations),
            "reward_components": {key: statistics.mean(values) for key, values in components.items()},
            "reward_component_episodes": {key: len(values) for key, values in components.items()},
            "empty_predictions": sum(components.get("empty_prediction", [])),
            "empty_prediction_rate": sum(components.get("empty_prediction", [])) / len(items),
            "episode_seconds_mean": statistics.mean(e.get("seconds", 0) for e in items),
        }
        if components.get("accuracy"):
            # reward_components retains conditional component means and their
            # observation counts. Classification accuracy must also expose the
            # full rollout denominator, including failed policy deliveries.
            result[name]["native_accuracy_all_episodes"] = sum(components["accuracy"]) / len(items)
            result[name]["native_accuracy_observed_episodes"] = len(components["accuracy"])
    return result


def rollout_quality_issues(episodes, limits):
    """Optional per-dataset stop gate; never drop, repair or resample failures."""
    if not limits:
        return []
    supported = {
        "minimum_completion_rate": ("completion_rate", True),
        "maximum_empty_prediction_rate": ("empty_prediction_rate", False),
        "minimum_active_question_group_rate": ("active_question_group_rate", True),
    }
    if not isinstance(limits, dict) or set(limits) - supported.keys():
        raise ValueError("unsupported rollout quality limit")
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not math.isfinite(value) or not 0 <= value <= 1 for value in limits.values()):
        raise ValueError("rollout quality limits must be finite fractions")
    if not episodes:
        return ["no collected episodes"]
    issues = []
    for name, measured in dataset_metrics(episodes).items():
        for key, threshold in limits.items():
            metric, minimum = supported[key]
            if metric == "empty_prediction_rate" and measured["reward_component_episodes"].get("empty_prediction", 0) < measured["termination_counts"].get("completed", 0):
                issues.append(f"{name}: completed predictions lack empty-answer diagnostics")
            elif (measured[metric] < threshold if minimum else measured[metric] > threshold):
                issues.append(f"{name}: {metric}={measured[metric]:.6g} violates {key}={threshold:.6g}")
    return issues
