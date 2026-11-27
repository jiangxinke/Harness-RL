"""DCC state partitions and credit over observed StackPlanner decisions."""

from __future__ import annotations

import heapq
import json
from collections import defaultdict
from collections.abc import Hashable, Mapping
from dataclasses import asdict, dataclass
from fractions import Fraction
from itertools import combinations, pairwise
from math import fsum, isclose, isfinite, sqrt
from typing import Any


Progress = tuple[int | None, int | None, int | None, int | None]
Fact = tuple[str, str, Any]


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True, slots=True)
class State:
    """Canonical replay snapshot at one original trajectory position.

    Context identifies the task, review target and material/rule versions. Evidence
    and knowledge hold current unit IDs. Verification holds the per-check result,
    objects and reporting status. Progress contains the four saved indicators per
    check. Facts identify the check, field and value of each knowledge record;
    critical is the subset that must agree before distance comparisons. Unknown
    marks positions whose necessary fields cannot be recovered from the log.
    Workflow records Central's observed execution state and action constraints.
    """

    context: Hashable
    phase: str
    evidence: tuple[str, ...]
    knowledge: tuple[str, ...]
    verification: tuple[tuple, ...]
    progress: tuple[tuple[str, Progress], ...]
    critical: tuple[Fact, ...]
    facts: tuple[Fact, ...]
    unknown: bool = False
    workflow: tuple = ()
    environment: tuple = ()

    @property
    def complete(self) -> bool:
        return not self.unknown and all(bit is not None for _, bits in self.progress for bit in bits)

    def signature(self) -> tuple:
        return (
            self.phase,
            _canonical(self.workflow),
            _canonical(self.environment),
            frozenset(self.evidence),
            frozenset(self.knowledge),
            tuple(sorted(map(_canonical, self.verification))),
        )

    def bucket(self) -> tuple:
        return (
            self.context,
            self.phase,
            _canonical(self.workflow),
            _canonical(self.environment),
            frozenset(map(_canonical, self.critical)),
            tuple(sorted(map(_canonical, self.verification))),
            tuple(sorted(self.progress)),
        )


def _checks_by_scope(checks):
    by_scope = defaultdict(list)
    seen = set()
    for check in checks:
        if check.id in seen:
            raise ValueError(f"Duplicate DCC check {check.id!r}")
        seen.add(check.id)
        by_scope[check.scope].append(check.id)
    return tuple(by_scope.values())


def _potential(state, scopes):
    if not scopes or state.unknown:
        return None
    progress = dict(state.progress)
    if len(progress) != len(state.progress):
        raise ValueError("Duplicate DCC progress records")
    potential = Fraction()
    for checks in scopes:
        points = 0
        for check in checks:
            bits = progress.get(check)
            if bits is None or any(bit is None for bit in bits):
                return None
            if len(bits) != 4 or any(bit not in (0, 1) for bit in bits) or any(
                earlier < later for earlier, later in pairwise(bits)
            ):
                raise ValueError(f"Invalid DCC progress for {check!r}: {bits}")
            points += sum(bit * weight for bit, weight in zip(bits, (3, 5, 8, 4), strict=True))
        potential += Fraction(points, 20 * len(scopes) * len(checks))
    return potential


def state_potential(state, checks):
    """Compute the scope-balanced potential, or None when progress is unknown."""
    score = _potential(state, _checks_by_scope(checks))
    return None if score is None else float(score)


def _complete_signature(state, check_ids):
    if state.complete and check_ids.issubset(check for check, _ in state.progress):
        return state.context, state.signature()
    return None


def _exact_partition(states, check_ids, previous):
    nodes = [list(node["occurrences"]) for node in previous.get("exact_nodes", ())]
    prior_states = previous.get("occurrences", ())
    mapping, by_signature, comparable = [], {}, {}
    for node, members in enumerate(nodes):
        state = State(**prior_states[members[0]]["state"])
        if (key := _complete_signature(state, check_ids)) is not None:
            comparable[node] = state
            by_signature[key] = node

    for index, state in enumerate(states, start=len(prior_states)):
        key = _complete_signature(state, check_ids)
        node = by_signature.get(key)
        if node is None:
            node = len(nodes)
            nodes.append([])
            if key is not None:
                by_signature[key] = node
                comparable[node] = state
        elif state.bucket() != comparable[node].bucket():
            raise ValueError("Equal DCC state signatures must have equal saved progress and critical knowledge")
        nodes[node].append(index)
        mapping.append(node)
    return nodes, mapping, comparable


def _intersecting_pairs(nodes, sets):
    """Index pairs sharing a member, including two empty sets."""
    postings = defaultdict(list)
    for node in nodes:
        for key in sets[node] or (None,):
            postings[key].append(node)
    return {pair for posting in postings.values() for pair in combinations(posting, 2)}


def _fact_values(state):
    fields = defaultdict(set)
    for check, field, value in state.facts:
        fields[check, field].add(_canonical(value))
    return fields


def _distance(left_e, right_e, left_k, right_k, alpha):
    union = len(left_e | right_e)
    total = len(left_k) + len(right_k)
    evidence = 1 - len(left_e & right_e) / union if union else 0.0
    knowledge = 1 - 2 * len(left_k & right_k) / total if total else 0.0
    return alpha * evidence + (1 - alpha) * knowledge


def _within_threshold(value, threshold):
    return value <= threshold or isclose(value, threshold, rel_tol=0, abs_tol=1e-15)


def _candidate_distances(nodes, comparable, alpha, threshold):
    evidence = {node: frozenset(comparable[node].evidence) for node in nodes}
    knowledge = {node: frozenset(comparable[node].knowledge) for node in nodes}
    facts = {node: _fact_values(comparable[node]) for node in nodes}
    indexed_pairs = None
    for weight, sets in ((alpha, evidence), (1 - alpha, knowledge)):
        if not _within_threshold(weight, threshold):
            pairs = _intersecting_pairs(nodes, sets)
            indexed_pairs = pairs if indexed_pairs is None else indexed_pairs & pairs
    pairs = combinations(nodes, 2) if indexed_pairs is None else indexed_pairs
    for left, right in pairs:
        common_fields = facts[left].keys() & facts[right].keys()
        if any(facts[left][field] != facts[right][field] for field in common_fields):
            continue
        distance = _distance(evidence[left], evidence[right], knowledge[left], knowledge[right], alpha)
        if _within_threshold(distance, threshold):
            yield left, right, distance


def _complete_link(nodes, candidates):
    members = {node: [node] for node in nodes}
    adjacency = {node: {} for node in nodes}
    queue = []
    for left, right, distance in candidates:
        adjacency[left][right] = adjacency[right][left] = distance
        queue.append((distance, left, right))
    heapq.heapify(queue)

    while queue:
        distance, left, right = heapq.heappop(queue)
        if adjacency[left].get(right) != distance:
            continue
        neighbors = adjacency[left].keys() & adjacency[right].keys()
        linked = {node: max(adjacency[left][node], adjacency[right][node]) for node in neighbors}
        for old in (left, right):
            for node in adjacency[old]:
                adjacency[node].pop(old)
            adjacency[old].clear()
        for node, new_distance in linked.items():
            adjacency[left][node] = adjacency[node][left] = new_distance
            heapq.heappush(queue, (new_distance, min(left, node), max(left, node)))
        members[left].extend(members.pop(right))
    return [sorted(cluster) for cluster in members.values()]


def _distance_partition(size, comparable, previous, alpha, threshold):
    old_size = len(previous.get("exact_nodes", ()))
    buckets = {node: state.bucket() for node, state in comparable.items()}
    reuse = previous.get("merge") == "distance" and (previous["alpha"], previous["threshold"]) == (alpha, threshold)
    changed = {bucket for node, bucket in buckets.items() if node >= old_size or not reuse}
    candidates = defaultdict(list)
    for node, bucket in buckets.items():
        if bucket in changed:
            candidates[bucket].append(node)

    clusters = [node["exact_nodes"] for node in previous.get("nodes", ()) if buckets.get(node["exact_nodes"][0]) not in changed]
    clusters.extend([node] for node in range(old_size, size) if node not in comparable)
    for nodes in candidates.values():
        clusters.extend(_complete_link(nodes, _candidate_distances(nodes, comparable, alpha, threshold)))
    return sorted(clusters, key=lambda cluster: cluster[0])


def _zscores(values):
    if not values or min(values) == max(values):
        return [0.0] * len(values)
    mean = fsum(values) / len(values)
    std = sqrt(fsum((value - mean) ** 2 for value in values) / len(values))
    return [(value - mean) / (std + 1e-4) for value in values]


def _known_conditions(conditions):
    if isinstance(conditions, Mapping):
        return all(_known_conditions(value) for value in conditions.values())
    if isinstance(conditions, (list, tuple)):
        return all(_known_conditions(value) for value in conditions)
    return conditions is not None


def _make_edges(rollouts, positions, prior_decisions):
    edges = []
    seen_decisions = set(prior_decisions)
    for rollout in rollouts:
        identity = rollout["id"]
        episode = rollout.get("episode_id", identity)
        for step, action in enumerate(rollout["actions"]):
            decision = action.get("decision_id")
            if not isinstance(decision, str) or not decision or (episode, decision) in seen_decisions:
                raise ValueError(f"Invalid or repeated sampled decision ID {decision!r}")
            seen_decisions.add((episode, decision))
            origin, destination = positions[identity, step], positions[identity, step + 1]
            edge = {
                **action,
                "rollout": identity,
                "episode_id": episode,
                "production_episode_id": rollout.get("production_episode_id", episode),
                "policy": rollout["policy"],
                "posterior_reference": rollout.get("posterior_reference") is True,
                "step": step,
                "actor_lane": action.get("actor_lane", rollout.get("actor_lane")),
                "source_occurrence": origin["occurrence"],
                "target_occurrence": destination["occurrence"],
                "exact_source": origin["exact_node"],
                "exact_target": destination["exact_node"],
                "source": origin["node"],
                "target": destination["node"],
                "phi_before": None,
                "phi_after": None,
                "reward": None,
                "comparison_group": None,
                "terminal_score": rollout["terminal_score"],
            }
            # Parallel tools share one sampled response and the same two
            # observed states. Their private intermediate order is unknown.
            attempts = action.get("executions") or [{"call": call} for call in action.get("calls") or (None,)]
            for attempt in attempts:
                call = attempt["call"]
                edges.append({**edge, **attempt, "tool_call_id": call.get("id") if call else None})
    return edges


def _assign_progress_rewards(edges, states, scopes, offset):
    potentials = [_potential(state, scopes) for state in states]
    for edge in edges:
        before = potentials[edge["source_occurrence"] - offset]
        after = potentials[edge["target_occurrence"] - offset]
        edge["phi_before"] = None if before is None else float(before)
        edge["phi_after"] = None if after is None else float(after)
        if not edge.get("external_material") and before is not None and after is not None:
            edge["reward"] = float(after - before)


def _check_terminal_scores(trajectories):
    scores = {}
    for row in trajectories:
        terminal = row["terminal_score"]
        if terminal is not None and (not isfinite(terminal) or not 0 <= terminal <= 1):
            raise ValueError(f"{row['id']}: terminal score must be in [0, 1]")
        episode = row["episode_id"]
        key = (True, episode) if row["posterior_reference"] else (False, row["policy"], row["context"], episode)
        if scores.setdefault(key, terminal) != terminal:
            raise ValueError(f"{episode}: terminal score differs between actor lanes")


def terminal_advantages(trajectories):
    """Normalize measured terminal scores among weak episodes in one policy/context."""
    terminal_groups = defaultdict(dict)
    for row in trajectories:
        if not row["posterior_reference"]:
            terminal_groups[row["policy"], row["context"]][row["episode_id"]] = row["terminal_score"]
    by_episode = {}
    for group, scores in terminal_groups.items():
        available = [(episode, score) for episode, score in scores.items() if score is not None]
        advantages = _zscores([score for _, score in available])
        for (episode, _), advantage in zip(available, advantages, strict=True):
            by_episode[group, episode] = advantage
    return {row["id"]: by_episode.get(((row["policy"], row["context"]), row["episode_id"]), 0.0)
            for row in trajectories if not row["posterior_reference"]}


def _score_edges(edges, trajectories, *, group_offset=0):
    terminals = terminal_advantages(trajectories)
    action_groups = defaultdict(dict)
    for edge in edges:
        episode, step = edge["episode_id"], edge["step"]
        reward, conditions = edge["reward"], edge.get("conditions")
        if edge["source"] == edge["target"] and reward not in (None, 0.0):
            raise ValueError("A DCC self-loop cannot change saved progress")
        edge.update(action_advantage=0.0, comparison_group=None)
        if edge.get("posterior_reference") is True:
            edge.update(trajectory_advantage=0.0, advantage=0.0)
            continue
        if (
            reward is not None
            and isinstance(conditions, Mapping)
            and conditions.get("pending") is False
            and {"materials", "tool_permissions", "remaining_graph_steps"} <= conditions.keys()
            and _known_conditions(conditions)
        ):
            group = (edge["source"], edge["policy"], _canonical(edge["actor_lane"]), _canonical(conditions))
            first = action_groups[group].get(episode)
            if first is None or edge.get("decision_order", step) < first.get("decision_order", first["step"]):
                action_groups[group][episode] = edge

    comparison_groups = []
    for (source, policy, _, _), selected in action_groups.items():
        if len(selected) < 2:
            continue
        group_id = group_offset + len(comparison_groups)
        comparison_groups.append({
            "id": group_id,
            "source": source,
            "policy": policy,
            "decisions": [edge["decision_id"] for edge in selected.values()],
        })
        advantages = _zscores([edge["reward"] for edge in selected.values()])
        for edge, advantage in zip(selected.values(), advantages, strict=True):
            edge.update(action_advantage=advantage, comparison_group=group_id)

    for edge in edges:
        if edge.get("posterior_reference") is True:
            continue
        terminal = terminals[edge["rollout"]]
        edge["trajectory_advantage"] = terminal
        edge["advantage"] = terminal + 0.5 * edge["action_advantage"]
    return comparison_groups


def _build_graph(rollouts, checks, distance=None, *, score, previous=None):
    scopes = _checks_by_scope(checks)
    merge = "exact" if distance is None else "distance"
    if previous is not None:
        if previous.get("score") is not score:
            raise ValueError("Rebuild DCC graphs from their observations before changing scoring mode or appending a legacy graph")
        if previous["check_scopes"] != scopes:
            raise ValueError("DCC graph extension requires the original check definitions")
    previous = previous if previous is not None else {}
    rollouts = tuple(rollouts)
    historical_trajectories = previous.get("trajectories", [])
    offset = len(previous.get("occurrences", ()))
    trajectories = []
    seen = {item["id"] for item in historical_trajectories}
    states, locations = [], []
    original_steps = {}
    for rollout in rollouts:
        identity = rollout["id"]
        snapshots = rollout["states"]
        if identity in seen:
            raise ValueError(f"Duplicate DCC trajectory {identity!r}")
        if len(snapshots) != len(rollout["actions"]) + 1:
            raise ValueError(f"{identity}: every DCC decision needs two state endpoints")
        if any(state.context != snapshots[0].context for state in snapshots):
            raise ValueError(f"{identity}: DCC context changed during rollout")
        seen.add(identity)
        states.extend(snapshots)
        locations.extend((identity, step) for step in range(len(snapshots)))
        for step, action in enumerate(rollout["actions"]):
            original_steps[identity, step] = {"decision_id": action["decision_id"], "decision_order": action.get("decision_order", step)}
        terminal_occurrence = offset + len(states) - 1 if rollout.get("episode_terminal") else None
        trajectories.append({
            "id": identity,
            "episode_id": rollout.get("episode_id", identity),
            "production_episode_id": rollout.get("production_episode_id", rollout.get("episode_id", identity)),
            "policy": rollout["policy"],
            "posterior_reference": rollout.get("posterior_reference") is True,
            "context": snapshots[0].context,
            "terminal_score": rollout["terminal_score"],
            "termination": rollout.get("termination"),
            "terminal_occurrence": terminal_occurrence,
        })

    _check_terminal_scores(historical_trajectories + trajectories)
    check_ids = {check for scope in scopes for check in scope}
    exact_nodes, exact_mapping, comparable = _exact_partition(states, check_ids, previous)
    if distance is None:
        clusters = [[node] for node in range(len(exact_nodes))]
    else:
        clusters = _distance_partition(len(exact_nodes), comparable, previous, *distance)
    merged_mapping = {exact: node for node, cluster in enumerate(clusters) for exact in cluster}
    positions = {
        (row["rollout"], row["step"]): dict(row, node=merged_mapping[row["exact_node"]])
        for row in previous.get("state_mapping", ())
    }
    for index, ((rollout, step), exact_node) in enumerate(zip(locations, exact_mapping, strict=True), start=offset):
        positions[rollout, step] = {
            "rollout": rollout,
            "step": step,
            "occurrence": index,
            **original_steps.get((rollout, step), {}),
            "exact_node": exact_node,
            "node": merged_mapping[exact_node],
        }
    occurrences = [
        dict(positions[row["rollout"], row["step"]], state=row["state"])
        for row in previous.get("occurrences", ())
    ]
    occurrences.extend(dict(positions[location], state=asdict(state))
                       for location, state in zip(locations, states, strict=True))
    historical_edges = previous.get("edges", [])
    edges = _make_edges(rollouts, positions, ((edge["episode_id"], edge["decision_id"]) for edge in historical_edges))
    topology_changed = any(merged_mapping[exact] != node["id"]
                           for node in previous.get("nodes", ()) for exact in node["exact_nodes"])
    shared_cohort = False
    if score:
        _assign_progress_rewards(edges, states, scopes, offset)
        historical_cohorts = {
            (row["policy"], row["context"]) for row in historical_trajectories if not row["posterior_reference"]
        }
        shared_cohort = any(
            not row["posterior_reference"] and (row["policy"], row["context"]) in historical_cohorts
            for row in trajectories
        )
    if topology_changed or shared_cohort:
        historical_edges = [
            dict(edge, source=merged_mapping[edge["exact_source"]], target=merged_mapping[edge["exact_target"]])
            for edge in historical_edges
        ]
    comparison_groups = []
    if score:
        if topology_changed or shared_cohort:
            comparison_groups = _score_edges(historical_edges + edges, historical_trajectories + trajectories)
        else:
            historical_groups = previous.get("comparison_groups", [])
            comparison_groups = historical_groups + _score_edges(edges, trajectories, group_offset=len(historical_groups))
    return {
        "merge": merge,
        "score": score,
        "posterior_checks_available": bool(scopes),
        "check_scopes": scopes,
        "trajectories": historical_trajectories + trajectories,
        "occurrences": occurrences,
        "exact_nodes": [{"id": node, "occurrences": members} for node, members in enumerate(exact_nodes)],
        "nodes": [{"id": node, "exact_nodes": cluster} for node, cluster in enumerate(clusters)],
        "state_mapping": list(positions.values()),
        "edges": historical_edges + edges,
        "comparison_groups": comparison_groups,
    }


def build_exact_graph(rollouts, checks, *, score=False, previous=None):
    """Group complete snapshots by context, workflow and (p, E, K, V).

    Each rollout supplies id, policy, terminal_score, states and actions. Split
    actor lanes use an additional shared episode_id. Each action supplies its
    decision_id and may carry receipts and any other raw execution fields.
    Mark the original episode's terminal lane with episode_terminal=True to
    preserve its terminal occurrence independently of the merged state. For
    local comparisons supply known conditions (materials, permissions and budgets),
    with pending=False only when no tool call is outstanding. actor_lane identifies
    comparable actor roles. decision_order can specify absolute episode order when
    there are multiple lanes of the same role. Set external_material for edges
    affected by independently delivered inputs.

    Rollouts marked posterior_reference share the graph topology and retain
    their measured rewards. Training advantage comparisons use the other rollouts.

    Use score=False to build topology and preserve raw outcomes without scoring.
    Supply previous to append under unchanged check definitions and scoring mode.
    Original occurrence and exact node IDs remain valid after the append.
    """
    return _build_graph(rollouts, checks, score=score, previous=previous)


def build_distance_graph(rollouts, checks, *, alpha, threshold, score=False, previous=None):
    """Apply complete linkage to complete snapshots, with optional edge scoring."""
    if not 0 < alpha < 1 or not 0 <= threshold <= 1:
        raise ValueError("DCC distance grouping requires 0 < alpha < 1 and 0 <= threshold <= 1")
    graph = _build_graph(rollouts, checks, distance=(alpha, threshold), score=score, previous=previous)
    return dict(graph, alpha=alpha, threshold=threshold)
