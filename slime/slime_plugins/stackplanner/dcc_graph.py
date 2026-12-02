"""DCC state partitions and credit over observed StackPlanner decisions."""

from __future__ import annotations

import heapq
import json
import re
from collections import defaultdict
from collections.abc import Hashable, Mapping
from dataclasses import asdict, dataclass
from math import fsum, isfinite, sqrt
from typing import Any


FOREST_SCHEMA = 14
ZERO_TERMINAL_TAU_MIN = 0.02

_EPHEMERAL_ID_RE = re.compile(
    r"\b(?:run|thread|user)-[0-9a-f]{8,64}\b"
    r"|\bspact_[A-Za-z0-9_-]{6,}\b"
    r"|\bchatcmpl-tool-[A-Za-z0-9_-]{6,}\b"
    r"|\bcall_[A-Za-z0-9_-]{8,}\b"
    r"|\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    re.I,
)


def sanitize_ephemeral_ids(value: Any) -> Any:
    """Strip per-episode random runtime/memory IDs without altering logical content."""
    if isinstance(value, str):
        return _EPHEMERAL_ID_RE.sub("<id>", value)
    if isinstance(value, Mapping):
        dropped = {"id", "tool_call_id", "entry_id", "action_id", "task_id", "run_id", "thread_id", "user_id",
                   "timestamp", "created_at", "updated_at"}
        return {k: sanitize_ephemeral_ids(v) for k, v in value.items() if k not in dropped}
    if isinstance(value, list):
        return [sanitize_ephemeral_ids(v) for v in value]
    if isinstance(value, tuple):
        return tuple(sanitize_ephemeral_ids(v) for v in value)
    return value


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True, slots=True)
class State:
    """Current grounded team information, independent of reward/path history.

    Proof paths, acquisition milestones and credit stay on the occurrence/event
    ledger. They must never become semantic facts or split equivalent states.
    """
    context: Hashable
    phase: str
    facts: tuple
    verification: tuple
    unknown: bool = False

    def __post_init__(self):
        if any(fact[0] == "check progress" for fact in self.facts):
            raise ValueError("Recompute DCC state from raw rollout traces: reward milestones are not state facts")

    @property
    def complete(self):
        return not self.unknown

    def signature(self):
        return (self.phase, tuple(sorted(map(_canonical, self.facts))),
                tuple(sorted(map(_canonical, self.verification))))


def checks_by_scope(checks):
    by_scope = defaultdict(list)
    seen = set()
    for check in checks:
        if check.id in seen:
            raise ValueError(f"Duplicate DCC check {check.id!r}")
        seen.add(check.id)
        by_scope[check.scope].append(check.id)
    return tuple(by_scope.values())


def _exact_partition(states, previous):
    nodes = [list(node["occurrences"]) for node in previous.get("exact_nodes", ())]
    prior_states = previous.get("occurrences", ())
    mapping, by_signature, comparable = [], {}, {}
    for node, members in enumerate(nodes):
        state = State(**prior_states[members[0]]["state"])
        if state.complete:
            key = state.context, state.signature()
            comparable[node] = state
            by_signature[key] = node

    for index, state in enumerate(states, start=len(prior_states)):
        key = (state.context, state.signature()) if state.complete else None
        node = by_signature.get(key)
        if node is None:
            node = len(nodes)
            nodes.append([])
            if key is not None:
                by_signature[key] = node
                comparable[node] = state
        nodes[node].append(index)
        mapping.append(node)
    return nodes, mapping, comparable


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


def _observed_model(action, lane):
    sampled = action.get("sampled") or {}
    return action.get("request_model") or sampled.get("policy_checkpoint") or lane.get("model")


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
            # One sampled response is one action. Its attempts share the
            # observed endpoints and stay attached to the decision edge.
            edges.append({
                **action,
                "executions": action.get("executions") or [{"call": call} for call in action.get("calls") or ()],
                "rollout": identity,
                "episode_id": episode,
                "production_episode_id": rollout.get("production_episode_id", episode),
                "behavior_policy_version": (action.get("sampled") or {}).get("policy_version"),
                "model": _observed_model(action, rollout),
                "policy": rollout["policy"],
                "policy_complete": rollout.get("policy_complete", True),
                "posterior_reference": rollout.get("posterior_reference") is True,
                "step": step,
                "actor_lane": action.get("actor_lane", rollout.get("actor_lane")),
                "source_occurrence": origin["occurrence"],
                "target_occurrence": destination["occurrence"],
                "exact_source": origin["exact_node"],
                "exact_target": destination["exact_node"],
                "source": origin["node"],
                "target": destination["node"],
                "reward": None,
                "comparison_group": None,
                "terminal_score": rollout["terminal_score"],
            })
    return edges


def _conserve_rewards(edges, trajectories):
    by_episode = defaultdict(list)
    for edge in edges:
        edge["conserved_reward"] = edge["conserved_return"] = None
        by_episode[edge["episode_id"]].append(edge)
    empty = {row["episode_id"] for row in trajectories if row.get("empty_checks")}
    incomplete = {row["episode_id"] for row in trajectories if row.get("missing")}
    for episode, steps in by_episode.items():
        finals = [step for step in steps if step.get("terminal_delivery")]
        reasons = []
        if episode in incomplete:
            reasons.append("incomplete_episode")
        if len(finals) != 1:
            reasons.append("terminal_delivery_unresolved")
        if episode in empty:
            reasons.append("empty_check_set")
        if any(step["reward"] is None for step in steps):
            reasons.append("incomplete_process_rewards")
        terminal = steps[0]["terminal_score"]
        if terminal is None:
            reasons.append("terminal_score_unavailable")
        for step in steps:
            step["conservation_missing"] = reasons
        if reasons:
            continue
        final, = finals
        for step in steps:
            step["conserved_reward"] = step["reward"]
        final["conserved_reward"] = terminal - fsum(step["reward"] for step in steps if step is not final)
        # Undiscounted team return from each decision's request. The terminal
        # residual belongs to the delivery, even if an artifact was authored early.
        remaining = 0.0
        for step in sorted(steps, key=lambda row: row["decision_order"], reverse=True):
            remaining += step["conserved_reward"]
            step["conserved_return"] = remaining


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
        if not row["posterior_reference"] and row.get("policy_complete", True):
            episode = row.get("production_episode_id", row["episode_id"])
            scores = terminal_groups[row["policy"], row["context"]]
            scores.setdefault(episode, set()).add(row["terminal_score"])
    by_episode = {}
    for group, scores in terminal_groups.items():
        available = [(episode, next(iter(values))) for episode, values in scores.items()
                     if len(values) == 1 and None not in values]
        advantages = _zscores([score for _, score in available])
        for (episode, _), advantage in zip(available, advantages, strict=True):
            by_episode[group, episode] = advantage
    return {row["id"]: by_episode.get(((row["policy"], row["context"]), row.get("production_episode_id", row["episode_id"])), 0.0)
            for row in trajectories if not row["posterior_reference"]}


def _action_phase(row, conditions):
    """Bucket step budget into coarse action phases rather than exact remaining steps."""
    if row.get("terminal_delivery"):
        return "terminal"
    remaining = conditions.get("remaining_graph_steps")
    if isinstance(remaining, (int, float)) and not isinstance(remaining, bool):
        if remaining <= 0:
            return "exhausted"
        if remaining <= 1:
            return "final"
        return "active"
    return "active"


def _comparison_conditions(row, conditions):
    """Normalize local comparison conditions by removing random IDs and exact remaining steps."""
    normalized = {
        k: sanitize_ephemeral_ids(v)
        for k, v in conditions.items()
        if k != "remaining_graph_steps"
    }
    normalized["action_phase"] = _action_phase(row, conditions)
    return normalized


def _guarded_zscores(values, *, zero_terminal_group: bool, tau_min: float = ZERO_TERMINAL_TAU_MIN):
    if not values or min(values) == max(values):
        return [0.0] * len(values)
    spread = max(values) - min(values)
    mean = fsum(values) / len(values)
    std = sqrt(fsum((value - mean) ** 2 for value in values) / len(values))
    if zero_terminal_group and tau_min > 0 and spread < tau_min:
        # Prevent tiny process-reward noise in 0/8 or 8/8 cohorts from exploding to ±1.0.
        scale = max(std, tau_min)
        return [(value - mean) / scale for value in values]
    return [(value - mean) / (std + 1e-4) for value in values]


def _score_decisions(edges, trajectories, *, group_offset=0, tau_min=ZERO_TERMINAL_TAU_MIN):
    terminals = terminal_advantages(trajectories)
    action_groups = defaultdict(dict)
    for row in edges:
        episode, step = row["production_episode_id"], row["step"]
        reward, conditions = row["reward"], row.get("conditions")
        row.update(action_advantage=0.0, comparison_group=None)
        if row.get("posterior_reference") is True:
            row.update(trajectory_advantage=0.0, advantage=0.0)
            continue
        if (
            row.get("policy_complete", True) and row.get("local_eligible", True) and reward is not None
            and row.get("actor_lane") and row.get("goal") and isinstance(conditions, Mapping) and conditions.get("visible_input")
            and conditions.get("pending") is False
            and {"materials", "tool_permissions", "tool_choice", "remaining_graph_steps"} <= conditions.keys()
            and _known_conditions(conditions)
        ):
            normalized = _comparison_conditions(row, conditions)
            group = (row["source"], row["policy"], _canonical(row["actor_lane"]),
                     _canonical((row["goal"], normalized)))
            first = action_groups[group].get(episode)
            if first is None or (row.get("branch_order", 0), step) < (first.get("branch_order", 0), first["step"]):
                action_groups[group][episode] = row

    comparison_groups = []
    for (source, policy, lane_key, _), selected in action_groups.items():
        if len(selected) < 2:
            continue
        rows = list(selected.values())
        group_id = group_offset + len(comparison_groups)
        zero_terminal_group = all(abs(terminals.get(row["rollout"], 0.0)) <= 1e-12 for row in rows)
        rewards = [row["reward"] for row in rows]
        advantages = _guarded_zscores(rewards, zero_terminal_group=zero_terminal_group, tau_min=tau_min)
        comparison_groups.append({
            "id": group_id,
            "source": source,
            "policy": policy,
            "actor_lane": rows[0].get("actor_lane"),
            "action_phase": _action_phase(rows[0], rows[0].get("conditions") or {}),
            "zero_terminal_guarded": bool(zero_terminal_group and tau_min > 0 and (max(rewards) - min(rewards)) < tau_min),
            "decisions": [(row["episode_id"], row["decision_id"]) for row in rows],
        })
        for row, advantage in zip(rows, advantages, strict=True):
            row.update(action_advantage=advantage, comparison_group=group_id)

    for row in edges:
        if row.get("posterior_reference") is True:
            continue
        terminal = terminals[row["rollout"]]
        row["trajectory_advantage"] = terminal
        row["advantage"] = terminal + 0.5 * row["action_advantage"]
    return comparison_groups


def build_graph(rollouts, checks, *, merge="exact", threshold=0.85, conclusion_weight=2.0, model=None, score=False, previous=None, judge_fn=None):
    from .dcc_merge import partition
    scopes = checks_by_scope(checks)

    if previous is not None:
        if previous.get("schema") != FOREST_SCHEMA or previous.get("score") is not score:
            raise ValueError("Rebuild DCC graphs from raw rollout traces before changing scoring mode or appending a legacy graph")
        if previous["check_scopes"] != scopes:
            raise ValueError("DCC graph extension requires the original check definitions")
    previous = previous if previous is not None else {}
    rollouts = tuple(rollouts)
    questions = dict(previous.get("questions", {}))
    for lane in rollouts:
        questions[_canonical(lane["states"][0].context)] = lane.get("question", "")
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
        for step in range(len(snapshots)):
            action = rollout["actions"][step] if step < len(rollout["actions"]) else {}
            request = action.get("request", {})
            original_steps[identity, step] = {
                "model": _observed_model(action or (rollout["actions"] or [{}])[-1], rollout),
                "boundary": rollout.get("event_boundaries", {}).get(step),
                "supports": rollout.get("observation_supports", {}).get(step, []),
                "decision_id": action.get("decision_id"), "decision_order": action.get("decision_order", step),
                "episode_id": rollout.get("episode_id", identity), "branch": rollout.get("branch"),
                "role": rollout.get("role"), "archive_row": request.get("archive_row"),
                "archive_message_index": request.get("archive_message_index"),
            }
        delivery = next((i for i, action in enumerate(rollout["actions"]) if action.get("terminal_delivery")), None)
        terminal_occurrence = offset + len(states) - len(snapshots) + delivery + 1 if delivery is not None else None
        trajectories.append({
            "id": identity,
            "episode_id": rollout.get("episode_id", identity),
            "production_episode_id": rollout.get("production_episode_id", rollout.get("episode_id", identity)),
            "policy": rollout["policy"],
            "posterior_reference": rollout.get("posterior_reference") is True,
            "policy_complete": rollout.get("policy_complete", True),
            "empty_checks": not bool(scopes),
            "context": snapshots[0].context,
            "terminal_score": rollout["terminal_score"],
            "role": rollout.get("role"),
            "model": rollout.get("model"),
            "branch": rollout.get("branch"),
            "goal": rollout.get("goal"),
            "parent_decision_id": rollout.get("parent_decision_id"),
            "parent_tool_call_id": rollout.get("parent_tool_call_id"),
            "missing": rollout.get("missing", ()),
            "additional_proofs": rollout.get("additional_proofs", {}),
            "causal_events": rollout.get("causal_events", ()),
            "team_events": rollout.get("team_events", ()),
            "unowned_executions": rollout.get("unowned_executions", ()),
            "termination": rollout.get("termination"),
            "terminal_occurrence": terminal_occurrence,
        })

    _check_terminal_scores(historical_trajectories + trajectories)
    exact_nodes, exact_mapping, comparable = _exact_partition(states, previous)
    semantic_observations = defaultdict(list)
    for row in previous.get("occurrences", ()):
        semantic_observations[row["exact_node"]].append(row)
    for occurrence, (location, exact_node) in enumerate(zip(locations, exact_mapping, strict=True), start=offset):
        semantic_observations[exact_node].append(dict(original_steps[location], occurrence=occurrence,
                                                     rollout=location[0], step=location[1]))
    semantic_metadata = {}
    clusters, comparisons = partition(len(exact_nodes), comparable, merge, threshold, conclusion_weight,
                                      model, previous.get("comparisons", {}), questions,
                                      observations=semantic_observations, semantic_metadata=semantic_metadata, judge_fn=judge_fn)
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
    for edge in edges:
        edge["reward"] = edge.get("process_reward") if score else None
    topology_changed = any(merged_mapping[exact] != node["id"]
                           for node in previous.get("nodes", ()) for exact in node["exact_nodes"])
    if topology_changed:
        historical_edges = [
            dict(edge, source=merged_mapping[edge["exact_source"]], target=merged_mapping[edge["exact_target"]])
            for edge in historical_edges
        ]
    comparison_groups = []
    if score:
        _conserve_rewards(edges, trajectories)
        historical_cohorts = {(r["policy"], r["context"]) for r in historical_trajectories if not r["posterior_reference"]}
        shared_cohort = any(not r["posterior_reference"] and (r["policy"], r["context"]) in historical_cohorts
                            for r in trajectories)
        if topology_changed or shared_cohort:
            if not topology_changed:
                historical_edges = [dict(edge) for edge in historical_edges]
            comparison_groups = _score_decisions(historical_edges + edges, historical_trajectories + trajectories)
        else:
            comparison_groups = list(previous.get("comparison_groups", ()))
            comparison_groups.extend(_score_decisions(edges, trajectories, group_offset=len(comparison_groups)))
    return {
        "schema": FOREST_SCHEMA, "questions": questions, "comparisons": comparisons,
        "state_representation": "current-grounded-team-information-v1",
        "merge_settings": dict(model=model, threshold=threshold, conclusion_weight=conclusion_weight),
        **({"semantic_equivalence": semantic_metadata} if semantic_metadata else {}),
        "statistics": _statistics(occurrences, historical_trajectories + trajectories, len(historical_edges) + len(edges)),
        "merge": merge,
        "score": score,
        "edge_unit": "decision",
        "posterior_checks_available": bool(scopes),
        "check_scopes": scopes,
        "episode_scores": {row["episode_id"]: row["terminal_score"] for row in historical_trajectories + trajectories},
        "trajectories": historical_trajectories + trajectories,
        "occurrences": occurrences,
        "exact_nodes": [{"id": node, "occurrences": members} for node, members in enumerate(exact_nodes)],
        "nodes": [{"id": node, "exact_nodes": cluster} for node, cluster in enumerate(clusters)],
        "state_mapping": list(positions.values()),
        "edges": historical_edges + edges,
        "comparison_groups": comparison_groups,
    }


def _statistics(occurrences, trajectories, edge_count):
    lanes = {row["id"]: row for row in trajectories}
    episodes, models = defaultdict(set), defaultdict(set)
    initial = {lanes[row["rollout"]]["episode_id"]: set(map(_canonical, row["state"]["facts"] + row["state"]["verification"]))
               for row in occurrences if row["step"] == 0 and lanes[row["rollout"]]["role"] == "central"}
    intermediate = defaultdict(set)
    for row in occurrences:
        node, state = row["node"], row["state"]
        lane = lanes[row["rollout"]]
        episodes[node].add(lane["production_episode_id"])
        if row.get("model"):
            models[node].add(row["model"])
        progress = set(map(_canonical, state["facts"] + state["verification"]))
        if state["phase"] == "ongoing" and progress - initial.get(lane["episode_id"], set()) and not state["unknown"]:
            intermediate[node].add(lane["production_episode_id"])
    memberships = sum(map(len, episodes.values()))
    shared = sum(len(members) > 1 for members in intermediate.values())
    return dict(observations=len(occurrences), nodes=len(episodes), action_edges=edge_count,
                within_episode_compression=len(occurrences)-memberships,
                cross_episode_compression=memberships-len(episodes),
                cross_model_nodes=sum(len(m) > 1 for m in models.values()),
                intermediate_shared_nodes=shared, intermediate_nodes=len(intermediate),
                intermediate_node_share=shared / len(intermediate) if intermediate else None)
