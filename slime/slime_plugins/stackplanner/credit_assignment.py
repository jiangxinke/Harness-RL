"""Unified multi-role credit assignment operators for StackPlanner RL training.

Provides a single ``compute_batch_advantages(episodes, config)`` entry point
returning ``dict[(episode_id, decision_id), float]`` across five methods:

- ``grpo``: Episode-level strict-binary group z-score shared by all roles.
- ``gigpo``: Role-isolated anchor step-group discounted return advantages.
- ``g2po``: Role-isolated exact observation-graph node + edge advantages.
- ``graphpo``: Role-isolated semantic quotient-graph correctness + efficiency.
- ``potential_rl``: Preserved ``dcc_replay`` + ``dcc_graph`` causal potential
  attribution supporting ``exact``/``embedding`` merging and ``local``/``conserved``
  credit with zero-terminal variance protection.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .config import TrainingConfig
from .dcc_graph import ZERO_TERMINAL_TAU_MIN, State, build_graph, sanitize_ephemeral_ids
from .dcc_replay import replay_group
from .dcc_semantic_equivalence import conflicts as state_conflicts
from .dcc_semantic_equivalence import summarize as state_summary

CREDIT_METHODS = frozenset({"grpo", "gigpo", "g2po", "graphpo", "potential_rl"})

_TOKEN_RE = re.compile(r"[A-Za-z0-9_:$%.-]+")


@dataclass(frozen=True, slots=True)
class DecisionStep:
    episode_id: str
    question_id: str
    decision_id: str
    actor_lane: str
    step_index: int
    total_steps: int
    terminal_reward: float
    state_key: str
    state_summary: str
    next_state_key: str
    next_state_summary: str
    action_phase: str = "active"
    process_reward: float | None = None
    state_obj: State | None = None
    next_state_obj: State | None = None
    terminal_delivery: bool = False


def _normalize_lane(role: Any) -> str:
    return str(role or "central").strip().lower().replace("_", "-")


def _zscores(values: Sequence[float], *, eps: float = 1e-6) -> list[float]:
    if not values:
        return []
    mean = math.fsum(values) / len(values)
    var = math.fsum((v - mean) ** 2 for v in values) / len(values)
    std = math.sqrt(var)
    if std <= 1e-12:
        return [0.0] * len(values)
    return [(v - mean) / (std + eps) for v in values]


def _guarded_zscores(values: Sequence[float], *, zero_terminal: bool, tau_min: float = ZERO_TERMINAL_TAU_MIN) -> list[float]:
    if not values or min(values) == max(values):
        return [0.0] * len(values)
    spread = max(values) - min(values)
    mean = math.fsum(values) / len(values)
    std = math.sqrt(math.fsum((v - mean) ** 2 for v in values) / len(values))
    if zero_terminal and tau_min > 0 and spread < tau_min:
        scale = max(std, tau_min)
        return [(v - mean) / scale for v in values]
    return [(v - mean) / (std + 1e-6) for v in values]


def _default_embed_texts(texts: Sequence[str], dim: int = 256) -> list[list[float]]:
    """Deterministic local bag-of-tokens + char-3gram hashed cosine embedding.

    Used when no external sentence encoder is supplied so GraphPO and GiGPO
    remain fully deterministic and offline-runnable on CPU without network calls.
    """
    vectors: list[list[float]] = []
    for text in texts:
        vec = [0.0] * dim
        normalized = str(sanitize_ephemeral_ids(text or "")).lower()
        tokens = _TOKEN_RE.findall(normalized)
        for tok in tokens:
            idx = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).hexdigest(), 16) % dim
            vec[idx] += 1.0
            if len(tok) >= 4:
                for i in range(len(tok) - 2):
                    gram = tok[i : i + 3]
                    g_idx = int(hashlib.blake2b(gram.encode("utf-8"), digest_size=4).hexdigest(), 16) % dim
                    vec[g_idx] += 0.35
        norm = math.sqrt(math.fsum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        vectors.append(vec)
    return vectors


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = math.fsum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(math.fsum(x * x for x in a))
    nb = math.sqrt(math.fsum(y * y for y in b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))


def _config_dict(config: Mapping[str, Any] | TrainingConfig) -> dict[str, Any]:
    if isinstance(config, TrainingConfig):
        base = {
            "credit_method": config.credit_method,
            "credit_config": dict(config.credit_config or {}),
            "dcc_merge": config.dcc_merge,
            "dcc_credit": config.dcc_credit,
            "dcc_similarity_threshold": config.dcc_similarity_threshold,
            "dcc_merge_model": config.dcc_merge_model,
            "samples_per_prompt": config.samples_per_prompt,
        }
        return base
    return dict(config)


def _episode_identity(ep: Mapping[str, Any], index: int, group_size: int) -> tuple[str, str, float]:
    ep_id = ep.get("episode_id") or ep.get("id")
    samples = ep.get("samples") or ()
    if not ep_id and samples and isinstance(samples[0], Mapping):
        ep_id = (samples[0].get("metadata") or {}).get("episode_id")
    ep_id = str(ep_id or f"ep-{index}")

    q_id = ep.get("question_id")
    if q_id is None and "group_index" in ep:
        q_id = ep["group_index"]
    if q_id is None and samples and isinstance(samples[0], Mapping):
        meta = samples[0].get("metadata") or {}
        q_id = meta.get("group_index")
        if q_id is None:
            dcc_ep = meta.get("dcc_episode")
            if isinstance(dcc_ep, Mapping) and dcc_ep.get("context"):
                q_id = str(dcc_ep["context"][:2])
    if q_id is None:
        raw_idx = ep.get("index", index)
        q_id = raw_idx // max(1, int(group_size))
    reward = float(ep.get("reward", ep.get("terminal_score", 0.0)) or 0.0)
    return ep_id, str(q_id), reward


def _extract_steps_from_episode(ep: Mapping[str, Any], index: int, group_size: int) -> list[DecisionStep]:
    ep_id, q_id, reward = _episode_identity(ep, index, group_size)

    # Path 1: Pre-structured decision steps (used by tests & direct offline pipelines).
    if isinstance(ep.get("decisions"), Sequence) and ep["decisions"]:
        raw = list(ep["decisions"])
        lane_counts: dict[str, int] = defaultdict(int)
        for item in raw:
            lane_counts[_normalize_lane(item.get("actor_lane", item.get("role", "central")))] += 1
        lane_idx: dict[str, int] = defaultdict(int)
        steps: list[DecisionStep] = []
        for idx, item in enumerate(raw):
            lane = _normalize_lane(item.get("actor_lane", item.get("role", "central")))
            step_i = int(item.get("step_index", lane_idx[lane]))
            lane_idx[lane] += 1
            total_i = int(item.get("total_steps", lane_counts[lane]))
            s_obj = item.get("state") if isinstance(item.get("state"), State) else None
            ns_obj = item.get("next_state") if isinstance(item.get("next_state"), State) else None
            s_summary = str(item.get("state_summary") or (state_summary(s_obj) if s_obj is not None else item.get("state_key", "")))
            ns_summary = str(item.get("next_state_summary") or (state_summary(ns_obj) if ns_obj is not None else item.get("next_state_key", "")))
            s_key = str(sanitize_ephemeral_ids(item.get("state_key") or s_summary or f"s{idx}"))
            ns_key = str(sanitize_ephemeral_ids(item.get("next_state_key") or ns_summary or f"s{idx + 1}"))
            steps.append(
                DecisionStep(
                    episode_id=ep_id,
                    question_id=q_id,
                    decision_id=str(item.get("decision_id", f"{ep_id}:{lane}:{idx}")),
                    actor_lane=lane,
                    step_index=step_i,
                    total_steps=max(1, total_i),
                    terminal_reward=reward,
                    state_key=s_key,
                    state_summary=s_summary,
                    next_state_key=ns_key,
                    next_state_summary=ns_summary,
                    action_phase=str(item.get("action_phase", "terminal" if item.get("terminal_delivery") else "active")),
                    process_reward=None if item.get("process_reward") is None else float(item["process_reward"]),
                    state_obj=s_obj,
                    next_state_obj=ns_obj,
                    terminal_delivery=bool(item.get("terminal_delivery", step_i == total_i - 1)),
                )
            )
        return steps

    # Path 2: Attached raw DCCEpisode manifest -> recover via dcc_replay.
    samples = ep.get("samples") or ()
    dcc_manifest = ep.get("dcc_episode")
    if dcc_manifest is None and samples and isinstance(samples[0], Mapping):
        dcc_manifest = (samples[0].get("metadata") or {}).get("dcc_episode")
    if isinstance(dcc_manifest, Mapping) and dcc_manifest.get("trace"):
        lanes, _ = replay_group([dcc_manifest])
        steps = []
        for lane_row in lanes:
            lane_name = _normalize_lane(lane_row.get("actor_lane") or lane_row.get("role"))
            states = lane_row.get("states") or ()
            actions = lane_row.get("actions") or ()
            total_i = max(1, len(actions))
            for idx, act in enumerate(actions):
                s_obj = states[idx] if idx < len(states) else None
                ns_obj = states[idx + 1] if idx + 1 < len(states) else s_obj
                s_sum = state_summary(s_obj) if isinstance(s_obj, State) else f"{lane_name}:step{idx}"
                ns_sum = state_summary(ns_obj) if isinstance(ns_obj, State) else f"{lane_name}:step{idx + 1}"
                cond = act.get("conditions") or {}
                phase = "terminal" if act.get("terminal_delivery") else ("final" if (isinstance(cond.get("remaining_graph_steps"), (int, float)) and cond["remaining_graph_steps"] <= 1) else "active")
                steps.append(
                    DecisionStep(
                        episode_id=ep_id,
                        question_id=q_id,
                        decision_id=str(act["decision_id"]),
                        actor_lane=lane_name,
                        step_index=idx,
                        total_steps=total_i,
                        terminal_reward=reward,
                        state_key=str(sanitize_ephemeral_ids(s_sum)),
                        state_summary=s_sum,
                        next_state_key=str(sanitize_ephemeral_ids(ns_sum)),
                        next_state_summary=ns_sum,
                        action_phase=phase,
                        process_reward=act.get("process_reward"),
                        state_obj=s_obj if isinstance(s_obj, State) else None,
                        next_state_obj=ns_obj if isinstance(ns_obj, State) else None,
                        terminal_delivery=bool(act.get("terminal_delivery")),
                    )
                )
        if steps:
            return steps

    # Path 3: Plain rollout samples (with or without explicit train_metadata.decision_id).
    steps = []
    lane_items: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for seg_i, sample in enumerate(samples):
        if not isinstance(sample, Mapping):
            continue
        meta = sample.get("metadata") or {}
        tmeta = sample.get("train_metadata") or {}
        lane = _normalize_lane(meta.get("role"))
        decisions = tmeta.get("decision_id")
        mask = sample.get("loss_mask") or ()
        seen_ids: list[str] = []
        if isinstance(decisions, list) and len(decisions) == len(mask):
            for m, dec_id in zip(mask, decisions, strict=True):
                if m and isinstance(dec_id, str) and dec_id and dec_id not in seen_ids:
                    seen_ids.append(dec_id)
        if not seen_ids:
            seen_ids = [f"{ep_id}:{lane}:seg{seg_i}"]
        prompt_text = str(sample.get("prompt") or "")
        resp_text = str(sample.get("response") or "")
        for dec_pos, dec_id in enumerate(seen_ids):
            s_text = str(sanitize_ephemeral_ids(prompt_text[-512:] if prompt_text else f"{lane}:step{len(lane_items[lane])}"))
            ns_text = str(sanitize_ephemeral_ids((prompt_text[-256:] + "\n" + resp_text[:256]).strip() or f"{lane}:after{len(lane_items[lane])}"))
            lane_items[lane].append((dec_id, s_text, ns_text))
    has_central = "central" in lane_items
    primary_lane = "central" if has_central else (next(iter(lane_items)) if lane_items else None)
    for lane, entries in lane_items.items():
        total_i = max(1, len(entries))
        for idx, (dec_id, s_text, ns_text) in enumerate(entries):
            is_terminal = lane == primary_lane and idx == total_i - 1
            steps.append(
                DecisionStep(
                    episode_id=ep_id,
                    question_id=q_id,
                    decision_id=dec_id,
                    actor_lane=lane,
                    step_index=idx,
                    total_steps=total_i,
                    terminal_reward=reward,
                    state_key=hashlib.sha256(s_text.encode("utf-8")).hexdigest()[:16],
                    state_summary=s_text,
                    next_state_key=hashlib.sha256(ns_text.encode("utf-8")).hexdigest()[:16],
                    next_state_summary=ns_text,
                    action_phase="terminal" if is_terminal else ("final" if idx == total_i - 1 else "active"),
                    terminal_delivery=is_terminal,
                )
            )
    return steps


def _episode_terminal_advantages(steps_by_question: Mapping[str, list[DecisionStep]]) -> dict[str, float]:
    ep_adv: dict[str, float] = {}
    for q_steps in steps_by_question.values():
        ep_rewards: dict[str, float] = {}
        for s in q_steps:
            ep_rewards.setdefault(s.episode_id, s.terminal_reward)
        ids = list(ep_rewards.keys())
        scores = _zscores([ep_rewards[eid] for eid in ids])
        for eid, adv in zip(ids, scores, strict=True):
            ep_adv[eid] = adv
    return ep_adv


def _compute_grpo(steps_by_question: Mapping[str, list[DecisionStep]]) -> tuple[dict[tuple[str, str], float], dict[str, Any]]:
    ep_adv = _episode_terminal_advantages(steps_by_question)
    result = {}
    for q_steps in steps_by_question.values():
        for s in q_steps:
            result[(s.episode_id, s.decision_id)] = ep_adv[s.episode_id]
    return result, {"method": "grpo", "decisions": len(result)}


def _compute_gigpo(
    steps_by_question: Mapping[str, list[DecisionStep]],
    params: Mapping[str, Any],
    encoder: Callable[[Sequence[str]], Sequence[Sequence[float]]],
) -> tuple[dict[tuple[str, str], float], dict[str, Any]]:
    gamma = float(params.get("gamma", 0.95))
    step_weight = float(params.get("step_weight", 1.0))
    sim_threshold = float(params.get("similarity_threshold", 0.90))
    ep_adv = _episode_terminal_advantages(steps_by_question)
    result: dict[tuple[str, str], float] = {}
    anchor_groups_formed = 0
    step_nonzero = 0

    for q_steps in steps_by_question.values():
        by_lane_phase: dict[tuple[str, str], list[DecisionStep]] = defaultdict(list)
        for s in q_steps:
            by_lane_phase[(s.actor_lane, s.action_phase)].append(s)

        for (_, _), bucket in by_lane_phase.items():
            # Embed distinct state summaries once per (lane, phase) bucket.
            summaries = list(dict.fromkeys(s.state_summary for s in bucket))
            vecs = dict(zip(summaries, encoder(summaries), strict=True))
            # Union-Find clustering by exact state_key OR cosine >= sim_threshold.
            n = len(bucket)
            parent = list(range(n))

            def find(x: int) -> int:
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            def union(a: int, b: int) -> None:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[rb] = ra

            for i in range(n):
                for j in range(i + 1, n):
                    si, sj = bucket[i], bucket[j]
                    if si.state_key == sj.state_key or _cosine(vecs[si.state_summary], vecs[sj.state_summary]) >= sim_threshold:
                        if si.state_obj is not None and sj.state_obj is not None and state_conflicts(si.state_obj, sj.state_obj):
                            continue
                        union(i, j)

            clusters: dict[int, list[DecisionStep]] = defaultdict(list)
            for idx, s in enumerate(bucket):
                clusters[find(idx)].append(s)

            for members in clusters.values():
                distinct_eps = {m.episode_id for m in members}
                if len(distinct_eps) >= 2:
                    anchor_groups_formed += 1
                    # Keep earliest step per episode inside the anchor group to avoid self-duplication bias,
                    # then score all members against the group's discounted return distribution.
                    returns = [
                        (gamma ** max(0, m.total_steps - 1 - m.step_index)) * m.terminal_reward
                        for m in members
                    ]
                    step_advs = _zscores(returns)
                else:
                    step_advs = [0.0] * len(members)
                for m, a_step in zip(members, step_advs, strict=True):
                    if abs(a_step) > 1e-8:
                        step_nonzero += 1
                    result[(m.episode_id, m.decision_id)] = ep_adv[m.episode_id] + step_weight * a_step

    return result, {
        "method": "gigpo",
        "decisions": len(result),
        "anchor_groups": anchor_groups_formed,
        "step_nonzero_decisions": step_nonzero,
    }


def _compute_g2po(
    steps_by_question: Mapping[str, list[DecisionStep]],
    params: Mapping[str, Any],
) -> tuple[dict[tuple[str, str], float], dict[str, Any]]:
    node_weight = float(params.get("node_weight", 0.25))
    edge_weight = float(params.get("edge_weight", 0.50))
    ep_adv = _episode_terminal_advantages(steps_by_question)
    result: dict[tuple[str, str], float] = {}
    branching_nodes = 0

    for q_steps in steps_by_question.values():
        ep_rewards = {s.episode_id: s.terminal_reward for s in q_steps}
        zero_terminal = len(set(ep_rewards.values())) <= 1

        # Exact role-isolated observation graph: node = (actor_lane, state_key).
        node_returns: dict[tuple[str, str], list[float]] = defaultdict(list)
        edge_returns: dict[tuple[str, str, str], list[float]] = defaultdict(list)
        outgoing_by_node: dict[tuple[str, str], set[str]] = defaultdict(set)
        nodes_by_lane: dict[str, set[tuple[str, str]]] = defaultdict(set)

        for s in q_steps:
            u = (s.actor_lane, s.state_key)
            node_returns[u].append(s.terminal_reward)
            edge_returns[(s.actor_lane, s.state_key, s.next_state_key)].append(s.terminal_reward)
            outgoing_by_node[u].add(s.next_state_key)
            nodes_by_lane[s.actor_lane].add(u)

        node_value = {u: math.fsum(vals) / len(vals) for u, vals in node_returns.items()}
        edge_value = {e: math.fsum(vals) / len(vals) for e, vals in edge_returns.items()}

        # Lane-local node value z-scores.
        node_adv: dict[tuple[str, str], float] = {}
        for lane, lane_nodes in nodes_by_lane.items():
            ordered = sorted(lane_nodes)
            scores = [0.0] * len(ordered) if zero_terminal else _zscores([node_value[u] for u in ordered])
            for u, val in zip(ordered, scores, strict=True):
                node_adv[u] = val

        # Local outgoing edge advantage from each branching node u.
        edge_adv: dict[tuple[str, str, str], float] = {}
        for u, next_keys in outgoing_by_node.items():
            lane, s_key = u
            if len(next_keys) >= 2:
                branching_nodes += 1
            ordered_next = sorted(next_keys)
            scores = (
                [0.0] * len(ordered_next)
                if zero_terminal or len(ordered_next) < 2
                else _zscores([edge_value[(lane, s_key, nk)] for nk in ordered_next])
            )
            for nk, val in zip(ordered_next, scores, strict=True):
                edge_adv[(lane, s_key, nk)] = val

        for s in q_steps:
            u = (s.actor_lane, s.state_key)
            e = (s.actor_lane, s.state_key, s.next_state_key)
            a_ep = ep_adv[s.episode_id]
            result[(s.episode_id, s.decision_id)] = a_ep + node_weight * node_adv[u] + edge_weight * edge_adv[e]

    return result, {
        "method": "g2po",
        "decisions": len(result),
        "branching_nodes": branching_nodes,
    }


def _compute_graphpo(
    steps_by_question: Mapping[str, list[DecisionStep]],
    params: Mapping[str, Any],
    encoder: Callable[[Sequence[str]], Sequence[Sequence[float]]],
) -> tuple[dict[tuple[str, str], float], dict[str, Any]]:
    sim_threshold = float(params.get("similarity_threshold", 0.92))
    pooling = float(params.get("pooling_weight", 0.7))
    eff_weight = float(params.get("efficiency_weight", 0.2))
    ep_adv = _episode_terminal_advantages(steps_by_question)
    result: dict[tuple[str, str], float] = {}
    quotient_merges = 0
    causal_blocks = 0

    for q_steps in steps_by_question.values():
        by_lane: dict[str, list[DecisionStep]] = defaultdict(list)
        for s in q_steps:
            by_lane[s.actor_lane].append(s)

        for lane, lane_steps in by_lane.items():
            # Collect unique exact states in this actor_lane.
            key_to_summary: dict[str, str] = {}
            key_to_obj: dict[str, State | None] = {}
            for s in lane_steps:
                key_to_summary.setdefault(s.state_key, s.state_summary)
                key_to_summary.setdefault(s.next_state_key, s.next_state_summary)
                if s.state_obj is not None:
                    key_to_obj.setdefault(s.state_key, s.state_obj)
                if s.next_state_obj is not None:
                    key_to_obj.setdefault(s.next_state_key, s.next_state_obj)

            keys = sorted(key_to_summary.keys())
            key_idx = {k: i for i, k in enumerate(keys)}
            vecs = encoder([key_to_summary[k] for k in keys])

            # Build transitive causal reachability within this actor_lane.
            adj: dict[int, set[int]] = defaultdict(set)
            for s in lane_steps:
                u, v = key_idx[s.state_key], key_idx[s.next_state_key]
                if u != v:
                    adj[u].add(v)

            reachable: dict[int, set[int]] = {}
            for node in range(len(keys)):
                seen: set[int] = set()
                stack = list(adj.get(node, ()))
                while stack:
                    cur = stack.pop()
                    if cur not in seen:
                        seen.add(cur)
                        stack.extend(adj.get(cur, ()))
                reachable[node] = seen

            # Class-aware Union-Find preventing ancestor-descendant merges even transitively.
            parent = list(range(len(keys)))
            members: dict[int, set[int]] = {i: {i} for i in range(len(keys))}

            def find(x: int) -> int:
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            candidates: list[tuple[float, int, int]] = []
            for i in range(len(keys)):
                for j in range(i + 1, len(keys)):
                    sim = _cosine(vecs[i], vecs[j])
                    if sim >= sim_threshold:
                        candidates.append((sim, i, j))
            candidates.sort(reverse=True)

            for _, i, j in candidates:
                ri, rj = find(i), find(j)
                if ri == rj:
                    continue
                # Explicit semantic conflict guard (e.g., NBA True vs False claim, numeric conflict).
                conflict = False
                for mi in members[ri]:
                    oi = key_to_obj.get(keys[mi])
                    if oi is None:
                        continue
                    for mj in members[rj]:
                        oj = key_to_obj.get(keys[mj])
                        if oj is not None and state_conflicts(oi, oj):
                            conflict = True
                            break
                    if conflict:
                        break
                if conflict:
                    continue
                # Class-level non-ancestor-descendant guard.
                has_causal = any(
                    (mj in reachable[mi]) or (mi in reachable[mj])
                    for mi in members[ri]
                    for mj in members[rj]
                )
                if has_causal:
                    causal_blocks += 1
                    continue
                parent[rj] = ri
                members[ri] |= members.pop(rj)
                quotient_merges += 1

            # Compute quotient-graph correctness & common-ancestor branching efficiency.
            q_node_rewards: dict[int, list[float]] = defaultdict(list)
            q_edge_rewards: dict[tuple[int, int], list[float]] = defaultdict(list)
            q_edge_counts: dict[tuple[int, int], int] = defaultdict(int)
            q_node_branches: dict[tuple[int, float], list[DecisionStep]] = defaultdict(list)

            for s in lane_steps:
                qu = find(key_idx[s.state_key])
                qv = find(key_idx[s.next_state_key])
                q_node_rewards[qu].append(s.terminal_reward)
                q_edge_rewards[(qu, qv)].append(s.terminal_reward)
                q_edge_counts[(qu, qv)] += 1
                q_node_branches[(qu, s.terminal_reward)].append(s)

            q_node_val = {qu: math.fsum(v) / len(v) for qu, v in q_node_rewards.items()}
            q_edge_val = {qe: math.fsum(v) / len(v) for qe, v in q_edge_rewards.items()}

            # Novelty-weighted pooled correctness score per decision in this lane.
            corr_raw: list[float] = []
            for s in lane_steps:
                qu = find(key_idx[s.state_key])
                qv = find(key_idx[s.next_state_key])
                edge_mean = q_edge_val[(qu, qv)]
                node_mean = q_node_val[qu]
                pooled = pooling * edge_mean + (1.0 - pooling) * node_mean
                novelty = 1.0 / math.sqrt(max(1, q_edge_counts[(qu, qv)]))
                # Center pooled return against question baseline, scaled by novelty.
                corr_raw.append((pooled - node_mean) * novelty + ep_adv[s.episode_id])

            # Efficiency advantage among same-outcome branches leaving the same quotient ancestor.
            eff_adv: dict[tuple[str, str], float] = {}
            for (_, outcome), branch_steps in q_node_branches.items():
                distinct_eps = {b.episode_id for b in branch_steps}
                if len(distinct_eps) >= 2 and outcome > 0:
                    neg_remaining = [-float(max(1, b.total_steps - b.step_index)) for b in branch_steps]
                    z_eff = _zscores(neg_remaining)
                else:
                    z_eff = [0.0] * len(branch_steps)
                for b, ze in zip(branch_steps, z_eff, strict=True):
                    eff_adv[(b.episode_id, b.decision_id)] = ze

            for s, c_val in zip(lane_steps, corr_raw, strict=True):
                key = (s.episode_id, s.decision_id)
                result[key] = c_val + eff_weight * eff_adv.get(key, 0.0)

    return result, {
        "method": "graphpo",
        "decisions": len(result),
        "quotient_merges": quotient_merges,
        "causal_blocks": causal_blocks,
    }


def _compute_potential_rl(
    episodes: Sequence[Mapping[str, Any]],
    steps_by_question: Mapping[str, list[DecisionStep]],
    cfg: Mapping[str, Any],
    reference_episodes: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[dict[tuple[str, str], float], dict[str, Any]]:
    params = cfg.get("credit_config") or {}
    merge_mode = str(params.get("merge", cfg.get("dcc_merge", "exact")))
    if merge_mode == "off":
        merge_mode = "exact"
    credit_mode = str(params.get("credit", cfg.get("dcc_credit", "local")))
    if credit_mode == "terminal":
        credit_mode = "local"
    sim_threshold = float(params.get("similarity_threshold", cfg.get("dcc_similarity_threshold", 0.85)))
    merge_model = params.get("merge_model", cfg.get("dcc_merge_model"))
    tau_min = float(params.get("tau_min", ZERO_TERMINAL_TAU_MIN))
    local_lambda = float(params.get("local_weight", 0.5))

    # Fast path 1: Full raw DCCEpisode manifests present -> run preserved dcc_replay + dcc_graph!
    manifests_by_q: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for idx, ep in enumerate(episodes):
        ep_id, q_id, _ = _episode_identity(ep, idx, cfg.get("samples_per_prompt", 8))
        manifest = ep.get("dcc_episode")
        if manifest is None:
            samples = ep.get("samples") or ()
            if samples and isinstance(samples[0], Mapping):
                manifest = (samples[0].get("metadata") or {}).get("dcc_episode")
        if isinstance(manifest, Mapping) and manifest.get("trace"):
            prepared = dict(manifest)
            prepared.setdefault("id", ep_id)
            if "policy_complete" not in prepared and not prepared.get("posterior_reference"):
                termination = prepared.get("termination")
                prepared["policy_complete"] = (termination == "completed") if termination is not None else True
            manifests_by_q[q_id].append(prepared)

    if manifests_by_q and sum(len(v) for v in manifests_by_q.values()) == len(episodes):
        refs_by_ctx: dict[Any, list[Mapping[str, Any]]] = defaultdict(list)
        for ref in reference_episodes or ():
            if isinstance(ref, Mapping) and ref.get("context") is not None:
                refs_by_ctx[tuple(ref["context"])].append(dict(ref, posterior_reference=True))

        result: dict[tuple[str, str], float] = {}
        total_groups = 0
        total_nodes = 0
        for q_id, q_manifests in manifests_by_q.items():
            ctx_key = tuple(q_manifests[0]["context"])
            seeded = [*refs_by_ctx.get(ctx_key, ()), *q_manifests]
            lanes, checks = replay_group(seeded)
            graph = build_graph(
                lanes,
                checks,
                merge=merge_mode,
                threshold=sim_threshold,
                model=merge_model,
                score=True,
            )
            total_groups += len(graph.get("comparison_groups", ()))
            total_nodes += len(graph.get("nodes", ()))
            for edge in graph.get("edges", ()):
                if edge.get("posterior_reference") is True:
                    continue
                if credit_mode == "conserved":
                    adv = float(
                        edge["conserved_return"]
                        if edge.get("conserved_reward") is not None and edge.get("conserved_return") is not None
                        else edge.get("trajectory_advantage", 0.0)
                    )
                else:
                    adv = float(edge.get("trajectory_advantage", 0.0)) + local_lambda * float(edge.get("action_advantage", 0.0))
                result[(str(edge["episode_id"]), str(edge["decision_id"]))] = adv
        return result, {
            "method": "potential_rl",
            "mode": "dcc_replay",
            "merge": merge_mode,
            "credit": credit_mode,
            "decisions": len(result),
            "comparison_groups": total_groups,
            "graph_nodes": total_nodes,
        }

    # Path 2: Structured DecisionStep episodes -> construct exact dcc_graph rollouts directly!
    result = {}
    total_groups = 0
    total_nodes = 0
    for q_id, q_steps in steps_by_question.items():
        by_ep_lane: dict[tuple[str, str], list[DecisionStep]] = defaultdict(list)
        for s in q_steps:
            by_ep_lane[(s.episode_id, s.actor_lane)].append(s)

        rollouts = []
        for (ep_id, lane), lane_steps in sorted(by_ep_lane.items()):
            lane_steps.sort(key=lambda x: x.step_index)
            states = []
            for idx_s, s in enumerate(lane_steps):
                if s.state_obj is not None:
                    states.append(s.state_obj)
                else:
                    states.append(State((q_id, lane), "ongoing", (("located", "state", s.state_key),), (), False))
                if idx_s == len(lane_steps) - 1:
                    if s.next_state_obj is not None:
                        states.append(s.next_state_obj)
                    else:
                        phase = "delivered" if s.terminal_delivery else "ongoing"
                        states.append(State((q_id, lane), phase, (("located", "state", s.next_state_key),), (), False))
            actions = []
            for s in lane_steps:
                rem = max(0, s.total_steps - s.step_index)
                actions.append(
                    {
                        "decision_id": s.decision_id,
                        "decision_order": s.step_index,
                        "terminal_delivery": s.terminal_delivery,
                        "goal": q_id,
                        "process_reward": 0.0 if s.process_reward is None else float(s.process_reward),
                        "conditions": {
                            "visible_input": s.state_key,
                            "materials": (s.state_key,),
                            "tool_permissions": lane,
                            "tool_choice": "auto",
                            "pending": False,
                            "remaining_graph_steps": rem,
                        },
                    }
                )
            rollouts.append(
                {
                    "id": f"{ep_id}/{lane}",
                    "episode_id": ep_id,
                    "production_episode_id": ep_id,
                    "policy": "actor",
                    "role": lane,
                    "actor_lane": lane,
                    "episode_terminal": lane == "central" or all(l != "central" for e, l in by_ep_lane if e == ep_id),
                    "terminal_score": lane_steps[0].terminal_reward,
                    "posterior_reference": False,
                    "states": states,
                    "actions": actions,
                }
            )
        # Ensure every episode has an episode_terminal rollout for terminal_advantages.
        by_ep_has_term = defaultdict(bool)
        for r in rollouts:
            if r["episode_terminal"]:
                by_ep_has_term[r["episode_id"]] = True
        for r in rollouts:
            if not by_ep_has_term[r["episode_id"]]:
                r["episode_terminal"] = True
                by_ep_has_term[r["episode_id"]] = True

        graph = build_graph(
            rollouts,
            (),
            merge="exact" if merge_mode == "embedding" and not merge_model else merge_mode,
            threshold=sim_threshold,
            model=merge_model,
            score=True,
        )
        total_groups += len(graph.get("comparison_groups", ()))
        total_nodes += len(graph.get("nodes", ()))

        # Propagate episode terminal advantage across all lanes of the same episode.
        ep_term = _episode_terminal_advantages({q_id: q_steps})
        if credit_mode == "conserved":
            # Group-normalize conserved returns (or step rewards on zero-terminal cohorts with explicit
            # process rewards) per lane; fall back to episode terminal advantage when unavailable.
            conserved_by_lane: dict[str, list[tuple[dict[str, Any], float]]] = defaultdict(list)
            zero_term = all(abs(v) <= 1e-12 for v in ep_term.values())
            has_process = any(abs(float(e.get("reward") or 0.0)) > 0.0 for e in graph.get("edges", ()))
            for edge in graph.get("edges", ()):
                ep_id = str(edge["episode_id"])
                creward = edge.get("conserved_reward")
                creturn = edge.get("conserved_return")
                if creward is None:
                    if zero_term and has_process:
                        conserved_by_lane[str(edge.get("actor_lane", "central"))].append(
                            (edge, float(edge.get("reward") or 0.0))
                        )
                    else:
                        result[(ep_id, str(edge["decision_id"]))] = ep_term.get(
                            ep_id, float(edge.get("trajectory_advantage", 0.0))
                        )
                    continue
                val = float(creward if zero_term else (creturn if creturn is not None else creward))
                conserved_by_lane[str(edge.get("actor_lane", "central"))].append((edge, val))
            for lane_edges in conserved_by_lane.values():
                vals = [v for _, v in lane_edges]
                advs = _guarded_zscores(vals, zero_terminal=zero_term, tau_min=tau_min)
                for (edge, _), adv in zip(lane_edges, advs, strict=True):
                    result[(str(edge["episode_id"]), str(edge["decision_id"]))] = adv
        else:
            for edge in graph.get("edges", ()):
                ep_id = str(edge["episode_id"])
                term = ep_term.get(ep_id, float(edge.get("trajectory_advantage", 0.0)))
                result[(ep_id, str(edge["decision_id"]))] = term + local_lambda * float(edge.get("action_advantage", 0.0))

    return result, {
        "method": "potential_rl",
        "mode": "structured_graph",
        "merge": merge_mode,
        "credit": credit_mode,
        "decisions": len(result),
        "comparison_groups": total_groups,
        "graph_nodes": total_nodes,
    }


def compute_batch_advantages(
    episodes: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any] | TrainingConfig,
    *,
    reference_episodes: Sequence[Mapping[str, Any]] | None = None,
    encoder: Callable[[Sequence[str]], Sequence[Sequence[float]]] | None = None,
    return_diagnostics: bool = False,
) -> dict[tuple[str, str], float] | tuple[dict[tuple[str, str], float], dict[str, Any]]:
    """Compute per-(episode_id, decision_id) advantages under the configured credit method."""
    cfg = _config_dict(config)
    method = str(cfg.get("credit_method", "grpo")).strip().lower()
    if method not in CREDIT_METHODS:
        raise ValueError(f"unsupported credit_method {method!r}; expected one of {sorted(CREDIT_METHODS)}")
    params = cfg.get("credit_config") or {}
    group_size = int(cfg.get("samples_per_prompt", 8) or 8)
    embed_fn = encoder or _default_embed_texts

    steps_by_question: dict[str, list[DecisionStep]] = defaultdict(list)
    for idx, ep in enumerate(episodes):
        for step in _extract_steps_from_episode(ep, idx, group_size):
            steps_by_question[step.question_id].append(step)

    if method == "grpo":
        advantages, diagnostics = _compute_grpo(steps_by_question)
    elif method == "gigpo":
        advantages, diagnostics = _compute_gigpo(steps_by_question, params, embed_fn)
    elif method == "g2po":
        advantages, diagnostics = _compute_g2po(steps_by_question, params)
    elif method == "graphpo":
        advantages, diagnostics = _compute_graphpo(steps_by_question, params, embed_fn)
    else:
        advantages, diagnostics = _compute_potential_rl(
            episodes,
            steps_by_question,
            cfg,
            reference_episodes=reference_episodes,
        )

    if return_diagnostics:
        return advantages, diagnostics
    return advantages
