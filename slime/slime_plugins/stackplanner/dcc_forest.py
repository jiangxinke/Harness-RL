"""Episode-wide causal links and credit for frozen, locally verified milestones."""

from __future__ import annotations

import heapq
from collections import defaultdict
from fractions import Fraction

from .dcc_graph import State, checks_by_scope
from dataclasses import astuple

# Units of 1/40, in proposal order.
_WEIGHTS = (6, 5, 5, 8, 8, 8)
_MILESTONES = ("evidence", "knowledge", "knowledge_delivered", "verification", "verification_delivered", "final_use")


def _link_delegations(lanes):
    delegates = defaultdict(set)
    for lane in lanes:
        for action in lane["actions"]:
            for call in (*action["declared_calls"], *action["calls"]):
                if call.get("name") == "sp_delegate" and call.get("id"):
                    owner = action["decision_id"], call["id"]
                    delegates[call["id"]].add(owner)
                    args = call.get("args") or {}
                    if isinstance(args, dict) and args.get("action_id"):
                        delegates[args["action_id"]].add(owner)
    for lane in lanes:
        if lane["branch"] == "central" or not lane["actions"]:
            continue
        identities = {lane["branch"].partition(":")[0]}
        for action in lane["actions"]:
            req = action["request"]
            identities.update((req.get("parent_action_id"), req.get("task_id")))
        matches = {owner for value in identities if isinstance(value, str)
                   for key in (value, value.removeprefix("spact_")) for owner in delegates[key]}
        if len(matches) == 1:
            lane["parent_decision_id"], lane["parent_tool_call_id"] = matches.pop()
        else:
            lane.setdefault("missing", []).append("parent_delegation_ambiguous_or_absent")


def _event_order(lanes):
    events, predecessors, ends, responses = [], [], defaultdict(list), {}
    starts = {}
    for branch, lane in enumerate(lanes):
        previous = None
        for event in lane.pop("progress_events"):
            index = len(events)
            events.append(dict(event, branch=branch))
            predecessors.append({previous} if previous is not None else set())
            if previous is None:
                starts[branch] = index
            previous = index
            if event["kind"] == "response":
                responses[event["decision_id"]] = index
        if previous is not None and lane.get("parent_decision_id"):
            ends[lane["parent_decision_id"], lane["parent_tool_call_id"]].append(previous)
    for branch, start in starts.items():
        parent = responses.get(lanes[branch].get("parent_decision_id"))
        if parent is not None:
            predecessors[start].add(parent)
    for index, event in enumerate(events):
        if event["kind"] == "handoff":
            children = ends[event["owner"], event["call_id"]]
            joined = [end for end in children if events[end]["order"] <= event["order"]]
            predecessors[index].update(joined)
            event["unique_producer"] = len(joined) == len(children) == 1
            if not joined or len(joined) != len(children):
                event["missing"] = "handoff_join_unresolved"
    followers = defaultdict(list)
    counts = [len(row) for row in predecessors]
    for index, deps in enumerate(predecessors):
        for pred in deps:
            followers[pred].append(index)
    queue = [(events[i]["order"], i) for i, count in enumerate(counts) if not count]
    heapq.heapify(queue)
    ordered = []
    # Sparse vector clocks retain branch order without inventing an order
    # between two concurrently executing delegates.
    clocks = {}
    while queue:
        _, index = heapq.heappop(queue)
        event = events[index]
        clock = {}
        for pred in predecessors[index]:
            for branch, position in clocks[pred].items():
                clock[branch] = max(clock.get(branch, -1), position)
        clock[event["branch"]] = index
        clocks[index] = clock
        ordered.append((index, event, clock))
        for child in followers[index]:
            counts[child] -= 1
            if counts[child] == 0:
                heapq.heappush(queue, (events[child]["order"], child))
    return ordered, len(ordered) == len(events)


def _milestone_changes(lanes, ordered, actions, checks):
    # The role that observed a write changes its local state. Team validity
    # also checks the material versions cited by every other active support.
    bases = {check.id: [frozenset((ref.source, ref.version) for ref in proof.evidence)
                        for proof in check.proofs] for check in checks}
    referenced_versions = defaultdict(set)
    for alternatives in bases.values():
        for refs in alternatives:
            for source, version in refs:
                referenced_versions[source].add(version)
    material_versions = {}
    observations = defaultdict(dict)
    holders = {}
    acquired = defaultdict(set)
    for index, event, clock in ordered:
        branch = event["branch"]
        central = lanes[branch]["role"] == "central"
        final = actions[event["decision_id"]]["terminal_delivery"] and event.get("terminal_event", False)
        updates = dict(event["material_updates"])
        changed = any(source in referenced_versions and
                      any((material_versions.get(source, original) == original) != (version == original)
                          for original in referenced_versions[source]) for source, version in updates.items())
        material_versions.update(updates)
        affected = set(observations) if changed else set()
        for check, (evidence, knowledge, verified, reported) in event["progress"]:
            levels = [evidence, knowledge, knowledge if central else (), verified, verified if central else ()]
            if final:
                levels.append(reported)
            for stage, alternatives in enumerate(levels):
                if event["kind"] == "delivery" and stage != 5:
                    continue
                key = check, stage
                values = tuple(alternatives)
                if event["kind"] == "execution":
                    if stage != 0:
                        continue
                    acquired[check, branch].update(values)
                if stage == 0:
                    values = tuple(sorted(set(values) | acquired[check, branch]))
                if observations[key].get(branch, ()) != values:
                    observations[key][branch] = values
                    affected.add(key)
        for key in sorted(affected):
            check, _ = key
            prior = holders.get(key, set())
            current = {lane for lane, paths in observations[key].items() if any(
                all(material_versions.get(source, version) == version for source, version in bases[check][path])
                for path in paths
            )}
            if prior != current:
                holders[key] = current
                proofs = {lanes[i]["branch"]: observations[key][i] for i in current}
                yield index, event, clock, key, prior, current, proofs


def _team_observations(lanes, ordered, actions, changes, checks, weights, complete):
    milestones = set()
    versions, private = {}, {}
    updates = defaultdict(list)
    for index, _, _, key, _, current, _ in changes:
        updates[index].append((key, bool(current)))
    certificates = defaultdict(list)
    received = defaultdict(set)
    delivered = False
    for index, event, clock in ordered:
        branch = event["branch"]
        versions.update(event["material_updates"])
        if event["kind"] == "execution":
            private[index, "execution"] = event["supports"]
        elif event["kind"] != "delivery":
            private[branch] = event["supports"]
        lane = lanes[branch]
        parent = lane.get("parent_decision_id"), lane.get("parent_tool_call_id")
        for fact, path, statement in event.get("certificates", ()):
            certificates[parent].append((branch, index, fact, path, statement))
        if event.get("received_report") and event.get("unique_producer") and lane["role"] == "central":
            for child, origin, fact, path, statement in certificates[event["owner"], event["call_id"]]:
                if clock.get(child, -1) >= origin and statement in event["received_report"]:
                    delivered_fact = ("delivered conclusion", fact[1], fact[2])
                    if path not in received[delivered_fact]:
                        received[delivered_fact].add(path)
                        event.setdefault("delivered_supports", []).append(dict(
                            fact=delivered_fact, evidence=[astuple(ref) for ref in path],
                            contributor=lanes[child]["branch"], origin_event=origin,
                            delegated_by=event["owner"], visible_at=event["decision_id"]))
        if received:
            private["certified handoffs"] = [(fact, path) for fact, paths in received.items() for path in paths]
        for key, active in updates[index]:
            if active:
                milestones.add(key)
            else:
                milestones.discard(key)
        delivered |= event.get("terminal_event", False) and actions[event["decision_id"]]["terminal_delivery"]
        if "position" not in event:
            continue
        lane, position = lanes[branch], event["position"]
        supports = defaultdict(set)
        for entries in private.values():
            for fact, refs in entries:
                if all(versions.get(ref.source, ref.version) == ref.version for ref in refs):
                    supports[fact].add(tuple(astuple(ref) for ref in refs))
        # Seeing the requested pair already establishes each endpoint's use.
        # Retain weaker supports in the observation in case the pair expires.
        implied = set()
        for kind, subject, value in supports:
            if subject == "dimension binding" and value[0] not in ("axis in instance", "member in instance"):
                axis, member = value
                implied.update(((kind, subject, ("axis in instance", axis)),
                                (kind, subject, ("member in instance", member))))
        facts = [fact for fact in supports if fact[0] != "verification" and fact not in implied]
        verification = [fact for fact in supports if fact[0] == "verification"]
        # Current supported information defines the semantic state. The reward
        # milestones below belong to the occurrence/credit ledger, not facts:
        # distinct acquisition paths can reach precisely the same information.
        old = lane["states"][position]
        lane["states"][position] = State(old.context, "delivered" if delivered else "ongoing",
                                         tuple(sorted(facts, key=repr)), tuple(sorted(verification, key=repr)),
                                         old.unknown or not complete)
        lane.setdefault("event_boundaries", {})[position] = dict(event=index, order=event["order"],
            causal_clock={lanes[b]["branch"]: pos for b, pos in clock.items()},
            potential=float(sum(weights[check][stage] for check, stage in milestones)) if checks else None,
            active_milestones=sorted((check, _MILESTONES[stage]) for check, stage in milestones))
        lane.setdefault("observation_supports", {})[position] = [
            (fact, sorted(paths)) for fact, paths in sorted(supports.items(), key=lambda pair: repr(pair[0]))
        ]


def attribute_episode(lanes, checks):
    _link_delegations(lanes)
    groups = checks_by_scope(checks)
    weights = {key: tuple(Fraction(weight, 40 * len(groups) * len(group)) for weight in _WEIGHTS)
               for group in groups for key in group}
    actions = {action["decision_id"]: action for lane in lanes for action in lane["actions"]}

    def branch_key(lane):
        parent = actions.get(lane.get("parent_decision_id"), {})
        slot = next((i for i, call in enumerate(parent.get("declared_calls", ()))
                     if call.get("id") == lane.get("parent_tool_call_id")), -1)
        start = lane["actions"][0]["decision_order"] if lane["actions"] else -1
        return parent.get("decision_order", -1), slot, start

    rank = sorted(lanes, key=branch_key)
    for branch_order, lane in enumerate(rank):
        for action in lane["actions"]:
            action["branch_order"] = branch_order
            action["credit_events"] = []
            action["reward_missing"] = list(dict.fromkeys([*lane.get("missing", ()), *action["missing"]]))
            if (action["request"].get("effective_history") and action["local_eligible"]
                    and "receipt_truncated" in action["reward_missing"]):
                action["reward_missing"].remove("receipt_truncated")
            if not action["local_eligible"]:
                action["reward_missing"].append("incomplete_observation")
            for execution in action["executions"]:
                call = execution["call"]
                if call.get("name") == "sp_delegate" and call.get("id") in action["missing_receipts"]:
                    action["reward_missing"].append("handoff_never_observed")
            if action.get("unowned_receipts"):
                action["reward_missing"].append("receipt_owner_unknown")
    finals = [action for action in actions.values() if action["terminal_delivery"]]
    if len(finals) > 1:
        for action in finals:
            action["terminal_delivery"] = False
            action["reward_missing"].append("ambiguous_terminal_delivery")
        for lane in lanes:
            lane["episode_terminal"] = False
    ordered, complete = _event_order(lanes)
    if not complete:
        for lane in lanes:
            lane.setdefault("missing", []).append("inconsistent_causal_links")
            lane["states"] = [State(s.context, s.phase, s.facts, s.verification, True) for s in lane["states"]]
    root_events = []
    branch_supports = {}
    for index, event, clock in ordered:
        if event.get("missing"):
            actions[event["decision_id"]]["reward_missing"].append(event["missing"])
        current = set((fact, tuple(path)) for fact, path in event["supports"])
        previous = branch_supports.get(event["branch"], set())
        if event["kind"] not in {"execution", "delivery"}:
            branch_supports[event["branch"]] = current
        root_events.append(dict(visible_input=actions[event["decision_id"]]["effective_input_digest"],
            gained_supports=[(fact, [astuple(ref) for ref in path]) for fact, path in sorted(current-previous, key=repr)],
            missing=event.get("missing"), id=index, kind=event["kind"], branch=lanes[event["branch"]]["branch"],
            decision_id=event["decision_id"], owner=event["owner"], call_id=event["call_id"], order=event["order"],
            causal_clock={lanes[b]["branch"]: pos for b, pos in clock.items()}))
    ledger = []
    root = next(lane for lane in lanes if lane["role"] == "central")
    root["team_events"] = ledger
    root["causal_events"] = root_events
    # Each uninterrupted positive-support interval has one credit budget.
    # Keep causally minimal, independently supported origins for its onset.
    onsets = {}
    balances = defaultdict(Fraction)
    potential = Fraction()
    initial = {lane["actions"][0]["decision_id"] for lane in lanes if lane["role"] == "central" and lane["actions"]}

    def pay(record, origins):
        if not origins:
            return
        owners = {event["owner"] for _, event in origins}
        if None in owners or any(owner not in actions for owner in owners):
            record["missing"] = "origin_unknown"
            for _, event in origins:
                actions[event["decision_id"]]["reward_missing"].append("origin_unknown")
            return
        share = record["delta"] / len(owners)
        record["contributors"] = sorted(owners)
        record["shares"] = {owner: 1 / len(owners) for owner in sorted(owners)}
        for owner in owners:
            balances[owner] += share
            actions[owner]["credit_events"].append(record["id"])

    def settle(key):
        record, origins = onsets.pop(key)
        if record.get("source") == "decision":
            pay(record, origins)

    changes = list(_milestone_changes(lanes, ordered, actions, checks))
    _team_observations(lanes, ordered, actions, changes, checks, weights, complete)
    for record, (_, event, _) in zip(root_events, ordered, strict=True):
        if event.get("delivered_supports"):
            record["delivered_supports"] = event["delivered_supports"]
    for index, event, clock, key, prior, current, proofs in changes:
        lane = lanes[event["branch"]]
        decision = actions[event["decision_id"]]
        check, stage = key
        before, bit = bool(prior), bool(current)
        if bit and before and event["branch"] in current - prior:
            # A delivery copies existing support. Only independently
            # produced, unordered support can share its original credit.
            record, origins = onsets[key]
            if (record.get("source") == "decision" and event["owner"] and
                event["kind"] in {"execution", "tool", "response"} and (lane["role"] == "central" or lane.get("parent_decision_id")) and
                all(clock.get(other["branch"], -1) < old for old, other in origins)):
                origins.append((index, event))
            continue
        if before == bit:
            continue
        delta = weights[check][stage] * (1 if bit else -1)
        source = "decision"
        if event["kind"] in {"request", "external"}:
            source = "initial" if event["kind"] == "request" and event["decision_id"] in initial else "environment"
        elif event["kind"] == "unowned_receipt":
            source = "origin_unknown"
            decision["reward_missing"].append(source)
        elif event["kind"] == "handoff" and stage in {0, 1, 3} and bit:
            # A returned statement establishes visibility, but cannot
            # identify which private decision first produced its basis.
            source = "unresolved_private_origin"
            actions.get(event["owner"], decision)["reward_missing"].append(source)
        record = dict(id=len(ledger), check=check, milestone=_MILESTONES[stage], delta=delta, source=source,
                      proof_indices=proofs, order=event["order"],
                      branch=lane["branch"], supporting_branches=sorted(lanes[i]["branch"] for i in current),
                      visible_at=event["decision_id"], call_id=event["call_id"],
                      phi_before=float(potential), phi_after=float(potential + delta))
        potential += delta
        ledger.append(record)
        if bit:
            onsets[key] = record, [(index, event)]
        else:
            settle(key)
            if source == "decision":
                pay(record, [(index, event)])
    for key in list(onsets):
        settle(key)
    for record in ledger:
        record["delta"] = float(record["delta"])
    for action in actions.values():
        if not complete:
            action["reward_missing"].append("inconsistent_causal_links")
        action["reward_missing"] = sorted(set(action["reward_missing"]))
        action["attributed_reward"] = float(balances[action["decision_id"]]) if checks else None
        action["process_reward"] = float(balances[action["decision_id"]]) if checks and not action["reward_missing"] else None
        action["local_eligible"] &= not action["reward_missing"]
