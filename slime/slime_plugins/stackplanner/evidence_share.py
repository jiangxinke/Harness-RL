"""Branch-local candidate retrieval. A proposal never grants execution permission."""

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import groupby

REF = re.compile(r"\b[^\W\d_][\w-]*\s+\d+\b")


def refs(text):
    return frozenset(REF.findall(text.casefold()))


def failed(text):
    if not text.strip() or text.lstrip().casefold().startswith(("error:", "failed:")):
        return True
    try:
        value = json.loads(text)
    except ValueError:
        return False
    return isinstance(value, dict) and bool(value.get("error") or value.get("success") is False)


@dataclass(frozen=True)
class Receipt:
    action: str
    text: str
    context: tuple | None
    step: object


class Ledger:
    """One instance per episode and scope. Only completed batches enter memory."""

    def __init__(self):
        self.history = defaultdict(list)
        self.previous = None
        self.touched = {}
        self.order = 0

    def decide(self, action):
        entries = self.history.get(action)
        if not entries:
            return None
        clock, last = entries[-1]
        consistent = all(old.text == last.text for _, old in entries)
        stable = len(entries) >= 2 and consistent
        baseline = stable and self.previous == last.context
        ids = refs(action) if "{" not in action else frozenset()
        aligned = ids <= refs(last.text)
        stale = any(self.touched.get(obj, 0) > clock for obj in ids)
        clean = not failed(last.text) and consistent
        local = bool(ids) and aligned and not stale
        eligible = clean and (local or not ids)
        relational = local and bool(refs(last.text) - ids)
        strict = eligible and (baseline or relational)
        return Candidate(last, baseline, eligible, strict)

    def commit(self, batch, step):
        self.order += 1
        for action, texts in batch.items():
            for obj in refs(action):
                self.touched[obj] = self.order
            if len(texts) != 1:
                self.history.pop(action, None)
                continue
            record = Receipt(action, texts[0], self.previous, step)
            self.history[action].append((self.order, record))
        self.previous = tuple(sorted(x for values in batch.values() for x in values))


def lookup(visible, action, summary):
    # Summary can recall multiple distinct sources. Never substitute another operation.
    candidates = [(text, atom) for act, text, atom in visible if act == action]
    matches = {text for text, _ in candidates}
    if len(matches) != 1 or not any(atom == summary for _, atom in candidates):
        return None
    return next(iter(matches))


def family(action):
    return action.partition("{")[0].split()[0] if action.strip() else ""


@dataclass(frozen=True)
class Candidate:
    receipt: Receipt
    baseline: bool
    eligible: bool
    strict: bool

    def accept(self, approved=()):
        """Default to the strict rule. Calibration may only expand eligible matches."""
        action = self.receipt.action
        if self.strict:
            return True
        if not self.eligible or family(action) not in approved:
            return False
        return "{" not in action or refs(action) <= refs(self.receipt.text)


def visible_receipts(trace):
    """Yield first visible receipt per call, keyed by branch and receiving decision."""
    pending = {}
    for e in trace:
        kind = e["kind"]
        if kind == "tool_result":
            call = e.get("call") or {}
            if not call.get("id") or not call.get("name") or not e.get("scope"):
                continue
            key = e["scope"], call["id"]
            pending[key] = (
                e["call"]["name"],
                json.dumps(call.get("args", {}), sort_keys=True),
                [m.get("content") for m in e.get("receipts") or ()],
            )
        if kind == "model_request" and e.get("scope") and e.get("decision_id"):
            for m in e.get("messages") or ():
                if not isinstance(m, dict):
                    continue
                key = e["scope"], m.get("tool_call_id")
                if m.get("type") == "tool" and key in pending:
                    name, args, body = pending.pop(key)
                    if body == [m.get("content")] and isinstance(body[0], str) and body[0].strip():
                        yield e["scope"], name + args, body[0], e["decision_id"]


def dialogue_receipts(turns):
    """Pair explicit dialogue actions with their next environment replies."""
    for i, m in enumerate(turns[:-1]):
        if m["from"] == "gpt" and "ACTION:" in m["value"] and turns[i + 1]["from"] == "human":
            yield "agent", m["value"].split("ACTION:")[-1].strip(), turns[i + 1]["value"], i + 1


@dataclass(frozen=True)
class EvidenceMatch:
    scope: str
    step: object
    candidate: Candidate
    observed: str

    @property
    def same(self):
        return self.observed == self.candidate.receipt.text


def replay_evidence(events):
    """Replay one episode. Compare before committing the entire visible batch.

    Matches are retrospective diagnostics. Online callers consult Ledger.decide
    before observing the new outcome. No match grants access to another scope.
    """
    branches = defaultdict(Ledger)
    for (scope, step), batch in groupby(events, lambda e: (e[0], e[3])):
        values = defaultdict(list)
        for _, action, text, _ in batch:
            values[action].append(text)
        ledger = branches[scope]
        for action, texts in values.items():
            if len(texts) == 1:
                candidate = ledger.decide(action)
                if candidate is not None:
                    yield EvidenceMatch(scope, step, candidate, texts[0])
        ledger.commit(values, step)


def calibrate(matches):
    """Fit action families on a disjoint set of completed episodes."""
    counts = Counter()
    rejected = set()
    for match in matches:
        if match.candidate.eligible:
            key = family(match.candidate.receipt.action)
            counts[key] += 1
            if not match.same:
                rejected.add(key)
    return sorted(k for k, n in counts.items() if n >= 10 and k not in rejected)


def evidence_links(trace):
    """Return compact source pointers for accepted candidates at receipt time."""
    for match in replay_evidence(visible_receipts(trace)):
        if match.candidate.accept():
            prior = match.candidate.receipt
            yield dict(scope=match.scope, decision_id=match.step, source_decision_id=prior.step, action=prior.action)
