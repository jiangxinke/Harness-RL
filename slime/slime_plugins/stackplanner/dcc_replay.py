"""Induce DCC checks from scored deliveries and replay Central decisions."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import astuple, dataclass, field
from decimal import Decimal, DecimalException, localcontext
from fractions import Fraction
from math import isfinite
from typing import Any

from .dcc_central_state import central_workflow
from .dcc_delegate_evidence import delegated_evidence
from .dcc_environment import Observation, environment_extractor, public_statement
from .dcc_graph import State
from .routing import is_central_role


_PROGRESS = re.compile(r"<dcc_progress>\s*(.*?)\s*</dcc_progress>", re.DOTALL)
_TRUNCATION = re.compile(r"\n\.\.\. \[truncated: showing first \d+ of \d+ chars\..*\] \.\.\.$", re.DOTALL)
_VERIFIED = {"satisfied", "violated", "not_applicable"}
_WRITES = {"write_file", "str_replace"}
_SCALAR = str | int | float | bool
_MEASURE = re.compile(
    r"(?<![\w.])(?P<sign>[-+])?\s*(?P<prefix>[$€£¥]|(?:usd|eur|gbp|cny)\s+)?"
    r"(?P<number>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?P<exponent>e[-+]?\d+)?"
    r"(?:\s+(?P<scale>thousand|million|billion|trillion))?"
    r"(?:\s*(?P<unit>%|percent|usd|eur|gbp|cny))?(?!\w|[.,]\d)", re.I,
)
_SCALES = {"thousand": 3, "million": 6, "billion": 9, "trillion": 12}
_CURRENCIES = {"$": "usd", "€": "eur", "£": "gbp", "¥": "cny"}
_STATE_SCHEMA = 4


def strip_progress(text: str) -> str:
    """Remove annotations found in historical rollout text."""
    return _PROGRESS.sub("", text).strip()


def _fingerprint(*values: Any) -> str:
    text = json.dumps(values, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def _text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(v["text"] for v in value if isinstance(v, Mapping) and isinstance(v.get("text"), str))
    return ""


def _key(value: Any) -> str:
    return " ".join(unicodedata.normalize("NFKC", _text(value)).casefold().split())


def _number(value: str) -> Decimal | None:
    if not re.fullmatch(r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:e[-+]?\d+)?", value, re.I):
        return None
    try:
        with localcontext() as ctx:
            ctx.prec = max(50, len(value))
            return Decimal(value).normalize()
    except DecimalException:
        return None


def _quantity(value: str) -> tuple[Decimal, str] | None:
    match = _MEASURE.fullmatch(value)
    if not match:
        return None
    prefix = (match["prefix"] or "").strip().casefold()
    prefix = _CURRENCIES.get(prefix, prefix)
    unit = (match["unit"] or "").casefold()
    if prefix and unit and unit != prefix:
        return None
    scale = _SCALES.get(match["scale"], 0)
    if unit in {"%", "percent"}:
        scale -= 2
        unit = ""
    number = _number((match["sign"] or "") + match["number"].replace(",", "") + (match["exponent"] or ""))
    if number is None or abs(number.adjusted()) > 1000:
        return None
    with localcontext() as ctx:
        ctx.prec = max(50, len(value))
        return number.scaleb(scale).normalize(), unit or prefix


def _value(value: _SCALAR) -> str:
    text = _key(str(value))
    quantity = _quantity(text)
    return " ".join(str(part) for part in quantity if part != "") if quantity else text


def _json(text: str) -> Any:
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate JSON field")
        return obj

    try:
        return json.loads(text, object_pairs_hook=unique)
    except (ValueError, RecursionError):
        return None


@dataclass(frozen=True, slots=True, order=True)
class Evidence:
    source: str
    version: str
    line: int
    column: int
    quote: str

    @property
    def id(self) -> str:
        return _fingerprint(self.source, self.version, self.line, self.column, self.quote)

    @property
    def extent(self) -> tuple[tuple[int, int], tuple[int, int]]:
        lines = self.quote.split("\n")
        end_column = self.column + len(lines[0]) if len(lines) == 1 else len(lines[-1])
        return (self.line, self.column), (self.line + len(lines) - 1, end_column)


@dataclass(frozen=True, slots=True)
class Fragment:
    source: str
    version: str
    line: int
    text: str
    column: int = 0
    line_starts: tuple[int, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(self, "line_starts", (0, *(match.end() for match in re.finditer("\n", self.text))))

    def contains(self, ref: Evidence) -> bool:
        line = ref.line - self.line
        column = ref.column - self.column if line == 0 else ref.column
        return (self.source == ref.source and self.version == ref.version and 0 <= line < len(self.line_starts)
                and column >= 0 and (line + 1 == len(self.line_starts) or self.line_starts[line] + column < self.line_starts[line + 1])
                and self.text.startswith(ref.quote, self.line_starts[line] + column))

    def locate(self, quote: str, line: int | None = None) -> set[Evidence]:
        pattern = r"\s+".join(re.escape(word) for word in quote.split())
        matches = set()
        for match in re.finditer(pattern, self.text):
            index = bisect_right(self.line_starts, match.start()) - 1
            start = self.line + index
            if line is None or line == start:
                column = match.start() - self.line_starts[index]
                if start == self.line:
                    column += self.column
                matches.add(Evidence(self.source, self.version, start, column, match.group()))
        return matches


@dataclass(frozen=True, slots=True)
class Knowledge:
    value: str
    refs: frozenset[Evidence]
    inputs: tuple[tuple[str, str], ...] = ()


@dataclass(slots=True)
class Finding:
    scope: str
    object: str
    fields: dict[str, Knowledge] = field(default_factory=dict)
    verdict: str = "pending"
    verdict_refs: frozenset[Evidence] = frozenset()
    report_refs: frozenset[Evidence] = frozenset()
    report_text: str = ""


@dataclass(frozen=True, slots=True, order=True)
class Proof:
    evidence: tuple[Evidence, ...]
    field_evidence: tuple[tuple[str, tuple[Evidence, ...]], ...]
    verdict_evidence: tuple[Evidence, ...]
    report_evidence: tuple[Evidence, ...]
    report_anchor: str
    trajectory: str = ""
    scope: str = ""
    decision_id: str = ""
    decision_order: int = -1


@dataclass(frozen=True, slots=True)
class Check:
    id: str
    scope: str
    object: str
    fields: tuple[tuple[str, str], ...]
    verdict: str
    proofs: tuple[Proof, ...]


_Candidate = tuple[str, str, tuple[tuple[str, str], ...], str]
_Definitions = dict[str, dict[_Candidate, frozenset[Proof]]]
_Artifact = tuple[int, dict[str, Finding], set[Fragment]]


def _freeze_checks(definitions: _Definitions) -> tuple[Check, ...]:
    checks = []
    for identifier, candidates in sorted(definitions.items()):
        # Earlier partial findings can be extended by a later supported verdict.
        # Competing values or incompatible verdicts still prevent freezing.
        candidates = {row: proofs for row, proofs in candidates.items() if not any(
            row != other and row[:2] == other[:2] and set(row[2]) <= set(other[2])
            and (row[3] == other[3] or row[3] == "pending") for other in candidates
        )}
        if len(candidates) == 1:
            candidate, proofs = next(iter(candidates.items()))
            checks.append(Check(identifier, *candidate, tuple(sorted(proofs))))
    # A plain quotation can corroborate a named finding in the same corpus.
    # Keep the richer check instead of a second criterion for the same source span.
    named_evidence = {ref for check in checks if check.scope != "source excerpt"
                      for proof in check.proofs for ref in proof.evidence}
    return tuple(check for check in checks if check.scope != "source excerpt" or not all(
        _covers(named_evidence, proof.evidence) for proof in check.proofs
    ))


def _pack_finding(finding: Finding) -> dict[str, Any]:
    return {
        "scope": finding.scope,
        "object": finding.object,
        "fields": {key: (row.value, tuple(map(astuple, sorted(row.refs))), row.inputs)
                   for key, row in finding.fields.items()},
        "verdict": finding.verdict,
        "verdict_refs": tuple(map(astuple, sorted(finding.verdict_refs))),
        "report_text": finding.report_text,
        "report_refs": tuple(map(astuple, sorted(finding.report_refs))),
    }


def _unpack_finding(row: dict[str, Any]) -> Finding:
    def references(items):
        return frozenset(Evidence(*item) for item in items)

    fields = {key: Knowledge(value, references(refs), inputs)
              for key, (value, refs, inputs) in row["fields"].items()}
    return Finding(row["scope"], row["object"], fields, row["verdict"],
                   references(row["verdict_refs"]), references(row["report_refs"]), row["report_text"])


def _unpack_proof(row: tuple) -> Proof:
    evidence, fields, verdict, report, anchor, *origin = row
    return Proof(tuple(Evidence(*ref) for ref in evidence),
                 tuple((key, tuple(Evidence(*ref) for ref in refs)) for key, refs in fields),
                 tuple(Evidence(*ref) for ref in verdict), tuple(Evidence(*ref) for ref in report), anchor, *origin)


@dataclass(frozen=True, slots=True)
class ReplayHistory:
    """Accumulated production traces and posterior observations for one audit context."""

    episodes: tuple[dict[str, Any], ...]
    success_threshold: float
    definitions: _Definitions
    artifacts: dict[str, _Artifact]
    checks: tuple[Check, ...]
    reference_only: bool = False
    empty_reason: str | None = None
    graph_scope: str | None = "central"
    state_schema: int | None = _STATE_SCHEMA

    def to_checkpoint(self) -> dict[str, Any]:
        """Encode with built-in types so Slime can load it in weights-only mode."""

        return {
            "episodes": self.episodes,
            "success_threshold": self.success_threshold,
            "reference_only": self.reference_only,
            "graph_scope": self.graph_scope,
            "empty_reason": self.empty_reason,
            "state_schema": self.state_schema,
            "definitions": {
                key: {candidate: tuple(map(astuple, sorted(proofs))) for candidate, proofs in candidates.items()}
                for key, candidates in self.definitions.items()
            },
            "artifacts": {
                key: (order, {name: _pack_finding(finding) for name, finding in findings.items()},
                      tuple(sorted((part.source, part.version, part.line, part.text, part.column) for part in fragments)))
                for key, (order, findings, fragments) in self.artifacts.items()
            },
        }

    @classmethod
    def from_checkpoint(cls, checkpoint: dict[str, Any]) -> ReplayHistory:
        definitions = {
            key: {candidate: frozenset(map(_unpack_proof, proofs)) for candidate, proofs in candidates.items()}
            for key, candidates in checkpoint["definitions"].items()
        }
        artifacts = {
            key: (order, {name: _unpack_finding(finding) for name, finding in findings.items()},
                  {Fragment(*part) for part in fragments})
            for key, (order, findings, fragments) in checkpoint["artifacts"].items()
        }
        return cls(checkpoint["episodes"], checkpoint["success_threshold"], definitions, artifacts,
                   _freeze_checks(definitions), reference_only=checkpoint.get("reference_only", False),
                   empty_reason=checkpoint.get("empty_reason"), graph_scope=checkpoint.get("graph_scope"), state_schema=checkpoint.get("state_schema"))


def _blocks(texts):
    for text in texts:
        for match in _PROGRESS.finditer(text):
            records = _json(match[1])
            if isinstance(records, list):
                yield from (entry for entry in records if isinstance(entry, Mapping))


def _citations(value, fragments, aliases) -> frozenset[Evidence]:
    resolved = set()
    if not isinstance(value, list) or not value:
        return frozenset()
    for row in value:
        if not isinstance(row, Mapping):
            return frozenset()
        source = row.get("source")
        quote = _text(row.get("quote"))
        line = row.get("line")
        if not isinstance(source, str) or not quote.strip() or (line is not None and (type(line) is not int or line < 1)):
            return frozenset()
        source = aliases.get(source, source)
        matches = set().union(*(part.locate(quote, line) for part in fragments if part.source == source))
        if len(matches) != 1:
            return frozenset()
        resolved.update(matches)
    return frozenset(resolved)


def _retained(refs, fragments) -> bool:
    return all(any(part.contains(ref) for part in fragments) for ref in refs)


def _covers(refs, needed) -> bool:
    return all(any(ref.source == wanted.source and ref.version == wanted.version and
                   ref.extent[0] <= wanted.extent[0] and wanted.extent[1] <= ref.extent[1]
                   for ref in refs) for wanted in needed)


def _report_contains(delivery: str, text: str) -> bool:
    clean = strip_progress(delivery)
    if text in clean:
        return True
    pending = [_json(clean)]
    while pending:
        value = pending.pop()
        if isinstance(value, str) and text in value:
            return True
        if isinstance(value, Mapping):
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)
    return False


def _grounded(value: str, refs: frozenset[Evidence]) -> bool:
    pattern = rf"(?<!\w){re.escape(value)}(?!\w)"
    quantity = _quantity(value)
    for ref in refs:
        quote = _key(ref.quote)
        if quantity is None and re.search(pattern, quote):
            return True
        if quantity is not None and any(_quantity(match.group().strip()) == quantity for match in _MEASURE.finditer(quote)):
            return True
    return False


def _calculate(row, fields) -> Knowledge | None:
    operation = row.get("operation")
    operands = row.get("operands")
    if not isinstance(operands, list) or len(operands) < 2:
        return None
    inputs = [f"fact:{_key(name)}" for name in operands]
    if not all(key in fields for key in inputs):
        return None
    quantities = [_quantity(fields[key].value) for key in inputs]
    expected = _quantity(_value(row["value"]))
    if expected is None or any(quantity is None for quantity in quantities):
        return None
    result, unit = quantities[0]
    result = Fraction(result)
    for value, operand_unit in quantities[1:]:
        value = Fraction(value)
        if operation in {"sum", "difference"} and unit == operand_unit:
            result = result + value if operation == "sum" else result - value
        elif operation == "product" and (not unit or not operand_unit):
            result, unit = result * value, unit or operand_unit
        elif operation == "ratio" and value and (not operand_unit or unit == operand_unit):
            result, unit = result / value, "" if operand_unit else unit
        else:
            return None
    if result != Fraction(expected[0]) or unit != expected[1]:
        return None
    return Knowledge(_value(row["value"]), frozenset().union(*(fields[key].refs for key in inputs)),
                     tuple((key, fields[key].value) for key in inputs))


def _invalidate(finding, fragments):
    stale = {key for key, row in finding.fields.items() if not _retained(row.refs, fragments)}
    while True:
        dependent = {key for key, row in finding.fields.items() if any(
            name in stale or name not in finding.fields or finding.fields[name].value != value for name, value in row.inputs
        )}
        if dependent <= stale:
            break
        stale.update(dependent)
    for key in stale:
        del finding.fields[key]
    if stale or not _retained(finding.verdict_refs, fragments):
        finding.verdict, finding.verdict_refs = "pending", frozenset()
    if stale or not _retained(finding.report_refs, fragments):
        finding.report_text, finding.report_refs = "", frozenset()


def _observe(workspace, entry, fragments, aliases, delivery):
    scope, criterion, obj = (_key(entry.get(key)) for key in ("scope", "check", "object"))
    if not all((scope, criterion, obj)):
        return
    check_id = _fingerprint(scope, criterion, obj)
    finding = workspace.setdefault(check_id, Finding(scope, obj))
    previous = finding.fields.copy()
    for prefix, key in (("fact", "facts"), ("rule", "rules")):
        rows = entry.get(key)
        if not isinstance(rows, Mapping):
            continue
        for name, row in rows.items():
            if not _key(name) or not isinstance(row, Mapping):
                continue
            field_id = f"{prefix}:{_key(name)}"
            if row.get("retract") is True:
                finding.fields.pop(field_id, None)
                continue
            if not isinstance(row.get("value"), _SCALAR):
                continue
            value = _value(row["value"])
            refs = _citations(row.get("refs", entry.get("refs")), fragments, aliases)
            knowledge = None
            if prefix == "fact" and "operation" in row:
                knowledge = _calculate(row, finding.fields)
            elif value and refs and _grounded(value, refs):
                knowledge = Knowledge(value, refs)
            if knowledge is not None:
                finding.fields[field_id] = knowledge
            elif field_id in finding.fields and finding.fields[field_id].value != value:
                del finding.fields[field_id]
    _invalidate(finding, fragments)
    if finding.fields != previous:
        finding.verdict, finding.verdict_refs = "pending", frozenset()
        finding.report_text, finding.report_refs = "", frozenset()

    verdict = _key(entry.get("verdict")).replace(" ", "_").replace("-", "_")
    refs = _citations(entry.get("refs"), fragments, aliases)
    if verdict in _VERIFIED and refs:
        if (finding.verdict, finding.verdict_refs) != (verdict, refs):
            finding.report_text, finding.report_refs = "", frozenset()
        finding.verdict, finding.verdict_refs = verdict, refs
    elif verdict in _VERIFIED or verdict in {"pending", "blocked"}:
        finding.verdict = "blocked" if verdict == "blocked" else "pending"
        finding.verdict_refs = frozenset()
        finding.report_text, finding.report_refs = "", frozenset()

    if delivery and isinstance(report := entry.get("report"), Mapping):
        text = _text(report.get("text")).strip()
        report_refs = _citations(report.get("refs"), fragments, aliases)
        if text and _report_contains(delivery, text) and report_refs:
            finding.report_text, finding.report_refs = text, report_refs
    return check_id


def _learn(identifier, finding, definitions, origin):
    if not finding.fields:
        return
    premises = frozenset().union(*(row.refs for row in finding.fields.values()))
    verified = finding.verdict in _VERIFIED and _covers(finding.verdict_refs, premises)
    verdict_refs = finding.verdict_refs if verified else frozenset()
    reported = verified and finding.report_text and _covers(finding.report_refs, verdict_refs)
    report_refs = finding.report_refs if reported else frozenset()
    proof = Proof(tuple(sorted(premises | verdict_refs | report_refs)),
                  tuple(sorted((name, tuple(sorted(row.refs))) for name, row in finding.fields.items())),
                  tuple(sorted(verdict_refs)), tuple(sorted(report_refs)),
                  _key(finding.report_text) if reported else "", *origin)
    fields = tuple(sorted((name, row.value) for name, row in finding.fields.items()))
    verdict = finding.verdict if verified else "pending"
    definitions[identifier][finding.scope, finding.object, fields, verdict].add(proof)


def _matching_progress(check, finding, observed, unknown):
    fields_match = finding is not None and all(
        field in finding.fields and finding.fields[field].value == value for field, value in check.fields
    )
    grounded = [proof for proof in observed if fields_match and all(
        _covers(finding.fields[field].refs, refs) for field, refs in proof.field_evidence
    )]
    verified = [proof for proof in grounded if proof.verdict_evidence and finding.verdict == check.verdict
                and _covers(finding.verdict_refs, proof.verdict_evidence)]
    reported = any(
        proof.report_evidence and _key(finding.report_text) == proof.report_anchor and _covers(finding.report_refs, proof.report_evidence)
        for proof in verified
    )
    return tuple(1 if bit else None if unknown else 0 for bit in (observed, grounded, verified, reported))


def _join_reads(fragments, materials):
    """Coalesce overlapping windows, including the newline between adjacent line reads."""
    runs = defaultdict(list)
    result = set()
    for part in fragments:
        original = materials.get(part.source)
        if original is None or original.version != part.version or not 1 <= part.line <= len(original.line_starts):
            result.add(part)
            continue
        start = original.line_starts[part.line - 1] + part.column
        if not original.text.startswith(part.text, start):
            result.add(part)
            continue
        runs[part.source].append((start, start + len(part.text), part))
    for source, windows in runs.items():
        original = materials[source]
        windows.sort(key=lambda row: row[:2])
        left, right, first = windows[0]
        for start, end, part in windows[1:]:
            if start <= right or (start == right + 1 and original.text[right:start] == "\n"):
                right = max(right, end)
            else:
                result.add(Fragment(source, original.version, first.line, original.text[left:right], first.column))
                left, right, first = start, end, part
        result.add(Fragment(source, original.version, first.line, original.text[left:right], first.column))
    return result


def _evidence_units(fragments):
    """Union observed spans per original line regardless of read window boundaries."""
    spans = defaultdict(set)
    for part in fragments:
        for offset, text in enumerate(part.text.split("\n")):
            if text:
                spans[part.source, part.version, part.line + offset].add((part.column if offset == 0 else 0, text))
    units = []
    for location, ranges in spans.items():
        start, body = -1, ""
        for column, text in sorted(ranges):
            if start < 0 or column > start + len(body):
                if start >= 0:
                    units.append(Evidence(*location, start, body).id)
                start, body = column, text
            else:
                body += text[max(0, start + len(body) - column):]
        units.append(Evidence(*location, start, body).id)
    return tuple(sorted(units))


def _state(context, phase, workspace, fragments, checks, unknown, cache, *, workflow=(), environment=()):
    available = {ref for check in checks for proof in check.proofs for ref in proof.evidence
                 if _retained((ref,), fragments)}
    evidence = _evidence_units(fragments)
    facts = tuple(sorted((identifier, name, row.value) for identifier, finding in workspace.items()
                         if not environment or finding.scope != "assertion"
                         for name, row in finding.fields.items()))
    critical_names = {(check.id, name) for check in checks for name, _ in check.fields}
    critical = tuple(row for row in facts if row[:2] in critical_names)
    knowledge = tuple(sorted(_fingerprint(*row) for row in facts))
    progress, verification = [], []
    for check in checks:
        finding = workspace.get(check.id)
        observed = tuple(proof for proof in check.proofs if available.issuperset(proof.evidence))
        observation = ((tuple(finding.fields.items()), finding.verdict, finding.verdict_refs,
                        finding.report_text, finding.report_refs) if finding else None)
        dependencies = (observed, observation, unknown)
        cached = cache.get(check.id)
        if cached is None or cached[0] != dependencies:
            cached = dependencies, _matching_progress(check, finding, observed, unknown)
            cache[check.id] = cached
        bits = cached[1]
        progress.append((check.id, bits))
        verdict = finding.verdict if finding else "pending"
        verification.append((check.id, check.object, verdict, bits))
    checked = {check.id for check in checks}
    verification.extend((identifier, finding.object, finding.verdict, None)
                        for identifier, finding in sorted(workspace.items()) if identifier not in checked and finding.fields
                        and (not environment or finding.scope != "assertion"))
    return State(context, phase, tuple(sorted(evidence)), knowledge, tuple(verification), tuple(progress), critical, facts,
                 unknown=unknown, workflow=workflow, environment=environment)


def _call_id(message):
    return message.get("tool_call_id", message.get("id"))


def _receipt_key(message):
    return _call_id(message), _text(message.get("content"))


def _material_receipts(messages):
    return [message for message in messages if message.get("type") == "tool"]


def _model_steps(events):
    """Align each scope's raw response, executed calls and receipt visibility."""
    scopes = defaultdict(list)
    ended = {}
    by_id = defaultdict(dict)
    calls = defaultdict(dict)
    executions = defaultdict(list)
    pending = defaultdict(list)
    raw_receipts = defaultdict(list)
    execution = defaultdict(list)
    requested = set()
    orphaned = {}
    for order, event in enumerate(events):
        kind = event.get("kind")
        scope = event.get("scope")
        decision = event.get("decision_id")
        if scope is None and is_central_role(event.get("role")):
            scope = "central"
        if not decision and kind in {"tool_start", "tool_result"} and scope is not None:
            call = event.get("call") or {}
            decision = f"{scope}/tool/{call.get('id') or _fingerprint(call)}"
        if decision and scope is not None and kind in {"model_response", "sampled_response", "tool_start", "tool_result"}:
            orphaned.setdefault(decision, (order, {"decision_id": decision, "scope": scope}))
        if kind == "model_request" and decision and scope is not None:
            requested.add(decision)
            scopes[scope].append((order, event))
        elif kind == "scope_end" and scope is not None:
            ended[scope] = (order, event)
        elif kind in {"model_response", "sampled_response", "model_error"} and decision:
            by_id[decision][kind] = event
        elif kind in {"tool_start", "tool_result"} and decision:
            call = event.get("call") or {}
            identity = call.get("id") or f"unidentified/{_fingerprint(call)}"
            call = call if call.get("id") else {**call, "id": identity}
            calls[decision][identity] = call
            waiting = pending[decision, identity]
            if kind == "tool_result" and waiting:
                waiting.pop(0)["result_order"] = order
            else:
                attempt = {"call": call, "start_order": order if kind == "tool_start" else None,
                           "result_order": order if kind == "tool_result" else None}
                executions[decision].append(attempt)
                if kind == "tool_start":
                    waiting.append(attempt)
            if kind == "tool_result":
                raw_receipts[decision].extend(event.get("receipts") or ())
                execution[decision].extend(event.get("execution_messages") or ())

    for decision in orphaned.keys() - requested:
        order, request = orphaned[decision]
        scopes[request["scope"]].append((order, request))
    for scope, requests in scopes.items():
        requests.sort(key=lambda item: item[0])
        steps = []
        deliveries = defaultdict(list)
        for order, request in requests:
            if by_id[request["decision_id"]].get("model_error"):
                continue
            for receipt in _material_receipts(request.get("messages") or ()):
                deliveries[_call_id(receipt)].append((order, request["decision_id"], receipt))
        for i, (order, request) in enumerate(requests):
            decision = request["decision_id"]
            response = by_id[decision].get("model_response")
            sampled = by_id[decision].get("sampled_response")
            model_messages = list((response or {}).get("messages") or ())
            if not calls[decision] and (
                (not model_messages and not sampled)
                or (sampled and sampled.get("finish_reason") == "length" and sampled.get("output_ids") == [])
            ):
                if steps:
                    steps[-1]["complete"] = False
                continue
            declared = [call for message in model_messages for call in (message.get("tool_calls") or ())]
            _, next_history = requests[i + 1] if i + 1 < len(requests) else ended.get(scope, (len(events), None))
            following = list((next_history or {}).get("messages") or ())
            recorded = list(raw_receipts[decision])
            returned = {_call_id(receipt) for receipt in [*_material_receipts(following), *recorded]}
            actual_calls = {call["id"]: call for call in declared if call.get("id") and call["id"] in returned}
            attempts = [*executions[decision], *({"call": call, "start_order": None, "result_order": None}
                        for key, call in actual_calls.items() if key not in calls[decision])]
            actual_calls.update(calls[decision])
            # scope_end is execution state, not another effective model request.
            visible_history = following if i + 1 < len(requests) and not by_id[next_history["decision_id"]].get("model_error") else []
            observed = [receipt for receipt in _material_receipts(visible_history) if _call_id(receipt) in actual_calls]
            raw_by_key = {_receipt_key(receipt): receipt for receipt in recorded}
            observed = [{**raw_by_key.get(_receipt_key(receipt), {}), **receipt} for receipt in observed]
            seen = {_receipt_key(receipt) for receipt in observed}
            receipts = [*observed, *(receipt for receipt in recorded if _receipt_key(receipt) not in seen)]
            returned = {_call_id(receipt) for receipt in receipts}
            replacements = {receipt["source_tool_call_id"] for receipt in [*_material_receipts(following), *recorded]
                            if receipt.get("source_tool_call_id")}
            attributed = all(call.get("id") and call["id"] in returned | replacements for call in declared)
            complete = ("messages" in request and bool(model_messages) and attributed and
                        actual_calls.keys() <= returned and (not declared and not actual_calls or next_history is not None))
            budget = request.get("receipt_budget") or {}
            window = budget.get("window")
            actual_tokens = len(sampled["prompt_ids"]) if sampled and isinstance(sampled.get("prompt_ids"), list) else None
            context_overflow = bool((by_id[decision].get("model_error") or {}).get("context_overflow")
                                    or (window and actual_tokens is not None and actual_tokens >= window))
            steps.append({
                "context_overflow": context_overflow,
                "decision_id": decision,
                "decision_order": order,
                "request": request,
                "response": model_messages,
                "declared_calls": declared,
                "sampled": sampled,
                "calls": tuple(attempt["call"] for attempt in attempts),
                "executions": attempts,
                "receipts": receipts,
                "raw_receipts": recorded,
                "visible_receipts": observed,
                "execution_messages": execution[decision],
                "next_history": visible_history,
                "receipt_deliveries": {
                    call_id: next((target for sequence, target, _ in deliveries.get(call_id, ()) if sequence > order), None)
                    for call_id in actual_calls
                },
                "missing_receipts": sorted(call_id for call_id in actual_calls
                                           if not any(seq > order for seq, _, _ in deliveries.get(call_id, ()))),
                "complete": complete and not context_overflow,
            })
        if steps:
            yield scope, steps


def _catalog(episode):
    aliases, materials = {}, {}
    for alias, row in (episode.get("sources") or {}).items():
        if not isinstance(row, Mapping) or not all(isinstance(row.get(key), str) and row[key]
                                                  for key in ("source", "version", "text")):
            continue
        source, version, body = (row[key] for key in ("source", "version", "text"))
        aliases[alias] = aliases[source] = source
        materials[source] = Fragment(source, version, 1, body.replace("\r\n", "\n"))
    return aliases, materials


def _inline(messages, materials):
    texts = [_text(message.get("content")).replace("\r\n", "\n") for message in messages
             if message.get("type") in {"human", "user", "system"}]
    return {part for part in materials.values() if any(part.text in text for text in texts)}


_QUOTED = re.compile(r'“([^”\n]+)”|"([^"\n]+)"|`([^`\n]+)`')
_LOCATION = re.compile(r"(?P<source>[^\s:]+)(?::|#L)(?P<line>[1-9][0-9]*)[:\s]+(?P<quote>.+)")


def _literal_refs(text, fragments, aliases):
    """Start with assertions or quotations in the log, then look them up."""
    refs = set()
    def resolve(quote, source=None, line=None):
        if not isinstance(quote, str) or not quote.strip():
            return
        matches = {ref for part in fragments if source is None or part.source == source
                   for ref in part.locate(quote, line)}
        if len(matches) == 1:
            refs.update(matches)

    def visit(value):
        if isinstance(value, list):
            for item in value:
                visit(item)
        elif isinstance(value, dict):
            if "quote" in value:
                source, line = value.get("source"), value.get("line")
                if isinstance(source, str) and (line is None or type(line) is int and line > 0):
                    resolve(value["quote"], aliases.get(source, source), line)
            else:
                for key, item in value.items():
                    if key not in {"source", "line", "path", "id"}:
                        visit(item)
        elif isinstance(value, str):
            for raw in value.splitlines():
                statement = raw.strip().lstrip("->* ").strip()
                if match := _LOCATION.search(statement):
                    source = match["source"]
                    resolve(match["quote"].strip('"“”` '), aliases.get(source, source), int(match["line"]))
                    continue
                candidates = [part for groups in _QUOTED.findall(statement) for part in groups if part]
                if not candidates:
                    candidates = re.split(r"(?<=[.!?。！？])\s+", statement)
                for candidate in candidates:
                    if (8 <= len(candidate) <= 500 and any(c.isalpha() for c in candidate)
                            and not candidate.endswith(("?", "？"))):
                        resolve(candidate)

    # A malformed structured reference must not become an anonymous quote.
    if "<dcc_evidence>" in text:
        for entry in delegated_evidence(text):
            resolve(entry.quote, aliases.get(entry.source, entry.source), entry.line)
    else:
        clean = strip_progress(text)
        payload = _json(clean)
        visit(payload if isinstance(payload, (list, dict)) else clean)
    return refs


_FIELD_PAIR = re.compile(r"([\w][\w /().%-]{0,79}?)\s*(?:[:=：]|\bis\b)\s*(.{1,160})$", re.I)


def _field_assertions(text):
    """Extract explicit label/value assertions from an older public response."""
    def walk(value):
        if isinstance(value, list):
            for item in value:
                yield from walk(item)
        elif isinstance(value, dict):
            if "quote" in value or "source" in value and "line" in value:
                return
            for name, item in value.items():
                if isinstance(item, (list, dict)):
                    yield from walk(item)
                elif isinstance(item, _SCALAR) and name not in {"id", "source", "line", "path", "quote"}:
                    yield name, str(item)
        elif isinstance(value, str):
            for line in value.splitlines():
                if match := _FIELD_PAIR.fullmatch(line.strip(" \t-*")):
                    yield match[1], match[2].strip().rstrip(".。")
    if "<dcc_evidence>" not in text and "<dcc_progress>" not in text:
        payload = _json(text)
        yield from walk(payload if isinstance(payload, (dict, list)) else text)


def _field_refs(text, fragments):
    for name, value in _field_assertions(text):
        if not name.strip() or not value.strip() or len(name) > 80 or len(value) > 160:
            continue
        label = r"[ \t]+".join(map(re.escape, name.strip().split()))
        literal = r"[ \t]+".join(map(re.escape, value.strip().split()))
        pattern = re.compile(rf'(?<!\w){label}["\x27]?[ \t]*(?:[:=：]|\bis\b)[ \t]*["\x27]?{literal}(?!\w|[.,]\d)', re.I)
        refs = set()
        for part in fragments:
            for match in pattern.finditer(part.text):
                index = bisect_right(part.line_starts, match.start()) - 1
                column = match.start() - part.line_starts[index] + (part.column if index == 0 else 0)
                refs.add(Evidence(part.source, part.version, part.line + index, column, match.group()))
        if len(refs) == 1:
            yield name, value, refs.pop()


def _delegate_fragments(body, aliases, materials):
    payload = _json(body)
    if not isinstance(payload, Mapping) or payload.get("action_type") != "DELEGATE" or payload.get("error"):
        return set()
    return {Fragment(ref.source, ref.version, ref.line, ref.quote, ref.column)
            for ref in _literal_refs(_text(payload.get("result")), materials.values(), aliases)}


def _source(receipt, call, aliases, materials):
    """Decode source content from actual tool output with an anchored location."""
    if receipt.get("status") == "error":
        return set(), None, False
    body = _text(receipt.get("content")).replace("\r\n", "\n")
    if not body or body.startswith("Error:"):
        return set(), None, False
    name = call.get("name", receipt.get("name"))
    args = call.get("args") or {}
    if not isinstance(args, Mapping):
        return set(), None, False
    if name == "sp_delegate":
        return _delegate_fragments(body, aliases, materials), None, False
    if name == "web_search":
        payload = _json(body)
        results = payload.get("results") if isinstance(payload, Mapping) else None
        if not isinstance(results, list):
            return set(), None, False
        return ({Fragment(row["url"], _fingerprint(row["content"]), 1, row["content"])
                 for row in results if isinstance(row, Mapping) and isinstance(row.get("url"), str)
                 and isinstance(row.get("content"), str) and row["content"].strip()}, None, False)
    if name == "grep":
        refs = set()
        for line in body.splitlines():
            if match := _LOCATION.fullmatch(line):
                original = materials.get(aliases.get(match["source"], match["source"]))
                if original and match["quote"].strip():
                    refs.update(original.locate(match["quote"], int(match["line"])))
        return {Fragment(ref.source, ref.version, ref.line, ref.quote, ref.column) for ref in refs}, None, False
    argument_path = args.get("path")
    path = receipt.get("source") or argument_path
    if not isinstance(path, str):
        return set(), None, False
    source = aliases.get(path) or (aliases.get(argument_path) if isinstance(argument_path, str) else None) or path
    registered = materials.get(source)
    if name in _WRITES:
        return set(), source if body.strip() == "OK" else None, False
    if name != "read_file":
        return set(), None, False

    body = _TRUNCATION.sub("", body.removesuffix("\n...<truncated>"))
    # Tool-output middleware can send a head/tail preview. Only the head
    # retains the starting coordinates of this read.
    for marker in ("\n\n[Full read_file output saved to ", "\n\n[... "):
        head, separator, tail = body.partition(marker)
        if separator and ("chars omitted from this preview." in tail or "chars omitted from read_file output." in tail):
            body = head
            break
    if not body:
        return set(), None, False
    if body == "(empty)":
        return set(), source if registered else None, False
    first, last = args.get("start_line"), args.get("end_line")
    partial = first is not None and last is not None
    if partial and (type(first) is not int or type(last) is not int or first < 1 or first > last):
        return set(), None, False
    line = first if partial else 1
    version = receipt.get("version")
    if registered:
        expected = "\n".join(registered.text.splitlines()[first - 1:last]) if partial else registered.text
        if version and version != registered.version:
            return {Fragment(source, version, line, body)}, source, True
        if not expected.startswith(body):
            return set(), source, False
        return {Fragment(source, registered.version, line, body)}, None, not partial and body == expected
    if isinstance(version, str) and version:
        return {Fragment(source, version, line, body)}, None, True
    return set(), None, False


def _texts(step):
    for message in step["response"]:
        if message.get("framework_message"):
            continue
        content = _text(message.get("content"))
        if content:
            yield content
    sampled_text = _text((step["sampled"] or {}).get("public_text"))
    if sampled_text and all(sampled_text != _text(message.get("content")) for message in step["response"]):
        yield sampled_text
    for call in step["declared_calls"]:
        field = {"sp_finish": "summary", "sp_think": "task", "sp_thought": "task",
                 "sp_revise": "correction", "sp_reflect": "task", "sp_summarize": "summary", "write_file": "content"}.get(call.get("name"))
        if field and isinstance(call.get("args"), Mapping) and (value := _text(call["args"].get(field))):
            yield value


def _delivery(episode, scope, step):
    answer = _text(episode.get("final_answer"))
    if scope != "central" or episode.get("delivery_external") or not answer.strip():
        return ""
    clean = strip_progress(answer)
    if not clean:
        return ""
    # StackPlanner renders its terminal answer from the sampled FINISH summary.
    for text in _texts(step):
        if strip_progress(text) and (clean == strip_progress(text) or clean.startswith(strip_progress(text) + "\n\n")):
            return answer
    return ""


def _artifact_delivery(episode, step):
    """Bind a selected artifact to the exact sampled successful file write."""
    path = episode.get("delivery_path")
    answer = _text(episode.get("final_answer"))
    if not episode.get("delivery_external") or not path or not answer:
        return ""
    for call in step["calls"]:
        args = call.get("args")
        if (call.get("name") == "write_file" and isinstance(args, Mapping) and args.get("path") == path
                and not args.get("append") and _text(args.get("content")) == answer
                and any(declared.get("id") == call["id"] and declared.get("args") == args
                        for declared in step["declared_calls"]) and any(
                    _call_id(receipt) == call["id"] and receipt.get("status") != "error"
                    and _text(receipt.get("content")).strip() == "OK" for receipt in step["receipts"]
                )):
            return answer
    return ""


def _observe_text(text, workspace, available, aliases, delivery, learn, origin, *, task_fragment=None, claim=False):
    # Only model-authored text or delivered result text can introduce a
    # candidate. The visible task is an optional verifier for task-input facts.
    verifiers = available | {task_fragment} if task_fragment else available
    entries = list(_blocks((text,)))
    if not entries:
        payload = _json(text)
        records = payload if isinstance(payload, list) else [payload]
        entries = [row for row in records if isinstance(row, Mapping) and {"scope", "check", "object"} <= row.keys()]
    findings = set()
    for entry in entries:
        key = _observe(workspace, entry, verifiers, aliases, delivery)
        if key:
            findings.add(key)
    if not entries:
        fields = list(_field_refs(text, available))
        if task_fragment:
            bound = {(_key(name), _value(value)) for name, value, _ in fields}
            fields.extend(row for row in _field_refs(text, (task_fragment,)) if (_key(row[0]), _value(row[1])) not in bound)
        for name, value, ref in fields:
            key = _key(name)
            identifier = _fingerprint("source field", ref.source, ref.version, ref.line, ref.column, key)
            workspace[identifier] = Finding("source field", ref.source, {f"fact:{key}": Knowledge(_value(value), frozenset({ref}))})
            findings.add(identifier)
        refs = _literal_refs(text, available, aliases)
        if task_fragment:
            # Registered originals take precedence over copies in the task.
            original_quotes = {ref.quote for ref in refs}
            refs.update(ref for ref in _literal_refs(text, (task_fragment,), aliases) if ref.quote not in original_quotes)
        for ref in refs:
            if any(_covers((field_ref,), (ref,)) for _, _, field_ref in fields):
                continue
            identifier = _fingerprint("source excerpt", ref.id)
            workspace[identifier] = Finding("source excerpt", ref.source, {"fact:excerpt": Knowledge(ref.quote, frozenset({ref}))})
            findings.add(identifier)
    for key in findings:
        finding = workspace[key]
        if task_fragment:
            for row in finding.fields.values():
                available.update(Fragment(ref.source, ref.version, ref.line, ref.quote, ref.column)
                                 for ref in row.refs if ref.source == task_fragment.source)
        if learn is not None:
            _learn(key, finding, learn, origin)
    # Preserve an expressed legacy conclusion independently of whether it can
    # supply a check. Unverified claims never enter the induction pass.
    if claim and not entries and learn is None:
        statement = re.sub(r"<dcc_evidence>.*?</dcc_evidence>", "", strip_progress(text), flags=re.S).strip()
        if statement and (not findings or statement != text):
            identifier = _fingerprint("assertion", _key(statement))
            workspace[identifier] = Finding("assertion", "central", {"claim": Knowledge(statement, frozenset())})


def _replay_scope(episode, scope, steps, checks=(), *, learn=None, induct=False):
    aliases, materials = _catalog(episode)
    workspace, progress_cache = {}, {}
    available, revoked, versions = set(), set(), {}
    calls, receipts, owners = {}, {}, {}
    seen_receipts = set()
    states, actions = [], []
    unknown = False
    task_text = _text(episode.get("task_text") or episode.get("prompt")).replace("\r\n", "\n")
    task = Fragment("task-prompt", _fingerprint(task_text), 1, task_text) if task_text else None
    context = episode["context"]
    extract = environment_extractor(context[0]) if isinstance(context, (tuple, list)) and context and not induct else None
    statements = []
    visible_task = ""

    def environment():
        if extract is None:
            return ()
        view = Observation(visible_task, tuple(available), tuple(statements))
        return tuple(sorted(extract(view).items()))

    task_visible = False
    if task:
        aliases.setdefault("prompt", task.source)
    for index, step in enumerate(steps):
        request = step["request"]
        messages = list(request.get("messages") or ())
        if isinstance(request.get("system"), Mapping):
            messages.insert(0, request["system"])
        origin = (episode["id"], scope, step["decision_id"], step["decision_order"])
        for msg in messages:
            for call in msg.get("tool_calls") or ():
                if call.get("id"):
                    calls[call["id"]] = call
        if task:
            task_visible |= any(msg.get("type") in {"user", "human"} and not msg.get("framework_message")
                                and task.text in _text(msg.get("content")).replace("\r\n", "\n") for msg in messages)
        task_fragment = task if task_visible else None
        if extract:
            if task_visible:
                visible_task = task.text
            elif not visible_task:
                visible_task = next((_text(msg.get("content")) for msg in messages if msg.get("type") in {"human", "user"}
                                     and not msg.get("framework_message")), "")
        visible = _inline(messages, materials)
        external = bool(visible - available)
        available.update(part for part in visible if part.source not in revoked and versions.get(part.source, part.version) == part.version)
        for raw in _material_receipts(messages):
            key = _receipt_key(raw)
            call_id = _call_id(raw)
            if key in seen_receipts:
                continue
            seen_receipts.add(key)
            receipt = {**receipts.get(key, {}), **raw}
            call = calls.get(call_id, {})
            parts, invalidated, restored = _source(receipt, call, aliases, materials)
            if invalidated:
                revoked.add(invalidated)
                available = {part for part in available if part.source != invalidated}
            if restored:
                revoked.difference_update(part.source for part in parts)
            for part in parts:
                if part.source in revoked:
                    continue
                if part.source in materials or not part.source.startswith(("http://", "https://")):
                    if versions.get(part.source, part.version) != part.version:
                        available = {old for old in available if old.source != part.source}
                    versions[part.source] = part.version
                if part not in available and call_id not in owners:
                    external = True
                available.add(part)
            if call.get("name", receipt.get("name")) == "sp_delegate" and receipt.get("status") != "error":
                payload = _json(_text(receipt.get("content")))
                if isinstance(payload, Mapping) and payload.get("action_type") == "DELEGATE" and not payload.get("error"):
                    result_text = _text(payload.get("result"))
                    if extract and (statement := public_statement(result_text)):
                        statements.append(statement)
                    _observe_text(result_text, workspace, available, aliases, "", learn,
                                  owners.get(call_id, origin), task_fragment=task_fragment, claim=True)
        available = _join_reads(available, materials)
        if actions and external:
            actions[-1]["external_material"] = True
        for finding in workspace.values():
            _invalidate(finding, available)
        unknown |= "messages" not in request or step["context_overflow"]
        workflow = central_workflow(request) if scope == "central" else ()
        missing_controls = scope == "central" and "tools" not in dict(workflow)
        if not induct:
            phase = dict(workflow).get("stage", "review")
            states.append(_state(episode["context"], phase, workspace, available, checks, unknown or missing_controls,
                                 progress_cache, workflow=workflow, environment=environment()))

        delivered = _delivery(episode, scope, step) if index == len(steps) - 1 else ""
        if induct and episode.get("delivery_external"):
            delivered = _artifact_delivery(episode, step)
        for text in _texts(step):
            if extract and (statement := public_statement(text)):
                statements.append(statement)
            _observe_text(text, workspace, available, aliases, delivered, learn, origin,
                          task_fragment=task_fragment, claim=scope == "central")
        for call in step["calls"]:
            calls[call["id"]] = call
            owners[call["id"]] = origin
        for receipt in step["raw_receipts"]:
            receipts[_receipt_key(receipt)] = receipt
        unknown |= not step["complete"]
        if not induct:
            conditions = request.get("conditions")
            pending = request.get("pending_calls")
            if isinstance(conditions, Mapping) and isinstance(pending, (tuple, list)):
                conditions = {**conditions, "pending": bool(pending), "materials": states[-1].evidence}
            else:
                conditions = None
            actions.append({**step, "external_material": False, "conditions": conditions, "actor_lane": scope,
                            "posterior_reference": episode.get("posterior_reference") is True})
    if induct:
        return
    states.append(_state(episode["context"], "ended", workspace, available, checks, unknown or missing_controls, progress_cache, environment=environment()))
    episode_id = episode["id"]
    return {"id": f"{episode_id}/{scope}", "episode_id": episode_id, "policy": episode["policy"],
            "production_episode_id": episode.get("production_episode_id", episode_id),
            "posterior_reference": episode.get("posterior_reference") is True,
            "episode_terminal": scope == "central",
            "termination": episode.get("termination"),
            "terminal_score": episode["terminal_score"], "states": states, "actions": actions}


def _strong(episode):
    if episode.get("model_tier") is not None:
        return episode["model_tier"] == "strong"
    return episode.get("posterior_reference") is True or ("posterior_reference" not in episode and episode.get("policy") == "strong")


def _eligible(episode, threshold):
    score = episode.get("terminal_score")
    return _strong(episode) and isinstance(score, (int, float)) and isfinite(score) and threshold <= score <= 1


def _replay_episode(episode, trajectories, checks):
    for scope, steps in trajectories:
        if scope == "central":
            return _replay_scope(episode, scope, steps, checks)
    context = episode["context"]
    extract = environment_extractor(context[0]) if isinstance(context, (tuple, list)) and context else None
    empty = tuple(sorted(extract(Observation("", (), ())).items())) if extract else ()
    state = _state(context, "ended", {}, (), checks, True, {}, environment=empty)
    return {"id": f"{episode['id']}/central", "episode_id": episode["id"], "policy": episode["policy"],
            "production_episode_id": episode.get("production_episode_id", episode["id"]),
            "posterior_reference": episode.get("posterior_reference") is True,
            "termination": episode.get("termination"),
            "terminal_score": episode["terminal_score"], "states": [state], "actions": []}


def extend_replay(
    previous: ReplayHistory | None, episodes, *, success_threshold: float = 1.0,
    reference_only: bool | None = None,
) -> tuple[ReplayHistory, list[dict[str, Any]], bool]:
    """Induce checks from new evidence, then replay affected Central decisions.

    The returned flag indicates that the caller must build the graph from the
    complete ordered replay. When the frozen definitions agree, the replay only
    contains newly appended episodes and can extend the previous graph.
    Reference-only replay derives checks from marked bootstrap episodes while
    retaining each episode's raw trace and its own delivery provenance. Submit
    all bootstrap references for a context together before extending that graph.
    """

    known = {episode["id"]: episode for episode in previous.episodes} if previous else {}
    context = next(iter(known.values()))["context"] if known else None
    appended = []
    for episode in episodes:
        if context is None:
            context = episode["context"]
        if episode["context"] != context:
            raise ValueError("DCC replay requires one audit context")
        if episode["id"] in known:
            if episode != known[episode["id"]]:
                raise ValueError(f"Conflicting DCC trajectory {episode['id']!r}")
            continue
        known[episode["id"]] = episode
        appended.append(episode)
    if not 0 < success_threshold <= 1:
        raise ValueError("DCC replay requires a success threshold in (0, 1]")

    if reference_only is None:
        reference_only = previous.reference_only if previous is not None else True
    if previous is not None and previous.reference_only and previous.episodes:
        if not reference_only or previous.success_threshold != success_threshold:
            raise ValueError("DCC bootstrap checks require their original reference mode and success threshold")
        if any(_strong(episode) for episode in appended) and any(_strong(episode) for episode in previous.episodes):
            raise ValueError("DCC bootstrap references for this context are already frozen")
    compatible = (previous is not None and previous.success_threshold == success_threshold
                  and previous.reference_only == reference_only and previous.state_schema == _STATE_SCHEMA)
    compatible_graph = (compatible and previous.graph_scope == "central"
                        and previous.state_schema == _STATE_SCHEMA)
    if compatible_graph and not appended:
        return previous, [], False

    to_induce = appended if compatible else known.values()
    trajectories = {episode["id"]: tuple(_model_steps(episode.get("trace") or ())) for episode in to_induce}
    learned = defaultdict(lambda: defaultdict(set))
    for episode in to_induce:
        if _eligible(episode, success_threshold):
            for scope, steps in trajectories[episode["id"]]:
                _replay_scope(episode, scope, steps, learn=learned, induct=True)

    definitions = dict(previous.definitions) if compatible else {}
    for key, candidates in learned.items():
        merged = dict(definitions.get(key, {}))
        for candidate, proofs in candidates.items():
            merged[candidate] = merged.get(candidate, frozenset()) | proofs
        definitions[key] = merged
    checks = previous.checks if compatible and not learned else _freeze_checks(definitions)
    replay_all = not compatible_graph or previous.checks != checks
    to_replay = known.values() if replay_all else appended
    rollouts = []
    for episode in to_replay:
        scopes = trajectories.get(episode["id"])
        if scopes is None:
            scopes = tuple(_model_steps(episode.get("trace") or ()))
        rollouts.append(_replay_episode(episode, scopes, checks))
    empty_reason = None
    if not checks:
        if not any(_eligible(ep, success_threshold) for ep in known.values()):
            empty_reason = "no strong trajectory reached the success threshold"
        elif definitions:
            empty_reason = "conflicting supported findings"
        else:
            empty_reason = "no locatable process fact in a qualifying strong trajectory"
    history = ReplayHistory(tuple(known.values()), success_threshold, definitions, {}, checks,
                            reference_only=reference_only, empty_reason=empty_reason)
    return history, rollouts, replay_all


def replay_group(episodes, *, success_threshold=1.0, reference_only=True):
    """Freeze posterior checks from successful episodes, then replay the group."""
    history, rollouts, _ = extend_replay(None, episodes, success_threshold=success_threshold,
                                        reference_only=reference_only)
    return rollouts, history.checks
