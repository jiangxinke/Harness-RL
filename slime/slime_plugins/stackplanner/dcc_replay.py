"""Freeze material-grounded DCC checks and replay role-local model decisions."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import asdict, astuple, dataclass, field, replace
from decimal import Decimal, DecimalException, localcontext
from fractions import Fraction
from math import isfinite
from typing import Any

from .dcc_central_state import visible_observations
from .evidence_share import evidence_links
from .dcc_delegate_evidence import delegated_evidence
from .dcc_environment import (
    Observation,
    environment_extractor,
    material_assertions,
    public_statement,
    submitted_claim_signature,
)
from .dcc_graph import FOREST_SCHEMA, State, sanitize_ephemeral_ids
from .dcc_process_facts import comparison_reports, taxonomy_facts, dimension_bindings, directed_relations, located_trade_facts, process_facts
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
_STATE_SCHEMA = FOREST_SCHEMA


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

    def anchor(self, start: int, end: int) -> Evidence:
        index = bisect_right(self.line_starts, start) - 1
        column = start - self.line_starts[index] + (self.column if index == 0 else 0)
        return Evidence(self.source, self.version, self.line + index, column, self.text[start:end])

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
    role: str = ""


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
    checks: tuple[Check, ...]
    reference_only: bool = False
    empty_reason: str | None = None
    graph_scope: str | None = "team"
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
        }

    @classmethod
    def from_checkpoint(cls, checkpoint: dict[str, Any]) -> ReplayHistory:
        if checkpoint.get("state_schema") != _STATE_SCHEMA or checkpoint.get("graph_scope") != "team":
            raise ValueError("Recompute DCC history from raw rollout traces")
        definitions = {
            key: {candidate: frozenset(map(_unpack_proof, proofs)) for candidate, proofs in candidates.items()}
            for key, candidates in checkpoint["definitions"].items()
        }
        return cls(checkpoint["episodes"], checkpoint["success_threshold"], definitions,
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


def _combine_quantities(left, operation, right):
    a, left_unit = left
    b, right_unit = right
    a, b = Fraction(a), Fraction(b)
    if operation in {"sum", "difference"} and left_unit == right_unit:
        return (a + b if operation == "sum" else a - b), left_unit
    if operation == "product" and (not left_unit or not right_unit):
        return a * b, left_unit or right_unit
    if operation == "ratio" and b and (not right_unit or left_unit == right_unit):
        return a / b, "" if right_unit else left_unit
    return None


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
    total = quantities[0]
    for operand in quantities[1:]:
        total = _combine_quantities(total, operation, operand)
        if total is None:
            return None
    result, unit = total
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
            elif value and refs and any(_key(name) in _key(ref.quote) and _grounded(value, (ref,)) for ref in refs):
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
    # A legacy status plus a real but unrelated citation proves no verdict.
    # Accept an explicit material finding or a deterministic equality check.
    material_verdict = any(_key(obj) in _key(ref.quote) and _key(criterion) in _key(ref.quote)
                           and re.search(r"(?<!\w)" + re.escape(verdict.replace("_", " ")) + r"(?!\w)", _key(ref.quote))
                           for ref in refs) if verdict in _VERIFIED else False
    computed = any(row.inputs for row in finding.fields.values())
    if verdict in _VERIFIED and refs and (material_verdict or verdict == "satisfied" and computed
                                          and criterion in {"calculation", "arithmetic equality"}):
        if (finding.verdict, finding.verdict_refs) != (verdict, refs):
            finding.report_text, finding.report_refs = "", frozenset()
        finding.verdict, finding.verdict_refs = verdict, refs
    elif verdict in _VERIFIED or verdict in {"pending", "blocked"}:
        finding.verdict = "blocked" if verdict == "blocked" else "pending"
        finding.verdict_refs = frozenset()
        finding.report_text, finding.report_refs = "", frozenset()

    if delivery and finding.verdict in _VERIFIED and isinstance(report := entry.get("report"), Mapping):
        text = _text(report.get("text")).strip()
        report_refs = _citations(report.get("refs"), fragments, aliases)
        if (text and _report_contains(delivery, text) and report_refs and
                _covers(_literal_refs(strip_progress(delivery), fragments, aliases), report_refs)):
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


def _matching_progress(check, finding, observed):
    fields_match = finding is not None and all(
        field in finding.fields and finding.fields[field].value == value for field, value in check.fields
    )
    grounded = [proof for proof in observed if fields_match and all(
        _covers(finding.fields[field].refs, refs) for field, refs in proof.field_evidence
    )]
    verified = [proof for proof in grounded if proof.verdict_evidence and finding.verdict == check.verdict
                and _covers(finding.verdict_refs, proof.verdict_evidence)]
    reported = bool(finding and finding.report_text and any(
        _covers(finding.report_refs, proof.verdict_evidence) for proof in verified
    ))
    return tuple(bool(bit) for bit in (observed, grounded, verified, reported))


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


def _supported_progress(workspace, extract, task, parts, standards):
    """Keep independent evidence paths outside semantic fact identities."""
    result = []
    def add(kind, subject, value, refs):
        result.append(((kind, subject, value), tuple(sorted(refs))))
    for finding in workspace.values():
        if finding.scope in {"assertion", "source excerpt"}:
            continue
        subject = finding.scope if finding.scope == "source field" else (finding.scope, finding.object)
        for name, field in finding.fields.items():
            if field.refs:
                add("conclusion", (subject, name), field.value, field.refs)
        if finding.verdict in _VERIFIED and finding.verdict_refs:
            add("verification", subject, finding.verdict, finding.verdict_refs)
    if extract:
        for part in parts:
            fields = extract(Observation(task, (part,), ()))
            for name in ("team_salaries", "located_concepts", "instance_facts", "defined_terms"):
                for item in fields.get(name, ()):
                    if name == "instance_facts":
                        item = item[2:]
                    add("located", name, item, (part.anchor(0, len(part.text)),))
            targets = {concept for pair in fields.get("target_elements", ()) for concept in pair}
            for *_, href in fields.get("element_locators", ()):
                concept = href.partition("#")[2].replace("_", ":", 1)
                if concept in targets or concept.split(":")[-1] in targets:
                    add("located", "concept", concept, (part.anchor(0, len(part.text)),))
            if "team_salaries" in fields:
                for subject, value, refs in located_trade_facts(part):
                    add("located", subject, value, refs)
            if (part.source, part.version) in standards:
                for subject, value, refs in taxonomy_facts(part, targets):
                    add("located", subject, value, refs)
            for binding, refs in dimension_bindings(part, targets):
                add("located", "dimension binding", binding, refs)
            for relation, refs in directed_relations(part, targets):
                add("located", "directed relation", relation, refs)
    return result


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
    response_orders = {}
    source_scopes = {e["decision_id"]: e.get("scope") for e in events if e.get("kind") == "model_request" and e.get("decision_id")}
    for order, event in enumerate(events):
        kind = event.get("kind")
        scope = event.get("scope")
        decision = event.get("decision_id")
        if scope is None and is_central_role(event.get("role")):
            scope = "central"
        if scope is None and decision:
            scope = source_scopes.get(decision) or f"unknown/{decision}"
        if decision and scope is not None and kind in {"model_response", "sampled_response", "model_error"}:
            orphaned.setdefault(decision, (order, dict(scope=scope, **{key: event[key] for key in
                                ("decision_id", "role", "task_id", "parent_action_id") if key in event})))
        if kind == "model_request" and decision and scope is not None:
            requested.add(decision)
            scopes[scope].append((order, event))
        elif kind == "scope_end" and scope is not None:
            ended[scope] = (order, event)
        elif kind in {"model_response", "sampled_response", "model_error"} and decision:
            by_id[decision][kind] = event
            if kind == "model_response" or decision not in response_orders:
                response_orders[decision] = order
        elif kind in {"tool_start", "tool_result"} and decision:
            call = event.get("call") or {}
            identity = call.get("id") or f"unidentified/{_fingerprint(call)}"
            call = call if call.get("id") else {**call, "id": identity}
            calls[decision][identity] = call
            waiting = pending[decision, identity]
            if kind == "tool_result" and waiting:
                attempt = waiting.pop(0)
                attempt["result_order"] = order
                if waiting:
                    attempt["lineage_uncertain"] = True
            else:
                attempt = {"call": call, "start_order": order if kind == "tool_start" else None,
                           "result_order": order if kind == "tool_result" else None}
                executions[decision].append(attempt)
                if kind == "tool_start":
                    waiting.append(attempt)
            if kind == "tool_result":
                attempt["results"] = list(event.get("receipts") or ())
                raw_receipts[decision].extend(attempt["results"])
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
            declared = [call for message in model_messages for call in (message.get("tool_calls") or ())]
            _, next_history = requests[i + 1] if i + 1 < len(requests) else ended.get(scope, (len(events), None))
            following = list((next_history or {}).get("messages") or ())
            recorded = list(raw_receipts[decision])
            actual_calls = {call["id"]: call for call in declared if call.get("id")}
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
            returned = {_call_id(receipt) for receipt in [*receipts, *_material_receipts(following)]}
            replacements = {receipt["source_tool_call_id"] for receipt in [*_material_receipts(following), *recorded]
                            if receipt.get("source_tool_call_id")}
            # A call explicitly pending at the next request is an observed
            # in-flight action. Its result is not yet visible to Central.
            pending_ids = (next_history or {}).get("pending_calls")
            pending_at_boundary = set()
            if isinstance(pending_ids, (list, tuple)):
                pending_at_boundary.update(key for key in pending_ids if isinstance(key, str))
            accounted = returned | pending_at_boundary
            declared_accounted = accounted | replacements
            attributed = all(call.get("id") and call["id"] in declared_accounted for call in declared)
            complete = ("messages" in request and bool(model_messages) and attributed and
                        actual_calls.keys() <= accounted and (not declared and not actual_calls or next_history is not None))
            budget = request.get("receipt_budget") or {}
            window = budget.get("window")
            actual_tokens = len(sampled["prompt_ids"]) if sampled and isinstance(sampled.get("prompt_ids"), list) else None
            context_overflow = bool(budget.get("overflow") or (by_id[decision].get("model_error") or {}).get("context_overflow")
                                    or (window and actual_tokens is not None and actual_tokens >= window))
            missing = []
            if "messages" not in request or request.get("visibility_estimated"):
                missing.append("effective_request_unavailable")
            if any(row.get("origin_decision_id") is None for row in request.get("first_visible_receipts", ())):
                missing.append("receipt_owner_unknown")
            if not model_messages:
                missing.append("model_response_unavailable")
            if context_overflow:
                missing.append("context_overflow")
            if budget.get("truncated_calls") or any(r.get("truncated") for r in _material_receipts(request.get("messages") or ())):
                missing.append("receipt_truncated")
            if not attributed or actual_calls.keys() - accounted:
                missing.append("execution_or_receipt_unavailable")
            if not next_history and i + 1 == len(requests):
                missing.append("branch_end_unavailable")
            for attempt in attempts:
                attempt.setdefault("results", [])
                if attempt.get("lineage_uncertain"):
                    missing.append("execution_attempt_ambiguous")
            steps.append({
                "request_failed": bool(by_id[decision].get("model_error")),
                "missing": missing,
                "context_overflow": context_overflow,
                "decision_id": decision,
                "decision_order": order,
                "request_model": request.get("request_model"),
                "response_order": response_orders.get(decision, order),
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
                "end_order": ended.get(scope, (None,))[0],
                "end_status": ended.get(scope, (None, {}))[1].get("status") if i == len(requests)-1 else None,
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

    # Legacy citation records and ordinary prose may coexist in a handoff.
    for entry in delegated_evidence(text):
        resolve(entry.quote, aliases.get(entry.source, entry.source), entry.line)
    clean = public_statement(text).partition("<dcc_evidence>")[0]
    payload = _json(clean)
    visit(payload if isinstance(payload, (list, dict)) else clean)
    return refs


_FIELD_PAIR = re.compile(r"([\w][\w /().%-]{0,79}?)\s*(?:[:=：]|\bis\b)\s*(.{1,160})$", re.I)


_CITED_LINE = re.compile(r"(?P<source>[\w./-]+)(?::(?:L)?|#L|\s+L)(?P<line>[1-9]\d*)\b")


def _cited_refs(text, available, aliases, candidates):
    found = _literal_refs(text, available, aliases)
    for match in _CITED_LINE.finditer(strip_progress(text)):
        source = aliases.get(match["source"], match["source"])
        line = int(match["line"])
        found.update(ref for ref in candidates if ref.source == source and ref.line == line and _retained((ref,), available))
    return found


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
    clean = public_statement(text)
    payload = _json(clean)
    yield from walk(payload if isinstance(payload, (dict, list)) else clean)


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
    if name == "sp_delegate" or receipt.get("transport") == "task_memory":
        return _delegate_fragments(body, aliases, materials), None, False
    if name == "web_search":
        payload = _json(body)
        results = payload.get("results") if isinstance(payload, Mapping) else None
        if not isinstance(results, list):
            return set(), None, False
        return ({Fragment(row["url"], _fingerprint(row["content"]), 1, row["content"])
                 for row in results if isinstance(row, Mapping) and isinstance(row.get("url"), str)
                 and isinstance(row.get("content"), str) and row["content"].strip()}, None, False)
    if name in {"grep", "bash"}:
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
            return set(), None if receipt.get("truncated") else source, False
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
    if any(strip_progress(text) == clean for text in _texts(step)):
        return answer
    for call in step["declared_calls"]:
        if call.get("name") == "sp_finish" and isinstance(call.get("args"), Mapping):
            summary = strip_progress(_text(call["args"].get("summary")))
            if summary and clean.startswith(summary + "\n\n"):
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


# Bind operands to the visible, versioned quotes accompanying an equation.
# A coincidental number elsewhere in the corpus cannot establish the operand.
_DECIMAL = r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_OPERAND = rf"(?:[$€£¥]\s*)?{_DECIMAL}(?:%)?"
_OPERATOR = r"[+*/×÷−-]"
_EQUATION = re.compile(
    rf"(?<![\w.,$€£¥])(?P<lhs>{_OPERAND}(?:[ \t]*{_OPERATOR}[ \t]*{_OPERAND})+)"
    rf"[ \t]*=[ \t]*(?:\*\*)?(?P<result>{_OPERAND})(?:\*\*)?(?!\w|[.,]\d)"
)
_OPERATIONS = {"+": "sum", "-": "difference", "−": "difference", "×": "product", "*": "product", "/": "ratio", "÷": "ratio"}
_NEXT_OPERAND = re.compile(rf"[ \t]*({_OPERATOR})[ \t]*({_OPERAND})")


def _evaluate_expression(quantities, operators):
    # Fold products/ratios first. Every intermediate retains its unit.
    terms = [quantities[0]]
    additions = []
    for op, quantity in zip(operators, quantities[1:], strict=True):
        if op in {"product", "ratio"}:
            terms[-1] = _combine_quantities(terms[-1], op, quantity)
            if terms[-1] is None:
                return None
        else:
            additions.append(op)
            terms.append(quantity)
    total = terms[0]
    for op, term in zip(additions, terms[1:], strict=True):
        total = _combine_quantities(total, op, term)
        if total is None:
            return None
    return total


def _equations(text, refs):
    if not refs:
        return
    text = strip_progress(text)
    for match in _EQUATION.finditer(text):
        # Do not validate a subexpression of an unsupported expression.
        if re.search(r"[+*/×÷−(-]\s*$", text[:match.start()]) or re.match(
                r"\s*(?:[+*/×÷−-]\s*[$€£¥\d(]|\))", text[match.end():]):
            continue
        lhs = match["lhs"]
        first = re.match(_OPERAND, lhs)
        tokens = [first[0]]
        operators = []
        for op in _NEXT_OPERAND.finditer(lhs, first.end()):
            operators.append(_OPERATIONS[op[1]])
            tokens.append(op[2])
        quantities = [_quantity(token) for token in tokens]
        expected = _quantity(match["result"])
        if expected is None or None in quantities or _evaluate_expression(quantities, operators) != expected:
            continue
        fields = {}
        for i, token in enumerate(tokens):
            value = _value(token)
            anchors = [ref for ref in refs if _grounded(value, (ref,))]
            if len(anchors) != 1:
                break
            fields[f"fact:operand {i + 1}"] = Knowledge(value, frozenset(anchors))
        if len(fields) == len(tokens):
            evidence = frozenset().union(*(row.refs for row in fields.values()))
            inputs = tuple((key, row.value) for key, row in fields.items())
            fields["fact:result"] = Knowledge(_value(match["result"]), evidence, inputs)
            operation = " ".join(operators)
            identifier = _fingerprint("arithmetic equality", operation, inputs)
            yield identifier, Finding("arithmetic equality", operation, fields, "satisfied", evidence), match[0]


def _explicit_check(text, value):
    """Require a stated check of this value in the same assertion."""
    return any(str(value).casefold() in sentence.casefold() and
               re.search(r"\b(?:confirmed|verified|cross.checked|checked against)\b", sentence, re.I) and
               not re.search(r"\b(?:not|never|unconfirmed|cannot)\b|\?", sentence, re.I)
               for sentence in re.split(r"\n|(?<=[.!?])\s+", text))


def _observe_text(text, workspace, available, aliases, delivery, learn, origin, *, task_fragment=None, sources=(), dataset="", certificates=None):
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
    natural = public_statement(text)
    if (natural or "<dcc_evidence>" in text) and (not entries or natural != text.strip()):
        text = strip_progress(text)
        documents = available - {task_fragment}
        fields = list(_field_refs(text, documents))
        if task_fragment:
            bound = {(_key(name), _value(value)) for name, value, _ in fields}
            fields.extend(row for row in _field_refs(text, (task_fragment,)) if (_key(row[0]), _value(row[1])) not in bound)
        for name, value, ref in fields:
            key = _key(name)
            identifier = _fingerprint("source field", key)
            workspace[identifier] = Finding("source field", key, {f"fact:{key}": Knowledge(_value(value), frozenset({ref}))})
            findings.add(identifier)
        refs = _literal_refs(text, documents, aliases)
        if task_fragment:
            # Registered originals take precedence over copies in the task.
            original_quotes = {ref.quote for ref in refs}
            refs.update(ref for ref in _literal_refs(text, (task_fragment,), aliases) if ref.quote not in original_quotes)
        for scope, obj, raw, part, match in material_assertions(dataset, text, verifiers):
            value = _value(raw)
            ref = part.anchor(*match.span())
            key = _fingerprint(scope, obj)
            anchors = frozenset({ref})
            finding = Finding(scope, obj, {"fact:value": Knowledge(value, anchors)})
            if _explicit_check(text, raw) and _covers(_cited_refs(text, verifiers, aliases, anchors), anchors):
                finding.verdict, finding.verdict_refs = "satisfied", anchors
                if delivery and _report_contains(delivery, raw):
                    finding.report_text, finding.report_refs = raw, anchors
            workspace[key] = finding
            findings.add(key)
        # Only registered, locally visible source windows can prove these
        # domain conclusions, including task premises actually sent to this role.
        process_parts = {part for part in verifiers if (part.source, part.version) in sources}
        for fact in process_facts(dataset, text, process_parts, aliases):
            obj = json.dumps(fact.subject, ensure_ascii=False)
            key = _fingerprint(fact.scope, obj)
            knowledge = {name: Knowledge(value, fact.evidence) for name, value in fact.fields}
            finding = Finding(fact.scope, obj, knowledge)
            if fact.checked:
                finding.verdict, finding.verdict_refs = "satisfied", fact.evidence
            if certificates is not None:
                for field_name, field in knowledge.items():
                    semantic = ("conclusion", ((fact.scope, obj), field_name), field.value)
                    certificates.append((semantic, tuple(sorted(field.refs)), fact.statement))
            if fact.cited and delivery and _report_contains(delivery, fact.statement):
                finding.report_text, finding.report_refs = fact.statement, fact.evidence
            workspace[key] = finding
            findings.add(key)
        explicit_refs = _cited_refs(text, documents, aliases, [ref for _, _, ref in fields])
        for identifier, finding, equation in _equations(text, refs):
            if delivery and _report_contains(delivery, equation):
                finding.report_text, finding.report_refs = equation, finding.verdict_refs
            workspace[identifier] = finding
            findings.add(identifier)
        # A stated field can be checked by direct comparison with a cited
        # source field. A bare excerpt only establishes reading/knowledge.
        for name, value, ref in fields:
            if not _explicit_check(text, value) or not _covers(explicit_refs, (ref,)):
                continue
            identifier = _fingerprint("source field", _key(name))
            finding = workspace[identifier]
            finding.verdict, finding.verdict_refs = "satisfied", frozenset({ref})
            if delivery and _report_contains(delivery, value):
                finding.report_text, finding.report_refs = value, finding.verdict_refs
        for ref in refs:
            if any(_covers((field_ref,), (ref,)) for _, _, field_ref in fields):
                continue
            identifier = _fingerprint("source excerpt", _key(ref.quote))
            workspace[identifier] = Finding("source excerpt", _key(ref.quote), {"fact:excerpt": Knowledge(ref.quote, frozenset({ref}))})
            findings.add(identifier)
    for key in findings:
        finding = workspace[key]
        if task_fragment:
            for row in finding.fields.values():
                available.update(Fragment(ref.source, ref.version, ref.line, ref.quote, ref.column)
                                 for ref in row.refs if ref.source == task_fragment.source)
        if learn is not None:
            proof_refs = {ref for field in finding.fields.values() for ref in field.refs} | finding.verdict_refs | finding.report_refs
            if proof_refs and all((ref.source, ref.version) in sources for ref in proof_refs):
                _learn(key, finding, learn, origin)


def _delegation_goal(task, aliases):
    """Normalize self-contained assignments; keep unresolved references contextual."""
    if not isinstance(task.get("task"), str) or (task.get("expected_output") is not None and not isinstance(task["expected_output"], str)):
        return _fingerprint(task)
    statement = " ".join(unicodedata.normalize("NFKC", task["task"]).split())
    output = _key(task.get("expected_output"))
    refs = task.get("input_refs") or []
    if not isinstance(refs, list) or not all(isinstance(ref, str) for ref in refs):
        return _fingerprint(task)
    materials = tuple(sorted({aliases.get(ref, ref) for ref in refs}))
    # A constrained grammar keeps object order, time, direction and any
    # unrecognized qualifier significant. Do not guess from shared keywords.
    concept = r"""['"]?((?:[\w.-]+:)?[A-Za-z][\w.-]*?)['"]?"""
    pair = concept + r" and " + concept
    classify = (
        r"(?:inspect the provided documents to identify|determine|identify) the (?:erroneous )?relationship type between "
        + pair + r"(?: based on the US GAAP taxonomy)?[.]?",
        r"search for " + pair + r" in the provided documents to determine the erroneous relationship type based on the US GAAP taxonomy[.]?",
    )
    for pattern in classify:
        match = re.fullmatch(pattern, statement, re.I)
        if match:
            labels = re.fullmatch(r"(?:identify the relationship type:\s*)?([\w]+),\s*([\w]+),?\s+or\s+([\w]+)[.]?", output)
            required = sorted(labels.groups()) if labels else output
            return _fingerprint("classify relationship", match.groups(), materials, required)
    salary = re.fullmatch(r"(?:find|verify|look up|check) (.+?)(?:'s|’s) (?:salary|annual salary) (?:for|in) (.+?)[.]?", statement, re.I)
    if salary:
        return _fingerprint("salary lookup", _key(salary[1]), _key(salary[2]), materials, output)
    # Relative tasks need the actual context to disambiguate their target.
    if materials and all(ref in aliases for ref in refs) and not re.search(
        r"\b(?:above|previous|prior|earlier|again|continue|same|that|these|those|it|its|their|this)\b", statement, re.I
    ):
        return _fingerprint("assignment", statement, materials, output)
    return _fingerprint(statement, materials, task.get("context_refs"), output)


def _assignment(scope, request, aliases):
    if scope == "central":
        return "central", "global"
    role = _key(request.get("role"))
    # Online and archived calls share the task/object/constraints visible in
    # the delegated prompt. Execution IDs identify instances, never goals.
    for msg in request.get("messages") or ():
        if msg.get("type") not in {"human", "user"} or msg.get("framework_message"):
            continue
        text = _text(msg.get("content"))
        match = re.search(r"<sp-subagent-task>(.*?)</sp-subagent-task>", text, re.S)
        if match:
            task = _json(match[1])
            if isinstance(task, Mapping) and task.get("task"):
                return role or _key(task.get("subagent_type")), _delegation_goal(task, aliases)
        elif text.strip():
            return role, _fingerprint(" ".join(unicodedata.normalize("NFKC", text).split()))
    return role, (request.get("conditions") or {}).get("delegated_assignment") or ""


def _replay_scope(episode, scope, steps, checks=(), *, learn=None, induct=False):
    aliases, materials = _catalog(episode)
    workspace = {}
    available, located, revoked, versions = set(), set(), set(), {}
    calls, receipts, owners = {}, {}, {}
    seen_receipts, delivered_calls = set(), set()
    executed_receipts = {(step["decision_id"], _receipt_key(receipt))
                         for step in steps for run in step["executions"] if run.get("result_order") is not None
                         for receipt in run["results"]}
    states, actions, events = [], [], []
    by_decision = {}
    unknown = False
    unlocated_sources = set()
    context = episode["context"]
    role, goal = _assignment(scope, steps[0]["request"], aliases)
    task_text = _text(episode.get("task_text") or episode.get("prompt")).replace("\r\n", "\n")
    task = Fragment("task-prompt", _fingerprint(task_text), 1, task_text) if task_text else None
    sources = {(part.source, part.version) for part in materials.values()}
    if task:
        sources.add((task.source, task.version))
    extract = environment_extractor(context[0]) if context and not induct else None
    standards = {tuple(pair) for pair in context[-1] if isinstance(pair, (tuple, list)) and len(pair) == 2}
    targets = set()
    if extract and context[0] == "finauditing_finre":
        targets = {name for pair in extract(Observation(task_text, (), ()))["target_elements"] for name in pair}
    report_paths = defaultdict(set)
    previous_live = set()
    support_paths = defaultdict(set)
    milestone_paths = defaultdict(set)
    previous_levels = {}
    visible_task = ""
    task_fragment = None
    if task:
        aliases.setdefault("prompt", task.source)

    def record(kind, decision, owner=None, call_id=None, final_text="", material_updates=()):
        if induct:
            return
        retained = {ref for check in checks for proof in check.proofs for ref in proof.evidence
                    if _retained((ref,), available)}
        current = _supported_progress(workspace, extract, task_text, located, standards)
        for fact, paths in report_paths.items():
            current.extend((fact, path) for path in paths if _retained(path, available))
        live = {fact for fact, _ in current}
        # A material update removes individual proof paths. An explicit change
        # in the finding also withdraws its superseded semantic value.
        for fact in list(support_paths):
            paths = {path for path in support_paths[fact] if _retained(path, available)}
            if fact in previous_live and fact not in live and kind in {"response", "handoff"}:
                paths.clear()
            if paths:
                support_paths[fact] = paths
            else:
                del support_paths[fact]
        previous_live.clear()
        previous_live.update(live)
        for fact, path in current:
            support_paths[fact].add(path)
        support = []
        cited_process = set()
        if final_text:
            parts = {part for part in available if (part.source, part.version) in sources}
            cited_process = {(_fingerprint(fact.scope, json.dumps(fact.subject, ensure_ascii=False)), fact.evidence)
                             for fact in process_facts(context[0], final_text, parts, aliases) if fact.cited}
        for check in checks:
            observed = [proof for proof in check.proofs if retained.issuperset(proof.evidence)]
            finding = workspace.get(check.id)
            reported = bool(final_text and finding and finding.report_text and _report_contains(final_text, finding.report_text)
                            and ((check.id, finding.report_refs) in cited_process or
                                 _covers(_cited_refs(final_text, available, aliases, finding.report_refs), finding.report_refs)))
            levels = [[], [], [], []]
            for number, proof in enumerate(check.proofs):
                if proof not in observed:
                    continue
                bits = _matching_progress(check, finding, (proof,))
                for stage, bit in enumerate(bits):
                    if bit and (stage != 3 or reported):
                        levels[stage].append(number)
            for stage in (1, 2):
                paths = milestone_paths[check.id, stage]
                if kind in {"response", "handoff"} and previous_levels.get((check.id, stage)) and not levels[stage]:
                    paths.clear()
                previous_levels[check.id, stage] = bool(levels[stage])
                paths.update(levels[stage])
                paths.intersection_update(i for i, proof in enumerate(check.proofs) if proof in observed)
                levels[stage] = sorted(paths)
            support.append((check.id, levels))
        events.append(dict(kind=kind, decision_id=decision, owner=owner, call_id=call_id,
                           order=step["response_order"] if kind == "response" else step["decision_order"],
                           progress=support, material_updates=material_updates,
                           supports=[(fact, path) for fact, paths in support_paths.items() for path in paths]))

    for index, step in enumerate(steps):
        request = step["request"]
        decision = step["decision_id"]
        messages = list(request.get("messages") or ())
        if isinstance(request.get("system"), Mapping):
            messages.insert(0, request["system"])
        origin = (episode["id"], scope, decision, step["decision_order"], role)
        for msg in messages:
            for call in msg.get("tool_calls") or ():
                if call.get("id"):
                    calls[call["id"]] = call
        visible = _inline(messages, materials)
        for msg in messages:
            if msg.get("type") not in {"human", "user"} or msg.get("framework_message"):
                continue
            body = _text(msg.get("content")).replace("\r\n", "\n")
            if task and task.text in body:
                visible_task, task_fragment = task.text, task
                visible.add(task)
            elif not visible_task:
                visible_task = body
            if scope != "central":
                visible.update(Fragment(ref.source, ref.version, ref.line, ref.quote, ref.column)
                               for ref in _literal_refs(body, materials.values(), aliases))
        incoming = _material_receipts(messages)
        for entry_id, action_id, summary in visible_observations(request):
            candidates = {key for key, call in calls.items() if isinstance(action_id, str) and
                          (key in (action_id, action_id.removeprefix("spact_"))
                           or isinstance(call.get("args"), Mapping) and call["args"].get("action_id") == action_id)}
            call_id = next(iter(candidates)) if len(candidates) == 1 else None
            if call_id is None:
                # Older archives may omit the memory-entry lineage. Require a
                # unique matching execution, never the last central decision.
                matches = set()
                for (key, _), raw in receipts.items():
                    payload = _json(_text(raw.get("content")))
                    if isinstance(payload, Mapping) and payload.get("action_type") == "DELEGATE" and summary and (
                        _text(payload.get("result")).startswith(summary.removesuffix("...<truncated>"))
                    ):
                        matches.add(key)
                if len(matches) == 1:
                    call_id, = matches
            incoming.append(dict(type="tool", tool_call_id=call_id or entry_id, transport="task_memory",
                                 content=json.dumps(dict(action_type="DELEGATE", result=summary))))
        # History compaction changes the current prompt, not what this branch
        # has already witnessed. Explicit writes/version changes revoke evidence.
        available.update(part for part in visible if part.source not in revoked and versions.get(part.source, part.version) == part.version)
        if index == 0 and visible_task and not induct:
            _observe_text(visible_task, workspace, available, aliases, "", None, origin, task_fragment=task_fragment)
        record("request", decision)
        for raw in ([] if step["request_failed"] else incoming):
            key = _receipt_key(raw)
            if key in seen_receipts:
                continue
            seen_receipts.add(key)
            call_id = _call_id(raw)
            receipt = {**receipts.get(key, {}), **raw}
            call = calls.get(call_id, {})
            owner = owners.get(call_id)
            parts, invalidated, restored = _source(receipt, call, aliases, materials)
            # A nonempty visible file response without a material anchor leaves
            # E unresolved. Keep the remainder of the snapshot for inspection.
            path = (call.get("args") or {}).get("path") if isinstance(call.get("args"), Mapping) else None
            source = receipt.get("source") or path
            if isinstance(source, str) and call.get("name") == "read_file":
                source = aliases.get(source, source)
                body = _text(raw.get("content")).strip()
                if (not parts and body and body not in {"(empty)", "...<truncated>"}
                        and not body.startswith("Error:") and raw.get("status") != "error"):
                    unlocated_sources.add(source)
                elif restored and parts:
                    unlocated_sources.discard(source)
            material_updates = {}
            if invalidated:
                material_updates[invalidated] = None
                revoked.add(invalidated)
                located = {p for p in located if p.source != invalidated}
                available = {part for part in available if part.source != invalidated}
            if restored:
                material_updates.update((part.source, part.version) for part in parts)
                revoked.difference_update(part.source for part in parts)
            for part in parts:
                if part.source in revoked:
                    continue
                if versions.get(part.source, part.version) != part.version:
                    available = {old for old in available if old.source != part.source}
                located = {p for p in located if p.source != part.source or p.version == part.version}
                located.add(part)
                versions[part.source] = part.version
                available.add(part)
            located = _join_reads(located, materials)
            available = _join_reads(available, materials)
            for finding in workspace.values():
                _invalidate(finding, available)
            delegated = call.get("name", receipt.get("name")) in {"sp_delegate", "sp_recall_memory"} or receipt.get("transport") == "task_memory"
            payload = None
            if delegated and receipt.get("status") != "error":
                payload = _json(_text(receipt.get("content")))
                if isinstance(payload, Mapping) and payload.get("action_type") == "DELEGATE" and not payload.get("error"):
                    result_text = _text(payload.get("result"))
                    _observe_text(result_text, workspace, available, aliases, "", learn, origin,
                                  task_fragment=task_fragment, sources=sources, dataset=context[0])
            kind = "handoff" if delegated else "tool"
            if owner is None:
                kind = "external" if raw.get("external") is True else "unowned_receipt"
            credit_owner = owner
            if kind == "handoff" and call.get("name") != "sp_delegate":
                credit_owner = None
                step.setdefault("missing", []).append("original_delegation_unresolved")
            # A delayed copy cannot roll the shared environment back to the
            # material version that was current when the tool executed.
            updates = () if (owner, key) in executed_receipts else material_updates
            record(kind, decision, credit_owner, call_id, material_updates=updates)
            if not induct and kind == "handoff" and isinstance(payload, Mapping) and not payload.get("error"):
                events[-1]["received_report"] = _text(payload.get("result"))
            if not induct and key not in delivered_calls:
                delivery = dict(tool_call_id=call_id, origin_decision_id=owner, visible_at_decision_id=decision,
                                transport=raw.get("transport", "tool_message"),
                                recipient_role=role, recipient_branch=scope, visibility_estimated=bool(request.get("visibility_estimated")),
                                evidence=_evidence_units(parts),
                                content=_text(raw.get("content")))
                if owner:
                    source = by_decision[owner]
                    source["deliveries"].append(delivery)
                    if call_id in source["missing_receipts"]:
                        source["missing_receipts"].remove(call_id)
                    if not source["receipt_deliveries"].get(call_id):
                        source["receipt_deliveries"][call_id] = decision
                    if actions and source is not actions[-1]:
                        source["delayed_receipts"].append(delivery)
                else:
                    if raw.get("external") is not True:
                        step.setdefault("unowned_receipts", []).append(delivery)
                delivered_calls.add(key)
        unknown |= "messages" not in request or step["context_overflow"]
        if unlocated_sources:
            step["unlocated_evidence_sources"] = sorted(unlocated_sources)
        incomplete = unknown or bool(unlocated_sources) or "effective_request_unavailable" in step["missing"] or (
            "receipt_truncated" in step["missing"] and not request.get("effective_history")
        )
        if not induct:
            record("observation", decision)
            events[-1]["position"] = index
            states.append(State(context, "ongoing", (), (), unknown or bool(unlocated_sources)))
            request_materials = _evidence_units(available)
        delivered = _delivery(episode, scope, step) if index == len(steps) - 1 else ""
        if episode.get("delivery_external"):
            delivered = _artifact_delivery(episode, step)
        certificates = []
        for text in _texts(step):
            if targets:
                parts = {p for p in available if (p.source, p.version) in sources}
                for fact, path, statement in comparison_reports(text, parts, targets, aliases, standards):
                    certificates.append((fact, path, statement))

            report = episode.get("final_answer") if induct and "rollout_index" in episode else text
            _observe_text(text, workspace, available, aliases, report, learn, origin,
                          task_fragment=task_fragment, sources=sources, dataset=context[0], certificates=certificates)
        for fact, path, _ in certificates:
            for prior in list(report_paths):
                if prior[:2] == fact[:2] and prior != fact:
                    del report_paths[prior]
            report_paths[fact].add(path)
        claim_texts = tuple(t for t in (delivered, *(_texts(step))) if isinstance(t, str) and t.strip())
        if claim_texts:
            claim = submitted_claim_signature(context[0], claim_texts)
            if claim is not None:
                claim_subject, claim_value = claim
                claim_fact = ("claim", claim_subject, claim_value)
                anchor_part = task_fragment or (min(located, key=lambda p: (p.source, p.version, p.line, p.column))
                                                if located else None)
                if anchor_part is not None:
                    anchor_path = (anchor_part.anchor(0, min(len(anchor_part.text), 64)),)
                    for prior in list(report_paths):
                        if prior[:2] == claim_fact[:2] and prior != claim_fact:
                            del report_paths[prior]
                    report_paths[claim_fact].add(anchor_path)
        record("response", decision, decision, final_text=delivered)
        if certificates and not induct:
            events[-1]["certificates"] = certificates
        if delivered and not induct:
            terminal_tool = "write_file" if episode.get("delivery_external") else "sp_finish"
            results = [run for run in step["executions"] if run["call"].get("name") == terminal_tool
                       and run.get("result_order") is not None and any(r.get("status") != "error" for r in run["results"])
                       and (terminal_tool != "write_file" or
                            (run["call"].get("args") or {}).get("path") == episode.get("delivery_path"))]
            response = events[-1]
            if results:
                execution = max(results, key=lambda run: run["result_order"])
                events.append(dict(response, kind="delivery", terminal_event=True, order=execution["result_order"],
                                   call_id=execution["call"].get("id")))
            else:
                response["terminal_event"] = True
        for call in (*step["declared_calls"], *step["calls"]):
            if call.get("id"):
                calls[call["id"]] = call
                if owners.setdefault(call["id"], decision) != decision:
                    owners[call["id"]] = None
        for receipt in step["raw_receipts"]:
            receipts[_receipt_key(receipt)] = receipt
        unknown |= not step["complete"]
        if not induct:
            conditions = request.get("conditions")
            pending = request.get("pending_calls")
            if isinstance(conditions, Mapping) and isinstance(pending, (tuple, list)):
                conditions = {**conditions, "pending": bool(pending), "materials": request_materials,
                              "visible_input": _fingerprint(sanitize_ephemeral_ids(messages))}
                if "delegated_assignment" in conditions:
                    conditions["delegated_assignment"] = goal
                budget = request.get("receipt_budget") or {}
                if budget.get("window"):
                    prompt_ids = (step["sampled"] or {}).get("prompt_ids")
                    conditions["generation_budget"] = (
                        max(0, min(budget["response_reserve"], budget["window"] - len(prompt_ids)))
                        if isinstance(prompt_ids, list) and budget.get("response_reserve") is not None else None
                    )
            else:
                conditions = None
            action = {**step, "terminal_delivery": bool(delivered), "delayed_receipts": [], "deliveries": [],
                      "local_eligible": not incomplete and step["complete"], "conditions": conditions,
                      "effective_input_digest": _fingerprint(request.get("system"), request.get("messages"), request.get("tools")),
                      "actor_lane": role, "branch": scope, "goal": goal}
            actions.append(action)
            by_decision[decision] = action
    if induct:
        return
    # Execution is a team event even if its receipt never reached another request.
    # A delegate summary only establishes delivery when the recipient sees it.
    for action in actions:
        for run in action["executions"]:
            call = run["call"]
            if run.get("result_order") is None or call.get("name") in {"sp_delegate", "sp_recall_memory"}:
                continue
            parts, updates = set(), {}
            for receipt in run["results"]:
                found, invalidated, restored = _source(receipt, call, aliases, materials)
                parts.update(found)
                if invalidated:
                    updates[invalidated] = None
                if restored:
                    updates.update((part.source, part.version) for part in found)
            if not parts and not updates:
                continue
            progress = [(check.id, ([i for i, proof in enumerate(check.proofs) if _retained(proof.evidence, parts)], [], [], []))
                        for check in checks]
            events.append(dict(kind="execution", decision_id=action["decision_id"], owner=action["decision_id"],
                               call_id=call.get("id"), order=run["result_order"], progress=progress,
                               material_updates=updates, supports=_supported_progress({}, extract, task_text, parts, standards)))
    record("end", step["decision_id"])
    events[-1].update(position=len(actions), order=step["end_order"] if step["end_order"] is not None
                      else max(e["order"] for e in events))
    events.sort(key=lambda e: e["order"])
    states.append(State(context, "ongoing", (), (), unknown or bool(unlocated_sources) or "branch_end_unavailable" in step["missing"]))
    episode_id = episode["id"]
    return {"id": f"{episode_id}/{scope}", "episode_id": episode_id, "policy": episode["policy"],
            "policy_complete": episode.get("policy_complete", False),
            "role": role, "goal": goal, "branch": scope, "progress_events": events,
            "production_episode_id": episode.get("production_episode_id", episode_id),
            "posterior_reference": episode.get("posterior_reference") is True,
            "episode_terminal": bool(actions and actions[-1]["terminal_delivery"]),
            "termination": episode.get("termination"),
            "terminal_score": episode["terminal_score"], "states": states, "actions": actions}


def _strong(episode):
    if episode.get("model_tier") is not None:
        return episode["model_tier"] == "strong"
    return episode.get("posterior_reference") is True or ("posterior_reference" not in episode and episode.get("policy") == "strong")


def native_reference_admission(episode):
    """Apply the predeclared per-subtask scalar and locate a verified delivered finding."""
    if episode.get("termination") != "completed":
        return {"accepted": False, "reason": "native_delivery_incomplete"}
    if episode.get("terminal_score") != 1.0:
        return {"accepted": False, "reason": "subtask_score_below_one_or_missing"}
    if not episode.get("trace_sha256") or episode.get("missing"):
        return {"accepted": False, "reason": "trace_incomplete"}
    learned = defaultdict(lambda: defaultdict(set))
    for scope, steps in _model_steps(episode["trace"]):
        _replay_scope(episode, scope, steps, learn=learned, induct=True)
    for check in _freeze_checks(learned):
        for proof in check.proofs:
            if proof.report_anchor and proof.report_evidence and proof.verdict_evidence:
                return {"accepted": True, "check_id": check.id, "decision_id": proof.decision_id,
                        "report_anchor": proof.report_anchor, "evidence": [asdict(ref) for ref in proof.report_evidence]}
    return {"accepted": False, "reason": "no_verified_finding_in_delivery"}


def _eligible(episode, threshold):
    if "rollout_index" in episode and not episode.get("reference_admission", {}).get("accepted"):
        return False
    score = episode.get("terminal_score")
    return _strong(episode) and isinstance(score, (int, float)) and isfinite(score) and threshold <= score <= 1


def _replay_episode(episode, trajectories, checks):
    from .dcc_forest import attribute_episode

    # A frozen semantic criterion can have an independently grounded proof in
    # another document. Only extend proof paths, never the criteria or weights.
    # Replay still requires each path's evidence, claim and verdict at its event.
    alternatives = defaultdict(lambda: defaultdict(set))
    if checks:
        for scope, steps in trajectories:
            _replay_scope(episode, scope, steps, learn=alternatives, induct=True)
    resolved = []
    added_proofs = {}
    for check in checks:
        known = {astuple(proof)[:5] for proof in check.proofs}
        extra = []
        for (scope, obj, fields, verdict), proofs in alternatives.get(check.id, {}).items():
            if (scope, obj, fields) != (check.scope, check.object, check.fields) or verdict not in {"pending", check.verdict}:
                continue
            for proof in sorted(proofs):
                identity = astuple(proof)[:5]
                if identity not in known:
                    extra.append(proof)
                    known.add(identity)
        if extra:
            added_proofs[check.id] = dict(first_index=len(check.proofs), paths=[asdict(proof) for proof in extra])
        resolved.append(replace(check, proofs=(*check.proofs, *extra)))
    checks = tuple(resolved)
    lanes = [_replay_scope(episode, scope, steps, checks) for scope, steps in trajectories]
    # Tool-only log entries must survive an import without becoming synthetic
    # model actions. Unresolved execution makes episode conservation undefined.
    unowned = [event for event in episode.get("trace", ()) if event.get("kind") in {"tool_start", "tool_result"}
               and not event.get("decision_id")]
    if not any(lane["role"] == "central" for lane in lanes):
        state = State(episode["context"], "ongoing", (), (), True)
        lanes.append(dict(id=f"{episode['id']}/central", episode_id=episode["id"], policy=episode["policy"],
                          production_episode_id=episode.get("production_episode_id", episode["id"]),
                          posterior_reference=episode.get("posterior_reference") is True,
                          branch="central", role="central", goal="global", states=[state], actions=[], progress_events=[],
                          termination=episode.get("termination"), terminal_score=episode["terminal_score"],
                          missing=["model_trace_unavailable"]))
    root = next(lane for lane in lanes if lane["role"] == "central")
    # Retrospective evidence candidates are episode metadata only. They never
    # modify PFV signatures, delivery, rewards or the actor's request messages.
    root["evidence_links"] = list(evidence_links(episode.get("trace") or ()))
    root["additional_proofs"] = added_proofs
    root.setdefault("missing", []).extend(episode.get("missing", ()))
    if unowned:
        root.setdefault("missing", []).append("execution_owner_unknown")
        root["unowned_executions"] = unowned
    if episode.get("delivery_external") and episode.get("delivery_path"):
        writes = []
        for lane in lanes:
            for action in lane["actions"]:
                for run in action["executions"]:
                    call = run["call"]
                    if (call.get("name") in _WRITES and isinstance(call.get("args"), Mapping)
                            and call["args"].get("path") == episode["delivery_path"]
                            and any(r.get("status") != "error" and _text(r.get("content")).strip() == "OK"
                                    for r in run.get("results", ()))):
                        writes.append((run["result_order"], action["decision_id"]))
        if writes and all(order is not None for order, _ in writes):
            last = max(writes)[1]
            for lane in lanes:
                for action in lane["actions"]:
                    action["terminal_delivery"] &= action["decision_id"] == last
    for lane in lanes:
        lane["question"] = _text(episode.get("task_text") or episode.get("prompt"))
        lane["model"] = episode.get("model", episode.get("policy"))
    attribute_episode(lanes, checks)
    return lanes


def extend_replay(
    previous: ReplayHistory | None, episodes, *, success_threshold: float = 1.0,
    reference_only: bool | None = None,
) -> tuple[ReplayHistory, list[dict[str, Any]], bool]:
    """Induce checks from new evidence, then replay affected role instances.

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
    if previous and (previous.graph_scope != "team" or previous.state_schema != _STATE_SCHEMA):
        raise ValueError("Recompute DCC graph from raw rollout traces")
    compatible = (previous is not None and previous.success_threshold == success_threshold
                  and previous.reference_only == reference_only and previous.state_schema == _STATE_SCHEMA)
    if compatible and not appended:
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
    replay_all = not compatible or previous.checks != checks
    to_replay = known.values() if replay_all else appended
    rollouts = []
    for episode in to_replay:
        scopes = trajectories.get(episode["id"])
        if scopes is None:
            scopes = tuple(_model_steps(episode.get("trace") or ()))
        rollouts.extend(_replay_episode(episode, scopes, checks))
    empty_reason = None
    if not checks:
        if not any(_eligible(ep, success_threshold) for ep in known.values()):
            empty_reason = "no strong trajectory reached the success threshold"
        elif definitions:
            empty_reason = "conflicting supported findings"
        else:
            empty_reason = "no locatable process fact in a qualifying strong trajectory"
    history = ReplayHistory(tuple(known.values()), success_threshold, definitions, checks,
                            reference_only=reference_only, empty_reason=empty_reason)
    return history, rollouts, replay_all


def replay_group(episodes, *, success_threshold=1.0, reference_only=True):
    """Freeze posterior checks from successful episodes, then replay the group."""
    history, rollouts, _ = extend_replay(None, episodes, success_threshold=success_threshold,
                                        reference_only=reference_only)
    return rollouts, history.checks
