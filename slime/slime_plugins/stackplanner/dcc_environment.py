"""Dataset-specific projections of the environment observed by Central during replay."""

from __future__ import annotations

import json
import re
from bisect import bisect_right
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .dcc_replay import Fragment


@dataclass(frozen=True, slots=True)
class Observation:
    task: str
    fragments: tuple[Fragment, ...]
    # Public statements in arrival order, including delivered specialist results.
    statements: tuple[str, ...]


Extractor = Callable[[Observation], dict[str, Any]]
_ANNOTATIONS = re.compile(r"<(dcc_progress|dcc_evidence)>.*?</\1>", re.S)
_FENCE = re.compile(r"`{3}(?:json)?\s*(.*?)\s*`{3}", re.S | re.I)


def public_statement(text: str) -> str:
    return _ANNOTATIONS.sub("", text).strip()


def _payloads(text):
    for candidate in [text, *_FENCE.findall(text)]:
        try:
            yield json.loads(candidate)
        except (ValueError, RecursionError):
            continue


def _nba(view):
    salaries, contracts, operations, articles = set(), set(), set(), set()
    for body in (view.task, *(part.text for part in view.fragments)):
        for match in re.finditer(r"(?im)^\s*(Team [\w -]+?) has a team salary of \$([\d,]+(?:\.\d+)?)", body):
            salaries.add((match[1].strip(), match[2].replace(",", "")))
        contracts.update(line.strip() for line in body.splitlines()
                         if re.match(r"^Player\s+.+?\s+signed\s+", line, re.I))
        operations.update((label, statement.strip()) for label, statement in
                          re.findall(r"(?im)^\s*([A-Z])\.\s+(Team\s+[^\n]+)", body))
        articles.update(re.findall(r"(?im)^#+\s*(Article\s+[IVXLCDM]+(?:,\s*Section\s+\d+[a-z]?)?)\b", body))
    verdict = operation = team = None
    for text in view.statements:
        match = re.search(r"\bAnswer:\s*(True|False)\b", text.replace("**", ""), re.I)
        if match:
            verdict = match[1].lower() == "true"
            op = re.search(r"Illegal Operation:\s*([^.;\n]+)", text, re.I)
            who = re.search(r"Problematic Team:\s*([^.;\n]+)", text, re.I)
            operation = op[1].strip() if verdict and op else None
            team = who[1].strip() if verdict and who else None
    return dict(team_salaries=tuple(sorted(salaries)), player_contracts=tuple(sorted(contracts)),
                scenario_operations=tuple(sorted(operations)), observed_articles=tuple(sorted(articles)),
                claimed_violation=verdict, claimed_operation=operation, claimed_team=team)


_ATTR = re.compile(r"""([\w:.-]+)\s*=\s*(["'])(.*?)\2""", re.S)
_ARC = re.compile(r"<(?:[\w.-]+:)?(presentation|calculation|definition)Arc\b([^<>]*)/?>")
_LOC = re.compile(r"<(?:[\w.-]+:)?loc\b([^<>]*)/?>")


def _attrs(body):
    return {name: value for name, _, value in _ATTR.findall(body)}


def _locators(view):
    rows = set()
    for part in view.fragments:
        for match in _LOC.finditer(part.text):
            attrs = _attrs(match[1])
            label = attrs.get("xlink:label")
            href = attrs.get("xlink:href")
            if label and href:
                index = bisect_right(part.line_starts, match.start()) - 1
                column = match.start() - part.line_starts[index] + (part.column if index == 0 else 0)
                rows.add((part.source, part.version, part.line + index, column, label, href))
    return tuple(sorted(rows))


def _arcs(view, kinds):
    # XLink labels are scoped to extended links. Preserve the observed arc
    # and its source position without resolving labels across unrelated links.
    rows = set()
    for part in view.fragments:
        for match in _ARC.finditer(part.text):
            if match[1] not in kinds:
                continue
            attrs = _attrs(match[2])
            if "xlink:from" in attrs and "xlink:to" in attrs:
                index = bisect_right(part.line_starts, match.start()) - 1
                column = match.start() - part.line_starts[index] + (part.column if index == 0 else 0)
                rows.add((part.source, part.version, part.line + index, column, match[1],
                          attrs["xlink:from"], attrs["xlink:to"], attrs.get("xlink:arcrole", ""), attrs.get("weight", "")))
    return tuple(sorted(rows))


def _finre(view):
    from .dcc_scoring import _finre_label

    pair = re.search(r"\bbetween\s+([\w:.-]+)\s+and\s+([\w:-]+)", view.task, re.I)
    label = None
    for text in view.statements:
        candidates = [text]
        for obj in _payloads(text):
            if isinstance(obj, dict):
                candidates.extend(obj.get(key) for key in ("label", "prediction", "answer"))
        if match := re.search(r"(?:^|\n)(?:answer|label|prediction):\s*([^\n]+)$", text, re.I):
            candidates.append(match[1])
        for candidate in candidates:
            if isinstance(candidate, str) and (new := _finre_label(candidate)):
                label = new
    return dict(target_elements=pair.groups() if pair else (), element_locators=_locators(view),
                observed_relationships=_arcs(view, {"presentation", "calculation", "definition"}),
                claimed_relation_error=label)


def _finsm(view):
    tags = {href.rpartition("#")[2] for *_, href in _locators(view) if "#" in href and not href.endswith("#")}
    ranking = None
    for text in view.statements:
        for obj in _payloads(text):
            if isinstance(obj, list) and all(isinstance(tag, str) and tag.strip() for tag in obj):
                ranking = tuple(tag.strip() for tag in obj)
    return dict(located_concepts=tuple(sorted(tags)), observed_arcs=_arcs(view, {"presentation", "calculation"}),
                proposed_tag_ranking=ranking)


_INSTANCE = re.compile(r"<([\w:.-]+)\b([^<>]*)>\s*([-+]?\d[\d,.]*(?:[eE][-+]?\d+)?)\s*</\1\s*>")


_CONTEXT = re.compile(r"<(?:[\w.-]+:)?context\b([^<>]*)>(.*?)</(?:[\w.-]+:)?context\s*>", re.S)
_DATE = re.compile(r"<(?:[\w.-]+:)?(instant|startDate|endDate)\b[^<>]*>\s*([^<>]+?)\s*</(?:[\w.-]+:)?\1\s*>")


def _numeric_value(value):
    text = str(value).strip()
    if not re.fullmatch(r"[-+]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?(?:[eE][-+]?\d{1,4})?", text):
        return text
    number = Decimal(text.replace(",", ""))
    # Keep exact decimal precision without expanding a large exponent.
    sign, digits, exponent = number.as_tuple()
    mantissa = "".join(map(str, digits))
    significant = mantissa.rstrip("0")
    if not significant:
        return "0"
    exponent += len(mantissa) - len(significant)
    return str(Decimal((sign, tuple(map(int, significant)), exponent)))


def _finmr(view):
    values, periods = set(), set()
    for part in view.fragments:
        for match in _CONTEXT.finditer(part.text):
            context_id = _attrs(match[1]).get("id")
            if context_id and (dates := _DATE.findall(match[2])):
                periods.add((part.source, part.version, context_id, tuple(sorted(dates))))
        for match in _INSTANCE.finditer(part.text):
            attrs = _attrs(match[2])
            if "contextRef" in attrs:
                values.add((part.source, part.version, match[1], attrs["contextRef"],
                            attrs.get("unitRef", ""), _numeric_value(match[3])))
    claims = {"extracted_value": None, "calculated_value": None}
    for text in view.statements:
        for obj in _payloads(text):
            if isinstance(obj, dict):
                for key in claims.keys() & obj.keys():
                    if type(obj[key]) in (str, int, float):
                        claims[key] = _numeric_value(obj[key])
    return dict(instance_facts=tuple(sorted(values)), reporting_periods=tuple(sorted(periods)),
                calculation_arcs=_arcs(view, {"calculation"}),
                claimed_reported_value=claims["extracted_value"], claimed_calculated_value=claims["calculated_value"])


def _clause(view):
    sections, references, terms = set(), set(), set()
    for part in view.fragments:
        references.update(re.findall(r"(?i)\bSection[ \t]+(\d+(?:\.\d+)+(?:\([a-z0-9]+\))*)", part.text))
        terms.update(re.findall(r'["“]([^"”\n]{1,100})["”]\s+(?:means|shall mean)\b', part.text, re.I))
        sections.update(re.findall(r"(?im)^\s*((?:Article|Section)\s+(?:\d+(?:\.\d+)*|[IVXLCDM]+))\b", part.text))
    findings = None
    for text in view.statements:
        for obj in _payloads(text):
            if isinstance(obj, list) and all(isinstance(item, dict) and isinstance(item.get("text"), str)
                                            and item["text"].strip() and isinstance(item.get("explanation"), str) for item in obj):
                findings = obj
    candidates = None
    if findings is not None:
        rows = set()
        for item in findings:
            quote = item["text"].strip()
            matches = {ref for part in view.fragments for ref in part.locate(quote)}
            anchor = ()
            if len(matches) == 1:
                ref = next(iter(matches))
                anchor = (ref.source, ref.version, ref.line, ref.column)
            rows.add((quote, item["explanation"].strip(), anchor))
        candidates = tuple(sorted(rows))
    return dict(observed_sections=tuple(sorted(sections)), referenced_sections=tuple(sorted(references)),
                defined_terms=tuple(sorted(terms)), proposed_discrepancies=candidates)


_EXTRACTORS: dict[str, Extractor] = {
    "rulearena_nba": _nba,
    "finauditing_finre": _finre,
    "finauditing_finsm": _finsm,
    "finauditing_finmr": _finmr,
    "clause": _clause,
}


def environment_extractor(dataset: str) -> Extractor | None:
    return _EXTRACTORS.get(dataset)
