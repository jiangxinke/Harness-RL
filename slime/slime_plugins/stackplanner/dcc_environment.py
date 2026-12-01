"""Dataset-specific projections of the environment visible to one role during replay."""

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
    # A JSON string can itself contain Markdown code fences. Decode the
    # complete value before looking for the outer closing fence.
    for opening in re.finditer(r"(?im)^[ \t]*`{3}(?:json)?[ \t]*\n", text):
        rest = text[opening.end():].lstrip()
        try:
            value, end = json.JSONDecoder().raw_decode(rest)
        except (ValueError, RecursionError):
            continue
        if rest[end:].lstrip().startswith("```"):
            yield value
    for candidate in [text, *_FENCE.findall(text)]:
        try:
            yield json.loads(candidate)
        except (ValueError, RecursionError):
            continue


def public_result_bodies(text):
    """Read public prose in archived artifact envelopes without mining metadata."""
    clean = public_statement(text).removesuffix("<|im_end|>").strip()
    for value in _payloads(clean):
        if isinstance(value, dict) and value.keys() & {"summary", "artifact_content", "artifact_metadata"}:
            yield from (value[key] for key in ("summary", "artifact_content", "answer", "content")
                        if isinstance(value.get(key), str))
            return
    if clean:
        yield clean


def _nba(view):
    salaries, contracts, operations, articles = set(), set(), set(), set()
    trade_terms, cap_thresholds, tpe_amounts = set(), set(), set()
    for body in (view.task, *(part.text for part in view.fragments)):
        for match in re.finditer(r"(?im)^\s*(Team [\w -]+?) has a team salary of \$([\d,]+(?:\.\d+)?)", body):
            salaries.add((match[1].strip(), match[2].replace(",", "")))
        for match in re.finditer(
            r"(?i)\b(first apron level|second apron level|luxury tax(?: level)?|salary cap)"
            r"(?: for the (?:prior|current) \(([\d-]+)\) (?:NBA )?Salary Cap Year)?"
            r"\s+(?:is|of|=|:)\s*\$([\d,]+(?:\.\d+)?)",
            body,
        ):
            cap_thresholds.add((match[1].lower(), match[2] or "", match[3].replace(",", "")))
        for match in re.finditer(
            r"(?i)\b(Team [\w -]+?)\s+(?:has|holds|creates?|receives?)\s+(?:a|an)?\s*"
            r"(?:traded player exception|trade exception|TPE)\s+(?:of|worth|for)?\s*\$([\d,]+(?:\.\d+)?)",
            body,
        ):
            tpe_amounts.add((match[1].strip(), match[2].replace(",", "")))
        contracts.update(line.strip() for line in body.splitlines()
                         if re.match(r"^Player\s+.+?\s+signed\s+", line, re.I))
        operations.update((label, statement.strip()) for label, statement in
                          re.findall(r"(?im)^\s*([A-Z])\.\s+(Team\s+[^\n]+)", body))
        trade_terms.update(" ".join(line.split()) for line in body.splitlines()
                           if re.search(r"\b(?:trade exception|traded player exception|trade bonus|salary cap|"
                                        r"first apron|second apron|sign-and-trade|matching salary)\b", line, re.I))
        articles.update(re.findall(r"(?im)^#+\s*(Article\s+[IVXLCDM]+(?:,\s*Section\s+\d+[a-z]?)?)\b", body))
    verdict = operation = team = None
    reported_provisions = set()
    for text in view.statements:
        for body in public_result_bodies(text):
            for article, section in re.findall(
                r"\bArt(?:icle|\.)\s+([IVXLCDM]+)[,\s]+(?:§|Sec(?:tion|\.))\s*(\d+(?:\([a-z0-9]+\))*)",
                body, re.I,
            ):
                reported_provisions.add((article.upper(), section.lower()))
        clean_text = text.replace("**", "").replace("`", "")
        match = re.search(r"\bAnswer:\s*(True|False)\b", clean_text, re.I)
        if match:
            verdict = match[1].lower() == "true"
            op = re.search(r"Illegal Operation:\s*([^.;\n]+)", clean_text, re.I)
            who = re.search(r"Problematic Team:\s*([^.;\n]+)", clean_text, re.I)
            operation = op[1].strip() if verdict and op else None
            team = who[1].strip() if verdict and who else None
    return dict(reported_provisions=tuple(sorted(reported_provisions)), trade_conditions=tuple(sorted(trade_terms)),
                team_salaries=tuple(sorted(salaries)), salary_cap_thresholds=tuple(sorted(cap_thresholds)),
                tpe_amounts=tuple(sorted(tpe_amounts)), player_contracts=tuple(sorted(contracts)),
                scenario_operations=tuple(sorted(operations)), observed_articles=tuple(sorted(articles)),
                claimed_violation=verdict, claimed_operation=operation, claimed_team=team)


_ATTR = re.compile(r"""([\w:.-]+)\s*=\s*(["'])(.*?)\2""", re.S)
_ARC = re.compile(r"<(?:[\w.-]+:)?(presentation|calculation|definition)Arc\b([^<>]*)/?>")
_LOC = re.compile(r"<(?:[\w.-]+:)?loc\b([^<>]*)/?>")
_EXPLICIT_MEMBER_TAG = re.compile(
    r"<(?:[\w.-]+:)?explicitMember\b([^<>]*)>\s*([\w:.-]+)\s*</(?:[\w.-]+:)?explicitMember\s*>"
)
_ROLE_REF_TAG = re.compile(r"<(?:[\w.-]+:)?roleRef\b([^<>]*)/?>")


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


def _explicit_members(view):
    rows = set()
    for part in view.fragments:
        for match in _EXPLICIT_MEMBER_TAG.finditer(part.text):
            attrs = _attrs(match[1])
            dimension = attrs.get("dimension")
            member = match[2].strip()
            if dimension and member:
                index = bisect_right(part.line_starts, match.start()) - 1
                column = match.start() - part.line_starts[index] + (part.column if index == 0 else 0)
                rows.add((part.source, part.version, part.line + index, column, dimension, member))
    return tuple(sorted(rows))


def _role_refs(view):
    rows = set()
    for part in view.fragments:
        for match in _ROLE_REF_TAG.finditer(part.text):
            attrs = _attrs(match[1])
            uri = attrs.get("roleURI")
            if uri:
                rows.add((part.source, part.version, uri))
    return tuple(sorted(rows))


def _finre(view):
    from .dcc_scoring import _finre_label

    task = view.task
    envelope = re.search(r"<sp-subagent-task>(.*?)</sp-subagent-task>", task, re.S)
    if envelope:
        assignment = next(_payloads(envelope[1]), None)
        if isinstance(assignment, dict) and isinstance(assignment.get("task"), str):
            task = assignment["task"]
    concept = r"""['"`]?([A-Za-z_][\w:-]*)['"`]?"""
    pair = re.search(r"\bbetween\s+" + concept + r"\s+and\s+" + concept, task, re.I)
    if not pair:
        match = re.search(r"\bsearch for\s+" + concept + r"\s+and\s+" + concept, task, re.I)
        if match and all(":" in name or re.search(r"[a-z][A-Z]", name) for name in match.groups()):
            pair = match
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
    return dict(target_elements=(pair.groups(),) if pair else (), element_locators=_locators(view),
                observed_relationships=_arcs(view, {"presentation", "calculation", "definition"}),
                explicit_members=_explicit_members(view), role_refs=_role_refs(view),
                claimed_relation_error=label)


def submitted_claim_signature(dataset: str, statements: tuple[str, ...]) -> tuple[str, Any] | None:
    """Extract an explicit submitted answer claim separately from grounded facts."""
    if not statements:
        return None
    extractor = environment_extractor(dataset)
    if extractor is None:
        return None
    projected = extractor(Observation("", (), statements))
    if dataset == "rulearena_nba":
        verdict = projected.get("claimed_violation")
        if verdict is None:
            return None
        return ("nba verdict", (verdict, projected.get("claimed_operation"), projected.get("claimed_team")))
    if dataset == "finauditing_finre":
        label = projected.get("claimed_relation_error")
        if label is None:
            return None
        return ("finre verdict", label)
    return None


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


def material_assertions(dataset, text, fragments):
    """Yield stated domain facts with enough identifiers to verify the binding."""
    clean = "\n".join(public_result_bodies(text)).replace("**", "").replace("`", "")
    if not clean:
        return
    for part in fragments:
        if dataset == "rulearena_nba":
            pattern = r"(?im)^\s*(Team [\w -]+?) has a team salary of \$([\d,]+(?:\.\d+)?)"
            for match in re.finditer(pattern, part.text):
                team, value = match.groups()
                number = re.escape(value).replace(",", ",?")
                assertion = rf"(?<!\w){re.escape(team)}(?:'s|’s| has a)?\s+team salary(?: of| is|:)?\s*\$\s*{number}(?!\w|[.,]\d)"
                if any(re.search(assertion, clause, re.I) and
                       not re.search(r"\b(?:not|never|incorrect|hypothetical|suppose)\b|\?", clause, re.I)
                       for clause in re.split(r"\n|(?<=[.;])\s+", clean)):
                    yield "team salary", team.strip(), value, part, match
        elif dataset.startswith("finauditing"):
            for match in _INSTANCE.finditer(part.text):
                attrs = _attrs(match[2])
                context = attrs.get("contextRef")
                if not context or match[1] not in clean or context not in clean:
                    continue
                # Keep the concept, period identity and value in one assertion.
                amount = re.compile(r"(?<![\w.,])" + re.escape(match[3]) + r"(?!\w|[.,]\d)")
                if not any(match[1] in line and context in line and amount.search(line)
                           for line in clean.splitlines()):
                    continue
                obj = (match[1], context, attrs.get("unitRef", ""))
                yield "reported metric", json.dumps(obj, ensure_ascii=False), match[3], part, match


_EXTRACTORS: dict[str, Extractor] = {
    "rulearena_nba": _nba,
    "finauditing_finre": _finre,
    "finauditing_finsm": _finsm,
    "finauditing_finmr": _finmr,
    "clause": _clause,
}


def environment_extractor(dataset: str) -> Extractor | None:
    return _EXTRACTORS.get(dataset)
