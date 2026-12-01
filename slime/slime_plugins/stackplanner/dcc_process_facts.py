"""Deterministic checks of process claims against a role's visible material."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING

from .dcc_environment import _ARC, _LOC, _attrs, public_result_bodies

if TYPE_CHECKING:
    from .dcc_replay import Evidence


@dataclass(frozen=True, slots=True)
class ProcessFact:
    scope: str
    subject: tuple[str, ...]
    fields: tuple[tuple[str, str], ...]
    evidence: frozenset[Evidence]
    statement: str
    cited: bool = False
    checked: bool = False


_MONEY = r"\$(?:\d{1,3}(?:,\d{3}){1,10}|\d{1,32})(?:\.\d{1,12})?(?!\w|[.,]\d)"
_THRESHOLD = re.compile(
    r"post[- ](?:assignment|trade) team salary (?:would |will )?"
    r"(?P<comparison>exceeds?|is above|is below|falls below) (?:the )?"
    r"(?P<threshold>(?:first|second) apron(?: level)?|salary cap)\b", re.I)
_SOURCE_ALLOWANCE = re.compile(
    rf"(?P<before>{_MONEY}) allowance(?: referenced in [^,;.]+?)? shall be reduced to (?P<after>{_MONEY})", re.I)
_STATED_ALLOWANCE = re.compile(
    rf"\breduces? (?:that |the )?(?P<before>{_MONEY}) allowance to (?P<after>{_MONEY})", re.I)
_CEILING = re.compile(
    rf"\b(?:no more than|at most|must not exceed) (?:an amount equal to )?"
    rf"(?:[a-z -]+ percent \()?(?P<percent>\d{{1,5}}(?:\.\d{{1,12}})?)%\)? of (?:the )?"
    rf"(?:outgoing )?pre-trade salary(?: of the traded player)?[,]? plus (?P<allowance>{_MONEY})", re.I)
_EXCEPTION = re.compile(r"\b(?:[A-Z][\w-]* )+Exception\b")
_LINE = re.compile(
    r"(?P<source>[\w./-]+)(?::L?|#L)(?P<explicit>[1-9]\d{0,8})\b|"
    r"(?:(?P<file>[\w./-]+\.txt)[, \t]+)?\bline\s+(?P<bare>[1-9]\d{0,8})\b", re.I)
_CONTRACT = re.compile(
    rf"^(?P<player>Player [\w -]+?) signed (?:an? )?(?P<years>\d{{1,3}})-year contract "
    rf"\(annual salary (?P<salary>{_MONEY}), (?P<rate>\d{{1,4}}(?:\.\d{{1,12}})?)% "
    r"(?P<direction>increase|decrease) per year\)", re.I | re.M)
_RAISE = re.compile(
    rf"\bYear\s+2(?:\s*\([^()]*\))?\s*=\s*(?P<salary>{_MONEY})\s*[×*]\s*"
    rf"(?P<factor>\d{{1,5}}(?:\.\d{{1,12}})?)\s*=\s*(?P<result>{_MONEY})(?=[.,;)]?(?:\s|$))", re.I)


def _amount(raw):
    return Fraction(raw.removeprefix("$").replace(",", ""))


def _terms(condition, allowance):
    above = condition["comparison"].lower() in {"exceed", "exceeds", "is above"}
    return (("rule:post-trade salary", "above" if above else "below"),
            ("rule:threshold", condition["threshold"].lower().removesuffix(" level")),
            ("rule:allowance before", str(_amount(allowance["before"]))),
            ("rule:allowance after", str(_amount(allowance["after"]))))


def _rule_clauses(parts, citation, aliases):
    clauses = set()
    for part in parts:
        if citation:
            source = citation["source"] or citation["file"]
            if source and part.source != aliases.get(source, source):
                continue
            offset = int(citation["explicit"] or citation["bare"]) - part.line
            if not 0 <= offset < len(part.line_starts) or (offset == 0 and part.column):
                continue
            starts = (part.line_starts[offset],)
        else:
            starts = part.line_starts[1:] if part.column else part.line_starts
        for start in starts:
            end = part.text.find("\n", start)
            end = len(part.text) if end < 0 else end
            if end > start:
                clauses.add(part.anchor(start, end))
    return clauses


def _ceiling_fields(match):
    return (("rule:salary basis", "outgoing pre-trade salary"),
            ("rule:maximum percent", str(Fraction(match["percent"]))),
            ("rule:base allowance", str(_amount(match["allowance"]))))


def _allowance_rule(clause):
    premise = _THRESHOLD.search(clause)
    consequence = _SOURCE_ALLOWANCE.search(clause)
    if not (premise and consequence):
        return None
    if (re.search(r"\bif (?:a |the )?team['’]s\s+$", clause[:premise.start()], re.I)
            and re.fullmatch(r",?\s*then (?:the )?", clause[premise.end():consequence.start()], re.I)
            and clause[consequence.end():].strip() == "."):
        return _terms(premise, consequence)
    return None


_APPLIED = re.compile(
    rf"(?P<team>Team [\w-]+)['’]s post[- ](?:trade|assignment) team salary \((?P<salary>{_MONEY})\) "
    rf"(?P<comparison>exceeds|is above|is below|falls below) (?:the )?"
    rf"(?P<threshold>(?:first|second) apron(?: level)?|salary cap) \((?P<limit>{_MONEY})\), "
    rf"(?:so|therefore) the allowance is (?P<result>{_MONEY})", re.I)


def _amount_supports(parts, label, amount):
    pattern = re.compile(rf"(?m)^[ \t]*{label}[ \t]*(?:is|:|=)[ \t]*(?P<amount>{_MONEY})[.;]?[ \t]*$", re.I)
    values = defaultdict(set)
    for part in parts:
        for match in pattern.finditer(part.text):
            values[_amount(match["amount"])].add(part.anchor(*match.span()))
    # Multiple copies of the same value are alternative proofs. Conflicting
    # amounts require additional period/entity qualifications.
    return values[amount] if set(values) == {amount} else ()


def _applications(body, parts):
    for line in body.splitlines():
        # Require a positive asserted comparison and its consequence together.
        match = _APPLIED.fullmatch(line.strip(" -*."))
        if not match:
            continue
        team, threshold = match["team"], match["threshold"].lower().removesuffix(" level")
        above = match["comparison"].lower() in {"exceeds", "is above"}
        salary, limit = _amount(match["salary"]), _amount(match["limit"])
        if not (salary > limit if above else salary < limit):
            continue
        team_refs = _amount_supports(parts, re.escape(team) + r"['’]s post[- ](?:trade|assignment) team salary", salary)
        cap_refs = _amount_supports(parts, re.escape(threshold) + r"(?: level)?", limit)
        if not team_refs or not cap_refs:
            continue
        rules = set()
        for part in parts:
            for clause in re.finditer(r"[^\n]+", part.text):
                terms = _allowance_rule(clause[0])
                if terms:
                    rule = dict(terms)
                    if (rule["rule:threshold"] == threshold and rule["rule:post-trade salary"] == ("above" if above else "below")
                            and rule["rule:allowance after"] == str(_amount(match["result"]))):
                        rules.add(part.anchor(*clause.span()))
        if rules:
            fields = (("fact:post-trade salary", str(salary)), ("fact:threshold", str(limit)),
                      ("rule:applicable allowance", str(_amount(match["result"]))))
            for rule in rules:
                for team_ref in team_refs:
                    for cap_ref in cap_refs:
                        yield ProcessFact("applied allowance", (team, threshold), fields,
                                          frozenset({rule, team_ref, cap_ref}), match[0], checked=True)


_EXPLICIT_MEMBER = re.compile(
    r"<(?:[\w.-]+:)?explicitMember\b([^<>]*)>\s*([\w:.-]+)\s*</(?:[\w.-]+:)?explicitMember\s*>")
_CAP_AMOUNT = re.compile(
    rf"\b(?P<kind>first apron level|second apron level|luxury tax|salary cap)"
    rf"(?: for the (?P<when>prior|current) \((?P<period>[\d-]+)\) (?:NBA )?Salary Cap Year)?"
    rf" is (?P<amount>{_MONEY})", re.I)


def dimension_bindings(part, targets):
    """Keep observed axis/member direction for the question's concepts."""
    if not targets:
        return
    xml = _XML_IGNORED.sub(lambda m: " " * len(m[0]), part.text)
    for match in _EXPLICIT_MEMBER.finditer(xml):
        axis = _attrs(match[1]).get("dimension")
        member = match[2]
        if not axis:
            continue
        relevant = tuple(name in targets or name.split(":")[-1] in targets for name in (axis, member))
        if not any(relevant):
            continue
        # Only the requested pair needs both endpoints. Other contexts establish
        # the observed use of the target without enumerating unrelated concepts.
        if all(relevant):
            value = (axis, member)
        elif relevant[0]:
            value = ("axis in instance", axis)
        else:
            value = ("member in instance", member)
        yield value, (part.anchor(*match.span()),)


_TRADE = re.compile(
    r"(?mi)^\s*(?:[A-Z]\.\s*)?(Team [\w-]+) trades "
    r"(Player [\w-]+(?: and Player [\w-]+)*) for (Player [\w-]+(?: and Player [\w-]+)*)[.]?\s*$")


def located_trade_facts(part):
    # Only unqualified rows are safe to project without the row's prose.
    for row in re.finditer(
        r"(?im)^\|\s*[A-Z]\. Team acquires a player using an? ([\w -]+? Exception) "
        r"\(as described in Section [^|\n]+? below\)\s*\|\s*((?:First|Second) Apron Level)\s*\|[ \t]*$",
        part.text,
    ):
        yield "transaction apron rule", (row[1].lower(), row[2].lower()), (part.anchor(*row.span()),)
    for match in _TRADE.finditer(part.text):
        yield "trade terms", (match[1], tuple(sorted(match[2].split(" and "))),
                              tuple(sorted(match[3].split(" and ")))), (part.anchor(*match.span()),)
    for match in _CAP_AMOUNT.finditer(part.text):
        yield "salary boundary", (match["kind"].lower(), match["period"] or "", str(_amount(match["amount"]))), (
            part.anchor(*match.span()),)
    for match in _CEILING.finditer(part.text):
        yield "salary matching ceiling", _ceiling_fields(match), (part.anchor(*match.span()),)
    for clause in re.finditer(r"[^\n]+", part.text):
        if fields := _allowance_rule(clause[0]):
            yield "conditional allowance", fields, (part.anchor(*clause.span()),)
    for contract in _CONTRACT.finditer(part.text):
        yield "contract", (contract["player"], contract["years"], contract["salary"].replace(",", ""),
                           contract["direction"].lower(), contract["rate"]), (part.anchor(*contract.span()),)


def _nba_checks(body, parts, aliases):
    # Match the conditional rule itself. Applying it to a team's actual trade
    # would additionally require the team figures and the numeric threshold.
    for line in body.splitlines():
        for sentence in re.split(r"(?<=[.])\s+(?=[A-Z])", line):
            cites = list(_LINE.finditer(sentence))
            condition = _THRESHOLD.search(sentence)
            allowance = _STATED_ALLOWANCE.search(sentence) or _SOURCE_ALLOWANCE.search(sentence)
            ceiling = _CEILING.search(sentence)
            if not (ceiling or condition and allowance) or len(cites) > 1:
                continue
            citation = cites[0] if cites else None
            # A stated section without a resolvable location must not be
            # silently rebound to a different provision with similar terms.
            if citation is None and re.search(r"\b(?:section|sec\.|art\.)\s*[\dIVX]", sentence, re.I):
                continue
            clauses = _rule_clauses(parts, citation, aliases)
            if ceiling:
                names = _EXCEPTION.findall(sentence)
                if len(names) == 1 and re.search(r"\bincoming salary (?:may be |is |must be )?$",
                                                  sentence[:ceiling.start()], re.I):
                    fields = _ceiling_fields(ceiling)
                    supporting = {ref for ref in clauses if re.match(
                        r"^(?:\([\w]+\)\s*)*" + re.escape(names[0]) + r"\.", ref.quote, re.I)
                                  and (bound := _CEILING.search(ref.quote)) and _ceiling_fields(bound) == fields}
                    if len(supporting) == 1 and not re.search(r"\b(?:incorrect|wrong|never)\b|\?", sentence, re.I):
                        ref, = supporting
                        yield ProcessFact("base salary-matching limit", (names[0].casefold(),),
                                          fields, frozenset(supporting), sentence.strip(), cited=bool(citation))
            if not (condition and allowance):
                continue
            if not re.search(r"\b(?:when|if)\b", sentence, re.I) or re.search(
                    r"\b(?:not|never|unless|might|except|incorrect|false)\b|\?", sentence, re.I):
                continue
            fields = _terms(condition, allowance)
            matches = set()
            for ref in clauses:
                if _allowance_rule(ref.quote) == fields:
                    matches.add(ref)
            if len(matches) == 1:
                ref, = matches
                yield ProcessFact("conditional allowance", (dict(fields)["rule:threshold"], dict(fields)["rule:post-trade salary"]), fields,
                                  frozenset(matches), sentence.strip(), cited=bool(citation))

    for part in parts:
        for contract in _CONTRACT.finditer(part.text):
            player = contract["player"]
            if int(contract["years"]) < 2:
                continue
            rate = Fraction(contract["rate"]) / 100
            factor = 1 + rate if contract["direction"].lower() == "increase" else 1 - rate
            for line in body.splitlines():
                # Limit the binding to the player's own labeled statement.
                if not re.match(rf"^\s*[-*]?\s*{re.escape(player)}\s*:", line, re.I):
                    continue
                clean = line.replace("**", "")
                match = _RAISE.search(clean)
                if (not match or _amount(match["salary"]) != _amount(contract["salary"])
                        or Fraction(match["factor"]) != factor
                        or _amount(match["result"]) != _amount(contract["salary"]) * factor
                        or re.search(r"\b(?:not|never|wrong|incorrect)\b|\?", clean, re.I)):
                    continue
                fields = (("fact:base salary", contract["salary"]), ("fact:annual change", str(factor - 1)),
                          ("fact:second year salary", match["result"].replace(",", "")))
                yield ProcessFact("contract salary calculation", (player, "year 2"), fields,
                                  frozenset({part.anchor(*contract.span())}), line.strip(), checked=True)

    # Verify team salary vs observed cap/apron/luxury-tax thresholds when both are grounded.
    team_salaries = {}
    cap_bounds = {}
    for part in parts:
        for match in re.finditer(r"(?im)^\s*(Team [\w -]+?) has a team salary of \$([\d,]+(?:\.\d+)?)", part.text):
            team_salaries[match[1].strip().casefold()] = (match[1].strip(), _amount(match[2]), part.anchor(*match.span()))
        for match in _CAP_AMOUNT.finditer(part.text):
            kind = match["kind"].lower()
            cap_bounds.setdefault(kind, []).append((_amount(match["amount"]), part.anchor(*match.span())))

    if team_salaries and cap_bounds:
        for line in body.splitlines():
            clean = line.replace("**", "")
            if re.search(r"\b(?:not|never|wrong|incorrect)\b|\?", clean, re.I):
                continue
            for team_key, (team_name, salary_val, salary_ref) in team_salaries.items():
                if team_key not in clean.casefold():
                    continue
                for kind, entries in cap_bounds.items():
                    if kind not in clean.casefold() or len(entries) != 1:
                        continue
                    bound_val, bound_ref = entries[0]
                    rel_match = re.search(
                        re.escape(team_name)
                        + r"[^.;,]*?\b(above|over|exceeds?|below|under)\s+(?:the\s+)?"
                        + re.escape(kind),
                        clean,
                        re.I,
                    )
                    if not rel_match:
                        continue
                    is_above_claim = rel_match[1].lower() in {"above", "over", "exceed", "exceeds"}
                    actual_above = salary_val > bound_val
                    if is_above_claim != actual_above:
                        continue
                    relation = "above" if actual_above else "below_or_equal"
                    fields = (
                        ("fact:team salary", str(salary_val)),
                        ("fact:threshold", str(bound_val)),
                        ("fact:relation", relation),
                    )
                    yield ProcessFact(
                        "team salary threshold check",
                        (team_name, kind),
                        fields,
                        frozenset({salary_ref, bound_ref}),
                        line.strip(),
                        checked=True,
                    )


_FINRE_ERROR_CLASS = re.compile(r"\b(Reversal|Inappropriateness|CombinationErr)\b")
_FINRE_CALC_WEIGHT = re.compile(
    r"(?:^|\b)(?:weight\s*=\s*([+-]?\d+(?:\.\d+)?)|sign\s*(?:is|=)\s*([+-]1))\b", re.I
)
_FINRE_EXPLICIT_MEMBER = re.compile(
    r"<(?:[\w.-]+:)?explicitMember\b([^<>]*)>\s*([\w:.-]+)\s*</(?:[\w.-]+:)?explicitMember\s*>"
)
_FINRE_CONCEPT_NAME = re.compile(r"\b([A-Za-z][A-Za-z0-9_-]*:[A-Za-z][A-Za-z0-9_-]*)\b")


def _finre_xml_checks(body, parts, aliases):
    """Three-stage FinRE XML/XSD/Linkbase grounded extraction:
    Stage 1: Locator grounding (xlink:label -> xlink:href#concept)
    Stage 2: Calculation weight / explicitMember grounding inside complete links
    Stage 3: Error classification (Reversal/Inappropriateness/CombinationErr) ONLY when
             grounded to >=2 observed concepts or a verified linkbase arc in `parts`.
    """
    observed_concepts = {}
    observed_explicit_members = {}
    observed_calc_weights = defaultdict(set)

    for part in parts:
        xml = _XML_IGNORED.sub(lambda m: " " * len(m[0]), part.text)
        # Complete extended links only (matching _relationships invariants).
        for link in _LINK.finditer(xml):
            end = _LINK_END.search(xml, link.end())
            if not end or end[1] != link["kind"] or _LINK.search(xml, link.end(), end.start()):
                continue
            link_attrs = _attrs(link["attrs"])
            role_uri = link_attrs.get("xlink:role")
            if not role_uri or link_attrs.get("xlink:type") != "extended":
                continue
            locators = defaultdict(list)
            for loc in _LOC.finditer(xml, link.end(), end.start()):
                attrs = _attrs(loc[1])
                if attrs.get("xlink:type") == "locator" and "xlink:label" in attrs and "xlink:href" in attrs:
                    concept = _concept(attrs["xlink:href"])
                    locators[attrs["xlink:label"]].append((attrs["xlink:href"], concept, loc))
                    if concept:
                        observed_concepts.setdefault(concept, set()).add(part.anchor(*loc.span()))
            for arc in _ARC.finditer(xml, link.end(), end.start()):
                attrs = _attrs(arc[2])
                left, right = attrs.get("xlink:from"), attrs.get("xlink:to")
                kind = arc[1]
                if (
                    kind != link["kind"]
                    or attrs.get("xlink:type") != "arc"
                    or attrs.get("use") == "prohibited"
                    or len(locators[left]) != 1
                    or len(locators[right]) != 1
                ):
                    continue
                _, p_concept, a = locators[left][0]
                _, c_concept, b = locators[right][0]
                if kind == "calculation" and attrs.get("weight") and p_concept and c_concept:
                    refs = frozenset(part.anchor(*m.span()) for m in (link, a, b, arc))
                    observed_calc_weights[(p_concept, c_concept)].add((role_uri, attrs["weight"], refs))

        # Explicit dimensional members observed in instance/linkbase fragments.
        for em in _FINRE_EXPLICIT_MEMBER.finditer(xml):
            attrs = _attrs(em[1])
            dim = attrs.get("dimension")
            member = em[2].strip()
            if dim and member:
                ref = part.anchor(*em.span())
                observed_explicit_members[(dim, member)] = ref
                observed_concepts.setdefault(dim, set()).add(ref)
                observed_concepts.setdefault(member, set()).add(ref)

    if not observed_concepts:
        return

    emitted = set()
    # Stage 1: explicit locator declarations matching observed locators.
    for line in body.splitlines():
        if header := _LOCATOR_HEADING.fullmatch(line):
            label, href = header.groups()
            concept = _concept(href)
            if concept and concept in observed_concepts:
                refs = frozenset(observed_concepts[concept])
                key = ("finre locator", concept, label)
                if key not in emitted:
                    emitted.add(key)
                    yield ProcessFact(
                        "finre locator",
                        (concept, label),
                        (("fact:href", href),),
                        refs,
                        line.strip(),
                    )
        # Stage 2a: explicit calculation weight assertions matching observed calculationArc.
        if weight_match := _FINRE_CALC_WEIGHT.search(line):
            weight_val = weight_match[1] or weight_match[2]
            concepts_in_line = _FINRE_CONCEPT_NAME.findall(line)
            for i in range(len(concepts_in_line)):
                for j in range(len(concepts_in_line)):
                    if i == j:
                        continue
                    pair = (concepts_in_line[i], concepts_in_line[j])
                    matches = [row for row in observed_calc_weights.get(pair, ()) if row[1] == weight_val]
                    if len(matches) == 1:
                        role_uri, _, refs = matches[0]
                        key = ("finre calculation weight", role_uri, pair[0], pair[1], weight_val)
                        if key not in emitted:
                            emitted.add(key)
                            yield ProcessFact(
                                "finre calculation weight",
                                (role_uri, pair[0], pair[1]),
                                (("fact:weight", weight_val),),
                                refs,
                                line.strip(),
                                checked=True,
                            )
        # Stage 2b: explicit dimensional member bindings mentioned in reasoning.
        for (dim, member), ref in observed_explicit_members.items():
            if dim in line and member in line:
                key = ("finre explicit member", dim, member)
                if key not in emitted:
                    emitted.add(key)
                    yield ProcessFact(
                        "finre explicit member",
                        (dim, member),
                        (("fact:member", member),),
                        frozenset({ref}),
                        line.strip(),
                        checked=True,
                    )

    # Stage 3: grounded relation-error classification (NEVER fires on bare labels!).
    mentioned_observed = [c for c in dict.fromkeys(_FINRE_CONCEPT_NAME.findall(body)) if c in observed_concepts]
    if len(mentioned_observed) >= 2:
        err_matches = _FINRE_ERROR_CLASS.findall(body)
        unique_errors = list(dict.fromkeys(err_matches))
        if len(unique_errors) == 1:
            error_label = unique_errors[0]
            pair_concepts = tuple(sorted(mentioned_observed[:2]))
            refs = frozenset().union(*(observed_concepts[c] for c in pair_concepts))
            yield ProcessFact(
                "finre relation error",
                pair_concepts,
                (("fact:error_class", error_label),),
                refs,
                f"{error_label} ({pair_concepts[0]}, {pair_concepts[1]})",
                checked=True,
            )


_LINK = re.compile(r"<(?:[\w.-]+:)?(?P<kind>definition|calculation|presentation)Link\b(?P<attrs>[^<>]*)>")
_LINK_END = re.compile(r"</(?:[\w.-]+:)?(definition|calculation|presentation)Link\s*>")
_XML_IGNORED = re.compile(r"<!--.*?(?:-->|$)|<!\[CDATA\[.*?(?:\]\]>|$)|<\?.*?(?:\?>|$)", re.S)
_LABEL = r"[\w.:-]+"
_DIRECTED = re.compile(
    rf"^\s*[-*]?\s*(?P<kind>definition|presentation|calculation)Arc\s+"
    rf"(?:order\s*=\s*[\d.]+,\s*)?(?:arcrole\s+(?P<arcrole>[^,\s]+),\s*)?"
    rf"from\s+(?P<parent>{_LABEL})(?:\s*\((?P<parent_name>[\w:.-]+)\))?,?\s+to\s+(?P<child>{_LABEL})"
    rf"(?:\s*\((?P<child_name>[\w:.-]+)\))?(?:,\s*order\s*=\s*[\d.]+)?\s*\.?\s*$", re.I)
_DOCUMENT = re.compile(r"(?<![\w./-])(?P<source>(?:/?[\w.-]+/)*[\w.-]+\.txt)\b")
_ROLE = re.compile(r"\brole\s+(https?://[^\s,]+)", re.I)
_NAMED_ROLE = re.compile(r"\bfiling['’]s ([\w.-]+) role\b", re.I)


_LOCATOR_HEADING = re.compile(rf"^\s*[-*]?\s*({_LABEL})\s*->\s*href\s+(\S+)\s*$")
_MEMBER = re.compile(
    r"(?:^|[,.]\s+)([\w.-]+:[\w.-]+) is (?:a |an )?domain-member of "
    r"([\w.-]+:[\w.-]+?)(?=\s*[(,;.]|$)")


@dataclass(frozen=True, slots=True)
class ArcClaim:
    statement: str
    source: str | None
    role: str | None
    arcrole: str | None
    orders: tuple[str, ...] = ()
    parent_href: str | None = None
    parent_name: str | None = None
    child_name: str | None = None


def _relationship_claims(body, aliases):
    claims = defaultdict(list)
    source = role = locator = None
    for line in body.splitlines():
        if path := _DOCUMENT.search(line):
            source = aliases.get(path["source"], path["source"])
            locator = None
            if "same role" not in line.lower():
                role = None
        if cited := _ROLE.search(line) or _NAMED_ROLE.search(line):
            role = cited[1]
        if header := _LOCATOR_HEADING.fullmatch(line):
            locator = header.groups()
        elif line and not line.startswith((" ", "\t")):
            locator = None
        statement = line.strip()
        # Short references are valid only under their explicit locator heading.
        directed = line
        href = None
        if locator and re.search(r"\bfrom the (?:axis|member|element|concept),", line):
            directed = re.sub(r"\bfrom the (?:axis|member|element|concept),", "from " + locator[0] + ",", line)
            href = locator[1]
        if match := _DIRECTED.fullmatch(directed):
            claims[match["kind"].lower(), match["parent"], match["child"]].append(
                ArcClaim(statement, source, role, match["arcrole"], tuple(re.findall(r"\border\s*=\s*([\d.]+)", line)),
                         href, match["parent_name"], match["child_name"]))
        for member in _MEMBER.finditer(line):
            # The XBRL dimension vocabulary defines domain-member as a directed
            # relation from the domain to the member. Bind both qualified names.
            claims["definition", member[2], member[1]].append(
                ArcClaim(member[0].lstrip(",. "), source, role, "http://xbrl.org/int/dim/arcrole/domain-member"))
    return claims


def _concept(href):
    name = href.partition("#")[2]
    return name.replace("_", ":", 1) if "_" in name else None


def directed_relations(part, targets):
    """Resolve task concepts inside a single complete extended link."""
    if not targets:
        return
    xml = _XML_IGNORED.sub(lambda match: " " * len(match[0]), part.text)
    for link in _LINK.finditer(xml):
        end = _LINK_END.search(xml, link.end())
        if not end or end[1] != link["kind"] or _LINK.search(xml, link.end(), end.start()):
            continue
        labels = defaultdict(list)
        for loc in _LOC.finditer(xml, link.end(), end.start()):
            attrs = _attrs(loc[1])
            if attrs.get("xlink:type") == "locator":
                labels[attrs.get("xlink:label")].append((_concept(attrs.get("xlink:href", "")), loc))
        domains, members = defaultdict(list), defaultdict(list)
        for arc in _ARC.finditer(xml, link.end(), end.start()):
            attrs = _attrs(arc[2])
            ends = [labels.get(attrs.get(key), ()) for key in ("xlink:from", "xlink:to")]
            if any(len(rows) != 1 for rows in ends) or attrs.get("use") == "prohibited" or arc[1] != link["kind"]:
                continue
            (left, a), (right, b) = (rows[0] for rows in ends)
            relevant = [name and (name in targets or name.split(":")[-1] in targets) for name in (left, right)]
            refs = tuple(part.anchor(*m.span()) for m in (link, a, b, arc))
            arcrole = attrs.get("xlink:arcrole", "")
            if all(relevant):
                yield (arc[1], left, right, arcrole), refs
            if arc[1] != "definition" or not left or not right or attrs.get("xbrldt:targetRole"):
                continue
            if relevant[0] and arcrole == "http://xbrl.org/int/dim/arcrole/dimension-domain":
                domains[right].append((left, refs))
            if relevant[1] and arcrole == "http://xbrl.org/int/dim/arcrole/domain-member":
                members[left].append((right, refs))
        for domain in domains.keys() & members.keys():
            for axis, axis_refs in domains[domain]:
                for member, member_refs in members[domain]:
                    if axis != member:
                        yield ("dimension-domain-member", axis, domain, member), tuple(sorted(set(axis_refs + member_refs)))


def _relationships(body, parts, aliases):
    claims = _relationship_claims(body, aliases)
    if not claims:
        return
    bindings = defaultdict(set)
    for part in parts:
        xml = _XML_IGNORED.sub(lambda m: " " * len(m[0]), part.text)
        for link in _LINK.finditer(xml):
            end = _LINK_END.search(xml, link.end())
            # An incomplete link cannot establish that a locator label is unique.
            if not end or end[1] != link["kind"] or _LINK.search(xml, link.end(), end.start()):
                continue
            link_attrs = _attrs(link["attrs"])
            role_uri = link_attrs.get("xlink:role")
            if not role_uri or link_attrs.get("xlink:type") != "extended":
                continue
            locators = defaultdict(list)
            for loc in _LOC.finditer(xml, link.end(), end.start()):
                attrs = _attrs(loc[1])
                if attrs.get("xlink:type") == "locator" and "xlink:label" in attrs and "xlink:href" in attrs:
                    locators[attrs["xlink:label"]].append((attrs["xlink:href"], loc))
            for arc in _ARC.finditer(xml, link.end(), end.start()):
                attrs = _attrs(arc[2])
                left, right = attrs.get("xlink:from"), attrs.get("xlink:to")
                kind = arc[1]
                arcrole = attrs.get("xlink:arcrole")
                if (kind != link["kind"] or not arcrole or attrs.get("xlink:type") != "arc" or attrs.get("use") == "prohibited"
                        or len(locators[left]) != 1 or len(locators[right]) != 1):
                    continue
                parent, a = locators[left][0]
                child, b = locators[right][0]
                keys = {(kind, left, right), (kind, _concept(parent), _concept(child))}
                for claim in (item for key in keys for item in claims.get(key, ())):
                    if ((claim.source and claim.source != part.source) or (claim.role and claim.role not in {role_uri, role_uri.rpartition("/")[2]})
                            or (claim.parent_href and claim.parent_href != parent)
                            or (claim.arcrole and claim.arcrole != arcrole)
                            or (claim.parent_name and claim.parent_name not in {_concept(parent), parent.partition("#")[2]})
                            or (claim.child_name and claim.child_name not in {_concept(child), child.partition("#")[2]})
                            or any(order != attrs.get("order", "1") for order in claim.orders)):
                        continue
                    refs = frozenset(part.anchor(*m.span()) for m in (link, a, b, arc))
                    fact = ProcessFact("filing relationship", (role_uri, kind, _concept(parent) or parent, _concept(child) or child),
                                       (("rule:arcrole", arcrole),), refs, claim.statement, cited=bool(claim.source))
                    bindings[claim].add(fact)
    for alternatives in bindings.values():
        if len(alternatives) == 1:
            yield next(iter(alternatives))


def process_facts(dataset, text, fragments, aliases):
    for body in public_result_bodies(text):
        if dataset == "rulearena_nba":
            yield from _nba_checks(body, fragments, aliases)
            yield from _applications(body, fragments)
        elif dataset.startswith("finauditing"):
            yield from _relationships(body, fragments, aliases)
            yield from _finre_xml_checks(body, fragments, aliases)


# The taxonomy export repeats the concept identifier in each material block.
# Never bind a type or relationship across a block boundary.
_RECORD = re.compile(r"(?m)^\[Concept (Core|Relations)\][ \t]*\nID: ([\w:.-]+)[ \t]*$")
_TYPE = re.compile(r"(?m)^Type: ([\w:.-]+)\s*\|[^\n]*?\bAbstract: (True|False)\b")
_CALC = re.compile(r"(?m)^(?:Calculation:|Presentation:|Definition[^\n]*:|References:|- As (?:Parent|Child):|  (?:parent|child)=[\w:.-]+[^\n]*)$")
_CITATION = re.compile(r"([\w./-]+)(?:\s+lines?\s+|:\s*L?)(\d+(?:\s*(?:[-–,])\s*\d+)*)", re.I)


def taxonomy_facts(part, targets):
    headers = list(_RECORD.finditer(part.text))
    for index, header in enumerate(headers):
        concept = header[2]
        if concept not in targets and concept.split(":")[-1] not in targets:
            continue
        end = headers[index+1].start() if index+1 < len(headers) else len(part.text)
        identity = part.anchor(*header.span(2))
        if header[1] == "Core":
            match = _TYPE.search(part.text, header.end(), end)
            if match:
                yield "standard concept type", (concept, match[1], match[2] == "True"), (
                    identity, part.anchor(*match.span()))
        else:
            calculation = False
            direction = None
            for row in _CALC.finditer(part.text, header.end(), end):
                line = row[0].strip()
                if line.endswith(":") and not line.startswith("- As"):
                    calculation = line == "Calculation:"
                    direction = None
                elif line.startswith("- As"):
                    direction = line
                elif calculation and direction:
                    # A target's calculation role matters; enumerating all its
                    # counterparties generally does not change this judgment.
                    key = line.split("=", 1)[0]
                    if (direction, key) in {("- As Parent:", "child"), ("- As Child:", "parent")}:
                        yield "standard calculation role", (concept, direction[5:-1].lower()), (
                            identity, part.anchor(*row.span()))


def cited_locations(body, aliases):
    locations = defaultdict(list)
    for match in _CITATION.finditer(body.replace("**", "").replace("`", "")):
        source = aliases.get(match[1], match[1])
        for item in match[2].split(","):
            bounds = re.split("[-–]", item)
            locations[source].append((int(bounds[0]), int(bounds[-1])))
    return locations


def comparison_reports(text, parts, targets, aliases, standards):
    """Certify a stated comparison of two positive, independently cited premises."""
    bodies = list(public_result_bodies(text))
    if not any("member" in body.lower() for body in bodies):
        return
    types = defaultdict(list)
    bindings = defaultdict(list)
    for part in parts:
        for name, value, refs in taxonomy_facts(part, targets) if (part.source, part.version) in standards else ():
            if name == "standard concept type":
                types[value[0]].append((value, refs))
        if (part.source, part.version) in standards:
            continue
        for value, refs in dimension_bindings(part, targets):
            if value[0] not in ("member in instance", "axis in instance"):
                bindings[value].append(refs)
    for body in bodies:
        cites = cited_locations(body, aliases)
        def supported(refs):
            return all(any(lo <= ref.line <= hi for lo, hi in cites[ref.source]) for ref in refs)
        for (axis, member), paths in bindings.items():
            local = re.escape(member.split(":")[-1])
            axis_name = re.escape(axis.split(":")[-1])
            for (_, datatype, abstract), refs in types[member]:
                if abstract or not supported(refs):
                    continue
                typename = datatype.split(":")[-1]
                if not typename.endswith("ItemType"):
                    continue
                category = re.escape(typename.removesuffix("ItemType"))
                # Require the authored contrast to bind both objects and the type.
                pattern = (rf"\b{local}\s+is\s+(?:an?\s+)?{category}\s+(?:line\s+)?item\b"
                           rf"[^.?!\n]{{0,350}}?\bnot\s+a\s+member\s+of\s+(?:[\w.-]+:)?{axis_name}\b")
                claim = re.search(pattern, body.replace("*", "").replace("`", ""), re.I)
                if not claim:
                    continue
                prefix = re.split(r"[.!?\n]", body.replace("*", "").replace("`", "")[:claim.start()])[-1]
                if re.search(r"\b(?:if|whether|suppose|incorrect|false|unverified|cannot confirm)\b", prefix, re.I):
                    continue
                # Bind both operands to the authored account of the filing,
                # rather than matching an arbitrary mention of an explicit member.
                declaration = rf"dimension\s*=\s*{re.escape(axis)}\s*,\s*member\s*=\s*{re.escape(member)}(?![\w:-])"
                usage = rf"\b{local}\s+(?:used\s+)?as\s+(?:an?\s+)?explicit\s*member\s+of\s+(?:[\w.-]+:)?{axis_name}\b"
                if not re.search(declaration + "|" + usage, body.replace("`", ""), re.I):
                    continue
                for binding in paths:
                    if supported(binding):
                        fact = ("conclusion", ("filing member versus standard type", axis, member), datatype)
                        path = tuple(sorted((*refs, *binding)))
                        yield fact, path, claim[0]
                        # A handoff may carry the short public summary only. Bind
                        # its two clauses independently to the same proven operands.
                        for summary in bodies:
                            explicit = re.search(
                                rf"(?<![\w:])(?:[\w.-]+:)?{local}\s+as\s+(?:an?\s+)?explicit\s*member"
                                rf"\s+of\s+(?:[\w.-]+:)?{axis_name}\b", summary, re.I)
                            if not explicit:
                                continue
                            short = "".join(re.findall("[A-Z]", member.split(":")[-1]))
                            names = [local]
                            if len(short) >= 2 and any(re.search(rf"\({re.escape(short)}\)", part.text)
                                                       for part in parts if part.source == refs[0].source
                                                       and part.contains(refs[0])):
                                names.append(re.escape(short))
                            standard = re.search(rf"\b(?:{'|'.join(names)}) is a(?:n)? {category} (?:line )?item\b",
                                                 summary, re.I)
                            if standard and explicit.end() <= standard.start():
                                yield fact, path, summary[explicit.start():standard.end()]
