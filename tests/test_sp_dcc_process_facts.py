import json

import pytest

from slime_plugins.stackplanner.dcc_environment import material_assertions
from slime_plugins.stackplanner.dcc_process_facts import process_facts
from slime_plugins.stackplanner.dcc_replay import Evidence, Fragment, ReplayHistory, _equations, extend_replay


RULE = ("If a Team’s post-assignment Team Salary would exceed the Second Apron Level, "
        "then the $825 allowance shall be reduced to $45.")
CLAIM = ("Under rules.txt:L17, the provision reduces the $825 allowance to $45 when "
         "the team's post-trade Team Salary exceeds the Second Apron Level.")
CONTRACT = "Player Z signed a 3-year contract (annual salary $9,000, 12% increase per year)"
RESULT = "Player Z: Year 2 = $9,000 × 1.12 = **$10,080**."
ROLE = "https://example.org/role/operating"
ARCROLE = "http://xbrl.org/int/dim/arcrole/domain-member"
XML = f'''<link:definitionLink xlink:type="extended" xlink:role="{ROLE}">
  <link:loc xlink:type="locator" xlink:label="p" xlink:href="example.xsd#ns_Domain"/>
  <link:loc xlink:type="locator" xlink:label="c" xlink:href="example.xsd#ns_Item"/>
  <link:definitionArc xlink:type="arc" xlink:from="p" xlink:to="c" xlink:arcrole="{ARCROLE}" order="3"/>
</link:definitionLink>'''
DIRECTION = f"definitionArc arcrole {ARCROLE}, from p (ns_Domain), to c (ns_Item), order=3"


def facts(text, *parts, dataset="rulearena_nba"):
    return list(process_facts(dataset, text, parts, {"rules.txt": "rules", "doc.txt": "filing"}))


def test_visible_rule_and_recomputed_contract():
    part = Fragment("rules", "r2", 17, RULE)
    fact, = facts(CLAIM, part)
    assert fact.evidence == {Evidence("rules", "r2", 17, 0, RULE)}
    inferred, = facts(CLAIM.replace("Under rules.txt:L17, ", ""), part)
    assert inferred.evidence == fact.evidence and not inferred.cited
    for claim in (CLAIM.replace("825", "826"), CLAIM.replace("45", "0"), CLAIM.replace("Second", "First"),
                  CLAIM.replace("17", "18"), CLAIM.replace("rules.txt", "other.txt")):
        assert not facts(claim, part)
    salary = Fragment("contracts", "v1", 21, CONTRACT)
    assert len(facts(RESULT, salary)) == 1
    for wrong in (RESULT.replace("10,080", "10,800"), RESULT.replace("1.12", "1.15"), RESULT.replace("Z:", "Q:")):
        assert not facts(wrong, salary)


def test_applying_a_rule_requires_all_its_premises():
    rule = Fragment("rules", "r2", 12, RULE)
    salary = Fragment("scenario", "s", 4, "Team East's post-trade team salary: $140")
    cap = Fragment("thresholds", "t", 1, "Second Apron Level: $112")
    claim = "Team East's post-trade team salary ($140) exceeds the Second Apron Level ($112), so the allowance is $45."
    fact, = facts(claim, salary, cap, rule)
    assert fact.scope == "applied allowance" and len(fact.evidence) == 3
    for incomplete in [(cap, salary), (cap, rule), (rule, salary)]:
        assert not facts(claim, *incomplete)
    assert not facts(claim.replace("exceeds", "is below"), rule, salary, cap)
    assert not facts(claim.replace("$45", "$0"), rule, salary, cap)


def test_salary_punctuation_does_not_allow_numeric_prefixes():
    src = Fragment("scenario", "v", 8, "Team East has a team salary of $13,800.")
    def extract(suffix):
        return list(material_assertions("rulearena_nba", "Team East's team salary is " + suffix, [src]))

    assert extract("$13,800, above the cap.")
    assert not extract("$13,800,000.")
    assert not extract("$13,800.25.")


@pytest.mark.parametrize("claim", [DIRECTION, "ns:Item is a domain-member of ns:Domain."])
def test_filing_arcs_are_directed_and_scoped(claim):
    part = Fragment("filing", "rev2", 11, XML)
    statement = f"doc.txt, role {ROLE}\n{claim}"
    wrapped = json.dumps({"artifact_content": statement, "artifact_metadata": {}})
    check, = facts(wrapped, part, dataset="finauditing_finre")
    assert {r.line for r in check.evidence} == {11, 12, 13, 14}
    assert check.cited and check.subject[-2:] == ("ns:Domain", "ns:Item")
    for other in (statement.replace("doc.txt", "other.txt"), statement.replace(ROLE, ROLE + "x"),
                  json.dumps({"artifact_metadata": {"summary": statement}}), "CombinationErr"):
        assert not facts(other, part, dataset="finauditing_finre")
    for invalid in (XML.replace('xlink:from="p" xlink:to="c"', 'xlink:from="c" xlink:to="p"'),
                    XML.replace('xlink:label="c"', 'xlink:label="other"'),
                    XML.replace('order="3"', 'use="prohibited" order="3"'),
                    XML.replace("  <link:definitionArc", "<!-- <link:definitionArc").replace('order="3"/>', 'order="3"/> -->'),
                    XML.replace("</link:definitionLink>", "")):
        assert not facts(statement, Fragment("filing", "rev2", 11, invalid), dataset="finauditing_finre")
    assert not facts(DIRECTION.replace("ns_Item", "ns_Other"), part, dataset="finauditing_finre")


def test_multi_operand_arithmetic_requires_units_and_unique_sources():
    refs = [Evidence("budget", "v", i, 0, value) for i, value in enumerate(("Base: $12", "Units: 4", "Fee: $3"), 1)]
    eq = "$12 + 4 × $3 = **$24**."
    key, finding, _ = next(_equations(eq, refs))
    assert key and finding.verdict == "satisfied" and finding.verdict_refs == set(refs)
    for wrong in (eq.replace("$24", "$48"), eq.replace("$24", "24"), eq.replace("$3", "€3")):
        assert not list(_equations(wrong, refs))
    assert not list(_equations(eq, refs[:2]))


def test_weak_replay_reuses_frozen_proofs_and_rejects_old_history():
    def episode(identity, strong, response, body):
        return dict(id=identity, context=("rulearena_nba", "synthetic"), policy="v3", posterior_reference=strong,
                    terminal_score=1.0, termination="completed", final_answer=response,
                    sources={"contracts": dict(source="contracts", version="v1", text=CONTRACT)},
                    trace=[dict(kind="model_request", decision_id="inspect", role="researcher", scope="branch:researcher",
                                messages=[dict(type="human", content=body)]),
                           dict(kind="model_response", decision_id="inspect", role="researcher", scope="branch:researcher",
                                messages=[dict(type="ai", content=response)])])
    ref = episode("teacher", True, RESULT, CONTRACT)
    history, _, _ = extend_replay(None, [ref])
    check, = history.checks
    assert check.proofs[0].trajectory == "teacher" and check.proofs[0].decision_id == "inspect"
    old = dict(history.to_checkpoint(), state_schema=history.state_schema - 1, definitions={})
    with pytest.raises(ValueError, match="raw rollout"):
        ReplayHistory.from_checkpoint(old)
    rebuilt, lanes, changed = extend_replay(history,
                                            [episode("weak", False, RESULT, "Inspect the contract."),
                                             episode("independent", False, RESULT, CONTRACT)])
    assert not changed and rebuilt.checks == history.checks
    weak = next(lane for lane in lanes if lane["episode_id"] == "weak" and lane["actions"])
    assert all(not state.verification for state in weak["states"])
    visible = next(lane for lane in lanes if lane["episode_id"] == "independent" and lane["actions"])
    assert visible["states"][-1].verification
    assert all(fact[0] != "check progress" for state in visible["states"] for fact in state.facts)
    assert (check.id, "verification") in visible["event_boundaries"][len(visible["states"])-1]["active_milestones"]


def test_independent_contributors_share_a_team_conclusion_across_materials():
    from slime_plugins.stackplanner.dcc_graph import build_graph

    episodes = []
    for role, source in (("researcher", "contract"), ("coder", "ledger")):
        scope = "branch:" + role
        call = dict(id="read", name="read_file", args={"path": source})
        prompt = dict(type="human", content="Check the second-year salary.")
        read = dict(type="ai", content="", tool_calls=[call])
        receipt = dict(type="tool", tool_call_id="read", name="read_file", source=source,
                       version="v1", content=CONTRACT)
        result = dict(type="ai", content=RESULT)
        history = [prompt, read, receipt]
        trace = [
            dict(kind="model_request", decision_id="locate", messages=[prompt]),
            dict(kind="model_response", decision_id="locate", messages=[read]),
            dict(kind="tool_result", decision_id="locate", call=call, receipts=[receipt]),
            dict(kind="model_request", decision_id="compute", messages=history),
            dict(kind="model_response", decision_id="compute", messages=[result]),
            dict(kind="scope_end", messages=[*history, result]),
        ]
        episodes.append(dict(id=role, context=("rulearena_nba", "salary"), policy=role, terminal_score=1,
                             task_text=prompt["content"], sources={source: dict(source=source, version="v1", text=CONTRACT)},
                             trace=[dict(event, role=role, scope=scope) for event in trace]))
    _, lanes, _ = extend_replay(None, episodes)
    graph = build_graph(lanes, ())
    a, b = [edge for edge in graph["edges"] if edge["decision_id"] == "compute"]
    assert a["target"] == b["target"] and a["source"] != a["target"]
    assert {a["episode_id"], b["episode_id"]} == {"researcher", "coder"}
    for edge in (a, b):
        member = graph["occurrences"][edge["target_occurrence"]]
        assert any(fact[0] == "conclusion" for fact in member["state"]["facts"])
        assert member["supports"]


def test_locators_arc_and_checked_direction_have_distinct_team_facts():
    from slime_plugins.stackplanner.dcc_environment import environment_extractor
    from slime_plugins.stackplanner.dcc_replay import Finding, Knowledge, _supported_progress

    task = "Investigate the relationship between ns:Domain and ns:Item."
    extract = environment_extractor("finauditing_finre")
    locators = Fragment("filing", "v1", 1, "\n".join(line for line in XML.splitlines() if "<link:loc " in line))
    link = Fragment("filing", "v1", 1, XML)
    def projection(parts, workspace):
        return {fact for fact, _ in _supported_progress(workspace, extract, task, parts, set())}
    concepts = projection([locators], {})
    relation = projection([link], {})
    assert {f[2] for f in concepts if f[1] == "concept"} == {"ns:Domain", "ns:Item"}
    assert concepts < relation
    result, = facts(DIRECTION, link, dataset="finauditing_finre")
    finding = Finding(result.scope, str(result.subject), {k: Knowledge(v, result.evidence) for k, v in result.fields},
                      "satisfied", result.evidence)
    verified = projection([link], {"check": finding})
    assert relation < verified and any(f[0] == "verification" for f in verified)


def test_instance_context_recovers_target_use_without_enumerating_unrelated_members():
    from slime_plugins.stackplanner.dcc_process_facts import dimension_bindings

    def recover(member):
        xml = f'<xbrldi:explicitMember dimension="ns:Axis">{member}</xbrldi:explicitMember>'
        part = Fragment("instance", "v1", 1, xml)
        (value, (ref,)), = dimension_bindings(part, {"ns:Axis", "ns:Target"})
        assert ref.quote == xml
        return value

    assert recover("ns:Target") == ("ns:Axis", "ns:Target")
    assert recover("ns:Other") == recover("ns:Another") == ("axis in instance", "ns:Axis")


def test_report_requires_a_visible_cited_pair_and_an_authored_comparison():
    from slime_plugins.stackplanner.dcc_process_facts import comparison_reports

    standard = Fragment("taxonomy", "rev", 5, "[Concept Core]\nID: ns:Revenue\n"
                        "Label: Revenue\nType: x:monetaryItemType | PeriodType: instant | Abstract: False")
    filing = Fragment("filing", "rev", 13,
                      '<x:explicitMember dimension="ns:Axis">ns:Revenue</x:explicitMember>')
    statement = ("Revenue is a monetary line item, not a member of Axis. "
                 "Filing uses Revenue as explicitMember of Axis. taxonomy:6-8 filing:13.")

    def recover(claim, materials=(standard, filing)):
        return list(comparison_reports(claim, materials, {"ns:Revenue", "ns:Axis"}, {},
                                       {("taxonomy", "rev")}))

    facts = recover(statement)
    assert {f for f, _, _ in facts} == {
        ("conclusion", ("filing member versus standard type", "ns:Axis", "ns:Revenue"), "x:monetaryItemType")}
    assert {r.line for _, refs, _ in facts for r in refs} == {6, 8, 13}
    for bad in ("Verified.", statement.replace("filing:13", "filing:14"),
                statement.replace("as explicitMember of Axis", "as explicitMember of Other"),
                "Suppose " + statement):
        assert not recover(bad)
    assert not recover(statement, [standard])
    assert not recover(statement, [filing])


def test_repeated_support_is_alternative_for_same_applied_rule():
    rule = Fragment("rules", "r2", 12, RULE)
    salary = Fragment("scenario", "s", 4, "Team East's post-trade team salary: $140")
    cap = Fragment("thresholds", "t", 1, "Second Apron Level: $112")
    copy = Fragment("appendix", "v2", 7, cap.text)
    claim = "Team East's post-trade team salary ($140) exceeds the Second Apron Level ($112), so the allowance is $45."
    recovered = facts(claim, salary, cap, copy, rule)
    assert len({fact.evidence for fact in recovered}) == 2
    assert len({(fact.subject, fact.fields) for fact in recovered}) == 1
    assert all(fact.checked for fact in recovered)


def test_nba_team_salary_threshold_verification():
    scenario = Fragment(
        "scenario.txt",
        "v1",
        1,
        "The First Apron Level for the current (2024-25) NBA Salary Cap Year is $178,132,000.\n"
        "Team A has a team salary of $185,000,000.\n"
        "Team B has a team salary of $160,000,000.\n",
    )
    valid = list(
        process_facts(
            "rulearena_nba",
            "Team A is above the First Apron Level, while Team B is below the First Apron Level.",
            {scenario},
            {},
        )
    )
    subjects = {(f.scope, f.subject, dict(f.fields)["fact:relation"]) for f in valid}
    assert ("team salary threshold check", ("Team A", "first apron level"), "above") in subjects
    assert ("team salary threshold check", ("Team B", "first apron level"), "below_or_equal") in subjects

    # Contradicted mathematical direction must not be emitted.
    wrong = list(
        process_facts(
            "rulearena_nba",
            "Team A is below the First Apron Level.",
            {scenario},
            {},
        )
    )
    assert not any(f.scope == "team salary threshold check" for f in wrong)


def test_finre_three_stage_xml_extraction_and_bare_label_rejection():
    calc_xml = (
        '<link:calculationLink xlink:type="extended" xlink:role="http://example.com/role/Income">'
        '<link:loc xlink:type="locator" xlink:href="us-gaap.xsd#us-gaap_Revenues" xlink:label="loc_Rev"/>'
        '<link:loc xlink:type="locator" xlink:href="us-gaap.xsd#us-gaap_CostOfRevenue" xlink:label="loc_Cost"/>'
        '<link:calculationArc xlink:type="arc" xlink:arcrole="http://www.xbrl.org/2003/arcrole/summation-item" '
        'xlink:from="loc_Rev" xlink:to="loc_Cost" order="1.0" weight="-1.0"/>'
        "</link:calculationLink>\n"
        '<xbrldi:explicitMember dimension="us-gaap:StatementBusinessSegmentsAxis">acme:CloudMember</xbrldi:explicitMember>'
    )
    part = Fragment("calc.txt", "v1", 1, calc_xml)
    # Bare error label without grounded concepts must remain rejected.
    assert list(process_facts("finauditing_finre", "Reversal", {part}, {})) == []

    report = (
        "loc_Rev -> href us-gaap.xsd#us-gaap_Revenues\n"
        "In calculationLink, us-gaap:Revenues to us-gaap:CostOfRevenue has weight=-1.0.\n"
        "The explicit member us-gaap:StatementBusinessSegmentsAxis uses acme:CloudMember.\n"
        "Therefore, between us-gaap:Revenues and us-gaap:CostOfRevenue this is a Reversal error."
    )
    facts = list(process_facts("finauditing_finre", report, {part}, {}))
    scopes = {f.scope for f in facts}
    assert {"finre locator", "finre calculation weight", "finre explicit member", "finre relation error"} <= scopes

