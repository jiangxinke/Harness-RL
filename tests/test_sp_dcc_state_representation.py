"""Semantic information is independent of acquisition/credit bookkeeping."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from slime_plugins.stackplanner.dcc_forest import _team_observations
from slime_plugins.stackplanner.dcc_graph import FOREST_SCHEMA, State, build_graph
from slime_plugins.stackplanner.dcc_replay import Evidence, ReplayHistory, replay_group


def project(*, stages=(), supports=None, phase='ongoing', unknown=False, check_id='check-a'):
    ref=Evidence('document','v1',1,0,'Annual salary: 100 USD')
    fact=('conclusion','annual salary','100 USD')
    lane=dict(id='ep/central',episode_id='ep',production_episode_id='ep',role='central',branch='central',
        policy='v1',posterior_reference=False,terminal_score=0.,actions=[],
        states=[State(('nba','task'),phase,(),(),unknown)])
    event=dict(kind='observation',decision_id='d',branch=0,order=7,position=0,
               material_updates={},supports=[(fact,(ref,))] if supports is None else supports)
    weights={check_id:(.1,)*6}
    changes=[(0,event,{0:0},(check_id,stage),set(),{0},{'central':(0,)}) for stage in stages]
    _team_observations([lane],[(0,event,{0:0})],{'d':{'terminal_delivery':False}},changes,[],weights,True)
    return lane


def test_same_current_information_merges_despite_different_milestones_and_ids():
    a=project(stages=(0,),check_id='first-check')
    b=project(stages=(0,1,2,5),check_id='different-check')
    assert a['states']==b['states']
    assert a['event_boundaries']!=b['event_boundaries']
    b.update(id='other/central',episode_id='other',production_episode_id='other')
    g=build_graph([a,b],())
    assert len(g['nodes'])==1
    assert g['occurrences'][0]['boundary']!=g['occurrences'][1]['boundary']
    assert g['statistics']['cross_episode_compression']==1
    assert all(f[0]!='check progress' for o in g['occurrences'] for f in o['state']['facts'])


def test_proof_paths_do_not_change_state_but_remain_traceable():
    fact=('conclusion','annual salary','100 USD')
    a=project(supports=[(fact,(Evidence('document','v1',1,0,'Annual salary: 100 USD'),))])
    b=project(supports=[(fact,(Evidence('document','v1',8,5,'Annual salary: 100 USD'),))])
    assert a['states']==b['states']
    assert a['observation_supports']!=b['observation_supports']


def test_genuine_knowledge_verification_delivery_and_unknown_remain_distinct():
    basic=project()['states'][0]
    different=project(supports=[(('conclusion','annual salary','200 USD'),
        (Evidence('document','v1',2,0,'Annual salary: 200 USD'),))])['states'][0]
    verified=project(supports=[(('conclusion','annual salary','100 USD'),
        (Evidence('document','v1',1,0,'Annual salary: 100 USD'),)),
        (('verification','annual salary','satisfied'),(Evidence('document','v1',1,0,'Annual salary: 100 USD'),))])['states'][0]
    assert len({basic,different,verified,replace(basic,phase='delivered'),replace(basic,unknown=True)})==5


def test_state_does_not_depend_on_frozen_reward_check_inventory():
    from test_sp_dcc_replay import _delegation_episode, _researcher_trace, _turn
    child=_researcher_trace()
    child[3:3]=_turn(child[0]['scope'],'explain',child[-1]['messages'],
        dict(type='ai',content='"The complete clause stays inside the specialist trace."'))
    reference=_delegation_episode(specialist_trace=child)
    ordinary=dict(reference,posterior_reference=False,policy='weak')
    strong_lanes,checks=replay_group([reference])
    weak_lanes,no_checks=replay_group([ordinary])
    assert checks and not no_checks
    assert [lane['states'] for lane in strong_lanes]==[lane['states'] for lane in weak_lanes]
    assert any(lane.get('team_events') for lane in strong_lanes)
    assert not any(lane.get('team_events') for lane in weak_lanes)


def test_previous_graph_and_history_schema_cannot_mix_representations():
    assert FOREST_SCHEMA==14
    with pytest.raises(ValueError,match='raw rollout'):
        ReplayHistory.from_checkpoint(dict(state_schema=13,graph_scope='team'))
    with pytest.raises(ValueError,match='raw rollout'):
        build_graph([],(),previous=dict(schema=13,score=False))


def test_nba_true_and_false_claims_do_not_collapse_in_exact_or_semantic_merge():
    from slime_plugins.stackplanner.dcc_environment import submitted_claim_signature
    from slime_plugins.stackplanner.dcc_semantic_equivalence import conflicts

    claim_true = submitted_claim_signature(
        "rulearena_nba",
        ("Answer: True. Illegal Operation: B. Problematic Team: Team A.",),
    )
    claim_false = submitted_claim_signature(
        "rulearena_nba",
        ("Answer: False.",),
    )
    assert claim_true == ("nba verdict", (True, "B", "Team A"))
    assert claim_false == ("nba verdict", (False, None, None))

    s_true = State(("rulearena_nba", "task"), "delivered", (("claim", *claim_true),), (), False)
    s_false = State(("rulearena_nba", "task"), "delivered", (("claim", *claim_false),), (), False)
    assert s_true != s_false
    assert "explicit_claim_conflict" in conflicts(s_true, s_false)

