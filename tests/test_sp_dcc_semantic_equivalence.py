"""Regression: equivalent evidence wording must reach the cosine comparator."""
from dataclasses import replace
import math
from types import SimpleNamespace

import pytest

from slime_plugins.stackplanner.dcc_graph import State, build_graph
from slime_plugins.stackplanner.dcc_semantic_equivalence import summarize, conflicts
from slime_plugins.stackplanner import dcc_semantic

MODEL='local-minilm-summary-v2:mock#sha256=mock'


def state(facts, verification=(), phase='ongoing'):
    return State(('nba','test'),phase,tuple(facts),tuple(verification))


def run(identity, states, branch='central', boundaries=None):
    return dict(id=identity+'/'+branch,episode_id=identity,production_episode_id=identity,policy='weak',
                terminal_score=0,role=branch,branch=branch,states=states,event_boundaries=boundaries or {},
                actions=[dict(decision_id=identity+branch+str(i),process_reward=.25,credit_events=[i],
                              request={'messages':[{'content':identity}]}) for i in range(len(states)-1)])


@pytest.fixture
def same_vectors(monkeypatch):
    calls=[]
    class Encoder:
        def encode_summaries(self,summaries):
            calls.extend(summaries)
            return [[1.,0.] for _ in summaries]
    monkeypatch.setattr(dcc_semantic,'get_encoder',lambda model:Encoder())
    return calls


def test_same_evidence_different_conclusion_wording_is_not_exact_vetoed(same_vectors):
    a=state([('conclusion','contract remuneration','annual salary')])
    b=state([('conclusion','contract remuneration','yearly pay')])
    runs=[run('a',[a,a]),run('b',[b,b])]
    # The old embedding backend vetoed this via _field_values before inference.
    exact=build_graph(runs,(),score=True)
    semantic=build_graph(runs,(),merge='embedding',model=MODEL,threshold=.92,score=True)
    assert len(exact['nodes'])==2 and len(semantic['nodes'])==1
    assert same_vectors
    assert next(iter(semantic['comparisons'].values()))['accepted']
    for x,y in zip(exact['edges'],semantic['edges'],strict=True):
        for key in ('episode_id','decision_id','process_reward','credit_events','request'):
            assert x[key]==y[key]


def test_reward_history_cannot_be_reintroduced_as_state_facts():
    with pytest.raises(ValueError,match='reward milestones are not state facts'):
        state([('check progress',('source excerpt','Annual salary is USD 100.','a'*64),('evidence','knowledge'))])


def test_different_verification_subject_wording_can_match(same_vectors):
    a=state([], [('verification','annual salary comparison','satisfied')])
    b=state([], [('verification','yearly pay comparison','satisfied')])
    g=build_graph([run('a',[a]),run('b',[b])],(),merge='embedding',model=MODEL,threshold=.92)
    assert len(g['nodes'])==1


def test_actual_progress_not_drowned_by_common_evidence(same_vectors):
    a=state([('located','concept','common evidence')])
    b=state([('located','concept','common evidence'),('delivered conclusion','salary','100 USD')])
    g=build_graph([run('a',[a]),run('b',[b])],(),merge='embedding',model=MODEL,threshold=.92)
    assert len(g['nodes'])==2
    row=next(iter(g['comparisons'].values()))
    assert row['similarity']==1 and row['semantic_coverage']==0
    assert 'unmatched_semantic_progress' in row['reasons']


def test_noncausal_requirement_in_same_branch(same_vectors):
    a=state([('conclusion','remuneration','annual salary')])
    b=state([('conclusion','remuneration','yearly pay')])
    g=build_graph([run('one',[a,b])],(),merge='embedding',model=MODEL,threshold=.92)
    assert len(g['nodes'])==2
    row=next(iter(g['comparisons'].values()))
    assert 'same_branch_ancestor' in row['reasons'] and row['causal_witness']['observations']==[0,1]


def test_cross_branch_join_uses_vector_clock_not_log_order(same_vectors):
    a=state([('conclusion','remuneration','annual salary')])
    b=state([('conclusion','remuneration','yearly pay')])
    runs=[run('same',[a],branch='researcher',boundaries={0:dict(event=3,causal_clock={'researcher':3})}),
          run('same',[b],branch='central',boundaries={0:dict(event=5,causal_clock={'researcher':3,'central':5})})]
    g=build_graph(runs,(),merge='embedding',model=MODEL,threshold=.92)
    assert len(g['nodes'])==2
    assert 'delegation_receipt_ancestor' in next(iter(g['comparisons'].values()))['reasons']
    runs[1]['event_boundaries'][0]['causal_clock']={'central':5}
    g=build_graph(runs,(),merge='embedding',model=MODEL,threshold=.92)
    assert len(g['nodes'])==1


def test_transitive_union_cannot_reintroduce_causal_pair(same_vectors):
    a=state([('conclusion','field','A')]);b=state([('conclusion','field','B')]);c=state([('conclusion','field','C')])
    g=build_graph([run('one',[a,c]),run('two',[b])],(),merge='embedding',model=MODEL,threshold=.92)
    assert len(g['nodes'])==2
    assert any('class_level_causal_or_conflict' in row['reasons'] for row in g['comparisons'].values())


def test_union_find_is_not_complete_link(monkeypatch):
    def v(degrees):return [math.cos(math.radians(degrees)),math.sin(math.radians(degrees))]
    class Encoder:
        def encode_summaries(self,texts):
            return [v(0 if 'AAA' in text else 20 if 'BBB' in text else 40) for text in texts]
    monkeypatch.setattr(dcc_semantic,'get_encoder',lambda model:Encoder())
    g=build_graph([run(name,[state([('located','concept',name)])]) for name in ['AAA','BBB','CCC']],(),
                  merge='embedding',model=MODEL,threshold=math.cos(math.radians(30)))
    assert len(g['nodes'])==1
    assert min(c['similarity'] for c in g['comparisons'].values())<g['merge_settings']['threshold']


@pytest.mark.parametrize('difference',['quantity','direction','verdict','phase','unknown'])
def test_real_distinctions_remain_separate(same_vectors,difference):
    a=state([('conclusion','salary','100 USD')]);b=a
    if difference=='quantity':b=state([('conclusion','salary','200 USD')])
    elif difference=='direction':
        a=state([('located','directed relation',('presentation','A','B'))]);b=state([('located','directed relation',('presentation','B','A'))])
    elif difference=='verdict':
        a=state([], [('verification','salary','satisfied')]);b=state([], [('verification','salary','violated')])
    elif difference=='phase':b=replace(a,phase='delivered')
    else:b=replace(a,unknown=True)
    g=build_graph([run('a',[a]),run('b',[b])],(),merge='embedding',model=MODEL,threshold=.92)
    assert len(g['nodes'])==2


def test_unknown_long_fact_error_does_not_silently_turn_into_zero_merges(monkeypatch):
    class Broken:
        def encode_summaries(self,texts):raise RuntimeError('embedding failed')
    monkeypatch.setattr(dcc_semantic,'get_encoder',lambda model:Broken())
    a=state([('located','concept','salary')])
    with pytest.raises(RuntimeError,match='embedding failed'):
        build_graph([run('a',[a])],(),merge='embedding',model=MODEL)


@pytest.mark.parametrize('left,right',[
    ('Team A salary is 100 USD','Team B salary is 100 USD'),
    ('first apron level 100 USD','second apron level 100 USD'),
    ('annual salary 100 USD','annual salary 100 EUR'),
])
def test_high_cosine_cannot_substitute_operands(same_vectors,left,right):
    a=state([('located','source field',left)])
    b=state([('located','source field',right)])
    g=build_graph([run('a',[a]),run('b',[b])],(),merge='embedding',model=MODEL,threshold=.92)
    assert len(g['nodes'])==2
    assert next(iter(g['comparisons'].values()))['semantic_coverage']<.92


def test_numeric_format_changes_are_not_new_evidence(same_vectors):
    a=state([('conclusion','salary','100 USD')]);b=state([('conclusion','salary','$100')])
    assert not conflicts(a,b)
    g=build_graph([run('a',[a]),run('b',[b])],(),merge='embedding',model=MODEL,threshold=.92)
    assert len(g['nodes'])==1
    assert summarize(state([('conclusion','salary','1.79E+8')]))==summarize(state([('conclusion','salary','179000000')]))


def test_cosine_only_merges_same_vector_across_phases(same_vectors):
    a = state([('located', 'concept', 'common evidence')])
    b = replace(a, phase='delivered')
    graph = build_graph([run('one', [a, b])], (), merge='cosine', model=MODEL, threshold=.92)
    assert len(graph['nodes']) == 1
    assert len(same_vectors) == 2
