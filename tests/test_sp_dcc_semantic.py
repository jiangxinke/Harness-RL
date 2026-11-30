"""Semantic similarity may collapse paraphrases, never progress or causal records."""
from dataclasses import replace
import math

import pytest

from slime_plugins.stackplanner.dcc_graph import State, build_graph
from slime_plugins.stackplanner import dcc_semantic


def state(name, **kwargs):
    return State(('nba', 'task'), 'ongoing', (('located', 'concept', name),), (), **kwargs)


def run(identity, states):
    return dict(id=identity, episode_id=identity, policy='weak', terminal_score=0,
                states=states, actions=[dict(decision_id=f'{identity}-{i}', process_reward=.25,
                    credit_events=[i], request={'messages': [{'type': 'human', 'content': identity}]})
                    for i in range(len(states)-1)])


def mock_encoder(monkeypatch, vectors):
    import json
    class Encoder:
        def encode(self, bodies, weight):
            return [vectors[json.loads(body)['facts'][0][2]] for body in bodies]
    monkeypatch.setattr(dcc_semantic, 'get_encoder', lambda model: Encoder())


def test_offline_semantic_merges_paraphrases_without_changing_actions(monkeypatch):
    mock_encoder(monkeypatch, {'annual salary': [1, 0], 'yearly salary': [1, 0]})
    runs = [run('a', [state('annual salary'), state('annual salary')]),
            run('b', [state('yearly salary'), state('yearly salary')])]
    exact = build_graph(runs, (), score=True)
    semantic = build_graph(runs, (), merge='embedding', threshold=.9, model='local-minilm-v1:mock', score=True)
    assert len(exact['nodes']) == 2 and len(semantic['nodes']) == 1
    for a, b in zip(exact['edges'], semantic['edges'], strict=True):
        for key in ('episode_id', 'decision_id', 'request', 'process_reward', 'credit_events'):
            assert a[key] == b[key]
    assert next(iter(semantic['comparisons'].values()))['accepted']


@pytest.mark.parametrize('different', ['phase', 'verification', 'subset', 'direction', 'quantity', 'unknown'])
def test_similarity_one_cannot_erase_hard_distinctions(monkeypatch, different):
    left = state('annual salary')
    right = state('yearly salary')
    if different == 'phase':
        right = replace(right, phase='delivered')
    elif different == 'verification':
        right = replace(right, verification=(('verification', 'salary', 'satisfied'),))
    elif different == 'subset':
        right = replace(left, facts=left.facts + right.facts)
    elif different == 'direction':
        left = replace(left, facts=(('located', 'directed relation', ('A', 'B')),))
        right = replace(right, facts=(('located', 'directed relation', ('B', 'A')),))
    elif different == 'quantity':
        left = replace(left, facts=(('conclusion', 'salary', '100 USD'),))
        right = replace(right, facts=(('conclusion', 'salary', '200 USD'),))
    else:
        right = replace(right, unknown=True)
    class Encoder:
        def encode(self, bodies, weight):
            return [[1, 0] for _ in bodies]
    monkeypatch.setattr(dcc_semantic, 'get_encoder', lambda model: Encoder())
    graph = build_graph([run('a', [left]), run('b', [right])], (), merge='embedding',
                        model='local-minilm-v1:mock', threshold=0)
    assert len(graph['nodes']) == 2
    assert not any(c['accepted'] for c in graph['comparisons'].values())


def test_complete_link_rejects_semantic_similarity_chaining(monkeypatch):
    vectors = {name: [math.cos(math.radians(deg)), math.sin(math.radians(deg))]
               for name, deg in [('A', 0), ('B', 20), ('C', 40)]}
    mock_encoder(monkeypatch, vectors)
    graph = build_graph([run(name, [state(name)]) for name in vectors], (), merge='embedding',
                        model='local-minilm-v1:mock', threshold=math.cos(math.radians(30)))
    assert len(graph['nodes']) == 2
    assert sum(c['accepted'] for c in graph['comparisons'].values()) == 2


def test_model_fingerprint_is_checked_before_loading(monkeypatch):
    monkeypatch.setattr(dcc_semantic, 'model_manifest', lambda path: {'sha256': 'actual'})
    with pytest.raises(ValueError, match='fingerprint mismatch'):
        dcc_semantic.LocalStateEncoder('local-minilm-v1:/unused#sha256=expected')


def test_long_fact_suffix_is_encoded_without_truncation():
    import torch
    from types import SimpleNamespace
    observed_tokens = []
    class Tokenizer:
        cls_token_id = 1001
        sep_token_id = 1002
        def __call__(self, text, **kwargs):
            return {'input_ids': list(range(len(text.split())))}
        def pad(self, chunks, **kwargs):
            width = max(len(c['input_ids']) for c in chunks)
            return {key: torch.tensor([c[key] + [0]*(width-len(c[key])) for c in chunks])
                    for key in ('input_ids', 'attention_mask')}
    class Model:
        def __call__(self, input_ids, attention_mask):
            assert input_ids.shape[1] <= 256
            observed_tokens.extend(v for v in input_ids[attention_mask.bool()].tolist() if v < 1000)
            return SimpleNamespace(last_hidden_state=input_ids.float().unsqueeze(-1).expand(-1,-1,384))
    encoder = object.__new__(dcc_semantic.LocalStateEncoder)
    encoder.torch, encoder.tokenizer, encoder.model = torch, Tokenizer(), Model()
    encoder.fact_vectors, encoder.state_vectors, encoder.token_lengths, encoder.chunk_counts = {}, {}, {}, {}
    text = ' '.join(['word']*600)
    encoder._encode_facts([text])
    assert encoder.token_lengths[text] == 600
    assert encoder.chunk_counts[text] == 3
    assert sorted(observed_tokens) == list(range(600))
    assert encoder.statistics()['dropped_tokens'] == 0
