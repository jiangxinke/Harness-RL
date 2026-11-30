#!/usr/bin/env python3
"""Offline, raw-trace-only rebuild of the explicitly selected DCC model pairs.

No sampling, remote judging, training or archive mutation. Output directories must
be new. The archived copy uses its bundled source snapshot by default.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import gzip
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
from xml.etree import ElementTree as ET

import torch

REPO = Path('/home/qgh/work/Harness-RL')
ROOT = Path('/home/qgh/work/Result/DCC-Formal-20261128')
BATCHES = ('sampling', 'append-20261129-145655-smoke-retry1', 'append-20261129-145655-bulk')
DIRECTORIES = {'3b': '3b', '7b': '7b-four-role-budgets'}
METHODS = ('exact', 'jaccard')


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def write_markdown_report(path, lines):
    """Render report paragraphs and existing TSV statistics as real Markdown."""
    output = []
    in_table = False
    for index, original in enumerate(lines):
        line = original.strip().replace('\\t', '\t')
        if index == 0:
            output.extend(['# ' + line, ''])
        elif '\t' in line:
            cells = [cell.replace('|', '\\|') for cell in line.split('\t')]
            if not in_table:
                output.extend(['', '| ' + ' | '.join(cells) + ' |',
                               '| ' + ' | '.join(['---'] * len(cells)) + ' |'])
                in_table = True
            else:
                output.append('| ' + ' | '.join(cells) + ' |')
        else:
            if in_table:
                output.append('')
            in_table = False
            if line:
                if line.endswith(('：', ':')) and len(line) < 90:
                    output.extend(['## ' + line.rstrip('：:'), ''])
                else:
                    output.extend([line, ''])
    path.write_text('\n'.join(output).rstrip() + '\n', encoding='utf-8')


def compressed(path, value):
    with gzip.open(path, 'wt', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False)


def read_json(path):
    with (gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()) as stream:
        return json.load(stream)


def freeze(value):
    return tuple(map(freeze, value)) if isinstance(value, (list, tuple)) else value


def prompt_content(prompt):
    prefix = '<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\n'
    suffix = '<|im_end|>\n<|im_start|>assistant\n'
    return (prompt.removeprefix(prefix).replace(suffix, '', 1) if prompt.startswith(prefix) else prompt).strip()


def occurrence_key(o):
    return o['episode_id'], o['branch'], o['step']


def raw_identity(e):
    return e.get('production_episode_id', e['id'])


def state_key(o):
    s = o['state']
    # Unknown observations are deliberately never merged, even if text agrees.
    return canonical([s['context'], s['phase'], sorted(s['facts'], key=canonical),
                      sorted(s['verification'], key=canonical)])


def local_audit(g):
    from slime_plugins.stackplanner.dcc_graph import _known_conditions
    reasons = Counter()
    eligible = []
    for e in g['edges']:
        if e['posterior_reference']:
            continue
        c = e.get('conditions')
        flags = {
            'policy_incomplete': not e.get('policy_complete', True),
            'local_ineligible': not e.get('local_eligible', True),
            'process_reward_unavailable': e['reward'] is None,
            'actor_or_goal_missing': not e.get('actor_lane') or not e.get('goal'),
            'conditions_unavailable': not isinstance(c, dict),
            'effective_visible_input_missing': not isinstance(c, dict) or not c.get('visible_input'),
            'pending_or_unknown': not isinstance(c, dict) or c.get('pending') is not False,
            'required_conditions_missing': not isinstance(c, dict) or not
                {'materials', 'tool_permissions', 'tool_choice', 'remaining_graph_steps'} <= c.keys(),
            'unknown_condition_value': not isinstance(c, dict) or not _known_conditions(c),
        }
        reasons.update(k for k, v in flags.items() if v)
        if not any(flags.values()):
            eligible.append(e)
    cohorts = defaultdict(set)
    for e in eligible:
        cohorts[canonical([e['source'], e['policy'], e['actor_lane'], e['goal'], e['conditions']])].add(e['production_episode_id'])
    rewards = {(e['episode_id'], e['decision_id']): e['reward'] for e in g['edges']}
    return dict(groups=len(g['comparison_groups']), eligible_actions=len(eligible),
                eligibility_failures=dict(reasons), failure_counts_overlap=True,
                eligible_single_episode_cohorts=sum(len(s) == 1 for s in cohorts.values()),
                groups_with_reward_variation=sum(len({rewards[tuple(k)] for k in c['decisions']}) > 1
                                                 for c in g['comparison_groups']),
                reward_missing=dict(Counter(r for e in g['edges'] for r in e['reward_missing'])),
                matching_required=['same source state', 'same behavior policy', 'same actor role', 'same goal',
                                   'identical effective visible input', 'identical complete conditions',
                                   'no pending calls', 'available process reward', 'at least two independent episodes'])


def growth(g, baseline, base_episodes, append_episodes):
    old = {occurrence_key(o): o for o in baseline['occurrences']}
    full = {occurrence_key(o): o for o in g['occurrences']}
    assert old.keys() <= full.keys()
    assert all(canonical(o['state']) == canonical(full[k]['state']) for k, o in old.items())
    members = defaultdict(list)
    old_members = defaultdict(list)
    for o in g['occurrences']:
        members[o['node']].append(o)
        if o['episode_id'] in base_episodes:
            old_members[o['node']].append(o)
    new_nodes, increased, started = [], [], []
    initial = {o['episode_id']: set(map(canonical, o['state']['facts'] + o['state']['verification']))
               for o in g['occurrences'] if o['role'] == 'central' and o['step'] == 0}
    def progress(o):
        s = o['state']
        return s['phase'] == 'ongoing' and not s['unknown'] and bool(
            set(map(canonical, s['facts'] + s['verification'])) - initial[o['episode_id']])
    for node, obs in members.items():
        before = {o['episode_id'] for o in old_members[node]}
        added = {o['episode_id'] for o in obs} & append_episodes
        row = dict(node=node, old_episode_support=sorted(before), added_episode_support=sorted(added),
                   observations=[o['occurrence'] for o in obs], intermediate_observations=[o['occurrence'] for o in obs if progress(o)])
        if not before:
            new_nodes.append(row)
        elif added:
            increased.append(row)
        if len(before) == 1 and added:
            started.append(row)
    return dict(new_nodes=len(new_nodes), new_complete_nodes=sum(not members[r['node']][0]['state']['unknown'] for r in new_nodes),
                new_unknown_singletons=sum(members[r['node']][0]['state']['unknown'] for r in new_nodes),
                existing_nodes_with_added_episode_support=len(increased),
                added_episode_node_memberships=sum(len(r['added_episode_support']) for r in increased),
                existing_nodes_becoming_shared=len(started),
                existing_intermediate_nodes_becoming_shared=sum(bool(r['intermediate_observations']) for r in started),
                new_node_members=new_nodes, increased_support_members=increased, newly_shared_members=started,
                baseline_nodes=len(baseline['nodes']), baseline_observations=len(baseline['occurrences']),
                baseline_node_partition_can_coalesce=(g['merge'] != 'exact'))


def metrics(g):
    members = defaultdict(list)
    for o in g['occurrences']:
        members[o['node']].append(o)
    extra = {**g['statistics'], 'self_loops': sum(e['source'] == e['target'] for e in g['edges']),
             'shared_nodes': sum(len({o['episode_id'] for o in obs}) > 1 for obs in members.values()),
             'unknown_observations': sum(o['state']['unknown'] for o in g['occurrences']),
             'terminal_deliveries': sum(e['terminal_delivery'] for e in g['edges']),
             'scored_actions': sum(e['process_reward'] is not None for e in g['edges']),
             'comparison_groups': len(g['comparison_groups'])}
    extra['intermediate_share_definition'] = ('numerator: complete ongoing nodes with substantive progress relative to the initial '
        'central observation, supported as such by >=2 independent episodes; denominator: all complete ongoing nodes with '
        'such progress. Unknown states and delivered states excluded; no weighting by repeated observations.')
    return extra


def validate_svg(picture, g):
    root = ET.fromstring(picture)
    nodes = [el for el in root.iter() if 'data-node' in el.attrib]
    assert {int(el.attrib['data-node']) for el in nodes} == {n['id'] for n in g['nodes']}
    assert len(nodes) == len(g['nodes'])
    observations = []
    for el in nodes:
        ids = json.loads(el.attrib['data-occurrences'])
        observations.extend(ids)
        assert all(g['occurrences'][i]['node'] == int(el.attrib['data-node']) for i in ids)
    assert sorted(observations) == list(range(len(g['occurrences'])))
    indices = []
    bundles = 0
    for el in root.iter():
        if 'data-edge-indices' not in el.attrib:
            continue
        bundles += 1
        ids = json.loads(el.attrib['data-edge-indices'])
        assert len(ids) == int(el.attrib['data-count'])
        for i in ids:
            e = g['edges'][i]
            assert (e['source'], e['target']) == (int(el.attrib['data-source']), int(el.attrib['data-target']))
        indices.extend(ids)
    assert sorted(indices) == list(range(len(g['edges'])))
    return dict(nodes=len(nodes), observations=len(observations), action_bundles=bundles, covered_actions=len(indices))


def audit_graph(g, records):
    episodes = {ep['id']: ep for ep in records}
    requests = {(ep['id'], ev['decision_id']): ev for ep in records for ev in ep['trace'] if ev['kind'] == 'model_request'}
    assert len(requests) == sum(ev['kind'] == 'model_request' for ep in records for ev in ep['trace'])
    decisions = {(e['episode_id'], e['decision_id']): e for e in g['edges']}
    assert len(decisions) == len(g['edges']) and requests.keys() == decisions.keys()
    for key, req in requests.items():
        edge = decisions[key]
        assert canonical(req) == canonical(edge['request'])
        assert edge['effective_input_digest']
        assert edge['source'] == g['occurrences'][edge['source_occurrence']]['node']
        assert edge['target'] == g['occurrences'][edge['target_occurrence']]['node']
        assert math.isfinite(edge['advantage'])
        assert edge['terminal_score'] == episodes[edge['episode_id']]['terminal_score']
    caps = {ep['id'] for ep in records if ep['termination'] == 'graph_recursion_capped'}
    assert not any(e['terminal_delivery'] for e in g['edges'] if e['episode_id'] in caps)
    assert not any(o['state']['phase'] == 'delivered' for o in g['occurrences'] if o['episode_id'] in caps)
    counters = Counter()
    lanes = {t['id']: t for t in g['trajectories']}
    for lane in g['trajectories']:
        ep = episodes[lane['episode_id']]
        raw = ep['trace']
        orders = {ev['decision_id']: i for i, ev in enumerate(raw) if ev['kind'] == 'model_request'}
        for event in lane['causal_events']:
            assert event['order'] < len(raw)
            if event['kind'] == 'handoff':
                counters['handoffs'] += 1
                if event['missing']:
                    counters['unresolved_handoffs'] += 1
                assert event['order'] == orders[event['decision_id']]
                owner = decisions.get((ep['id'], event['owner']))
                if owner:
                    counters['owned_handoffs'] += 1
                    matching = [r for r in owner['deliveries'] if r['tool_call_id'] == event['call_id']
                                and r['visible_at_decision_id'] == event['decision_id']]
                    assert matching, (ep['id'], event)
                    assert all(orders[r['visible_at_decision_id']] >= owner['decision_order'] for r in matching)
                    if owner['decision_id'] != event['decision_id']:
                        counters['handoffs_to_later_decision'] += 1
            for support in event.get('delivered_supports', ()):
                counters['certified_delivered_supports'] += 1
                assert event['kind'] == 'handoff'
                assert event['causal_clock'].get(support['contributor'], -1) >= support['origin_event']
                assert support['visible_at'] == event['decision_id']
        # Private sibling progress may be in the global team state, but cannot
        # enter an actor's model input or its local comparison conditions.
        for e in g['edges']:
            if e['rollout'] != lane['id']:
                continue
            for delivery in e['deliveries']:
                target = decisions[ep['id'], delivery['visible_at_decision_id']]
                assert target['decision_order'] > e['decision_order']
                assert target['actor_lane'] == delivery['recipient_role']
                counters['first_deliveries'] += 1
            counters['delayed_receipts'] += len(e['delayed_receipts'])
            if e.get('conditions'):
                assert e['conditions'].get('visible_input')
    return dict(unique_request_action_bijection=True, capped_without_synthetic_delivery=True,
                exact_effective_requests_preserved=True, causal_receipt_audit=dict(counters),
                branch_information_rule='team state is a global union at real event boundaries; actor inputs remain raw role-private requests')


def accepted_merges(g):
    rows = []
    for key, c in g['comparisons'].items():
        if not c['accepted']:
            continue
        a, b = c['nodes']
        left = g['occurrences'][g['exact_nodes'][a]['occurrences'][0]]
        right = g['occurrences'][g['exact_nodes'][b]['occurrences'][0]]
        x, y = (set(map(canonical, o['state']['facts'])) for o in (left, right))
        rows.append(dict(key=key, **c, left_occurrence=left['occurrence'], right_occurrence=right['occurrence'],
                         left_only=[json.loads(v) for v in sorted(x-y)], right_only=[json.loads(v) for v in sorted(y-x)],
                         same_final_cluster=left['node'] == right['node'],
                         basis='weighted fact Jaccard >=0.85, conclusion weight=2; same phase/verification, protected facts, quantities and typed fields; neither fact set a strict subset; complete-link'))
    return dict(accepted_candidate_pairs=len(rows), extra_node_reduction=len(g['exact_nodes'])-len(g['nodes']), pairs=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--source-repo', type=Path)
    args = parser.parse_args()
    root = args.root
    out = args.output or root / ('paired-enriched-team-state-' + time.strftime('%Y%m%d-%H%M%S', time.gmtime()))
    out.mkdir(parents=False, exist_ok=False)
    bundled = Path(__file__).parent / 'source'
    source = args.source_repo or (bundled if bundled.exists() else REPO)
    sys.path.insert(0, str(source / 'slime'))
    from slime_plugins.stackplanner.dcc_graph import FOREST_SCHEMA, build_graph
    from slime_plugins.stackplanner.dcc_replay import replay_group
    spec = importlib.util.spec_from_file_location('dcc_svg', source / 'scripts/dcc_graph_to_svg.py')
    svg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(svg)
    print('OUTPUT', out, flush=True)
    files = sorted({p for d in DIRECTORIES.values() for b in BATCHES
                    for p in (root / d / b / 'rollouts/rollout_data').glob('*.pt')}
                   | set((root / 'deepseek-resampled').glob('*.json.gz'))
                   | {root / 'additional-sampling-20261129-145655/collection-summary.json'})
    before = {str(p): digest(p) for p in files}
    dump(out / 'raw-sha256-before.json', before)
    collection = read_json(root / 'additional-sampling-20261129-145655/collection-summary.json')
    inventory = dict(files=[], duplicates=[], exclusions=[], identity='production_episode_id, falling back to id',
                     excluded_batches=['7b/sampling', 'all batches other than the three explicitly selected per model'],
                     evidence_input='raw dcc_episode.trace + recorded task/prompt/sources/termination only; never saved graph metadata')
    groups = {pair: defaultdict(list) for pair in DIRECTORIES}
    seen = {}
    for pair, directory in DIRECTORIES.items():
        appended = set()
        for batch in BATCHES:
            for path in sorted((root / directory / batch / 'rollouts/rollout_data').glob('*.pt')):
                rows = torch.load(path, map_location='cpu', weights_only=True)['samples']
                segments, count = 0, 0
                for row in rows:
                    ep = row.get('metadata', {}).get('dcc_episode')
                    if ep is None:
                        segments += 1
                        continue
                    identity = raw_identity(ep)
                    if identity in seen:
                        assert canonical(seen[identity]['episode']) == canonical(ep), identity
                        inventory['duplicates'].append(dict(episode=identity, source=str(path)))
                        continue
                    seen[identity] = dict(episode=ep, source=str(path), pair=pair, batch=batch)
                    assert 'Qwen2.5-' + pair.upper() + '-Instruct' in ep['policy'], (pair, ep['policy'])
                    assert ep['termination'] in {'completed', 'graph_recursion_capped'}
                    score = ep['terminal_score']
                    assert type(score) in (int, float) and math.isfinite(score) and 0 <= score <= 1
                    assert any(e['kind'] == 'model_request' for e in ep['trace'])
                    assert any(e['kind'] == 'model_response' for e in ep['trace'])
                    if ep['termination'] == 'graph_recursion_capped':
                        assert not ep.get('final_answer', '').strip()
                    if batch != 'sampling':
                        appended.add(identity)
                    groups[pair][ep['context'][1]].append(dict(ep, raw_archive=str(path), archive_run=directory, archive_batch=batch))
                    count += 1
                inventory['files'].append(dict(path=str(path), pair=pair, batch=batch, rows=len(rows),
                                               independent_manifests=count, specialist_segments=segments, sha256=before[str(path)]))
                print('LOAD', pair, batch, path.name, count, 'episodes', segments, 'segments', flush=True)
        assert appended == set(collection['models'][pair]['episode_ids'])
        for entry in collection['models'][pair]['files']:
            path = root / Path(entry['path']).relative_to('/data/pkuiti/qgh/Result/DCC-Formal-20261128')
            assert before[str(path)] == entry['sha256']
    references = {}
    for path in sorted((root / 'deepseek-resampled').glob('*.json.gz')):
        ep = read_json(path)
        assert ep['posterior_reference'] is True
        references[ep['context'][1]] = dict(ep, raw_archive=str(path), archive_run='deepseek-resampled', archive_batch='reference')
    assert len(references) == 4
    dump(out / 'inventory.json', inventory)
    summary = dict(methods=METHODS, threshold=0.85, conclusion_weight=2.0, source_schema=FOREST_SCHEMA,
                   selected_batches={p: [f'{d}/{b}' for b in BATCHES] for p, d in DIRECTORIES.items()},
                   groups={}, validation={}, no_remote_calls=True,
                   metric_notes=['Task graphs are disjoint: aggregate node and compression counts are sums.',
                                 'Each pair reuses the same four DeepSeek episodes; do not add pair episode totals as distinct global episodes.',
                                 'Intermediate denominator follows current complete-state substantive-progress definition.',
                                 'Jaccard accepted pair count differs from complete-link node reduction.'])
    checks_by_task = {}
    for pair, tasks in groups.items():
        summary['groups'][pair] = {}
        folder = out / pair
        folder.mkdir()
        for task, weak in sorted(tasks.items()):
            assert len(weak) == {'3b': 16, '7b': 12}[pair], (pair, task, len(weak))
            assert Counter(e['archive_batch'] for e in weak) == Counter({'sampling': {'3b': 8, '7b': 4}[pair], BATCHES[1]: 1, BATCHES[2]: 7})
            ref = references[task]
            for ep in weak:
                assert freeze(ep['context'][:2]) == freeze(ref['context'][:2])
                assert freeze(ep['context'][4:]) == freeze(ref['context'][4:])
                assert ep['task_text'].strip() == ref['task_text'].strip()
                assert prompt_content(ep['prompt']) == prompt_content(ref['prompt'])
            context = (ref['context'][0], task, hashlib.sha256(ref['task_text'].strip().encode()).hexdigest(), *freeze(ref['context'][4:]))
            records = [dict(ep, context=context, archive_context=ep['context']) for ep in [ref, *weak]]
            base = [e for e in records if e['archive_batch'] in {'reference', 'sampling'}]
            base_ids = {e['id'] for e in base}
            append_ids = {e['id'] for e in records} - base_ids
            assert not base_ids & append_ids
            assert len({raw_identity(e) for e in records}) == len(records)
            compressed(folder / f'{task}.raw-episodes.json.gz', records)
            print('REPLAY', pair, task, len(records), flush=True)
            lanes, checks = replay_group(records)
            base_lanes, base_checks = replay_group(base)
            assert canonical([asdict(c) for c in checks]) == canonical([asdict(c) for c in base_checks])
            check_value = canonical([asdict(c) for c in checks])
            assert checks_by_task.setdefault(task, check_value) == check_value
            episode_info = [dict(id=e['id'], production_episode_id=raw_identity(e), archive=e['raw_archive'], batch=e['archive_batch'],
                                 model=e.get('model', e['policy']), policy=e['policy'], termination=e['termination'],
                                 terminal_score=e['terminal_score'], original_context=e['archive_context']) for e in records]
            info = dict(episodes=len(records), qwen_episodes=len(weak), deepseek_episodes=1,
                        terminations=dict(Counter(e['termination'] for e in records)),
                        qwen_terminations=dict(Counter(e['termination'] for e in weak)),
                        batches=dict(Counter(e['archive_batch'] for e in records)), checks=len(checks),
                        input_episodes=episode_info, methods={})
            old_summary = read_json(root / 'paired-latest-team-state-20261129-142931/summary.json')['groups'][pair][task]
            invariant = None
            for method in METHODS:
                baseline = build_graph(base_lanes, base_checks, merge=method, threshold=0.85, conclusion_weight=2.0, score=True)
                g = build_graph(lanes, checks, merge=method, threshold=0.85, conclusion_weight=2.0, score=True)
                g['checks'] = [asdict(c) for c in checks]
                g['input_episodes'] = episode_info
                g['provenance'] = dict(raw_files={e['raw_archive']: before[e['raw_archive']] for e in records},
                                       reconstruction='fresh replay from raw traces, no previous graph input',
                                       context_normalization='identical task text, unwrapped prompt, versioned materials/rules')
                validations = audit_graph(g, records)
                # Exclude only graph partition IDs and partition-dependent local training scores.
                excluded = {'source', 'target', 'comparison_group', 'action_advantage', 'advantage'}
                edge_invariant = canonical([{k: v for k, v in e.items() if k not in excluded} for e in g['edges']])
                observation_invariant = canonical([{k: v for k, v in o.items() if k != 'node'} for o in g['occurrences']])
                value = edge_invariant, observation_invariant, canonical([(t['team_events'], t['causal_events']) for t in g['trajectories']])
                if invariant is None:
                    invariant = value
                else:
                    assert invariant == value
                expected_models = {e['model'] for e in g['edges']}
                assert len(expected_models) == 2, expected_models
                assert any('Qwen2.5-' + pair.upper() in m for m in expected_models)
                difference = growth(g, baseline, base_ids, append_ids)
                merge_info = accepted_merges(g)
                compressed(folder / f'{task}.{method}.json.gz', g)
                compressed(folder / f'{task}.baseline.{method}.json.gz', baseline)
                picture = svg.render(g, f'DeepSeek + Qwen-{pair.upper()} · {task}')
                coverage = validate_svg(picture, g)
                (folder / f'{task}.{method}.svg').write_text(picture)
                dump(folder / f'{task}.{method}.growth.json', difference)
                dump(folder / f'{task}.{method}.merges.json', merge_info)
                info['methods'][method] = dict(metrics(g), growth={k: v for k, v in difference.items() if not k.endswith('_members')},
                                               baseline=metrics(baseline), prior_published_statistics=old_summary['methods'][method],
                                               local_training=local_audit(g), accepted_candidate_pairs=merge_info['accepted_candidate_pairs'],
                                               extra_node_reduction=merge_info['extra_node_reduction'], svg_coverage=coverage,
                                               validation=validations, models=sorted(expected_models))
                print('PASS', pair, task, method, canonical(metrics(g)), flush=True)
            summary['groups'][pair][task] = info
            dump(out / 'summary.json', summary)
    summary['totals'] = {}
    fields = ['observations', 'nodes', 'action_edges', 'self_loops', 'within_episode_compression', 'cross_episode_compression',
              'shared_nodes', 'cross_model_nodes', 'intermediate_nodes', 'intermediate_shared_nodes', 'unknown_observations',
              'terminal_deliveries', 'scored_actions', 'comparison_groups', 'accepted_candidate_pairs', 'extra_node_reduction']
    for pair, tasks in summary['groups'].items():
        counts = Counter()
        for info in tasks.values():
            counts.update(info['terminations'])
        total = dict(episodes=sum(i['episodes'] for i in tasks.values()), qwen_episodes=sum(i['qwen_episodes'] for i in tasks.values()),
                     deepseek_episodes=4, terminations=dict(counts), methods={})
        for method in METHODS:
            stats = {k: sum(i['methods'][method][k] for i in tasks.values()) for k in fields}
            stats['intermediate_node_share'] = stats['intermediate_shared_nodes'] / stats['intermediate_nodes'] if stats['intermediate_nodes'] else None
            growth_fields = ['new_nodes', 'new_complete_nodes', 'new_unknown_singletons', 'existing_nodes_with_added_episode_support',
                             'added_episode_node_memberships', 'existing_nodes_becoming_shared', 'existing_intermediate_nodes_becoming_shared']
            stats['growth'] = {k: sum(i['methods'][method]['growth'][k] for i in tasks.values()) for k in growth_fields}
            total['methods'][method] = stats
        summary['totals'][pair] = total
    after = {str(p): digest(p) for p in files}
    assert before == after
    dump(out / 'raw-sha256-after.json', after)
    summary['validation'] = dict(raw_files_unchanged=True, raw_file_count=len(files), duplicate_episode_count=len(inventory['duplicates']),
                                 request_decision_bijection=True, same_observations_actions_rewards_and_credit_between_methods=True,
                                 baseline_states_identical_when_replayed_in_full_group=True, frozen_checks_same_across_pairs=True,
                                 exact_model_and_material_checks=True, svg_node_and_action_coverage=True,
                                 old_7b_sampling_excluded=True, remote_judge_sampling_training_calls=0)
    dump(out / 'summary.json', summary)
    # Capture source sufficient to rerun without depending on the modified worktree.
    snapshot = out / 'source'
    shutil.copytree(source / 'slime/slime_plugins/stackplanner', snapshot / 'slime/slime_plugins/stackplanner',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (snapshot / 'scripts').mkdir(parents=True)
    shutil.copy2(source / 'scripts/dcc_graph_to_svg.py', snapshot / 'scripts/dcc_graph_to_svg.py')
    shutil.copy2(source / 'scripts/dcc_team_state_audit.py', snapshot / 'scripts/dcc_team_state_audit.py')
    shutil.copy2(source / 'scripts/dcc_enrich_team_state.py', snapshot / 'scripts/dcc_enrich_team_state.py')
    shutil.copy2(__file__, out / 'reproduce.py')
    dump(out / 'source-sha256.json', {str(p.relative_to(out)): digest(p) for p in snapshot.rglob('*') if p.is_file()})
    dump(out / 'runtime.json', dict(python=sys.version, torch=torch.__version__, source=str(source),
                                  command=[sys.executable, str(out / 'reproduce.py'), '--output', str(out) + '-reproduced'],
                                  git_head=subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip(),
                                  git_status=subprocess.check_output(['git', '-C', str(REPO), 'status', '--short'], text=True)))
    report_spec = importlib.util.spec_from_file_location('dcc_team_report', snapshot / 'scripts/dcc_team_state_audit.py')
    report = importlib.util.module_from_spec(report_spec)
    report_spec.loader.exec_module(report)
    report.audit(out)
    print('COMPLETE', out, flush=True)


legacy_main=main


def main():
    path=Path(__file__).parent/'dcc_current_team_state.py'
    if not path.exists():path=Path(__file__).parent/'source/scripts/dcc_current_team_state.py'
    spec=importlib.util.spec_from_file_location('dcc_current_entry',path)
    current=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(current)
    current.main()


if __name__ == '__main__':main()
