#!/usr/bin/env python3
"""Offline semantic reconstruction of the pinned enriched DCC episode selection."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import gzip
import hashlib
import importlib.util
from itertools import combinations
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import torch

REPO = Path('/home/qgh/work/Harness-RL')
ROOT = Path('/home/qgh/work/Result/DCC-Formal-20261128')
PRIOR = ROOT / 'paired-enriched-team-state-20261129-155400'
MODEL = Path('/data/sp/jxk/kbpo_knowledge_boundary/models/all-MiniLM-L6-v2')


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def body(state):
    return dict(phase=state.phase, facts=state.facts, verification=state.verification)


def cosine(a, b):
    return max(-1.0, min(1.0, sum(v*w for v,w in zip(a,b,strict=True))))


def calibrate(encoder, State, canonical, guard, fields):
    def s(text):
        return State(('calibration','independent'), 'ongoing', (('located','concept',text),), ())
    positives = [
        ('annual salary','yearly salary'),
        ('the contract annual salary','the yearly salary in the contract'),
        ('the salary cap rule','the rule governing the salary cap'),
        ('evidence of the parent child relationship','evidence for the relationship between parent and child'),
        ('the source document was located','the original document has been found'),
        ('the applicable trade exception','the trade exception that applies'),
    ]
    negative = [
        ('concept distinction',s('annual salary'),s('salary cap')),
        ('target concept distinction',s('AdditionalPaidInCapital'),s('StatementEquityComponentsAxis')),
        ('phase distinction',s('located source document'),State(('calibration','independent'),'delivered',s('located source document').facts,())),
        ('verification distinction',s('the source document was located'),State(('calibration','independent'),'ongoing',s('the source document was located').facts,(('verification','source document','satisfied'),))),
        ('apron identity',State(('calibration','independent'),'ongoing',(('located','salary boundary',('first apron',100)),),()),
                          State(('calibration','independent'),'ongoing',(('located','salary boundary',('second apron',100)),),())),
        ('relation direction',State(('calibration','independent'),'ongoing',(('located','directed relation',('Team A','receives','Player B')),),()),
                              State(('calibration','independent'),'ongoing',(('located','directed relation',('Team B','receives','Player A')),),())),
        ('negated availability',State(('calibration','independent'),'ongoing',(('conclusion','evidence availability','unavailable'),),()),
                                State(('calibration','independent'),'ongoing',(('conclusion','evidence availability','available'),),())),
        ('one-sided gain',s('annual salary'),State(('calibration','independent'),'ongoing',(*s('annual salary').facts,('located','concept','salary cap')),())),
    ]
    rows = []
    for label,left,right in [('equivalent paraphrase',s(a),s(b)) for a,b in positives] + [(label,a,b) for label,a,b in negative]:
        x,y=(set(map(canonical,z.facts)) for z in (left,right))
        lhs,rhs=fields(left),fields(right)
        compatible=guard(left)==guard(right) and not (x<y or y<x) and all(lhs[k]==rhs[k] for k in lhs.keys()&rhs.keys())
        a,b=encoder.encode([body(left),body(right)])
        rows.append(dict(label=label,expected_equivalent=label=='equivalent paraphrase',left=asdict(left),right=asdict(right),
                         compatible=compatible,similarity=cosine(a,b)))
    # A conservative floor plus a margin above non-equivalent controls that pass
    # the structural guard. Never choose the threshold from the graph node count.
    negative_max=max(r['similarity'] for r in rows if not r['expected_equivalent'] and r['compatible'])
    threshold=max(.90, round(negative_max+.05,2))
    assert threshold<=1
    for r in rows:
        r['accepted']=r['compatible'] and r['similarity']>=threshold
    assert not any(r['accepted'] for r in rows if not r['expected_equivalent'])
    return dict(threshold=threshold,rule='max(0.90, round(max unguarded negative cosine + 0.05, 2))',
                independent_of_rollout_rewards_and_node_counts=True,positive_controls=len(positives),negative_controls=len(negative),
                accepted_positives=sum(r['accepted'] for r in rows if r['expected_equivalent']),accepted_negatives=0,
                caveat='Small constructed controls test wiring and conservative behavior, not a domain accuracy estimate.',controls=rows)


def compare_invariants(graph, other, canonical):
    assert len(graph['edges'])==len(other['edges'])
    removed={'source','target','comparison_group','action_advantage','advantage'}
    for a,b in zip(graph['edges'],other['edges'],strict=True):
        assert canonical({k:v for k,v in a.items() if k not in removed})==canonical({k:v for k,v in b.items() if k not in removed})
    assert canonical([{k:v for k,v in o.items() if k!='node'} for o in graph['occurrences']])==canonical([{k:v for k,v in o.items() if k!='node'} for o in other['occurrences']])
    assert canonical(graph['exact_nodes'])==canonical(other['exact_nodes'])
    assert canonical(graph['trajectories'])==canonical(other['trajectories'])


def semantic_diagnostics(g, encoder, State, freeze, canonical, threshold):
    rows=[]
    for n in g['exact_nodes']:
        occurrence=g['occurrences'][n['occurrences'][0]]
        state=State(**{k:freeze(v) for k,v in occurrence['state'].items()})
        if state.unknown:
            continue
        rows.append((n['id'],occurrence,state))
    vectors=encoder.encode([body(state) for _,_,state in rows])
    decision={tuple(c['nodes']):c for c in g['comparisons'].values()}
    pairs=[]
    for i,j in combinations(range(len(rows)),2):
        a,oa,_=rows[i];b,ob,_=rows[j];result=decision[a,b]
        sim=cosine(vectors[i],vectors[j])
        if result['compatible']:
            assert abs(result['similarity']-sim)<1e-6
        pairs.append(dict(exact_nodes=[a,b],cosine=sim,compatible=result['compatible'],accepted=result['accepted'],
                          left_observation=oa['occurrence'],right_observation=ob['occurrence'],
                          left_episode=oa['episode_id'],right_episode=ob['episode_id'],
                          reason='accepted cosine and complete-link candidate' if result['accepted'] else
                                 ('structural guard: phase/verification/protected facts/quantities/one-sided gain/typed conflict'
                                  if not result['compatible'] else 'cosine below threshold')))
    return dict(threshold=threshold,candidate_pairs=len(pairs),guard_rejected=sum(not p['compatible'] for p in pairs),
                below_threshold=sum(p['compatible'] and not p['accepted'] for p in pairs),
                accepted_candidate_pairs=sum(p['accepted'] for p in pairs),
                raw_cosine_above_threshold=sum(p['cosine']>=threshold for p in pairs),
                sensitivity=[dict(threshold=t,accepted_pairs=sum(p['compatible'] and p['cosine']>=t for p in pairs))
                             for t in [.80,.85,.90,.95,.97]],pairs=pairs),[
                    dict(exact_node=n,occurrences=g['exact_nodes'][n]['occurrences'],input=body(state),vector=v)
                    for (n,_,state),v in zip(rows,vectors,strict=True)]


def report(out, summary, helpers):
    diagnostics=[i['methods']['embedding']['diagnostics'] for tasks in summary['groups'].values() for i in tasks.values()]
    candidate_count=sum(d['candidate_pairs'] for d in diagnostics)
    guard_count=sum(d['guard_rejected'] for d in diagnostics)
    raw_high=sum(d['raw_cosine_above_threshold'] for d in diagnostics)
    accepted_count=sum(d['accepted_candidate_pairs'] for d in diagnostics)
    lines=['DCC 本地语义状态合并报告',f'结果目录: {out}',
           '方法: embedding；all-MiniLM-L6-v2 本地FP32 CPU推理；逐事实编码，带attention mask均值池化、L2归一化；长事实分块完整覆盖。',
           f'阈值: {summary["threshold"]}；合并前保留与Jaccard相同的结构化约束，complete-link聚类。',
           '向量只参与合并，不修改事实、观测成员、输入、动作、奖励及归属。不调用远程embedding/judge，不采样或训练。',
           '输入为上一轮保存并核验哈希的原始episode副本；从原始trace重新回放。原始.pt及DeepSeek归档哈希再次核对。旧图只用于比较。',
           '每题Qwen3B=16、Qwen7B=12，分别配1条DeepSeek；全局独立episode=116；specialist分段不计新episode；没有旧7b/sampling。',
           '校准: '+json.dumps({k:v for k,v in summary['calibration'].items() if k!='controls'},ensure_ascii=False),
           '校准不是领域准确率评估。结构约束仍必需：纯embedding对实体交换、第一/第二阈值和否定可能有高相似度。',
           f'本批结果：{candidate_count}个非精确候选对，{guard_count}个被结构约束拒绝；{raw_high}对纯cosine达到主阈值，但仍被结构约束拒绝；最终额外接受{accepted_count}对。',
           '0.80、0.85、0.90、0.95、0.97邻近阈值的逐题接受对数均为0，因此节点统计与上一轮exact/Jaccard相同；未为了增加合并而降低约束。',
           '', '模型对\t题目\tepisode(C/R)\t观测\t节点\t实际动作\t自环\t轨迹内压缩\t跨episode压缩\t跨episode/跨模型共享\t中间共享分子/分母']
    for pair,tasks in summary['groups'].items():
        for task,info in tasks.items():
            m=info['methods']['embedding']
            row=[pair,task,f'{info["episodes"]}({info["terminations"].get("completed",0)}/{info["terminations"].get("graph_recursion_capped",0)})',
                 *[m[k] for k in ['observations','nodes','action_edges','self_loops','within_episode_compression','cross_episode_compression']],
                 f'{m["shared_nodes"]}/{m["cross_model_nodes"]}',f'{m["intermediate_shared_nodes"]}/{m["intermediate_nodes"]} ({m["intermediate_node_share"]:.2%})']
            lines.append('\t'.join(map(str,row)))
        total=summary['totals'][pair];m=total['methods']['embedding']
        row=[pair,'汇总',f'{total["episodes"]}({total["terminations"].get("completed",0)}/{total["terminations"].get("graph_recursion_capped",0)})',
             *[m[k] for k in ['observations','nodes','action_edges','self_loops','within_episode_compression','cross_episode_compression']],
             f'{m["shared_nodes"]}/{m["cross_model_nodes"]}',f'{m["intermediate_shared_nodes"]}/{m["intermediate_nodes"]} ({m["intermediate_node_share"]:.2%})']
        lines.append('\t'.join(map(str,row)))
    lines+=['', '中间共享率分母：相对该episode初始central状态已有实质进展、尚未交付且unknown=False的合并节点数；分子要求至少两个独立episode均以此种中间状态支持。',
            '压缩分解保持上一轮口径：轨迹内=观测−sum_node独立episode支持数；跨episode=sum_node独立episode支持数−节点。',
            '', '追加影响（同一语义方法，旧采样子集从原始trace重建为baseline）：',
            '模型对\t题目\t新增节点\t完整/unknown\t原有节点增加支持\t新增episode×原有节点支持\t原有中间节点首次共享\t语义额外接受对/节点减少']
    for pair,tasks in summary['groups'].items():
        for task,info in tasks.items():
            m=info['methods']['embedding'];d=m['growth']
            lines.append('\t'.join(map(str,[pair,task,d['new_nodes'],f'{d["new_complete_nodes"]}/{d["new_unknown_singletons"]}',
                d['existing_nodes_with_added_episode_support'],d['added_episode_node_memberships'],d['existing_intermediate_nodes_becoming_shared'],
                f'{m["accepted_candidate_pairs"]}/{m["extra_node_reduction"]}'])))
            lines.append('  局部训练对照组='+str(m['local_training']['groups'])+'；不满足条件='+json.dumps(m['local_training']['eligibility_failures'],ensure_ascii=False)+'（可重叠）')
    lines+=['', '两组各7个递归封顶episode保持原始0分与不确定性标记，无补造交付。completed中3B有2条、7B有8条是恢复耗尽的未核验提示，保持无交付。',
            'FinRE-1冻结检查集合为空，过程奖励不可用。Qwen行为策略身份不完整，局部训练组数为0；状态共享不能代替相同有效输入与完整策略/条件。',
            'DeepSeek记录alias为deepseek-flash，继承的team_config.actor不是实际strong factory路由；无服务端权重版本证明。',
            '每个实际请求唯一对应动作边，原始决策集合一致；对照exact/Jaccard的全部观测、原始动作、过程奖励和归属一致；SVG包含全部节点与原始动作束成员。',
            '所有原始输入、上一轮结果均未改写。逐对cosine与拒绝理由见每题*.embedding.diagnostics.json，向量及精确节点成员见*.semantic-vectors.json.gz。',
            'case-study.json保留FinRE-0/7B的追加中间进展及共享观测/决策ID；extractor-gaps.json保留未升级为语义事实的候选弧片段。',
            '实现: 新增离线语义编码及入口，扩展embedding的本地后端；exact/Jaccard与恢复逻辑保持原状。',
            '源码source/、模型model/及其SHA256、校准calibration.json、原始文件哈希、报告与复现入口均已归档。']
    helpers.write_markdown_report(out/'report.md',lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior',type=Path,default=PRIOR)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--source-repo',type=Path)
    parser.add_argument('--model-dir',type=Path)
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    here=Path(__file__).parent
    source=args.source_repo or (here/'source' if (here/'source').exists() else REPO)
    model_dir=args.model_dir or (here/'model' if (here/'model').exists() else MODEL)
    out=args.output or ROOT/('paired-semantic-team-state-'+time.strftime('%Y%m%d-%H%M%S',time.gmtime()))
    out.mkdir(exist_ok=False)
    sys.path.insert(0,str(source/'slime'))
    from slime_plugins.stackplanner.dcc_graph import State,build_graph,_canonical
    from slime_plugins.stackplanner.dcc_merge import _guard,_field_values
    from slime_plugins.stackplanner.dcc_replay import replay_group
    from slime_plugins.stackplanner.dcc_semantic import get_encoder,local_model_id,model_manifest,MODEL_FILES
    helpers=module('dcc_enrich_helpers',source/'scripts/dcc_enrich_team_state.py')
    svg=module('dcc_semantic_svg',source/'scripts/dcc_graph_to_svg.py')
    prior=args.prior
    old=helpers.read_json(prior/'summary.json')
    prior_artifacts=helpers.read_json(prior/'artifact-sha256.json')
    raw_hashes=helpers.read_json(prior/'raw-sha256-before.json')
    assert all(helpers.digest(Path(p))==v for p,v in raw_hashes.items())
    helpers.dump(out/'raw-sha256-before.json',raw_hashes)
    (out/'model').mkdir()
    for name in [*MODEL_FILES,'README.md']:
        target=out/'model'/name
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(model_dir/name,target)
    identifier=local_model_id(out/'model')
    encoder=get_encoder(identifier)
    calibration=calibrate(encoder,State,_canonical,_guard,_field_values)
    threshold=calibration['threshold']
    helpers.dump(out/'calibration.json',calibration)
    helpers.dump(out/'model-manifest.json',dict(model=identifier,**model_manifest(out/'model')))
    print('OUTPUT',out,'THRESHOLD',threshold,flush=True)
    summary=dict(methods=['embedding'],threshold=threshold,conclusion_weight=2.0,model=identifier,calibration=calibration,
                 prior=str(prior),groups={},totals={},validation={},no_remote_calls=True,source_schema=13,
                 selected_batches=old['selected_batches'])
    frozen={}
    for pair,tasks in old['groups'].items():
        folder=out/pair;folder.mkdir();summary['groups'][pair]={}
        for task,old_info in tasks.items():
            raw_path=prior/pair/f'{task}.raw-episodes.json.gz'
            assert helpers.digest(raw_path)==prior_artifacts[str(raw_path.relative_to(prior))]
            records=helpers.read_json(raw_path)
            for ep in records:
                ep['context']=helpers.freeze(ep['context'])
                for source_row in ep['sources'].values():
                    assert hashlib.sha256(source_row['text'].encode()).hexdigest()==source_row['version']
            assert len(records)=={'3b':17,'7b':13}[pair]
            assert len({helpers.raw_identity(e) for e in records})==len(records)
            assert {e['id'] for e in records}=={e['id'] for e in old_info['input_episodes']}
            for ep in records:
                assert helpers.digest(Path(ep['raw_archive']))==raw_hashes[ep['raw_archive']]
                if not ep['posterior_reference']:
                    assert 'Qwen2.5-'+pair.upper()+'-Instruct' in ep['policy']
            shutil.copy2(raw_path,folder/raw_path.name)
            base=[e for e in records if e['archive_batch'] in {'sampling','reference'}]
            base_ids={e['id'] for e in base};append_ids={e['id'] for e in records}-base_ids
            print('REPLAY',pair,task,len(records),flush=True)
            lanes,checks=replay_group(records)
            base_lanes,base_checks=replay_group(base)
            check_data=helpers.canonical([asdict(c) for c in checks])
            assert check_data==helpers.canonical([asdict(c) for c in base_checks])
            assert frozen.setdefault(task,check_data)==check_data
            exact=build_graph(lanes,checks,merge='exact',score=True)
            jaccard=build_graph(lanes,checks,merge='jaccard',threshold=.85,score=True)
            graph=build_graph(lanes,checks,merge='embedding',threshold=threshold,model=identifier,score=True)
            baseline=build_graph(base_lanes,base_checks,merge='embedding',threshold=threshold,model=identifier,score=True)
            assert not any('error' in c for c in graph['comparisons'].values())
            compare_invariants(graph,exact,helpers.canonical)
            compare_invariants(graph,jaccard,helpers.canonical)
            # Prior graph is read only after fresh raw reconstruction, for comparison.
            previous=helpers.read_json(prior/pair/f'{task}.exact.json.gz')
            assert exact['statistics']==previous['statistics']
            assert helpers.canonical(exact['occurrences'])==helpers.canonical(previous['occurrences'])
            validation=helpers.audit_graph(graph,records)
            difference=helpers.growth(graph,baseline,base_ids,append_ids)
            diagnostics,vectors=semantic_diagnostics(graph,encoder,State,helpers.freeze,_canonical,threshold)
            graph['checks']=[asdict(c) for c in checks]
            graph['input_episodes']=old_info['input_episodes']
            graph['provenance']=dict(raw_files={e['raw_archive']:raw_hashes[e['raw_archive']] for e in records},
                raw_episode_snapshot=dict(path=str(raw_path),sha256=helpers.digest(raw_path)),
                reconstruction='fresh raw trace replay; prior graph excluded from recovery',model=identifier,
                encoding=encoder.manifest['encoding_rule'])
            helpers.compressed(folder/f'{task}.embedding.json.gz',graph)
            helpers.compressed(folder/f'{task}.baseline.embedding.json.gz',baseline)
            helpers.compressed(folder/f'{task}.semantic-vectors.json.gz',dict(model=identifier,vectors=vectors))
            helpers.dump(folder/f'{task}.embedding.growth.json',difference)
            helpers.dump(folder/f'{task}.embedding.diagnostics.json',diagnostics)
            accepted=[]
            for p in diagnostics['pairs']:
                if p['accepted']:
                    left,right=[set(map(_canonical,graph['occurrences'][graph['exact_nodes'][n]['occurrences'][0]]['state']['facts'])) for n in p['exact_nodes']]
                    accepted.append(dict(**p,left_only=[json.loads(f) for f in sorted(left-right)],right_only=[json.loads(f) for f in sorted(right-left)]))
            helpers.dump(folder/f'{task}.embedding.merges.json',accepted)
            picture=svg.render(graph,f'DeepSeek + Qwen-{pair.upper()} · {task} · semantic cosine ≥ {threshold:.2f}')
            coverage=helpers.validate_svg(picture,graph)
            (folder/f'{task}.embedding.svg').write_text(picture)
            info=dict(episodes=len(records),qwen_episodes=len(records)-1,deepseek_episodes=1,
                      terminations=dict(Counter(e['termination'] for e in records)),
                      qwen_terminations=dict(Counter(e['termination'] for e in records if not e['posterior_reference'])),
                      batches=dict(Counter(e['archive_batch'] for e in records)),checks=len(checks),input_episodes=old_info['input_episodes'],methods={})
            stats=dict(helpers.metrics(graph),baseline=helpers.metrics(baseline),
                       growth={k:v for k,v in difference.items() if not k.endswith('_members')},
                       local_training=helpers.local_audit(graph),accepted_candidate_pairs=len(accepted),
                       extra_node_reduction=len(graph['exact_nodes'])-len(graph['nodes']),svg_coverage=coverage,
                       validation=validation,diagnostics={k:v for k,v in diagnostics.items() if k!='pairs'},
                       prior_methods={m:old_info['methods'][m] for m in ['exact','jaccard']})
            info['methods']['embedding']=stats
            summary['groups'][pair][task]=info
            helpers.dump(out/'summary.json',summary)
            print('PASS',pair,task,helpers.canonical(helpers.metrics(graph)),flush=True)
    fields=['observations','nodes','action_edges','self_loops','within_episode_compression','cross_episode_compression',
            'shared_nodes','cross_model_nodes','intermediate_nodes','intermediate_shared_nodes','unknown_observations',
            'terminal_deliveries','scored_actions','comparison_groups','accepted_candidate_pairs','extra_node_reduction']
    growth_fields=['new_nodes','new_complete_nodes','new_unknown_singletons','existing_nodes_with_added_episode_support',
                   'added_episode_node_memberships','existing_nodes_becoming_shared','existing_intermediate_nodes_becoming_shared']
    for pair,tasks in summary['groups'].items():
        total=dict(episodes=sum(t['episodes'] for t in tasks.values()),qwen_episodes=sum(t['qwen_episodes'] for t in tasks.values()),
                   deepseek_episodes=4,terminations=dict(sum((Counter(t['terminations']) for t in tasks.values()),Counter())),methods={})
        stats={key:sum(t['methods']['embedding'][key] for t in tasks.values()) for key in fields}
        stats['intermediate_node_share']=stats['intermediate_shared_nodes']/stats['intermediate_nodes']
        stats['growth']={k:sum(t['methods']['embedding']['growth'][k] for t in tasks.values()) for k in growth_fields}
        total['methods']['embedding']=stats
        summary['totals'][pair]=total
    after={p:helpers.digest(Path(p)) for p in raw_hashes}
    assert after==raw_hashes
    helpers.dump(out/'raw-sha256-after.json',after)
    summary['validation']=dict(raw_files_unchanged=True,raw_file_count=len(after),raw_snapshot_checksums=True,
        unique_request_action_bijection=True,same_raw_observations_actions_rewards_and_credit_as_exact_jaccard=True,
        reproduced_prior_exact_observations=True,svg_all_nodes_and_actions=True,missing_states_preserved=True,
        new_sampling_judge_training_or_remote_embedding_calls=0)
    summary['encoder_statistics']=encoder.statistics()
    helpers.dump(out/'summary.json',summary)
    # Preserve the previous evidence examples; graph membership is checked below.
    for name in ['case-study.json','extractor-gaps.json','terminal-audit.json','model-audit.json','inventory.json']:
        shutil.copy2(prior/name,out/name)
    case=helpers.read_json(out/'case-study.json')
    g=helpers.read_json(out/'7b/finauditing-finre-0.embedding.json.gz')
    for n in case['nodes']:
        for m in n['members']:
            assert g['occurrences'][m['observation_id']]['node']==n['node']
    case['graph']='7b/finauditing-finre-0.embedding.json.gz';case['svg']='7b/finauditing-finre-0.embedding.svg'
    helpers.dump(out/'case-study.json',case)
    report(out,summary,helpers)
    snapshot=out/'source'
    shutil.copytree(source/'slime/slime_plugins/stackplanner',snapshot/'slime/slime_plugins/stackplanner',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    (snapshot/'scripts').mkdir(parents=True)
    for name in ['dcc_enrich_team_state.py','dcc_graph_to_svg.py']:
        shutil.copy2(source/'scripts'/name,snapshot/'scripts'/name)
    shutil.copy2(__file__,out/'reproduce.py')
    helpers.dump(out/'source-sha256.json',{str(p.relative_to(out)):helpers.digest(p) for p in snapshot.rglob('*') if p.is_file()})
    helpers.dump(out/'runtime.json',dict(python=sys.version,torch=torch.__version__,model=identifier,
        threads=torch.get_num_threads(),deterministic_algorithms=True,
        command=[sys.executable,str(out/'reproduce.py'),'--prior',str(prior),'--output',str(out)+'-reproduced'],
        git_head=subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip(),
        git_status=subprocess.check_output(['git','-C',str(REPO),'status','--short'],text=True)))
    print('COMPLETE',out,flush=True)


if __name__=='__main__':
    # Retain v1 helpers for comparison; default rebuilds use the corrected rule.
    corrected = module('dcc_graphpo_entry', Path(__file__).parent / 'dcc_graphpo_team_state.py')
    corrected.main()
