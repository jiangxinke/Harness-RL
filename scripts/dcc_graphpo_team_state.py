#!/usr/bin/env python3
"""Rebuild DCC virtual semantic classes following GraphPO's summary/cosine design.

This offline adaptation uses grounded S_team summaries and MiniLM instead of
new policy-LLM summaries and SFR. No generation, judge, training or archive edits.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, replace
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import torch

REPO=Path('/data/pkuiti/qgh/Harness-RL')
ROOT=Path('/data/pkuiti/qgh/Result/DCC-Formal-20261128')
PRIOR=ROOT/'paired-enriched-team-state-20261129-155400'
PREVIOUS=ROOT/'paired-semantic-team-state-20261129-161806'
MODEL=PREVIOUS/'model'


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    result=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def controls(model,helpers,State):
    from slime_plugins.stackplanner.dcc_semantic_equivalence import partition
    from slime_plugins.stackplanner.dcc_merge import _guard, _field_values
    def state(facts,verification=(),phase='ongoing'):
        return State(('controlled','same-evidence'),phase,tuple(facts),tuple(verification))
    a=state([('conclusion','contract remuneration','annual salary is 100 USD')])
    b=state([('conclusion','contract remuneration','yearly salary is 100 USD')])
    cases=[('same anchored evidence, paraphrased findings and check labels',a,b,True),
        ('same current grounded information',a,a,True),
        ('same field value paraphrased',state([('conclusion',('source field','salary'),'the yearly salary in the contract')]),
            state([('conclusion',('source field','salary'),'the contract annual salary')]),True),
        ('different team',state([('located','source field','Team A salary is 100 USD')]),
            state([('located','source field','Team B salary is 100 USD')]),False),
        ('different apron',state([('located','salary boundary',('first apron',100))]),
            state([('located','salary boundary',('second apron',100))]),False),
        ('numeric conflict',state([('conclusion','salary','100 USD')]),state([('conclusion','salary','200 USD')]),False),
        ('direction reversed',state([('located','directed relation',('presentation','A','B'))]),
            state([('located','directed relation',('presentation','B','A'))]),False),
        ('new grounded conclusion not just reward bookkeeping',state([('located','concept','annual salary')]),
            state([('located','concept','annual salary'),('conclusion','contract remuneration','100 USD')]),False),
        ('new delivery not just new wording',a,replace(a,phase='delivered'),False),
        ('verification conflict',state([], [('verification','salary','satisfied')]),state([], [('verification','salary','violated')]),False),
    ]
    rows=[]
    for name,left,right,expected in cases:
        classes,comparisons,meta=partition(2,{0:left,1:right},.92,model,{}, {})
        row=next(iter(comparisons.values()))
        actual=len(classes)==1
        assert actual==expected,(name,row)
        lv,rv=_field_values(left),_field_values(right)
        x,y=(set(map(helpers.canonical,s.facts)) for s in (left,right))
        legacy_compatible=(_guard(left)==_guard(right) and not(x<y or y<x)
                           and all(lv[k]==rv[k] for k in lv.keys()&rv.keys()))
        rows.append(dict(name=name,synthetic_control=True,not_an_episode=True,
            left=asdict(left),right=asdict(right),expected_equivalent=expected,actual_equivalent=actual,
            cosine=row['similarity'],bidirectional_coverage=row['semantic_coverage'],reasons=row['reasons'],
            legacy_v1_exact_prefilter_compatible=legacy_compatible))
    return dict(threshold=.92,source='GraphPO §5.1 reference operating point, checked on local regression controls',
        threshold_is_not_transferable_accuracy_guarantee=True,controls=rows,passed=len(rows),
        positives=sum(r['expected_equivalent'] for r in rows),negative_acceptances=0)


def write_report(out,summary,helpers=None):
    lines=['DCC GraphPO-inspired 语义状态等价修正报告',f'结果目录: {out}',
        'GraphPO来源: https://arxiv.org/html/2606.18954v1 ，§4.2/§5.1/Appendix G。论文未提供可核验的官方源码入口；这里按论文算法实现，不声称复刻官方代码。',
        '发现的问题：v1在embedding前要求_guard/_field_values及check progress逐字匹配；普通同义field值和检查标签/ID差异会被精确否决。',
        'v1编码是独立事实向量的均值；大段相同背景会稀释局部差异，旧测试仅覆盖抽象词对，未覆盖真实结论字段与检查身份。',
        'v2：先从原始trace恢复累计S_team，再构造完整状态摘要；内部check哈希仅保留在原始成员，不作为语义内容。对完整摘要联合编码，cosine≥0.92生成非因果候选，Union-Find构造虚拟等价类，成员保留原始上下文。',
        'DCC扩展：按进展阶段进行双向语义断言覆盖，允许同义与多对一冗余表达，不要求断言/字段/检查ID逐字相同；阻止大段共同证据掩盖新知识/核验/送达。稳定数值/单位、Team/Player身份、ordinal及明确方向冲突仍区分。',
        '类级检查阻止传递合并重新连接祖先与后代。原有exact分区及其自环保留；本离线商图不声称完全成为论文的DAG，也不做suffix奖励池化或训练。',
        '与论文差异：使用已从原始trace接地恢复的确定性S_team摘要及本地MiniLM，而非新增policy-LLM摘要与SFR。阈值0.92是参考工作点，控制样例通过不等于领域准确率保证。',
        '', '模型对\t题目\tepisode(completed/capped)\t观测\t节点\t动作\t自环\t轨迹内压缩\t跨episode压缩\t跨episode/跨模型共享\t中间共享分子/分母\t额外接受对/节点减少']
    for pair,tasks in summary['groups'].items():
        for task,i in tasks.items():
            m=i['methods']['embedding_v2']
            lines.append('\t'.join(map(str,[pair,task,f'{i["episodes"]}({i["terminations"].get("completed",0)}/{i["terminations"].get("graph_recursion_capped",0)})',
                *[m[k] for k in ['observations','nodes','action_edges','self_loops','within_episode_compression','cross_episode_compression']],
                f'{m["shared_nodes"]}/{m["cross_model_nodes"]}',f'{m["intermediate_shared_nodes"]}/{m["intermediate_nodes"]} ({m["intermediate_node_share"]:.2%})',
                f'{m["accepted_candidate_pairs"]}/{m["extra_node_reduction"]}'])))
        t=summary['totals'][pair];m=t['methods']['embedding_v2']
        lines.append('\t'.join(map(str,[pair,'汇总',f'{t["episodes"]}({t["terminations"].get("completed",0)}/{t["terminations"].get("graph_recursion_capped",0)})',
            *[m[k] for k in ['observations','nodes','action_edges','self_loops','within_episode_compression','cross_episode_compression']],
            f'{m["shared_nodes"]}/{m["cross_model_nodes"]}',f'{m["intermediate_shared_nodes"]}/{m["intermediate_nodes"]} ({m["intermediate_node_share"]:.2%})',
            f'{m["accepted_candidate_pairs"]}/{m["extra_node_reduction"]}'])))
    lines+=['', '中间共享率：分母为相对本episode初始central状态已有实质进展、尚未交付且unknown=False的节点；分子要求至少两个独立episode均以此种状态支持。',
        '每题16条Qwen3B或12条Qwen7B，各加1条DeepSeek；全局共116个独立episode，两组复用4条DeepSeek。没有新episode、采样、judge、训练。',
        '', '追加影响（语义v2旧数据baseline同样从原始trace恢复）']
    for pair,tasks in summary['groups'].items():
        for task,i in tasks.items():
            m=i['methods']['embedding_v2'];d=m['growth']
            lines.append(f'{pair} {task}: 新节点{d["new_nodes"]}（完整{d["new_complete_nodes"]}/unknown {d["new_unknown_singletons"]}），原有{d["existing_nodes_with_added_episode_support"]}节点新增{d["added_episode_node_memberships"]}份独立episode支持；原有中间节点首次共享{d["existing_intermediate_nodes_becoming_shared"]}。')
            lines.append('  局部训练组='+str(m['comparison_groups'])+'；不满足条件（可重叠）：'+json.dumps(m['local_training']['eligibility_failures'],ensure_ascii=False))
            lines.append('  候选拒绝原因（可重叠）：'+json.dumps(m['diagnostics']['reasons'],ensure_ascii=False))
    lines+=['', '控制回归：同一接地证据的不同结论表述、不同检查ID/标签及同义source field均实际使用本地模型通过；这些是明确标记的合成控制，不计入rollout或真实共享。',
        '实际数据的逐对summary、cosine、语义覆盖及最佳断言对齐均保存在graph JSON/comparisons与diagnostics；无需从“0合并”推断实现正确。',
        '仅按完整摘要cosine而取消进展覆盖的消融候选数保存在summary；其中包含真实进展差异，不能全部称为同义表达。',
        '递归封顶保留真实进展/unknown/原始0分；completed中的恢复耗尽提示不增加交付。FinRE-1没有冻结checks，过程奖励不可用。Qwen policy_complete不足，局部训练对照组仍为0。',
        '全部观测、模型请求、动作边、过程奖励和归属与fresh exact/Jaccard及上一轮原始回放一致；成员与有效输入均不替换，SVG全节点/动作束成员可回查。',
        '原始文件与旧结果保留；源码、模型权重哈希、复现入口、阈值与控制回归均归档。',
        '原始case-study及extractor-gap保留为比较资料，不用作恢复输入。']
    if helpers is None:
        here=Path(__file__).parent
        path=here/'dcc_enrich_team_state.py'
        if not path.exists():path=here/'source/scripts/dcc_enrich_team_state.py'
        helpers=module('markdown_graphpo_helpers',path)
    helpers.write_markdown_report(out/'report.md',lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior',type=Path,default=PRIOR)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--model-dir',type=Path)
    parser.add_argument('--source-repo',type=Path)
    args=parser.parse_args()
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    here=Path(__file__).parent
    source=args.source_repo or (here/'source' if (here/'source').exists() else REPO)
    model_dir=args.model_dir or (here/'model' if (here/'model').exists() else MODEL)
    out=args.output or ROOT/('paired-graphpo-team-state-'+time.strftime('%Y%m%d-%H%M%S',time.gmtime()))
    out.mkdir(exist_ok=False)
    sys.path.insert(0,str(source/'slime'))
    from slime_plugins.stackplanner.dcc_graph import State,build_graph
    from slime_plugins.stackplanner.dcc_replay import replay_group
    from slime_plugins.stackplanner.dcc_semantic import get_encoder,local_model_id,MODEL_FILES,model_manifest
    helpers=module('enrich_v2_helpers',source/'scripts/dcc_enrich_team_state.py')
    previous_helpers=module('semantic_v1_helpers',source/'scripts/dcc_semantic_team_state.py')
    svg=module('graphpo_svg',source/'scripts/dcc_graph_to_svg.py')
    old=helpers.read_json(args.prior/'summary.json')
    raw=helpers.read_json(args.prior/'raw-sha256-before.json')
    artifacts=helpers.read_json(args.prior/'artifact-sha256.json')
    assert all(helpers.digest(Path(p))==d for p,d in raw.items())
    helpers.dump(out/'raw-sha256-before.json',raw)
    (out/'model').mkdir()
    for name in [*MODEL_FILES,'README.md']:
        p=out/'model'/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(model_dir/name,p)
    model=local_model_id(out/'model',summary=True)
    control_data=controls(model,helpers,State)
    helpers.dump(out/'controls.json',control_data)
    encoder=get_encoder(model)
    helpers.dump(out/'model-manifest.json',dict(model=model,**encoder.manifest))
    summary=dict(methods=['embedding_v2'],threshold=.92,model=model,selected_batches=old['selected_batches'],
        reference='https://arxiv.org/html/2606.18954v1',groups={},totals={},validation={},controls=control_data,
        prior=str(args.prior),no_remote_calls=True)
    print('OUTPUT',out,flush=True)
    for pair,tasks in old['groups'].items():
        folder=out/pair;folder.mkdir();summary['groups'][pair]={}
        for task,old_info in tasks.items():
            p=args.prior/pair/f'{task}.raw-episodes.json.gz'
            assert helpers.digest(p)==artifacts[str(p.relative_to(args.prior))]
            records=helpers.read_json(p)
            for ep in records:
                ep['context']=helpers.freeze(ep['context'])
                assert helpers.digest(Path(ep['raw_archive']))==raw[ep['raw_archive']]
                for row in ep['sources'].values():
                    assert hashlib.sha256(row['text'].encode()).hexdigest()==row['version']
            assert len(records)=={'3b':17,'7b':13}[pair]
            assert len({helpers.raw_identity(ep) for ep in records})==len(records)
            assert {e['id'] for e in records}=={e['id'] for e in old_info['input_episodes']}
            shutil.copy2(p,folder/p.name)
            base=[e for e in records if e['archive_batch'] in {'reference','sampling'}]
            base_ids={e['id'] for e in base};append_ids={e['id'] for e in records}-base_ids
            print('REPLAY',pair,task,len(records),flush=True)
            lanes,checks=replay_group(records);blanes,bchecks=replay_group(base)
            assert helpers.canonical([asdict(c) for c in checks])==helpers.canonical([asdict(c) for c in bchecks])
            exact=build_graph(lanes,checks,score=True)
            jaccard=build_graph(lanes,checks,merge='jaccard',threshold=.85,score=True)
            g=build_graph(lanes,checks,merge='embedding',threshold=.92,model=model,score=True)
            baseline=build_graph(blanes,bchecks,merge='embedding',threshold=.92,model=model,score=True)
            previous_helpers.compare_invariants(g,exact,helpers.canonical)
            previous_helpers.compare_invariants(g,jaccard,helpers.canonical)
            earlier=helpers.read_json(args.prior/pair/f'{task}.exact.json.gz')
            assert helpers.canonical(exact['occurrences'])==helpers.canonical(earlier['occurrences'])
            assert exact['statistics']==earlier['statistics']
            valid=helpers.audit_graph(g,records)
            growth=helpers.growth(g,baseline,base_ids,append_ids)
            g['checks']=[asdict(c) for c in checks];g['input_episodes']=old_info['input_episodes']
            g['provenance']=dict(raw_files={e['raw_archive']:raw[e['raw_archive']] for e in records},
                reconstruction='fresh grounded S_team replay from raw traces; virtual semantic classes preserve every direct occurrence/input')
            reasons=Counter(r for c in g['comparisons'].values() for r in c['reasons'])
            accepted=[c for c in g['comparisons'].values() if c['accepted']]
            ablation=[c for c in g['comparisons'].values() if c['threshold_pass'] and not set(c['reasons'])-{'unmatched_semantic_progress','class_level_causal_or_conflict'}]
            diag=dict(candidate_pairs=len(g['comparisons']),reasons=dict(reasons),accepted_pairs=len(accepted),
                summary_cosine_noncausal_ablation_pairs=len(ablation),
                ablation_contains_genuine_progress_differences=True,
                threshold_sensitivity=[dict(threshold=t,pairs=sum(c['similarity']>=t and c['semantic_coverage']>=t and not
                    set(c['reasons'])-{'unmatched_semantic_progress','class_level_causal_or_conflict'} for c in g['comparisons'].values()))
                    for t in [.90,.92,.95,.97]],comparisons=list(g['comparisons'].values()))
            helpers.dump(folder/f'{task}.embedding_v2.diagnostics.json',diag)
            helpers.dump(folder/f'{task}.embedding_v2.growth.json',growth)
            helpers.dump(folder/f'{task}.embedding_v2.merges.json',accepted)
            for method,graph in [('embedding_v2',g),('exact',exact),('jaccard',jaccard)]:
                helpers.compressed(folder/f'{task}.{method}.json.gz',graph)
            helpers.compressed(folder/f'{task}.baseline.embedding_v2.json.gz',baseline)
            picture=svg.render(g,f'DeepSeek + Qwen-{pair.upper()} · {task} · GraphPO-inspired semantic ≥ 0.92')
            coverage=helpers.validate_svg(picture,g)
            (folder/f'{task}.embedding_v2.svg').write_text(picture)
            stats=dict(helpers.metrics(g),growth={k:v for k,v in growth.items() if not k.endswith('_members')},
                baseline=helpers.metrics(baseline),accepted_candidate_pairs=len(accepted),extra_node_reduction=len(g['exact_nodes'])-len(g['nodes']),
                svg_coverage=coverage,local_training=helpers.local_audit(g),validation=valid,
                diagnostics={k:v for k,v in diag.items() if k!='comparisons'},prior_methods={m:old_info['methods'][m] for m in ['exact','jaccard']})
            info={k:old_info[k] for k in ['episodes','qwen_episodes','deepseek_episodes','terminations','qwen_terminations','batches','checks','input_episodes']}
            info['methods']={'embedding_v2':stats};summary['groups'][pair][task]=info
            helpers.dump(out/'summary.json',summary)
            print('PASS',pair,task,stats['nodes'],stats['action_edges'],'accepted',len(accepted),'cosine-only candidates',len(ablation),flush=True)
    fields=['observations','nodes','action_edges','self_loops','within_episode_compression','cross_episode_compression','shared_nodes','cross_model_nodes',
        'intermediate_nodes','intermediate_shared_nodes','unknown_observations','terminal_deliveries','scored_actions','comparison_groups','accepted_candidate_pairs','extra_node_reduction']
    gf=['new_nodes','new_complete_nodes','new_unknown_singletons','existing_nodes_with_added_episode_support','added_episode_node_memberships',
        'existing_nodes_becoming_shared','existing_intermediate_nodes_becoming_shared']
    for pair,tasks in summary['groups'].items():
        m={k:sum(i['methods']['embedding_v2'][k] for i in tasks.values()) for k in fields}
        m['intermediate_node_share']=m['intermediate_shared_nodes']/m['intermediate_nodes']
        m['growth']={k:sum(i['methods']['embedding_v2']['growth'][k] for i in tasks.values()) for k in gf}
        summary['totals'][pair]=dict(episodes=sum(i['episodes'] for i in tasks.values()),qwen_episodes=sum(i['qwen_episodes'] for i in tasks.values()),
            deepseek_episodes=4,terminations=dict(sum((Counter(i['terminations']) for i in tasks.values()),Counter())),methods={'embedding_v2':m})
    after={p:helpers.digest(Path(p)) for p in raw};assert raw==after
    helpers.dump(out/'raw-sha256-after.json',after)
    summary['validation']=dict(raw_files_unchanged=True,raw_file_count=len(raw),same_observations_actions_rewards_credit=True,
        decision_bijection=True,svg_nodes_actions_covered=True,raw_terminations_preserved=True,baseline_replayed=True,
        positive_paraphrase_controls_passed=control_data['positives'],negative_controls_passed=len(control_data['controls'])-control_data['positives'],
        no_sampling_judge_training=True)
    summary['encoder_statistics']=encoder.statistics()
    helpers.dump(out/'summary.json',summary)
    for name in ['case-study.json','extractor-gaps.json','terminal-audit.json','model-audit.json','inventory.json']:
        shutil.copy2(args.prior/name,out/name)
    case=helpers.read_json(out/'case-study.json')
    graph=helpers.read_json(out/'7b/finauditing-finre-0.embedding_v2.json.gz')
    for item in case['nodes']:
        for member in item['members']:
            assert graph['occurrences'][member['observation_id']]['node']==item['node']
    case['graph']='7b/finauditing-finre-0.embedding_v2.json.gz';case['svg']='7b/finauditing-finre-0.embedding_v2.svg'
    helpers.dump(out/'case-study.json',case)
    write_report(out,summary,helpers)
    snapshot=out/'source'
    shutil.copytree(source/'slime/slime_plugins/stackplanner',snapshot/'slime/slime_plugins/stackplanner',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    (snapshot/'scripts').mkdir(parents=True)
    for name in ['dcc_enrich_team_state.py','dcc_semantic_team_state.py','dcc_graph_to_svg.py','dcc_graphpo_team_state.py']:
        shutil.copy2(source/'scripts'/name,snapshot/'scripts'/name)
    shutil.copy2(__file__,out/'reproduce.py')
    helpers.dump(out/'source-sha256.json',{str(p.relative_to(out)):helpers.digest(p) for p in snapshot.rglob('*') if p.is_file()})
    helpers.dump(out/'runtime.json',dict(python=sys.version,torch=torch.__version__,threads=4,model=model,
        command=[sys.executable,str(out/'reproduce.py'),'--prior',str(args.prior),'--output',str(out)+'-reproduced'],
        git_branch=subprocess.check_output(['git','-C',str(REPO),'branch','--show-current'],text=True).strip()))
    print('COMPLETE',out,flush=True)


def current_main():
    corrected=module('dcc_current_entry',Path(__file__).parent/'dcc_current_team_state.py')
    corrected.main()


# Retain earlier implementation helpers for comparison; route both public
# semantic entry scripts through the history-free state representation.
legacy_main=main
main=current_main


if __name__=='__main__':main()
