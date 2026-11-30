#!/usr/bin/env python3
"""Rebuild current-information DCC graphs, preserving the historical credit ledger.

All states are freshly replayed from the pinned raw episode selection. Old
results are read only for a projection/conservation audit, never as state input.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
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
RAW=ROOT/'paired-current-team-state-20261130-020321'
PRIOR=RAW/'comparison'
METHODS=('exact','jaccard','embedding')


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result)
    return result


def terminal_counts(g):
    rows={t['id']:t for t in g['trajectories']}
    ends={}
    for o in g['occurrences']:
        if rows[o['rollout']]['role']=='central' and o['step']>ends.get(o['rollout'],{'step':-1})['step']:
            ends[o['rollout']]=o
    return dict(central_end_nodes=len({o['node'] for o in ends.values()}),
        delivery_nodes=len({e['target'] for e in g['edges'] if e['terminal_delivery']}),
        central_end_unknown=sum(o['state']['unknown'] for o in ends.values()),
        central_end_phases=dict(Counter(o['state']['phase'] for o in ends.values())))


def invariant_actions(g,old,canonical):
    excluded={'source','target','exact_source','exact_target','comparison_group','action_advantage','advantage'}
    assert len(g['edges'])==len(old['edges'])
    for a,b in zip(g['edges'],old['edges'],strict=True):
        assert canonical({k:v for k,v in a.items() if k not in excluded})==canonical({k:v for k,v in b.items() if k not in excluded})
    def trajectories(rows):
        rows=json.loads(canonical(rows))
        for lane in rows:
            for event in lane['causal_events']:
                # These are alternative proofs, populated from a set of source
                # fragments. Python hash ordering can change their list order
                # across historical processes. Retain every member/multiplicity;
                # never reorder causal events, credit events or proof indices.
                if 'delivered_supports' in event:
                    event['delivered_supports'].sort(key=canonical)
        return rows
    assert canonical(trajectories(g['trajectories']))==canonical(trajectories(old['trajectories']))
    assert canonical(g['episode_scores'])==canonical(old['episode_scores'])


def projection_audit(g,old,canonical):
    assert len(g['occurrences'])==len(old['occurrences'])
    removed=0
    classes=defaultdict(lambda:dict(old_nodes=set(),observations=[]))
    for new,previous in zip(g['occurrences'],old['occurrences'],strict=True):
        expected=dict(previous)
        expected['state']=dict(previous['state'])
        facts=expected['state']['facts']
        expected['state']['facts']=[f for f in facts if f[0]!='check progress']
        removed+=len(facts)-len(expected['state']['facts'])
        # All effective boundaries, causal clocks, supports and raw members stay
        # identical; only partition IDs and milestone facts may change.
        assert canonical({k:v for k,v in new.items() if k not in {'node','exact_node'}})==canonical(
            {k:v for k,v in expected.items() if k not in {'node','exact_node'}})
        classes[new['node']]['old_nodes'].add(previous['node'])
        classes[new['node']]['observations'].append(new['occurrence'])
    groups=[dict(node=n,old_nodes=sorted(row['old_nodes']),observations=row['observations'])
            for n,row in classes.items() if len(row['old_nodes'])>1]
    return dict(only_milestone_facts_removed=True,removed_milestone_memberships=removed,
        all_supports_boundaries_raw_members_preserved=True,
        coalesced_classes=groups,coalesced_class_count=len(groups),old_nodes=len(old['nodes']),new_nodes=len(g['nodes']))


def write_report(out,s,helpers=None):
    lines=['DCC 当前信息状态表示修复报告',f'结果目录: {out}',
        'schema=14，state_representation=current-grounded-team-information-v1。',
        '修复：从State.facts移除check progress；保留当前有证据支持的located/conclusion/delivered conclusion及verification、实际交付phase、unknown。',
        '六阶段里程碑、check ID、获取/贡献路径、potential与奖励归属留在occurrence.boundary、team_events、causal_events、credit_events、checks及原始trace中，不参与状态等价。',
        '旧schema=13图/checkpoint拒绝续接，必须从原始轨迹重建。原始数据保留；旧派生版本按清理清单移除，必要历史对照留在comparison/。',
        '精确、Jaccard(0.85)和GraphPO-inspired语义(0.92)使用同一批新恢复状态与原始动作。语义匹配仍保留当前信息的双向语义覆盖、因果限制及明确冲突检查。',
        '语义后端为本地MiniLM与确定性接地状态摘要；不是论文SFR/策略LLM摘要的完整复现。无新采样、judge、训练。',
        '', '模型对\t题目\t方法\tepisode(completed/capped)\t观测\t旧节点→新节点\t动作\t自环\t轨迹内压缩\t跨episode压缩\t跨episode/跨模型共享\t中间共享分子/分母\t旧交付节点→新交付节点']
    for pair,tasks in s['groups'].items():
        for task,i in tasks.items():
            for method,m in i['methods'].items():
                before=i['before']['terminals']['delivery_nodes']
                lines.append('\t'.join(map(str,[pair,task,method,f'{i["episodes"]}({i["terminations"].get("completed",0)}/{i["terminations"].get("graph_recursion_capped",0)})',
                    m['observations'],f'{i["before"]["nodes"]}→{m["nodes"]}',m['action_edges'],m['self_loops'],m['within_episode_compression'],m['cross_episode_compression'],
                    f'{m["shared_nodes"]}/{m["cross_model_nodes"]}',f'{m["intermediate_shared_nodes"]}/{m["intermediate_nodes"]} ({m["intermediate_node_share"]:.2%})',
                    f'{before}→{m["terminals"]["delivery_nodes"]}'])))
    lines+=['', '汇总（各题分图，计数求和；两组复用4个DeepSeek episode，不应直接相加为全局独立数）：']
    for pair,t in s['totals'].items():
        lines.append(f'**DeepSeek + Qwen-{pair.upper()}**：独立 episode {t["episodes"]}，completed {t["terminations"].get("completed",0)}，graph_recursion_capped {t["terminations"].get("graph_recursion_capped",0)}。')
    lines+=['', '模型对\t方法\t观测\t节点\t动作\t自环\t轨迹内压缩\t跨episode压缩\t共享节点\t跨模型共享\t中间共享分子/分母\t交付末态节点']
    for pair,t in s['totals'].items():
        for method,m in t['methods'].items():
            lines.append('\t'.join(map(str,[pair,method,*[m[k] for k in ['observations','nodes','action_edges','self_loops','within_episode_compression','cross_episode_compression','shared_nodes','cross_model_nodes']],
                f'{m["intermediate_shared_nodes"]}/{m["intermediate_nodes"]} ({m["intermediate_node_share"]:.2%})',m['delivery_nodes']])))
    lines+=['', '中间共享率分母：相对本episode初始central当前信息已有事实/核验增量、尚未交付、unknown=False的合并节点；分子要求至少两个独立episode均以此种中间状态支持。移除奖励进度后重新计算分母，不把奖励里程碑增长算语义进展。',
        '轨迹内压缩=观测−sum_node独立episode支持数；跨episode压缩=sum_node独立episode支持数−节点。',
        '', '追加影响与局部训练对照：']
    for pair,tasks in s['groups'].items():
        for task,i in tasks.items():
            for method,m in i['methods'].items():
                d=m['growth']
                lines.append(f'{pair} {task} {method}: 新状态{d["new_nodes"]}（完整{d["new_complete_nodes"]}/unknown {d["new_unknown_singletons"]}）；原有{d["existing_nodes_with_added_episode_support"]}节点增加{d["added_episode_node_memberships"]}份episode支持；原有中间状态首次共享{d["existing_intermediate_nodes_becoming_shared"]}；额外合并候选{m["accepted_candidate_pairs"]}，节点减少{m["extra_node_reduction"]}。')
                lines.append('  局部训练组='+str(m['comparison_groups'])+'；未满足条件（可重叠）='+json.dumps(m['local_training']['eligibility_failures'],ensure_ascii=False))
    lines+=['', '限制与验证：',
        '删除的是奖励进度事实，并未补造新的语义事实。未被现有语义提取器覆盖的原始片段仍保存在原始请求/回执、来源材料、checks和奖励证据账本中；事实投影不等同于完整角色输入。',
        '当前事实、验证、实际送达信息、材料版本和unknown仍可能不同，因此末态不会全部归并为一个成功/失败节点。',
        '节点共享不共享原始模型输入；训练比较仍要求完整策略版本、相同有效输入及完整条件。所有Qwen的policy_complete不足，FinRE-1冻结checks为空的限制保持。',
        '递归封顶轨迹保留原终止原因/0分和unknown，不新增交付。原有completed恢复耗尽提示仍不算可归属交付。',
        '重放逐观测核对：相较旧状态仅删除check progress，其余state字段、supports、boundary、成员ID均相同；全部原始动作、过程奖励、归属账本与旧结果一致。',
        '对三种方法核对相同原始决策、动作、过程奖励、归属；SVG覆盖全部节点和动作束。',
        '逐题projection-audit.json可查哪些旧节点因纯历史差异合并；case-study.json给出具体观测和决策ID。',
        '新源码快照、模型权重、复现入口、原始文件哈希与完整JSON均归档；没有提交或推送。']
    validation=s.get('validation',{})
    if 'targeted_tests_passed' in validation:
        lines+=['', '测试记录：',f'针对性回归 {validation["targeted_tests_passed"]} 项通过；扩展检查 {validation.get("extended_tests_passed",0)} 项通过；已有失败 {validation.get("preexisting_test_failures",0)} 项。',
            '已有路由契约失败 `test_dcc_routes_train_only_central[False-frozen]` 已用修复前代码复现；详见 `validation/tests.json`。']
    if helpers is None:
        here=Path(__file__).parent
        path=here/'dcc_enrich_team_state.py'
        if not path.exists():path=here/'source/scripts/dcc_enrich_team_state.py'
        helpers=module('markdown_report_helpers',path)
    helpers.write_markdown_report(out/'report.md',lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-selection',type=Path)
    parser.add_argument('--prior',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--source-repo',type=Path)
    parser.add_argument('--model-dir',type=Path)
    args=parser.parse_args()
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    here=Path(__file__).parent
    args.raw_selection=args.raw_selection or (here if (here/'summary.json').exists() else RAW)
    args.prior=args.prior or args.raw_selection/'comparison'
    source=args.source_repo or (here/'source' if (here/'source').exists() else REPO)
    model_dir=args.model_dir or (here/'model' if (here/'model').exists() else args.raw_selection/'model')
    out=args.output or ROOT/('paired-current-team-state-'+time.strftime('%Y%m%d-%H%M%S',time.gmtime()))
    out.mkdir(exist_ok=False)
    sys.path.insert(0,str(source/'slime'))
    from slime_plugins.stackplanner.dcc_graph import FOREST_SCHEMA,State,build_graph
    from slime_plugins.stackplanner.dcc_replay import replay_group
    from slime_plugins.stackplanner.dcc_semantic import local_model_id,get_encoder,MODEL_FILES
    helpers=module('current_helpers',source/'scripts/dcc_enrich_team_state.py')
    svg=module('current_svg',source/'scripts/dcc_graph_to_svg.py')
    semantics=module('current_semantics',source/'scripts/dcc_graphpo_team_state.py')
    raw_info=helpers.read_json(args.raw_selection/'summary.json')
    raw_hashes=helpers.read_json(args.raw_selection/'raw-sha256-before.json')
    manifest=helpers.read_json(args.raw_selection/'artifact-sha256.json')
    assert all(helpers.digest(Path(p))==d for p,d in raw_hashes.items())
    helpers.dump(out/'raw-sha256-before.json',raw_hashes)
    (out/'model').mkdir()
    for name in [*MODEL_FILES,'README.md']:
        p=out/'model'/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(model_dir/name,p)
    model=local_model_id(out/'model',summary=True)
    controls=semantics.controls(model,helpers,State)
    helpers.dump(out/'controls.json',controls)
    encoder=get_encoder(model)
    helpers.dump(out/'model-manifest.json',dict(model=model,**encoder.manifest))
    s=dict(schema=FOREST_SCHEMA,state_representation='current-grounded-team-information-v1',methods=METHODS,
        thresholds=dict(exact=None,jaccard=.85,embedding=.92),model=model,groups={},totals={},validation={},
        prior=str(args.prior),raw_selection=str(args.raw_selection),selected_batches=raw_info['selected_batches'],no_remote_calls=True)
    print('OUTPUT',out,flush=True)
    for pair,tasks in raw_info['groups'].items():
        s['groups'][pair]={};folder=out/pair;folder.mkdir()
        for task,info in tasks.items():
            raw_path=args.raw_selection/pair/f'{task}.raw-episodes.json.gz'
            assert helpers.digest(raw_path)==manifest[str(raw_path.relative_to(args.raw_selection))]
            records=helpers.read_json(raw_path)
            for e in records:
                e['context']=helpers.freeze(e['context'])
                assert helpers.digest(Path(e['raw_archive']))==raw_hashes[e['raw_archive']]
                for row in e['sources'].values():assert hashlib.sha256(row['text'].encode()).hexdigest()==row['version']
            assert len(records)=={'3b':17,'7b':13}[pair]
            assert len({helpers.raw_identity(e) for e in records})==len(records)
            assert {e['id'] for e in records}=={e['id'] for e in info['input_episodes']}
            shutil.copy2(raw_path,folder/raw_path.name)
            base=[e for e in records if e['archive_batch'] in {'reference','sampling'}]
            base_ids={e['id'] for e in base};append_ids={e['id'] for e in records}-base_ids
            print('REPLAY',pair,task,len(records),flush=True)
            lanes,checks=replay_group(records);blanes,bchecks=replay_group(base)
            assert helpers.canonical([asdict(c) for c in checks])==helpers.canonical([asdict(c) for c in bchecks])
            # Only now inspect the old graph; it is a conservation reference.
            old=helpers.read_json(args.prior/pair/f'{task}.embedding_v2.json.gz')
            assert helpers.canonical([asdict(c) for c in checks])==helpers.canonical(old['checks'])
            group={k:info[k] for k in ['episodes','qwen_episodes','deepseek_episodes','terminations','qwen_terminations','batches','checks','input_episodes']}
            group['before']=dict(helpers.metrics(old),terminals=terminal_counts(old));group['methods']={}
            exact=None
            for method in METHODS:
                threshold=.92 if method=='embedding' else .85
                kwargs=dict(merge=method,threshold=threshold,model=model if method=='embedding' else None,score=True)
                g=build_graph(lanes,checks,**kwargs);baseline=build_graph(blanes,bchecks,**kwargs)
                invariant_actions(g,old,helpers.canonical)
                audit=projection_audit(g,old,helpers.canonical)
                assert not any(f[0]=='check progress' for o in g['occurrences'] for f in o['state']['facts'])
                if exact is None:exact=g
                else:
                    invariant_actions(g,exact,helpers.canonical)
                    assert helpers.canonical([{k:v for k,v in o.items() if k!='node'} for o in g['occurrences']])==helpers.canonical([{k:v for k,v in o.items() if k!='node'} for o in exact['occurrences']])
                valid=helpers.audit_graph(g,records)
                growth=helpers.growth(g,baseline,base_ids,append_ids)
                g['checks']=[asdict(c) for c in checks];g['input_episodes']=info['input_episodes']
                g['provenance']=dict(raw_files={e['raw_archive']:raw_hashes[e['raw_archive']] for e in records},
                    reconstruction='fresh replay from original trace; history only in ledgers, not state facts')
                helpers.compressed(folder/f'{task}.{method}.json.gz',g)
                helpers.compressed(folder/f'{task}.baseline.{method}.json.gz',baseline)
                helpers.dump(folder/f'{task}.{method}.projection-audit.json',audit)
                helpers.dump(folder/f'{task}.{method}.growth.json',growth)
                picture=svg.render(g,f'DeepSeek + Qwen-{pair.upper()} · {task} · current information')
                coverage=helpers.validate_svg(picture,g);(folder/f'{task}.{method}.svg').write_text(picture)
                accepted=[r for r in g['comparisons'].values() if r['accepted']]
                helpers.dump(folder/f'{task}.{method}.merges.json',accepted)
                group['methods'][method]=dict(helpers.metrics(g),terminals=terminal_counts(g),
                    growth={k:v for k,v in growth.items() if not k.endswith('_members')},baseline=helpers.metrics(baseline),
                    local_training=helpers.local_audit(g),accepted_candidate_pairs=len(accepted),extra_node_reduction=len(g['exact_nodes'])-len(g['nodes']),
                    validation=valid,svg_coverage=coverage,projection={k:v for k,v in audit.items() if k!='coalesced_classes'})
                print('PASS',pair,task,method,'nodes',len(old['nodes']),'->',len(g['nodes']),'deliveries',terminal_counts(old)['delivery_nodes'],'->',terminal_counts(g)['delivery_nodes'],flush=True)
            s['groups'][pair][task]=group;helpers.dump(out/'summary.json',s)
    fields=['observations','nodes','action_edges','self_loops','within_episode_compression','cross_episode_compression','shared_nodes','cross_model_nodes',
        'intermediate_nodes','intermediate_shared_nodes','unknown_observations','terminal_deliveries','scored_actions','comparison_groups','accepted_candidate_pairs','extra_node_reduction']
    gf=['new_nodes','new_complete_nodes','new_unknown_singletons','existing_nodes_with_added_episode_support','added_episode_node_memberships',
        'existing_nodes_becoming_shared','existing_intermediate_nodes_becoming_shared']
    for pair,tasks in s['groups'].items():
        total=dict(episodes=sum(i['episodes'] for i in tasks.values()),qwen_episodes=sum(i['qwen_episodes'] for i in tasks.values()),deepseek_episodes=4,
            terminations=dict(sum((Counter(i['terminations']) for i in tasks.values()),Counter())),
            before_nodes=sum(i['before']['nodes'] for i in tasks.values()),before_delivery_nodes=sum(i['before']['terminals']['delivery_nodes'] for i in tasks.values()),methods={})
        for method in METHODS:
            m={k:sum(i['methods'][method][k] for i in tasks.values()) for k in fields}
            m['intermediate_node_share']=m['intermediate_shared_nodes']/m['intermediate_nodes'] if m['intermediate_nodes'] else None
            m['delivery_nodes']=sum(i['methods'][method]['terminals']['delivery_nodes'] for i in tasks.values())
            m['central_end_nodes']=sum(i['methods'][method]['terminals']['central_end_nodes'] for i in tasks.values())
            m['growth']={k:sum(i['methods'][method]['growth'][k] for i in tasks.values()) for k in gf};total['methods'][method]=m
        s['totals'][pair]=total
    after={p:helpers.digest(Path(p)) for p in raw_hashes};assert after==raw_hashes
    helpers.dump(out/'raw-sha256-after.json',after)
    s['validation']=dict(raw_files_unchanged=True,raw_file_count=len(raw_hashes),only_check_progress_removed=True,
        same_effective_requests_actions_process_rewards_credit=True,ledger_and_causal_events_preserved=True,
        decision_bijection=True,svg_all_nodes_actions=True,old_schema_rejected=True,controls_passed=controls['passed'],
        no_new_sampling_judge_training=True,alternative_delivered_proof_lists_compared_as_multisets=True)
    s['encoder_statistics']=encoder.statistics();helpers.dump(out/'summary.json',s)
    # Example: old nodes 9/18/23 differed in milestones but retain the same current information.
    old=helpers.read_json(args.prior/'7b/rulearena-nba-comp0-006.embedding_v2.json.gz')
    new=helpers.read_json(out/'7b/rulearena-nba-comp0-006.exact.json.gz')
    example=dict(task='7b/rulearena-nba-comp0-006',graph='7b/rulearena-nba-comp0-006.exact.json.gz',members=[])
    for n in [9,18,23]:
        candidates=[o for o in old['occurrences'] if o['node']==n]
        previous=next(o for o in candidates if any(e['target_occurrence']==o['occurrence'] and e['terminal_delivery'] for e in old['edges']))
        o=new['occurrences'][previous['occurrence']]
        incoming=next(e for e in new['edges'] if e['target_occurrence']==o['occurrence'])
        example['members'].append(dict(old_node=n,new_node=o['node'],observation_id=o['occurrence'],episode_id=o['episode_id'],
            decision_id=incoming['decision_id'],state=o['state'],preserved_boundary=o['boundary'],
            removed_history_facts=[f for f in previous['state']['facts'] if f[0]=='check progress']))
    assert len({m['new_node'] for m in example['members']})==1
    helpers.dump(out/'case-study.json',example)
    for name in ['extractor-gaps.json','terminal-audit.json','model-audit.json','inventory.json']:
        shutil.copy2(args.raw_selection/name,out/name)
    if (args.raw_selection/'provenance').is_dir():
        shutil.copytree(args.raw_selection/'provenance',out/'provenance')
    write_report(out,s,helpers)
    # Only the eight legacy audit graphs are required, not the superseded run.
    comparison=out/'comparison'
    comparison.mkdir()
    for pair,tasks in s['groups'].items():
        (comparison/pair).mkdir()
        for task in tasks:
            shutil.copy2(args.prior/pair/f'{task}.embedding_v2.json.gz',comparison/pair/f'{task}.embedding_v2.json.gz')
    if (args.prior/'manifest.json').exists():
        shutil.copy2(args.prior/'manifest.json',comparison/'manifest.json')
    snapshot=out/'source'
    shutil.copytree(source/'slime/slime_plugins/stackplanner',snapshot/'slime/slime_plugins/stackplanner',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    (snapshot/'scripts').mkdir(parents=True)
    for name in ['dcc_current_team_state.py','dcc_graphpo_team_state.py','dcc_enrich_team_state.py','dcc_semantic_team_state.py','dcc_graph_to_svg.py']:
        shutil.copy2(source/'scripts'/name,snapshot/'scripts'/name)
    shutil.copy2(__file__,out/'reproduce.py')
    helpers.dump(out/'source-sha256.json',{str(p.relative_to(out)):helpers.digest(p) for p in snapshot.rglob('*') if p.is_file()})
    helpers.dump(out/'runtime.json',dict(python=sys.version,torch=torch.__version__,model=model,threads=4,
        command=[sys.executable,str(out/'reproduce.py'),'--output',str(out)+'-reproduced'],
        git_branch=subprocess.check_output(['git','-C',str(REPO),'branch','--show-current'],text=True).strip()))
    helpers.dump(out/'artifact-sha256.json',{str(p.relative_to(out)):helpers.digest(p)
        for p in sorted(out.rglob('*')) if p.is_file() and p.name!='artifact-sha256.json'})
    print('COMPLETE',out,flush=True)


if __name__=='__main__':main()
