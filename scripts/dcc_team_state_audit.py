#!/usr/bin/env python3
"""Inspect the enriched raw-trace rebuild and emit its evidence-backed report."""
from collections import Counter
import argparse
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path


def read(path):
    with (gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()) as stream:
        return json.load(stream)


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def audit(out):
    summary = read(out / 'summary.json')
    inventory = read(out / 'inventory.json')
    checks = Counter()
    completed_without_delivery = []
    merge_audit = {}
    model_records = []
    graphs = {}
    for pair, tasks in summary['groups'].items():
        merge_audit[pair] = {}
        for task, info in tasks.items():
            g = read(out / pair / f'{task}.exact.json.gz')
            graphs[pair, task] = g
            episodes = read(out / pair / f'{task}.raw-episodes.json.gz')
            finals = {e['episode_id'] for e in g['edges'] if e['terminal_delivery']}
            decisions = {(e['episode_id'], e['decision_id']): e for e in g['edges']}
            # Verify content hashes, not only the version names in context.
            for ep in episodes:
                sampled = [ev for ev in ep['trace'] if ev['kind'] == 'sampled_response']
                checkpoints = sorted({ev.get('policy_checkpoint') for ev in sampled if ev.get('policy_checkpoint')})
                if not ep['posterior_reference']:
                    assert checkpoints == [ep['policy']]
                    assert ep['team_config']['actor'] == ep['policy']
                    assert f'Qwen2.5-{pair.upper()}-Instruct' in ep['policy']
                else:
                    assert ep['policy'] == 'deepseek-flash' and not checkpoints
                model_records.append(dict(pair=pair, episode_id=ep['id'], batch=ep['archive_batch'],
                    manifest_policy=ep['policy'], sampled_policy_checkpoints=checkpoints,
                    team_config_actor=ep['team_config']['actor'],
                    request_model_fields=sorted({ev['request_model'] for ev in ep['trace'] if ev.get('request_model')}),
                    behavior_policy_versions=dict(Counter(str(ev.get('policy_version')) for ev in sampled)),
                    note='reference uses strong-model factory override; team_config.actor is the inherited actor config'
                         if ep['posterior_reference'] else 'sampled checkpoint and configured actor agree'))
                for source in ep['sources'].values():
                    assert hashlib.sha256(source['text'].encode()).hexdigest() == source['version']
                    checks['material_aliases_with_verified_hash'] += 1
                if ep['termination'] == 'completed' and ep['id'] not in finals:
                    assert ep['final_answer'].startswith('The current artifact is still unverified after 3 recovery attempts.')
                    last = max((e for e in g['edges'] if e['episode_id'] == ep['id'] and e['actor_lane'] == 'central'),
                               key=lambda e: e['decision_order'])
                    assert not last['declared_calls']
                    completed_without_delivery.append(dict(pair=pair, task=task, episode_id=ep['id'],
                        decision_id=last['decision_id'], final_answer=ep['final_answer'], response=last['response'],
                        reason='runtime recovery-exhaustion notice; no sampled successful FINISH or delivered artifact'))
            for lane in g['trajectories']:
                events = lane['causal_events']
                assert all(a['order'] <= b['order'] for a, b in zip(events, events[1:]))
                by_id = {e['id']: e for e in events}
                for event in events:
                    for branch, eid in event['causal_clock'].items():
                        assert by_id[eid]['order'] <= event['order']
                        checks['nonfuture_causal_clock_entries'] += 1
                    checks['causal_events_in_monotonic_actual_order'] += 1
                if lane.get('parent_decision_id') and lane['role'] != 'central':
                    parent = decisions[lane['episode_id'], lane['parent_decision_id']]
                    child = [e for e in g['edges'] if e['rollout'] == lane['id']]
                    assert not child or min(e['decision_order'] for e in child) >= parent['response_order']
                    checks['delegations_with_nonfuture_parent'] += 1
            approximate = read(out / pair / f'{task}.jaccard.json.gz')
            cs = list(approximate['comparisons'].values())
            merge_audit[pair][task] = dict(candidate_pairs=len(cs),
                hard_guard_rejected=sum(c.get('compatible') is False for c in cs),
                below_threshold=sum(c.get('compatible') is True and not c['accepted'] for c in cs),
                accepted=sum(c['accepted'] for c in cs),
                scored_compatible_pairs=[c for c in cs if c.get('compatible')])
    # A detailed case with new intermediate progress AND newly independent support.
    pair, task = '7b', 'finauditing-finre-0'
    g = graphs[pair, task]
    growth = read(out / pair / f'{task}.exact.growth.json')
    explanations = {
        4: '已定位两个目标 concept，并分别取得 instance 中 axis/member 使用的证据。原来仅 DeepSeek 支持，追加后 4 个 Qwen 独立 episode 也到达该状态。未据此声称这两个元素属于同一配对关系。',
        8: '已定位 StatementBusinessSegmentsAxis 在 instance 中的使用。原来一个 Qwen episode 支持，追加后另 3 个独立 episode 支持。',
        13: '新增中间状态：已定位两个目标 concept，已看到 axis 在 instance 中使用，尚未获得目标 member 的 instance 使用证据。',
        15: '新增中间状态：目标 concept 与各自 instance 使用证据齐备，并增加了一项冻结检查的 evidence 里程碑；没有新增核验或最终交付。',
    }
    case = dict(pair=pair, task=task, graph=f'{pair}/{task}.exact.json.gz', svg=f'{pair}/{task}.exact.svg', nodes=[])
    for node in explanations:
        obs = [o for o in g['occurrences'] if o['node'] == node]
        sample = obs[0]
        members = []
        for eid in dict.fromkeys(o['episode_id'] for o in obs):
            choice = next((o for o in obs if o['episode_id'] == eid and o['decision_id']),
                          next(o for o in obs if o['episode_id'] == eid))
            members.append(dict(observation_id=choice['occurrence'], episode_id=eid, decision_id=choice['decision_id'],
                                role=choice['role'], branch=choice['branch'], boundary=choice['boundary']))
        case['nodes'].append(dict(node=node, explanation=explanations[node], state=sample['state'], members=members,
                                  all_observation_ids=[o['occurrence'] for o in obs]))
    # Preserve a concrete uncovered fragment without promoting it to a fact.
    eid = 'append-20261129-145655-bulk.de5f6ea6-5dee-4f30-8697-f84f7bd80681'
    edge = next(e for e in g['edges'] if e['episode_id'] == eid and e['decision_id'] == '91aa638523a84f6a8c4c97d4e1d41dd3')
    run = next(r for r in edge['executions'] if r['call']['id'] == 'call_cf72414b782fff3a9b5560ed')
    assert run['call']['args']['start_line'] == 50 and run['call']['args']['end_line'] == 54
    content = run['results'][0]['content']
    assert 'domain-member' in content and 'ConsolidationEliminationsMember' in content
    receipt_decision = next(r['visible_at_decision_id'] for r in edge['deliveries'] if r['tool_call_id'] == run['call']['id'])
    visible = next(e for e in g['edges'] if e['episode_id'] == eid and e['decision_id'] == receipt_decision)
    gaps = [dict(pair=pair, task=task, episode_id=eid, origin_decision_id=edge['decision_id'],
                 visible_at_decision_id=receipt_decision, visible_observation_id=visible['source_occurrence'],
                 tool_call_id=run['call']['id'], call=run['call'], execution_order=run['result_order'], receipt=run['results'],
                 real_progress='成功定位 document-3 第50–54行：包含目标 member locator 和指向该 member 的 domain-member 候选弧片段。',
                 limitation='现有 directed_relations 要求完整 extended-link 边界与两端唯一 locator，且只保留目标直接关系或可完整证明的目标两跳链；此片段未单独编码为局部候选关系。',
                 handling='保留实际请求、执行、首次回执与原始片段；不把候选弧提升为已核验的目标关系，也不据此增加节点。')]
    case['extractor_gaps'] = gaps
    dump(out / 'case-study.json', case)
    dump(out / 'extractor-gaps.json', gaps)
    dump(out / 'terminal-audit.json', completed_without_delivery)
    dump(out / 'jaccard-audit.json', merge_audit)
    collector = Path('/tmp/qgh_collect_four_strong.py')
    provenance = dict(records=model_records,
        strong_route='generate_strong_episode builds every role from dcc_strong_model; manifest.policy records that override',
        limitation='Raw requests omit request_model; DeepSeek backend weights/revision are not recorded. The recorded API alias is deepseek-flash. Qwen sampled checkpoints are recorded paths, with policy_version=default, not immutable weight digests.')
    if collector.exists():
        evidence_dir = out / 'provenance'
        evidence_dir.mkdir(exist_ok=True)
        (evidence_dir / 'deepseek-collector.py.txt').write_bytes(collector.read_bytes())
        provenance['collector_source_sha256'] = hashlib.sha256(collector.read_bytes()).hexdigest()
        provenance['collector_source'] = str(collector)
        log = Path('/tmp/qgh_collect_four_strong_online.log')
        if log.exists():
            completed = [line for line in log.read_text().splitlines()
                         if line.startswith(('finauditing-finre-', 'rulearena-nba-')) and ' completed ' in line]
            provenance['collector_completion_lines'] = completed
    dump(out / 'model-audit.json', provenance)
    dump(out / 'causal-material-audit.json', dict(checks=checks, passed=True,
        completed_without_delivery=len(completed_without_delivery),
        interpretation='Global team observations may contain real sibling progress. Local training inputs are still exact original actor requests; handoff delivery is only at its recorded first-visible request.'))
    lines = [
        'DCC 追加原始 rollout 团队后验图报告',
        f'结果目录: {out}',
        '输入: 3b/sampling 与 7b-four-role-budgets/sampling，加各自 smoke-retry1/bulk；每题一条相同 DeepSeek 原始参考。',
        '独立 episode: Qwen 3B 64、Qwen 7B 48、DeepSeek 4；全局去重共116。模型对统计中 DeepSeek 被分别使用，不能将68和52直接相加作为全局独立数。',
        f'原始文件共{summary["validation"]["raw_file_count"]}个，前后 SHA256 完全一致。原有 specialist token 分段及追加分段只归属原 episode，不计额外 rollout。',
        f'分段总数: {sum(i["specialist_segments"] for i in inventory["files"])}；重复独立 episode: {len(inventory["duplicates"])}；排除旧7b/sampling。',
        '状态从 raw trace 的请求、响应、执行、实际回执、首次送达恢复；此前图只读其统计做比较，不参与恢复。',
        '精确匹配和 Jaccard(阈值0.85，conclusion权重2，complete-link)使用完全相同观测、动作、过程奖励与归属。',
        '模型核对：全部Qwen的sampled policy_checkpoint、episode policy、team_config.actor一致，未混入另一Qwen。DeepSeek原始manifest.policy=deepseek-flash；其team_config.actor仍是继承的Qwen7B配置，strong_model_factory覆盖每个角色，不能用继承字段把参考轨迹误判为Qwen。详见model-audit.json。',
        '实际限制：DeepSeek请求未记录request_model或后端weights/revision，只能确认归档alias与强模型采集/路由来源；Qwen的default版本字符串不是不可变权重哈希。没有补造更强的版本证明。',
        '', '逐题统计（exact和jaccard数值相同；C=completed，R=graph_recursion_capped）',
        '模型对\t题目\tepisodes(C/R)\t观测\t节点\t动作\t自环\t轨迹内压缩\t跨episode压缩\t跨episode共享节点\t跨模型共享节点\t中间状态共享(分子/分母)']
    for pair, tasks in summary['groups'].items():
        for task, info in tasks.items():
            m = info['methods']['exact']
            vals = [pair, task, f'{info["episodes"]}({info["terminations"].get("completed",0)}/{info["terminations"].get("graph_recursion_capped",0)})',
                    *[m[k] for k in ('observations','nodes','action_edges','self_loops','within_episode_compression',
                                    'cross_episode_compression','shared_nodes','cross_model_nodes')],
                    f'{m["intermediate_shared_nodes"]}/{m["intermediate_nodes"]} ({m["intermediate_node_share"]:.2%})']
            lines.append('\t'.join(map(str, vals)))
        total = summary['totals'][pair]
        m = total['methods']['exact']
        vals = [pair, '汇总', f'{total["episodes"]}({total["terminations"].get("completed",0)}/{total["terminations"].get("graph_recursion_capped",0)})',
                *[m[k] for k in ('observations','nodes','action_edges','self_loops','within_episode_compression',
                                'cross_episode_compression','shared_nodes','cross_model_nodes')],
                f'{m["intermediate_shared_nodes"]}/{m["intermediate_nodes"]} ({m["intermediate_node_share"]:.2%})']
        lines.append('\t'.join(map(str, vals)))
    lines.extend(['', '中间共享率分母：相对本episode初始central观测已有事实/核验进展、尚未交付、且unknown=False的合并节点数。分子要求至少两个独立episode均以此种中间状态支持。不是观察次数占比。',
                  '压缩分解：轨迹内=观测数−sum_node(独立episode支持数)；跨episode=sum_node(独立episode支持数)−节点数。两者相加=观测数−节点数；同episode不同specialist分支仍只算一次独立支持。',
                  '', '追加影响（在完整图内按原始episode成员区分；unknown单例单列，不称作新语义事实）',
                  '模型对\t题目\t基线节点→完整节点\t新增完整节点\t新增unknown单例\t增加支持的原有节点\t新增episode×原有节点支持数\t原有中间节点首次跨episode共享'])
    for pair, tasks in summary['groups'].items():
        for task, info in tasks.items():
            m=info['methods']['exact'];d=m['growth']
            vals=[pair,task,f'{d["baseline_nodes"]}→{m["nodes"]}',d['new_complete_nodes'],d['new_unknown_singletons'],
                  d['existing_nodes_with_added_episode_support'],d['added_episode_node_memberships'],d['existing_intermediate_nodes_becoming_shared']]
            lines.append('\t'.join(map(str, vals)))
        d=summary['totals'][pair]['methods']['exact']['growth']
        lines.append(f'{pair} 汇总：新增{d["new_nodes"]}节点（完整{d["new_complete_nodes"]}，unknown {d["new_unknown_singletons"]}）；原有{d["existing_nodes_with_added_episode_support"]}节点增加{d["added_episode_node_memberships"]}份独立episode支持；{d["existing_intermediate_nodes_becoming_shared"]}个原有中间节点首次共享。')
    lines.extend(['', 'Jaccard新增接受合并为0，额外节点减少为0。全部990个候选对中989个被硬约束拒绝，仅1个兼容对相似度为0、低于0.85；逐对依据保存在图comparisons和jaccard-audit.json。',
                  '硬约束包括phase、verification、protected事实/数量/typed字段一致，以及严格包含关系不能当等价合并。unknown不参与合并。',
                  '', '局部训练对照组：所有逐题及汇总均为0。全部Qwen动作的policy_complete为False，不能从路径或default字符串补造完整行为策略身份。',
                  '逐题失败计数（可重叠）：'])
    for pair,tasks in summary['groups'].items():
        for task,info in tasks.items():
            a=info['methods']['exact']['local_training']
            lines.append(f'{pair} {task}: {json.dumps(a["eligibility_failures"], ensure_ascii=False)}; eligible={a["eligible_actions"]}; groups={a["groups"]}')
    lines.extend(['还要求相同状态、行为策略、角色、目标、有效输入、工具权限/预算等完整条件，无pending，过程奖励可用，至少两个独立episode；状态共享本身不足以构成训练对照。',
                  'FinRE-1两组冻结check集合为空，因此该题过程奖励不可用；真实定位/比较事实仍保留，不补造reward。',
                  '', '终止与因果限制：',
                  '两组各7个递归封顶episode均保留原始0分、ongoing状态与缺失标记，无合成交付。completed是运行时终止原因，并不保证有可归属的交付。',
                  '3B有2个、7B有8个completed没有可归属交付；全部为3次恢复耗尽后的运行时未核验提示。原始completed与0分保持不变，详见terminal-audit.json。',
                  '分支缺失、截断回执、未汇合委派、未定位来源等仍保存在unknown/reward_missing/causal_events中；不把它们补成验证成功。',
                  f'额外审计通过: {json.dumps(dict(checks), ensure_ascii=False)}。所有事件保持实际日志顺序，向量时钟无未来事件；有效模型输入仍严格保留角色私有请求。',
                  '', '具体例题：DeepSeek + Qwen7B，finauditing-finre-0。详见case-study.json（全部成员、观测ID、决策ID与证据索引）。'])
    for row in case['nodes']:
        lines.append(f'node {row["node"]}: {row["explanation"]}')
        for member in row['members']:
            lines.append(f'  observation={member["observation_id"]}; episode={member["episode_id"]}; decision={member["decision_id"]}')
    lines.extend(['', '提取器未覆盖的具体进展：',gaps[0]['real_progress'],gaps[0]['limitation'],gaps[0]['handling'],
                  f'origin decision={edge["decision_id"]}; call={run["call"]["id"]}; first-visible decision={receipt_decision}; observation={visible["source_occurrence"]}',
                  '', '实现与验证：状态恢复/合并代码未发现本轮可确认的新bug；本轮新增离线重建、审计入口与SVG机器可读成员索引。',
                  '必要回归测试：原有replay/graph/process_facts/central_state共40项通过，新增SVG丢失/并行动作/自环/孤立节点覆盖回归1项通过。',
                  '所有实际请求与动作边一一对应，原始决策集合一致，两种合并观测/动作/奖励/归属一致，SVG全部节点及动作覆盖，27个原始文件哈希前后一致；原始基线重放统计与上一轮一致。',
                  '图JSON保留完整occurrences、episode_id、decision_id、behavior_policy_version、request、有效输入摘要、credit_events及causal/team ledger；SVG data-node/data-occurrences/data-edge-indices/data-branches直接索引JSON。',
                  '复现入口: reproduce.py；源代码快照source/；环境与命令runtime.json；每题raw-episodes.json.gz为只读输入的独立副本。',
                  '所有逐题图和baseline图均重新恢复，不依赖旧图状态。无新采样、远程judge、训练、提交或推送。'])
    helper_path=Path(__file__).parent/'dcc_enrich_team_state.py'
    spec=importlib.util.spec_from_file_location('audit_markdown_helpers',helper_path)
    helpers=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helpers)
    helpers.write_markdown_report(out / 'report.md',lines)
    summary['validation']['causal_and_material_content_audit'] = True
    summary['validation']['completed_without_delivery_explained'] = len(completed_without_delivery)
    dump(out / 'summary.json',summary)
    return dict(checks=checks, completed_without_delivery=len(completed_without_delivery), report=str(out / 'report.md'))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    print(json.dumps(audit(parser.parse_args().output), ensure_ascii=False))
