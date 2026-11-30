# HarnessRL 真实案例：字段恢复、检查项与状态合并

核对日期：2026-11-30。代码为 `Potential-RL` 当前工作区；数据为 `paired-current-team-state-20261130-020321` 的 schema 14 归档。本次仅只读分析原始快照和现有图，没有新采样、judge、训练或重建图。

术语约定：本文以一条独立 rollout 采样轨迹为采样与去重单位；同一轨迹中的角色分支、模型请求和 token 分段不另计一条 rollout。JSON 原字段 `episode_id` 用于标识该原始 rollout，代码字段和归档文件名保留原样。

结论先列明：当前真实数据上，Jaccard 与语义方法相对精确分区均没有新增合并。语义方法能接受人工构造的同义表述控制样例，但没有真实 rollout 的补合成功案例。同时，本例发现了已在精确分区中存在、被语义图继承的任务级终态混同：两个相反的实际答案落到同一节点。

## 案例与可复核位置

选用 **DeepSeek + Qwen2.5-7B，`rulearena-nba-comp0-001`**。题目要求判断操作 A 是否违规，以及涉及哪支球队。此处只分析数据和实现行为，不重新判断 NBA 规则。

数据均位于 [当前结果目录](../../Result/DCC-Formal-20261128/paired-current-team-state-20261130-020321/report.md)：

- [原始 rollout 快照](../../Result/DCC-Formal-20261128/paired-current-team-state-20261130-020321/7b/rulearena-nba-comp0-001.raw-episodes.json.gz)：13 条独立 rollout 采样轨迹，其中 DeepSeek 1 条、Qwen 12 条。
- [精确图](../../Result/DCC-Formal-20261128/paired-current-team-state-20261130-020321/7b/rulearena-nba-comp0-001.exact.json.gz)、[Jaccard 图](../../Result/DCC-Formal-20261128/paired-current-team-state-20261130-020321/7b/rulearena-nba-comp0-001.jaccard.json.gz)、[语义图](../../Result/DCC-Formal-20261128/paired-current-team-state-20261130-020321/7b/rulearena-nba-comp0-001.embedding.json.gz)。
- [精确 SVG](../../Result/DCC-Formal-20261128/paired-current-team-state-20261130-020321/7b/rulearena-nba-comp0-001.exact.svg)、[语义 SVG](../../Result/DCC-Formal-20261128/paired-current-team-state-20261130-020321/7b/rulearena-nba-comp0-001.embedding.svg)。

下文观测编号是该题 JSON 中的 `occurrence`，节点编号是该题的节点 ID；不能跨题直接比较这些编号。末态观测的 `decision_id` 可以为 null，产生它的决策需查对应入边。

## 1. 状态内字段怎么得到，存成什么，检查项怎么产生

### 1.1 从材料到 `located` 事实

本题 `scenario.txt` 的原始材料包括：

```text
第 2 行：Team A has a team salary of $160,000,000;
第 3 行：Team B has a team salary of $130,000,000.
```

该材料的 SHA256/版本为：

```text
18428fdeb16b28fcaeb62bc5d6dd2e3654fe9845aec8794e24ad7cb791b210be
```

强模型 rollout 采样轨迹 为 `deepseek-rulearena-nba-comp0-001-fbf65bf668`。其中读取 scenario 的一次实际工具执行是：

| 项目 | 实际值 |
| --- | --- |
| 工具 | `read_file` |
| 参数 | `path=/mnt/user-data/uploads/scenario.txt` |
| 所属决策 | `d4cecce1de164ea7a8da1a03a006adb0` |
| 调用 ID | `call_00_VOH09tjgUfmZLRvxISOZ9520` |

`dcc_environment._nba` 用任务专用规则从可定位的材料片段中抽取球队薪资；`dcc_replay._supported_progress` 把它写成语义事实：

```json
["located", "team_salaries", ["Team A", "160000000"]]
```

这不是让模型随意填写的状态字段，也不是将整段回复直接做 embedding。它有明确的抽取规则与原文支持。金额去掉千分位，实体保留为 Team A。

源代码：[材料提取器](../slime/slime_plugins/stackplanner/dcc_environment.py)、[支持事实投影](../slime/slime_plugins/stackplanner/dcc_replay.py)。

### 1.2 从回复中的有支持陈述到 `conclusion`

同一强模型 rollout 采样轨迹 的 perception 回复 `0d8047f3abc54f0a9760e3ea4a0efa11` 在实际返回的 artifact 内容中重述了这两条薪资。`material_assertions` 要求球队实体、金额与当前可用材料匹配，再建立 `Finding(scope="team salary", object="Team A")`，其字段是 `fact:value`。

经过数值规范化，状态中出现：

```json
["conclusion", [["team salary", "Team A"], "fact:value"], "1.6E+8"]
```

`1.6E+8` 是十进制数规范化后的字符串，不是另一个薪资值。在强轨迹的观测 4、决策 `2c13a2c873434050901207144eaa53af` 前，节点 2 有 11 项事实，其中包括这两条薪资 conclusion。更早的观测 2、节点 1 有 9 项事实，只有 located 事实，尚无这两条 conclusion。

`located` 与 `conclusion` 在当前设计中属于不同进展类别，所以即使它们涉及相同金额，也不会直接互相替换。

本题全部 143 条观测的 `verification` 都为空。强参考得分为 1 不意味着每个事实都经过核验，更不意味着可以填入 `verification=satisfied`。

### 1.3 实际存储形式

运行时使用不可变 `State`，事实和核验以 tuple 保存；归档时经 `asdict` 序列化为 JSON 数组，整个图压缩为 `*.json.gz`。

例如观测 32 的状态字段如下，`context` 单列说明，其余字段完整列出：

```json
{
  "phase": "delivered",
  "facts": [
    ["located", "contract", ["Player A", "4", "$20000000", "increase", "5"]],
    ["located", "contract", ["Player B", "4", "$35000000", "increase", "5"]],
    ["located", "team_salaries", ["Team A", "160000000"]],
    ["located", "team_salaries", ["Team B", "130000000"]]
  ],
  "verification": [],
  "unknown": false
}
```

它的 `context` 保存数据集 `rulearena_nba`、题目 ID、任务摘要、scenario 版本与 nba-cba 规则版本。`phase=delivered` 来自实际匹配的 `sp_finish` 交付，`unknown=false` 表示没有触发当前恢复完整性缺口，不保证语义抽取覆盖全部任务内容。

外层观测另存：

| JSON 位置 | 内容 |
| --- | --- |
| `occurrences[].state` | 当前语义状态 |
| `occurrences[].episode_id / decision_id / role / branch` | 原始成员身份 |
| `occurrences[].supports` | 每个事实的全部有效证据路径 |
| `occurrences[].boundary` | 原始事件边界、因果时钟、里程碑和势能 |
| `edges[]` | 真实请求、回复、工具执行、回执、奖励及决策归属 |
| `checks[]` | 冻结检查项及证明来源 |

证据身份为 `(source, version, line, column, quote)`。普通 located 薪资事实本例的支持是整份 scenario 窗口；conclusion 的支持可精确到第 2 行对应金额句。两种粒度均保留，不能把整个窗口支持误写成已经存在的精确行级定位。

### 1.4 检查项不是预设的“所有应做事项”

检查项由终局得分达到阈值的强轨迹中可定位的 `Finding` 归纳，经 `_learn` 记录候选及来源，再由 `_freeze_checks` 处理部分发现、冲突和冗余，随后冻结。

Team A 薪资的实际检查项为：

```json
{
  "id": "b613a3165b52a184569f8a11a938ba088afb5a28eeb21ef3e857e6a05d3206ce",
  "scope": "team salary",
  "object": "Team A",
  "fields": [["fact:value", "1.6E+8"]],
  "verdict": "pending"
}
```

其 `proofs[0]` 绑定 scenario 的上述版本、第 2 行、第 0 列、原文 `Team A has a team salary of $160,000,000`，并记录强模型 rollout 采样轨迹、perception 角色、决策 `0d8047f3abc54f0a9760e3ea4a0efa11`。

该 ID 是 `("team salary", "Team A")` 的稳定指纹，证据路径独立存储。检查项不会因为每次引用行号或生产者变化就变成新语义目标。

**本题实际冻结了 34 项：32 项 `source excerpt`、2 项 `team salary`；全部 `verdict=pending`。** 其中还包括章节标题等普通摘录。这说明当前后验检查项较偏向“读到了什么、重述了什么”，没有形成完整的任务级违规推理核验体系。成功答案不会自动生成完整检查清单。

## 2. 状态合并的实际结果

| 指标 | 精确 | Jaccard 0.85 | 语义 0.92 |
| --- | ---: | ---: | ---: |
| 独立 rollout 采样轨迹数 | 13 | 13 | 13 |
| 原始状态观测 | 143 | 143 | 143 |
| 合并节点 | 16 | 16 | 16 |
| 动作边 | 116 | 116 | 116 |
| 自环 | 77 | 77 | 77 |
| 相对精确新增合并 | — | 0 | 0 |

16 个节点包含 13 个完整精确状态类和 3 个 unknown 单例。143→16 的压缩全部由精确状态共享实现；轨迹内压缩 100，跨独立 rollout 压缩 27；7 个跨 rollout 共享节点，其中 3 个跨模型共享；实质中间状态共享为 3/6=50%。这些压缩量是观测/成员计数，不是额外动作或新 rollout 采样轨迹。

可以具体看到：

- **节点 4**：4 项 located 事实，涵盖两支球队薪资和两份合同。15 条观测、4 条独立 rollout 采样轨迹，DeepSeek 与 Qwen 共享。强 perception 的观测 7 / 决策 `aee54418d984435cb59533a58d014562`，与 Qwen Central 的观测 31 / 决策 `4c9bea37f9684bcaab67982c626f7d88` 已在精确层合并。
- **节点 5**：上述 4 项再加 3 条 apron 规则。34 条观测、5 条独立 rollout 采样轨迹，其中 3 个来自原始数据、2 个来自追加批次；同样跨模型共享。强观测 8 / 决策 `8219d04c9fef43c6b153f0156c491f65` 与 Qwen 观测 41 / 决策 `c429a40546df483481289530485ebf99` 是两个可追溯成员。
- **节点 13**：只包含 3 条 apron 规则，是追加轨迹带来的新中间状态，由两条独立追加 rollout 采样轨迹 支持。成员为观测 84 / 决策 `85f7da9b768440719ad0ee4635e3e89e`，以及观测 92 / 决策 `d5a62a2dc12c456eb15178da16d6ac6d`。

追加前 baseline 为 77 条观测、12 个节点；追加后 143 条观测、16 个节点。新增 4 个节点，其中 3 个完整状态、1 个 unknown 单例；3 个原有节点共新增 12 份独立 rollout 对节点的支持。

路径历史修复前本题有 20 个节点，修复后变为 16 个。这是状态表示修复产生的合并，不是语义相似度额外带来的收益。

## 3. Jaccard 实际怎样执行

输入是**去重后的事实三元组集合**，不是原始回复词集合，也不是 embedding。设 `conclusion` 权重为 2，其他事实为 1：

$$
J_w(A,B)=\frac{\sum_{f\in A\cap B}w_f}{\sum_{f\in A\cup B}w_f}.
$$

但当前实现先执行 `_guard` 和字段相容检查：交付阶段、核验签名、事实类别、受保护类型字段和数值条件需兼容；共享字段不能冲突；严格集合包含也被拒绝。只有通过这些约束才实际计算 Jaccard，然后按 0.85 阈值及 complete-link 聚类。

### 3.1 同样事实也可能不合

节点 4 与节点 8 的事实集合完全相同，若单算事实集合则 Jaccard=1。但节点 4 是 `ongoing`，节点 8 是 `delivered`，因此相容检查直接拒绝。这保留了是否真正交付的区别。

### 3.2 用真实节点手算加权 Jaccard

节点 9 与节点 11 都是 delivered，核验均为空：

- 节点 9 有 7 项 located 事实。
- 节点 11 有相同 7 项，再多一项 Team A 薪资 conclusion。

因此裸加权分数为：

$$
J_w(9,11)=\frac{7}{7+2}=0.7778<0.85.
$$

此外，事实类别不同且一方是严格包含，预过滤已拒绝。**归档记录是 `compatible=false, accepted=false`，没有计算出的 `similarity` 字段；0.7778 是本次按真实事实集合复核的公式值，不应伪装成历史已执行的分数。**

本题 13 个完整精确状态类共 78 对，全部在 Jaccard 前置相容检查被拒绝。全批 8 张逐题图共 558 对，只有 1 对通过该过滤，实算 Jaccard=0，其余 557 对未进入打分。当前 Jaccard 没有额外合并，不能只解释为阈值偏高；前置约束也非常严格。

来源：[Jaccard 与预过滤实现](../slime/slime_plugins/stackplanner/dcc_merge.py)。

## 4. 语义有没有补合成功，是否误合

### 4.1 真实轨迹：新增接受为 0

| 模型对 | 题目 | 精确节点 | Jaccard 节点 | 语义节点 |
| --- | --- | ---: | ---: | ---: |
| 3B | FinRE-0 | 5 | 5 | 5 |
| 3B | FinRE-1 | 22 | 22 | 22 |
| 3B | NBA-001 | 17 | 17 | 17 |
| 3B | NBA-006 | 18 | 18 | 18 |
| 7B | FinRE-0 | 12 | 12 | 12 |
| 7B | FinRE-1 | 14 | 14 | 14 |
| 7B | NBA-001 | 16 | 16 | 16 |
| 7B | NBA-006 | 19 | 19 | 19 |

全批语义比较 558 对中，90 对整体余弦达到 0.92，其中 27 对没有祖先关系拒绝标记；继续检查冲突与双向进展覆盖后，最终接受 0 对。这些是按逐题、模型对统计的候选数，不是独立 rollout 采样轨迹数。

本题比较 78 对，12 对整体余弦过线，2 对没有祖先关系拒绝标记，但也没有最终接受。因此，**没有真实 rollout 的“精确不同、语义判断等价并通过”的成功样例，尚不能由本批数据证明语义补合有效。**

### 4.2 一个确实被挡下来的高余弦候选

仍取本题节点 9 与 11：

| 字段 | 实际值 |
| --- | --- |
| 整体余弦 | 0.9557030789 |
| 阈值 | 0.92 |
| `semantic_coverage` | 0 |
| 原因 | `unmatched_semantic_progress` |
| 最终接受 | false |

这对来自不同的独立 rollout 采样轨迹。节点 9 的一个末态是观测 44，其交付决策为 `0b4e60a508804eaca58d0bfc3fc06b57`；节点 11 是观测 61，其交付决策为 `0b378bcdc1454844b7893f4575e0ccd9`。

两者共同的 7 项背景事实使整体余弦很高，但节点 11 多了 conclusion 类别，节点 9 无对应项。当前算法按进展类别要求双向覆盖，所以拒绝。仅按余弦阈值会接受这对；按当前状态契约，它们存在进展类别差异，不应仅因主题相似就合并。

### 4.3 人工控制样例通过，但不能替代真实效果

[controls.json](../../Result/DCC-Formal-20261128/paired-current-team-state-20261130-020321/controls.json) 使用本地真实编码器记录：

- `annual salary is 100 USD` 与 `yearly salary is 100 USD`：整体余弦 0.996310，双向覆盖 0.990704，接受。
- Team A 与 Team B 的同金额陈述：整体余弦 0.959713，但实体锚点不同，拒绝。

控制集合 3 个正例通过、7 个负例拒绝，均标记 `synthetic_control=true, not_an_episode=true`。它说明同义表述能够到达并通过比较器，并不说明真实轨迹中已经找到了这种补合，也不是误合率估计。

### 4.4 不能把“语义新增误合为 0”说成“整张语义图无误合”

本题有一个真实反例。两条 Qwen rollout 采样轨迹 的实际 `sp_finish.summary` 分别是：

| 项目 | 轨迹 A | 轨迹 B |
| --- | --- | --- |
| rollout 轨迹 ID（原字段 `episode_id`） | `sampling.bf5a7514-128d-4d64-bf7b-6e56ee5ec9b8` | `sampling.2fb7db35-5c91-4415-ae76-136f3abf49f7` |
| 交付决策 | `4c9bea37f9684bcaab67982c626f7d88` | `322c8178494a4228ac44dfc2b19d9ac8` |
| 末态观测 | 32 | 71 |
| 实际答案 | Operation A is compliant… | Answer: True. Illegal Operation: A. Problematic Team: A. |
| 已记录终局得分 | 0 | 1 |
| 精确节点 / 语义节点 | 8 / 8 | 8 / 8 |

A 明确称操作合规，B 明确称操作 A 违规、球队 A 有问题。二者都确实交付，原始 final answer 与工具参数相符；差异不是缺失日志推测。

它们恢复出的 `phase/facts/verification/unknown` 却完全相同，就是前面展示的 4 项 located 事实、`delivered`、空核验、`unknown=false`。因此它们先在精确层合并，语义方法没有重新拆分。

原因是当前 `_supported_progress` 的状态投影没有保留这两个最终任务判断。`dcc_environment._nba` 虽有 `claimed_violation/claimed_operation/claimed_team` 的解析逻辑，但这些输出没有在这条状态恢复路径中成为对应的状态字段。`sp_finish.summary` 本身已被回放读取，并非最终答案未存档。

**判断需要分层：**

- 语义阶段额外引入的误合：本批没有新增接受，因而没有这类新增误合记录；接受集合为空，不能估计其真实精度。
- 在当前已提取的四项事实投影下：二者确实相同。
- 若节点要表达“当前任务结论/最终答案是否等价”：该节点把相反答案混同，属于已有的表征遗漏，语义图继承了这个问题。

终局得分不同单独并不能证明状态不等价；这里的直接证据是原始交付判断的极性相反。不能通过把终局分硬塞进状态来掩盖问题，也不能把未经证据核验的最终主张标记为已核验事实。

若后续修复，需要明确保留任务级最终主张的目标、极性和核验状态，或建立独立的主张层，同时继续剥离路径历史。这是本次分析识别出的后续设计问题，本次未修改提取器或重建图。

## 核对范围

本次检查了 8 张逐题图的精确/Jaccard/语义分区、558 对语义比较记录及全部新增接受集合；对主案例核对材料、原始回复、检查证明、状态支持和两条相反实际交付。报告中的原始 JSON 片段和编号均可回查，不将控制样例计入 rollout。

三种方法的分区一致说明语义阶段未增加节点混同；它不证明原有精确分区完整保留了任务语义，也不证明所有被拒候选都不是漏合。本报告没有为全批状态对建立人工等价标签，不能给出召回率或总体误合率。
