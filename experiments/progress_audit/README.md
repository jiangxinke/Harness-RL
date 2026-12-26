# Harness-RL 局部证据共享（冻结版）

[Proposal 第 2、3.1 和 8.1 节](../../../HarnessRL_Method_Design.md)给出规则和评价边界。[正式方法](../../slime/slime_plugins/stackplanner/evidence_share.py)为每条轨迹的每个分支单独维护 Ledger。[DCC 重放](../../slime/slime_plugins/stackplanner/dcc_replay.py)将默认候选的来源写入根分支 evidence_links。实验目录仅负责数据读取与评估。先用 decide 查询当前批次，全部查询结束后调用 commit。Candidate.accept() 默认只接受严格规则。传入从独立数据校准得到的动作类型时才放宽条件。返回值只用于提出证据候选，不能直接转移动作、势值或奖励。

## 自然重复动作

按同分支的完整动作键匹配。表中每格为有效命中数 / 候选数。命中要求回执逐字一致，且未识别为错误。分母为各方法实际接受的候选数。

|数据|轨迹|重复对|历史稳定且上下文相同|默认规则|两折校准|
|---|---:|---:|---:|---:|---:|
|DCC|112|110|5 / 11|5 / 5|31 / 31|
|WideSearch|200|511|132 / 138|132 / 132|244 / 245|
|ALFWorld|336|315|7 / 7|21 / 21|39 / 39|
|合计|648|936|144 / 156|158 / 158|314 / 315|

共 538 对回执相同且未识别为错误，另有 84 对重复报错。基线接受了其中 8 对报错，另有 4 对文本不符。校准版在 WideSearch 有 1 对文本不符。各数据源按轨迹枚举顺序奇偶分折，合并训练折后按工具名或动作首词统计，通过基础检查的至少 10 对且无不同回执才可扩展。每折只用另一折的统计。开发时已接触这些数据，题目可跨折，不能解释为盲测泛化。

## 受控证据查询

每组用种子 42 打乱符合条件的轨迹，取 16 条。每条取同一分支最早连续三个动作互异且回执互异的窗口。分别删除或隐藏前两条之一，查询前两条之一，保持末条不变。每格为误合并数 / 误拆分数，分母各为 64，同一窗口的样本相关。

|表示和判定|DCC|WideSearch|ALFWorld|
|---|---:|---:|---:|
|末条观测|64 / 0|64 / 0|64 / 0|
|MiniLM 历史向量|48 / 16|59 / 5|60 / 4|
|Qwen 历史摘要|35 / 29|38 / 26|33 / 31|
|抽取事实集合|34 / 30|41 / 23|32 / 32|
|仅可见事实集合|4 / 60|18 / 46|0 / 64|
|动作相关事实|4 / 0|18 / 0|0 / 0|
|摘要和原始动作绑定|0 / 0|0 / 0|0 / 0|

Qwen2.5-1.5B-Instruct 贪心生成最多 12 个 token，单条事实输入取前 110 字符，历史中每条取前 50 字符。all-MiniLM-L6-v2 使用均值池化和余弦阈值 0.90。动作键按构造唯一，末条始终相同。此对照只检验证据定位。自然重复实验不使用这些模型。

## 复现

从实验目录执行，使用本地 conda 环境。输入为 Result 中固定的 DCC Formal 八份原始归档、工作区 WideSearch 的 trajectory_index.jsonl 和对应日志、Result/progress_audit/alf.parquet。后者来自 [AgentInstruct ALFWorld](https://huggingface.co/datasets/zai-org/AgentInstruct/viewer/default/alfworld)，SHA256 为 d272314940a75333b65885cb9f6e7427340f63ddb15adf2242b2f82bf32c1dd6。具体路径见 adapters.py。模型父目录可用 MODEL_ROOT 指定。

```bash
export PYTHONPATH="$PWD/../../slime"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=10 TOKENIZERS_PARALLELISM=false
PY=../../../conda/envs/harness-rl/bin/python
$PY -m pytest -q ../../tests/test_sp_evidence_share.py ../../tests/test_sp_dcc_replay.py
$PY evaluate_share.py
$PY probe.py
```

两个入口分别写入 [natural.json](../../../Result/progress_audit/natural.json) 和 [probe.json](../../../Result/progress_audit/probe.json)，不落盘逐条推理文本。冻结清单见 [freeze.sha256](../../../Result/progress_audit/freeze.sha256)，从工作区根目录运行 sha256sum -c Result/progress_audit/freeze.sha256 校验。

## 相关独立对照

以下仅保留先前实验的汇总，口径不同，不并入主表。

- DCC 824 次决策的逐前缀重放，已检查的 PFV 与支持摘要均无漂移。另按角色、调用名和去除 description 的参数配对，254 个非初始跨轨迹访问对均返回相同文本。增加 PFV 约束保留 151 对，增加规范化历史约束保留 0 对。缺少负例。
- NBA 定版规则读取留出 74 题，公开原文切片与跨题组合都命中 1298 次。局部区间覆盖实验的 1098 个片段中，经验菜单判正的 846 个片段有 293 个在允许长读取的压力对照中变为零。考虑任意允许的区间组合后，同图与独立端点分别确认 545、544 个片段。该诊断目标只衡量全文收集，不能推断正式 RL 收益。
