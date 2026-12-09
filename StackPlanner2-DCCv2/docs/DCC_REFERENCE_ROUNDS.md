# DeepSeek 原生训练集参考采样

两个数据集各建四个独立 inference 目录。FinAuditing 每轮 882 题，NBA 每轮 173 题，共 4,220 个原始槽位。以下是 Bash 正式运行模板。在安装好原生 harness 的环境中执行，模型名和裁判修订填实际部署值。

## 准备固定训练分区

已有对应训练 bundle 时直接设置 FIN、NBA。首次从本机 Release 构建时执行以下命令。export 会同时产出独立 test 分区，后续命令只选 train。

```bash
cd /home/qgh/work/Harness-RL/StackPlanner2-DCCv2
export DATA=/path/to/prepared-bundles
mkdir -p "$DATA"
python scripts/dcc_split.py export --bundle /home/qgh/work/Benchmark/FinAuditing/bundle \
  --definition configs/dcc/splits/finauditing-80-20-v1.json --output "$DATA/fin-split"
python scripts/dcc_preprocess.py export-files --config configs/dcc/preprocessing.finauditing.files.example.json \
  --bundle "$DATA/fin-split/train" --output "$DATA/fin-files-train"
python scripts/dcc_split.py export --bundle /home/qgh/work/Benchmark/RuleArena-NBA/bundle \
  --definition configs/dcc/splits/rulearena-nba-80-20-v1.json --output "$DATA/nba-split"
export FIN="$DATA/fin-files-train" NBA="$DATA/nba-split/train"
```

## 八个 run

在宿主环境设置 DCC_MODEL_API_KEY、DCC_MODEL_BASE_URL 和 DCC_MODEL_NAME。OUT 使用绝对路径。模板采用 temperature 0.7、top_p 1、关闭 thinking、每次响应 4096 token、每题 900 秒和最多 20 个 Central 动作。模型与子代理的配置进入每轮 manifest。不同槽位独立调用，相同答案也计入原槽位。

```bash
cd /home/qgh/work/Harness-RL/StackPlanner2-DCCv2
set -euo pipefail
export OUT=/path/to/reference-runs
: "${DCC_MODEL_API_KEY:?}" "${DCC_MODEL_BASE_URL:?}" "${DCC_MODEL_NAME:?}"
select_dataset() {
  if [[ $1 == fin ]]; then
    export DCC_BUNDLE="$FIN"
    bench=dcc_files
    factory=make_file_plugin
  else
    export DCC_BUNDLE="$NBA"
    bench=dcc_inline
    factory=make_inline_plugin
  fi
  plugin="dcc_harness.preprocessing.native:$factory"
}
for ds in fin nba; do
  select_dataset "$ds"
  for i in 0 1 2 3; do
    run="$OUT/$ds/round-$i/inference"
    resume=()
    if [[ -f "$run/manifest.json" ]]; then resume=(--resume); fi
    rc=0
    python scripts/infer_sp_benchmarks.py --benchmark "$bench" --dataset-plugin "$plugin" \
      --dataset-source internal-80-20-v1 --tasks "$DCC_BUNDLE/public/tasks.jsonl" \
      --run-dir "$run" --rollout-index "$i" --trace-model-calls "${resume[@]}" \
      --thinking disabled --temperature 0.7 --top-p 1 --max-actions 20 --max-tokens 4096 --timeout 900 || rc=$?
    if (( rc != 0 )); then
      [[ $rc == 2 ]] && jq -e '.predictions == .tasks and .completed < .tasks' "$run/report.json" >/dev/null || exit "$rc"
    fi
  done
done
```

相同配置续跑会跳过所有已入 predictions 的题，包括未完成、超时和错误。进程中断留下的 attempt 保留，已持久化的 result 优先恢复。显式给某个 run 的相同命令加上 `--resume --retry-infrastructure`，会为每个已有 infrastructure_error 创建一个独立诊断 attempt。正式 predictions 仍指向原始结果。诊断重试的用量在自己的 result 中单列。

单题诊断沿用同一命令和完整训练 tasks 文件，改用独立 `--run-dir`，并加上 `--smoke-task-id rulearena-nba-comp0-000`。采样入口先验证完整固定划分，再只处理选中的任务。离线评测可直接复用完整 tasks 文件，并按 manifest 选取该题。正式四轮冻结会拒绝诊断 run。

## 对保存的交付评分

继续在上述 shell 中操作。裁判与提取器通过独立 DCC_JUDGE_API_KEY 或私有文件提供认证。下列模板用官方适配器及官方提示，裁判部署可自行指定。NBA 配置 rule_extractor 后输出规则 Precision/Recall，删除该配置及 extraction_attempts 即仅评 Accuracy。每次重评使用新的 EVAL_NAME 和输出目录。

```bash
export EVAL_NAME=evaluation-completed-subset
: "${DCC_JUDGE_MODEL:?}" "${DCC_JUDGE_BASE_URL:?}" "${DCC_JUDGE_REVISION:?}"
for ds in fin nba; do
  select_dataset "$ds"
  if [[ $ds == fin ]]; then spec=finauditing.files; else spec=rulearena-nba; fi
  options="$OUT/$ds/$EVAL_NAME.options.json"
  jq --arg b "$bench" --arg bundle "$DCC_BUNDLE" --arg model "$DCC_JUDGE_MODEL" \
     --arg url "$DCC_JUDGE_BASE_URL" --arg rev "$DCC_JUDGE_REVISION" \
     '.[$b].bundle=$bundle | (.[$b].datasets[][]) |= (if type=="object" then . + {model:$model,base_url:$url,revision:$rev} else . end)' \
     "configs/dcc/evaluation/$spec.example.json" > "$options"
  for i in 0 1 2 3; do
    round="$OUT/$ds/round-$i"
    rc=0
    python scripts/evaluate_sp_benchmarks.py --benchmark "$bench" --dataset-plugin "$plugin" \
      --tasks "$DCC_BUNDLE/public/tasks.jsonl" --run-dir "$round/inference" \
      --output-dir "$round/$EVAL_NAME" --options "$options" --allow-partial || rc=$?
    if (( rc != 0 )); then
      [[ $rc == 2 ]] && jq -e '.status == "evaluation_failed"' "$round/$EVAL_NAME/report.json" >/dev/null || exit "$rc"
    fi
  done
done
```

report 的 expected_tasks、completed_tasks、scored_tasks 分别对应计划、原生完成、有评分输出的题数。部分规则评分同时计入 partially_scored_tasks。裁判无法解析、空 gold、提取失败按对应指标的分母解读。strict 评测可在新目录移除 `--allow-partial`，要求完整划分。

## 冻结原始轨迹并比较合并方法

弱模型使用同一训练 bundle。可选 `--weak /path/to/weak-per-task` 接受按题命名的原始弱轨迹归档，每个文件为 `<task-id>.raw-episodes.json.gz`，需要匹配 context、材料版本、split 与 input_sha256。缺少新身份字段的历史导出需要从原始输入核实。每个数据集的冻结目录只创建一次。

```bash
cd /home/qgh/work/Harness-RL
export PYTHONPATH="$PWD/slime:$PWD/StackPlanner2-DCCv2:$PWD/StackPlanner2-DCCv2/backend/packages/harness${PYTHONPATH:+:$PYTHONPATH}"
: "${EMBEDDING_DIR:?}"  # 已安装的本地语义编码器
for ds in fin nba; do
  select_dataset "$ds"
  python scripts/dcc_freeze_rounds.py --bundle "$DCC_BUNDLE" \
    --round "$OUT/$ds"/round-{0,1,2,3} --evaluation-name "$EVAL_NAME" --output "$OUT/$ds/frozen"
  python scripts/dcc_compare_merges.py "$OUT/$ds/frozen" "$OUT/$ds/comparison" \
    --embedding-dir "$EMBEDDING_DIR" --skip-judge
done
```

每个归档保留原始候选，包括未入选的题次。reference_admission 按原生完成、子任务标量 1.0、有效请求与回执归属、以及能在实际交付中定位到的已核验结论筛选。沿用 dcc_archive 的训练标量，FinRE/NBA 取 Accuracy，FinSM 取 Recall@20，FinMR 取裁判标签 A。正式指标和裁判配置以离线评测目录为准。精确、Jaccard 和本地语义合并使用相同的冻结文件、决策和检查项，图中保存原始文件哈希。
