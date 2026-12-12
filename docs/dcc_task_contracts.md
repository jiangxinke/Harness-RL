# DCC 任务训练契约与边界

本文说明 DCC 原生数据、奖励、分组、训练及恢复的契约。
源码行号用于定位接口，后续修改可能移动行号。合成 fixture 仅用于检查接口行为，
不能作为真实任务训练、模型质量或部署成功的证据。

## 数据到奖励

| 任务 | 原始数据与转换 | 模型可见输入 | 实际训练奖励与额外资源 |
| --- | --- | --- | --- |
| NBA | `StackPlanner2-DCCv2/dcc_harness/preprocessing/rulearena.py:31,42,76` 校验 pin 的源文件，保留完整 team/player/operations、CBA、原 Boolean/operation/team/rule 标签；原行均为 test。`preprocessing/splits.py:32,90,160` 按同背景场景族分组，再按难度与答案分层导出内部 train/test。 | `pipeline.py:257` 生成 `dcc_inline`；完整场景在 prompt，规则与 context 为中性文件；ID、split、标签不进入 `Task.public_input()`。 | `slime/slime_plugins/stackplanner/benchmark_data.py:236` 的 `dcc_reward` 取原生 accuracy。`evaluation/dcc/rulearena_nba.py:44` 保留官方答案串包含匹配：True 还要求 operation/team，False 匹配原 False 串。训练禁止 rule-extractor 选项；无 RAGFlow、无 judge。完整规则引用指标只能另做离线模型提取，不能用 accuracy 冒充。 |
| CLAUSE | `datasets/clause_data.py:24,85,161` 校验归档、全部文件、固定 split membership、base group 和规范化文本隔离，输出 public/private manifests。训练转换用 `scripts/prepare_benchmark_training.py:17`、`benchmark_data.py:20`；只接收 train、L1、有 gold/group 的原生 Task。 | `datasets/clause.py:35` 通过单个 `document.txt` 提供保留原始 UTF-8/CRLF 的合同；私有 annotation 只在 host。 | `benchmark_data.py:350` 的 `clause_reward` 用原生 JSON schema、句子对齐，再算 alignment-F1 × 匹配组平均 ROUGE-L。空数组/坏 JSON/未完成为零，资源或评分异常是 infrastructure。训练 lexical 资源要求 `nltk==3.8.1`、`rouge-score==0.1.2` 和 pin 的 Punkt/WordNet；`clause_metrics.py:232` 校验版本/资源。正式七指标另需 pin 的 RoBERTa/BERTScore/Transformers，不能与训练代理奖励混称。 |
| FinAuditing / FinRE | `preprocessing/loaders.py:81` 从各子任务 `test.parquet` 读入，严格拆原 query 的 XML/证据、taxonomy、任务说明和问题，单独存 gold。`document_splits.py:16,80` 将跨子任务共享任何证据 hash 的题目连成传递组件，整组件导出内部 train/test。 | `pipeline.py:257` 默认 `dcc`，每题独立 RAGFlow scope；既有 `dcc_files` 变体直接提供原始证据文件，无检索服务；不将测试集改名后训练。 | `benchmark_data.py:268`：FinRE 为原生单题 accuracy；FinSM 为未舍入 Macro-F1@5；FinMR 为官方 A/S/E/C prompt 下 A=1、其余=0。FinRE 的官方 excerpt 导入 `sklearn.metrics` 和 `tqdm`。FinRE/FinSM 无 judge；FinMR 必须显式配置 chat judge，缺服务/无效判分属于 infrastructure。 |

`classification_rewards.py:212,245,250` 是显式可选的训练 shaping：先保留 native accuracy，
再对 NBA/FinRE 使用严格字段/类别 guard 与有界 partial credit，NBA 上限 0.3、FinRE 上限 0.1。
v1/v2 是独立协议；不能把 shaped reward 当官方 accuracy，不能恢复时静默换协议。
CLAUSE 的语法/引用/语义辅助位于原生 Harness，`benchmark_training.py:404,447` 只收集其诊断；
这些诊断不直接修改 reward。输出必须先通过原生完成/来源/交付检查，不能把语法通过当任务成功。

## 两个训练入口的共用边界

公共路径为 `train_stackplanner.py` → `slime_plugins/stackplanner/cli.py:553` →
`slime/train.py` 或 `slime/train_async.py` → rollout custom hook
`slime_plugins.stackplanner.benchmark_training.generate`。
`fully_async: true` 在这个 CLI 中只选择 driver 的整批预取；持续后台 consumer 需要另外选择
`slime.rollout.fully_async_rollout.generate_rollout_fully_async`，两者不能混为同一开关。

`benchmark_training.py:339` 每题先还原并验证私有 Task，向输入 builder 只给 PublicTask，
通过真实 `deerflow.sp.runtime.make_sp_agent` 执行多轮/工具/子 agent；
`433` 提取已接受交付，`444` 调宿主奖励，`452` 将同 episode 奖励分配给全部可训练分段。
同进程 native 全局状态由 `worker_gate`（`82`）串行保护；不能假定增加 asyncio 并发就得到同进程多题并行。
`model_factory.py:276,310` 及共用 `slime/agent/trajectory.py` 管 session、原生 token/logprob/mask 和分段。

公共路径用 `rewards.normalize_by_episode`（`rewards.py:107`）调用
`slime/rollout/reward_normalization.py:32`：GRPO 按 group_index 分题、rollout_id 去重 episode，
排除 removed/无可训练 token 的分段；FP32 同奖严格为零，singleton 不求无定义 std。
随后进入公共 Megatron loss、DP/CP 归一、TIS/监控、optimizer、初次同步、权重屏障和 source checkpoint。
这些修复是否经过完整 DCC GPU 路径仍需真实训练证据。

独立路径是 `torchrun experiments/dcc_20261104/train_lora.py`。
`_episode`（`180`）仍调用同一个 benchmark hook、原生 Harness/adapter 和奖励，
但 `main`（`391`）自行加载 Transformers/PEFT/FSDP、FP32 LoRA、AdamW，直接调用外部 SGLang adapter load/unload。
它不进入公共 Ray/Megatron actor、loss、driver 或 data source。

| 环节 | 独立 LoRA 的实际行为 | 公共修复不能自动覆盖的部分 |
| --- | --- | --- |
| 采样与分组 | `train_lora.py:443,783` 固定 8 题 × 每题 8 条；按完成结果的 index 放回原位置；全部 64 episode 完成后才训练。`mixing.py:138` 轮转 3/3/2 的 dataset 配额；`CoverageSampler:16` 是另一个显式协议。 | 公共 continuous-worker 就绪组先训练、背压、取消与续跑能力不经过这个 loop。LoRA 的 `fully_async` 只重叠下一整批，未实现长尾 partial episode 恢复。 |
| 优势 | `train_lora.py:78` 用 Python 双精度统计、population std；可选 `advantages.py:15` 将 strict-success 标准化、partial-credit 仅中心化。 | 公共 FP32 normalizer 修复不会替换它；它与公共 GRPO 的 sample std 数学尺度也不同。 |
| 分段/loss | `train_lora.py:829` 每个 episode 的全部 mask token 数为 denominator，`562` 自己实现温度缩放的 clipped GRPO loss；`1018` 使用 world/64，最后手动 all-reduce LoRA 梯度并除 world。 | 公共 PPO/REINFORCE++/KL loss、TIS、DP/CP 归一、全 mask 防护、CAPO/OLE hooks 都不在调用链中；配置通过不代表这些算法已支持。它明确只记录 detached old→new KL，并在 `104` 拒绝非零 reference KL。 |
| 发布 | `RolloutPrefetch:40` 最多一批，`937` 先 take/drain，`943` 再 publish，`992` 提交下一批；`310` 导出并在 fleet 上卸旧载新。 | 不经过公共 actor 初次同步、manager pause/drain 或 full-disk coordinator。正确性依赖它自己的发布顺序及每个 serving endpoint 的实际加载结果。 |
| 恢复 | `1123` 保存 adapter、optimizer、已消费 sampler/RNG 到完整目录；`90` 限制 reward/advantage/sampling 协议变更。 | 不经过公共 source/consumer checkpoint；在途预取/工具进程不保存。重启会从消费后的 sampler 重新采样；不能声称跨重启工具恰好一次，或复现未中断运行的旧策略预取轨迹。也未保存全部 torch/CUDA RNG。 |
| 统计 | `mixing.py:185` 按 dataset 记录奖励、完成率、空答案、组内方差；`train_lora.py:1065` 记录梯度、adapter delta、耗时、版本 lag。 | 诊断和 optimizer.step 调用本身不证明有效学习；真实验收还须非零有限梯度、参数变化与实际更新计数。 |

## 测试集隔离的结论与缺口

NBA/FinAuditing 的实际转换在 `benchmark_data.py:110,177` 强制显式 `train` bundle，自动读同级 test，
验证 split-definition、两分区 ready bundle、ID/group、证据 hash 无交集、private label 与 public-input hash。
重建每条样本时再核验 source_task/protocol/plugin/bundle。
不提供 test 分区不能绕过校验。固定内部划分是 NBA 173/43、FinAuditing 882/220；
FinAuditing train 内含 FinRE 352、FinMR 266、FinSM 264，定义位于
`StackPlanner2-DCCv2/configs/dcc/splits/`。
这些从原官方 test 数据构建的内部划分，不能再称官方独立 test。

CLAUSE 固定 bundle 的原生 prepare 会验证 4025/501/500 的划分和源 membership，
训练转换若传入 `--held-out`，会检查 ID、base group、精确文档重合；
但 `--held-out` 默认为空（`scripts/prepare_benchmark_training.py:19`）。
任意手写、重标 split 的 Task 只要满足局部 schema/hash 就没有外部 held-out 可比较。
因此可信原生 bundle + 固定 manifests + 显式 validation/test 是隔离成立的条件，不能只凭 `split=train` 宣称成立。
两种 trainer 共用此限制。

独立评测 `experiments/dcc_20261104/evaluate.py:513` 要求 `training_use=false`、唯一固定 ID，
拒绝 train；full-test 模式要求完整且仅 test 的集合。`538` 在评分端单独绑定 CLAUSE 私有标签。
它不反向审计实际训练历史；selection 的声明不能证明没有对测试集调参。
公共 `benchmark_training.generate(..., evaluation=True)` 仍先做 train-only reconstruction（`359`），
并在 `360` 拒绝非 train，不能直接拿此 hook 做 held-out test rollout；应走独立原生推理/离线评分路径。

采样与版本边界：

- benchmark 入口在 worker/tool 执行前复用共享
  `sampling.validate_builtin_sampling`；配置检查覆盖点与冒号两种入口写法。
  没有 nucleus replay 时，训练拒绝有效配置或单次调用的 `top_p != 1`；
  eval 保留原定义。独立 LoRA 也接入相同 guard，详见下文。
- HF 目录和 adapter 名只能表示 checkpoint 或 episode/batch 身份，不能证明每次模型调用
  的真实行为策略版本。逐调用版本、跨重启策略滞后和未中断轨迹等价性必须另行核验。
- 独立 LoRA 的零方差重采样是显式、有界的可选策略，默认不启用。
  它不经过公共 continuous-worker 或公共 source checkpoint。

## 最短真实 Qwen 训练切片

准备原生 NBA 数据时，先核对公开来源 pin、完整源文件与许可，再复用
`StackPlanner2-DCCv2/dcc_harness/preprocessing/rulearena.py` 和固定 split exporter。
由原生 exporter 生成私有 train/test bundle，再用
`scripts/prepare_benchmark_training.py` 导出仅 train 的 JSONL。
保持完整规则、场景族隔离、标签及 protocol，不把 gold 或 test 写入模型可见输入。
公开来源与划分定义位于 `StackPlanner2-DCCv2/configs/dcc/`。

可复现训练需要以下输入与服务：

- 可用 Qwen 模型及匹配 tokenizer，由配置指定模型路径。
- 完整且互相隔离的原生 train/test bundle、训练 JSONL 与匹配的 reward 配置。
- 原生 StackPlanner runtime 及相应轻量/训练依赖；使用项目提供的安装说明，
  不以 stub 替代真实 Harness 导入或外部评分。
- 由调度者提供可访问的 actor/rollout 资源和服务地址。冻结角色需要独立、可用的模型服务；
  其权重、身份和请求路径必须与可训练 actor 隔离。
- 有界的 episode、工具、上下文和响应预算。规则读取及交付仍需通过原生完整验收，
  不以截断必需来源、放松奖励或跳过完整覆盖来规避预算问题。

先准备配置并验证，再使用已有训练入口：

```bash
python train_stackplanner.py --config "$TRAINING_CONFIG"
```

`TRAINING_CONFIG` 使用本地私有配置；模型、数据、runtime、输出目录、服务地址和
资源拓扑均由该配置及调度环境提供，不能从本说明推断具体机器或部署已经就绪。
选择 native benchmark hook、原生数据转换和奖励；持续后台采集另选 native
fully-async consumer，不能只依据 driver 的预取开关判断启用。

完整恢复需要 native model/optimizer/RNG、source/consumer、分组和 publication 状态。
HF 导出只用于模型权重，不等价于完整恢复。恢复必须核对源协议与身份、已消费和
ready 队列、历史 token/logprob/mask/版本及原生 optimizer 更新，不能重标历史版本。
实际可行性仍取决于依赖、资源放置、checkpoint 可见性及原生完整任务链路。

## CPU 契约检查与依赖

使用项目依赖环境，按原生脚本文档设置源码导入路径；下列命令不包含本机环境路径：

```bash
python -m pytest -q tests/test_dcc_task_contracts.py
python -m pytest -q tests/test_dcc_lora_sampling_policy.py
```

契约 fixture 检查 train/test bundle 的路径与身份、固定划分及训练样本重建；
采样 fixture 检查 opt-in、轮次上限、零方差 skip、预算和恢复协议。
这些测试只说明合成输入下的接口行为，不证明 GPU/Ray、模型服务、原生真实任务
完成、有效学习或外部评分成功。

原生 NBA/FinAuditing 数据读取及奖励可能需要 `python-dotenv`、`pydantic-settings`、
`scikit-learn` 和相应 LangChain/LangGraph/OpenAI 依赖；具体以原生包声明和使用的
任务入口为准。FinMR 的 judge、RAGFlow 路线的检索服务与 CLAUSE 的 pin 资源另有要求。
缺失依赖或服务应记录为未验证/基础设施失败，不伪装为任务零分或成功。

## 独立 LoRA 的零方差采样与 actor guard

`experiments/dcc_20261104/train_lora.py` 使用自己的
优化、发布和恢复循环；上述逐调用 weight-version 证明及其他公共修复的边界继续适用。

默认每个预算 step 只收集一轮 8 题 × 8 条 trajectory。组内优势全零时，原始 rollout 仍落盘，
metrics/status 标明 `zero_variance=true`、`skipped_update=true`；跳过 `optimizer.step()`，
即使 AdamW 已有动量也不会用零梯度再改参数。空优化批次的 KL 和 logprob difference 为 null。
原来的有界重采样改为显式 `--resample-zero-variance`，
并以正整数 `--max-rollout-attempts` 限制每个 step 的总轮数（含第一轮，默认上限 8）。
仅设置上限不会启用重采样；启用后达到上限仍无方差，会保留全部原始轮次并停止诊断，沿用旧实验的耗尽行为。
基础 reward、标签、优势公式、每题分组、混训配额和固定评测划分保持原定义。

`--steps` 是总 rollout-round 预算位置：默认零方差轮次也消费一个 step，最多收集
`64 × steps` 条完整 episode；显式重采样时上界为 `64 × steps × max_rollout_attempts`。
基础设施失败的既有有限重试独立记录，未完成请求的 token 消耗不计入这些完整 episode 计数。
问题采样与 cosine LR 仍使用该轮次位置；不会为了补齐成功更新数无限取新题。
metrics 的 `step/completed_rounds` 和 recovery 的 `step` 表示已消费预算位置，
`completed_updates` 表示实际执行 `optimizer.step()` 的次数；仍须结合有限梯度和 adapter delta 判断更新是否有效。
`rollout_attempts/sampled_episodes/sampled_episodes_total` 显示本 step 的轮数、完整 episode 数和累计数。
终态为 `sample_budget_exhausted`；`TRAINING_COMPLETE` 内容改为实际 optimizer 调用次数，允许为 0。
依赖旧 `step` 或该文件判断“学了多少步”的外部分析应改读 `completed_updates`。

每轮（包括 skip）checkpoint 保存已消费 sampler 状态、实际更新数、累计 episode 数和
`zero_variance_sampling` 策略。恢复校验禁止静默切换该策略；没有策略字段的历史 checkpoint
按原先的“启用、最多八轮”处理，需要显式 opt-in 才能恢复。历史 checkpoint 未记载的累计 episode 数保持 null。
恢复时 `--steps` 仍是总预算终点，例如恢复 `step002` 并指定 `--steps 3`，只再消费一轮。

旧实验迁移命令如下；`TORCHRUN_ARGS` 复用已有节点/rank 配置，数据、endpoint、协议和 run ID 使用原值：

```bash
torchrun "${TORCHRUN_ARGS[@]}" experiments/dcc_20261104/train_lora.py \
  --config "$LORA_CONFIG" --server "$ACTOR_SERVER" --steps "$ROUND_BUDGET" \
  --resample-zero-variance --max-rollout-attempts 8
# 恢复旧 checkpoint 时，在同一命令中再加 --resume "$OLD_RECOVERY"。
```

省略这两个重采样参数即为新的默认策略；从旧策略改用默认策略应开独立新 trial。
actor 的 `top_p` 现在复用共享 `slime_plugins.stackplanner.sampling.validate_builtin_sampling`：
主配置和每个 row-specific 配置都在加载 ML 模型前校验，worker 在 adapter 创建前复查。
无 nucleus replay 时训练 `top_p != 1` 被拒绝；eval 沿用已有采样定义。
这不补齐独立 LoRA 未经过的公共 optimizer/loss/恢复能力，也不证明逐调用版本重放。
