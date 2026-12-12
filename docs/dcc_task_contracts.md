# DCC 任务训练契约审计（2026-12-12）

范围是 DCC 合并中的工作树；只审查真实入口，新增独立 CPU 契约测试。
没有启动 GPU、Ray、模型服务、RAGFlow 或外部评分，也没有把 fixture 的正确答案当作真实任务训练结果。
下述行号对应审计时源码；公共合并及后续修复可能移动行号。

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

审计基线发现的限制及后续修复：

- `benchmark_training.generate:334` 丢弃 sampling_params，未经过 `generate.generate:336` 新加的
  effective top-p 拒绝逻辑；`config.py:321` 的检查只匹配原 generate 点路径，benchmark 点/冒号路径均绕过。
  LoRA 的重算（`train_lora.py:580`）只有全词表温度 softmax，不具备 nucleus replay。
  主控已先在主分支提交共享 `sampling.validate_builtin_sampling`，再由 DCC benchmark 入口在
  worker/tool 执行前复用；配置检查同时覆盖 benchmark 的点与冒号路径。训练拒绝有效 args 或
  单次调用 top_p!=1，eval 保留原行为。独立 LoRA 尚未接入此修复，不能把公共 guard 视为覆盖它。
- `benchmark_training.py:374` 仍用 HF 目录作 model_version，`agent/trajectory.py:28` 的 TurnRecord
  无逐调用 weight-version 字段。LoRA 在 `train_lora.py:234` 事后把 sample.metadata.model_version 改为 adapter 名，
  并记录 batch policy version；这是依赖自有屏障的 episode/batch 标识，不是逐模型调用的版本证明。
- `train_lora.py:783,883` 固定对零方差 round 重采样，最多八轮，无显式 opt-in。
  这是旧实验现存行为，与本轮任务要求“改变采样分布的策略只显式可选”有差距，需独立修复/对照。

## 最短真实 Qwen 训练切片

优先 NBA inline + 公共 trainer：没有 RAGFlow 或 judge；现成 `clause_central.yaml` 可复用 Qwen3-8B 架构，
显式覆盖 NBA 数据与 `dcc_reward`。本机已只读确认
`/home/aiscuser/data/eg/models/Qwen3-8B` 有 config/tokenizer 和五个 safetensors 分片，
config 为 36 层、hidden=4096、FFN=12288、Qwen3 dense。
该工作树没有 `data/`、`models/`、`third_party/` 或 `.benchmark-data`；没有在本侧任务验证 Megatron 转换权重、
GPU训练环境、可用分配、Ray/SGLang/frozen 服务或跨节点共享路径。
不能因模型目录存在就声称可立即训练。

本地 NBA 数据候选与缺失证据（2026-12-12，只读检查）：

| 候选 | 检查结果 |
| --- | --- |
| `/home/aiscuser/zzx/SP/{harness/Harness-RL,potential/Harness-RL,sprl-1212-worktrees/DCC}/StackPlanner2-DCCv2/.benchmark-data/rulearena-nba-v1/bundle/public/tasks.jsonl` | 三处均不存在；Release 尚无本机已安装证据。 |
| 上述三个根目录下 `StackPlanner2-DCCv2/.benchmark-data/rulearena-nba-80-20-v1/{train,test}/public/tasks.jsonl` | 六个 manifest 均不存在；不能复用手册所述的已导出 173/43 划分。 |
| 上述三个根目录下 `dcc-data/nba_train.jsonl`、`data/nba_train.jsonl`、根 `.benchmark-data` | 均不存在。 |
| `/home/aiscuser/data/eg` | `public` 仅见 `squad-v1.1-20261204`；相关 authoring/preparations manifests 的文件名属于 SQuAD 工作流，没有 NBA bundle 的路径证据。未读取这些私有 manifests 内容。 |
| DCC 与 `potential/Harness-RL` 的 `StackPlanner2-DCCv2/configs/dcc/{releases,sources,splits}/rulearena-nba*.json` | 存在，分别是包 pin、上游文件 pin、固定划分定义；这些描述不是数据 bundle。 |

搜索覆盖 `/home/aiscuser/data/eg` 和 `/home/aiscuser/zzx/SP`，使用 `rg --files --hidden --no-ignore --follow`，
排除 `.git/node_modules/.venv/__pycache__`；没有找到 `rulearena-nba-v1.tar.gz`、NBA `tasks.jsonl`、
`nba_train.jsonl` 或源文件 `comp_0/1/2.json`、`reference_rules.txt`、`auto_test.py`。
未打开 gold、未打印私有样本、未下载数据。
`docs/NBA_training.md:169` 的“服务器已安装”是既有文档记录，未提供可在本机核实的绝对安装路径；
其 `$DCC_WORK_ROOT` 仍为占位符。因此本侧结论是上述搜索范围内缺少数据，不能断言所有挂载或远端均无数据。

准备数据复用现有 CLI，输出到新私有目录（以下命令未执行）：

```bash
export DCC_ROOT=/absolute/path/to/Harness-RL
export DCC_DATA_ROOT=/absolute/private/new-dcc-data
export PYTHONPATH="$DCC_ROOT/slime:$DCC_ROOT/StackPlanner2-DCCv2:$DCC_ROOT/StackPlanner2-DCCv2/backend/packages/harness"
python "$DCC_ROOT/StackPlanner2-DCCv2/scripts/dcc_preprocess.py" download \
  --release rulearena-nba-v1 --output "$DCC_DATA_ROOT/nba-release"
python "$DCC_ROOT/StackPlanner2-DCCv2/scripts/dcc_split.py" export \
  --bundle "$DCC_DATA_ROOT/nba-release/bundle" \
  --definition "$DCC_ROOT/StackPlanner2-DCCv2/configs/dcc/splits/rulearena-nba-80-20-v1.json" \
  --output "$DCC_DATA_ROOT/nba-split"
python "$DCC_ROOT/scripts/prepare_benchmark_training.py" \
  --tasks "$DCC_DATA_ROOT/nba-split/train/public/tasks.jsonl" \
  --bundle "$DCC_DATA_ROOT/nba-split/train" --output "$DCC_DATA_ROOT/nba_train.jsonl"
```

下载复用已 pin 的 195463-byte Release 描述与 SHA-256（`configs/dcc/releases/rulearena-nba-v1.json`）；
已有归档可用 `--archive` 离线安装。下载权限和网络未验证。无需下载整个 NBA 源仓库，也无需执行原 auto_test.py。
在 repo 根目录，使用已验收 GPU 环境、转换 checkpoint 和实际服务地址，最小真实更新命令可由
`docs/NBA_training.md:194` 的 TRAIN_ARGS 原样构造，并指定：

```bash
python train_stackplanner.py --config configs/clause_central.yaml \
  --run-id UNIQUE_RUN_ID --mode central-only \
  --stackplanner-path "$DCC_ROOT/StackPlanner2-DCCv2" \
  --deer-flow-config-path "$DCC_ROOT/StackPlanner2-DCCv2/configs/stackplanner_benchmarks.yaml" \
  --megatron-path "$MEGATRON_ROOT" --hf-checkpoint "$QWEN3_MODEL" --tokenizer "$QWEN3_MODEL" \
  --reference-checkpoint "$QWEN3_TORCH_DIST" \
  --data-path "$DCC_DATA_ROOT/nba_train.jsonl" \
  --reward-function slime_plugins.stackplanner.benchmark_data:dcc_reward \
  --reward-config "{\"bundle\":\"$DCC_DATA_ROOT/nba-split/train\"}" \
  --frozen-model "$FROZEN_MODEL_NAME" --frozen-base-url "$FROZEN_BASE_URL" \
  --ray-address "$RAY_ADDRESS" --output-root "$DCC_RUN_ROOT" \
  --data-limit 2 --train-steps 2 --samples-per-prompt 4 --rollout-batch-size 1 \
  --checkpoint-save-mode weights_only --no-dry-run
```

这条命令继承 YAML 的单节点训练 TP2 与独立 rollout 资源配置；资源不足时要按已分配拓扑配置
`num_nodes/gpus_per_node/TP/PP/CP`、rollout 分卡以及路由/引擎端口，不能把此示例认作双机验证。
`weights_only` 仅验证更新和导出；中断恢复验收必须另用 `full`。
actor/frozen/辅助模型必须支持工具调用，frozen endpoint 需要所有 rollout 节点可达，
模型、native source、数据 train/test bundle 和输出路径也必须按实际节点可见。
公共 `slime/tools/convert_hf_to_torch_dist.py` 是已有转换入口，不能把原 HF 目录直接当 torch-dist。
若采用独立 LoRA 路径，还须 PEFT/FSDP、兼容的 Qwen3MoE 环境与模型、可动态 load/unload LoRA 的 SGLang 服务，
以及至少八道可用训练题；现有脚本按 Qwen3MoeDecoderLayer wrap/优化，不能直接把本机 dense 8B 当已验证替代。

FinRE-only 也可走既有 `dcc_files`、无需 judge/RAGFlow；必须先从原固定 FinAuditing 分区导出文件 transport，
保留同级 test/definition，再在私有 train manifest 选择 FinRE 后用原转换 CLI。
默认 FinAuditing 三任务混训仍需 RAGFlow 及 FinMR judge，不能因最前两题是 FinRE 就认定另外两任务服务已验收。

## 独立 CPU 验证与依赖

新测试 `tests/test_dcc_task_contracts.py` 直接使用真实 native prepare/render/split/label/scorer，
不替换 Harness 模块、不伪造外部判分。合成 NBA inline/FinRE files fixtures 不需要 RAG 索引；
测试还在训练 context 缓存预热后修改同级 test 的证据或标签，验证重新取样被拒绝。
另用真实 `dcc_harness.data.load_tasks` 验证独立评测 full-test 的完整集合、train 排除和源 fingerprint；
既有同类 selection 单测替换了该模块，本测试补足这个实际 loader 的契约缺口。

```bash
export PYTHONPATH="$PWD/slime:$PWD/StackPlanner2-DCCv2:$PWD/StackPlanner2-DCCv2/backend/packages/harness"
PYTHONDONTWRITEBYTECODE=1 /tmp/sprl-1212-cpu/bin/python -m pytest -p no:cacheprovider \
  tests/test_dcc_task_contracts.py -q
PYTHONDONTWRITEBYTECODE=1 /tmp/sprl-1212-cpu/bin/python -m pytest -p no:cacheprovider \
  experiments/dcc_20261104/test_mixing.py \
  experiments/dcc_20261104/test_classification_advantages.py \
  experiments/dcc_20261104/test_coverage_sampling.py \
  experiments/dcc_20261104/test_training_async.py -q
```

主控统一补齐正常依赖后，新测试结果为 **8 passed，2.46s**，没有 stub/skip。
此前真实 FinRE scorer 的缺失依赖定位到 `sklearn`，没有修改官方 scorer 来绕过。
四组既有独立 LoRA 测试 **36 passed，0.57s**。
两个公共 benchmark 测试由主控统一运行，本侧任务未重复运行。

`tests/test_sp_benchmark_data.py` 的轻量依赖为 pytest、PyYAML、Pydantic 2、python-dotenv、
pydantic-settings，以及 FinRE excerpt 的 scikit-learn/tqdm、judge callback HTTP 契约测试的 openai/httpx。
`tests/test_sp_benchmark_training.py:14` 会另启隔离 pytest；还需 langchain-core、langchain、
langgraph、langchain-openai、jsonschema、torch、aiohttp、Transformers 及其正常依赖。
递归查看 native eager-import 链的 183 个本地模块，外部顶层为 dotenv/jsonschema/langchain/
langchain_core/langchain_openai/langgraph/openai/pydantic/yaml；动态工具分支仍以实际 traceback 为准，
不据此安装整套 frontend/Gateway/CUDA 依赖。

注意 Python 发行包名是 `python-dotenv`（import dotenv）、`scikit-learn`（import sklearn）、
`PyYAML`（import yaml）。实际 traceback 已定位
`StackPlanner2-DCCv2/dcc_harness/evaluation/dcc_official/finre.py:13` 的 sklearn 导入。
`tests/conftest.py` 对父进程的 sys.path 注入不会自动传到转换 CLI 子进程，三条绝对 PYTHONPATH 必须导出。
现有 data 测试的 `lexical_resource` 只替换 TextMetrics，不能据其通过声称真实 NLTK/ROUGE/BERT 资源可用；
FinMR/NBA 提取相关已有 fake HTTP 测试也不是外部服务验收。

## 后续：独立 LoRA 的零方差采样与 actor guard

本段记录前述基线审计后的修复。`experiments/dcc_20261104/train_lora.py` 仍使用自己的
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
主配置和每个 row-specific 配置都在加载 ML 模型前校验，worker 在 adapter 创建前复查，
并向 benchmark hook 传递有效 `rollout_top_p`。训练 `top_p != 1` 被拒绝；
frozen/eval 的既有采样设置保持原语义。这里只补全 nucleus replay 缺失时的拒绝路径。

验证：此前四组独立测试基线 **36 passed，0.57s**；新增
`tests/test_dcc_lora_sampling_policy.py` **29 例**与四组基线合跑 **65 passed，5.41s**。
新增测试执行真实 `main()` 的预算/采样/持久化/优化循环，用真实 CPU tensors、AdamW 和 PPO loss，
在模型、分布式通信与 serving 边界使用明确的 fixtures；这不是原生 Harness 或 GPU/服务集成验收。
覆盖同步与整批预取、全零批次恢复、已有动量时跳过更新、零/非零批次的实际更新计数、
显式重采样成功/耗尽、旧 checkpoint 策略迁移、row-specific/worker guard，以及 stdlib 隔离进程中
在任何 ML/agent runtime 导入前拒绝不支持的 actor top-p。

```bash
PYTHONDONTWRITEBYTECODE=1 /tmp/sprl-1212-cpu/bin/python -m pytest -p no:cacheprovider \
  tests/test_dcc_lora_sampling_policy.py \
  experiments/dcc_20261104/test_mixing.py \
  experiments/dcc_20261104/test_classification_advantages.py \
  experiments/dcc_20261104/test_coverage_sampling.py \
  experiments/dcc_20261104/test_training_async.py -q
```

沿用上文三条绝对 PYTHONPATH；未启动 GPU、Ray、模型服务或外部评分，未新增依赖。
