<div align="center">

# Harness-RL

### Black-Box Reinforcement Learning with Action-Args Decoupling for Central-Agent Multi-Agent Harnesses

[![Paper](https://img.shields.io/badge/arXiv-2608.29641-b31b1b.svg)](https://arxiv.org/abs/2608.29641)
[![Python](https://img.shields.io/badge/Python-3.12-3776ab.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](slime/LICENSE)

Official implementation of **Harness-RL**, accepted at PCC 2026.

</div>

Harness-RL trains language-model agents inside a central-agent multi-agent
harness without flattening the execution into a single token sequence. It
constructs black-box trajectories from interface calls and session prefix trees,
then applies **Conflict-Aware Policy Optimization (CAPO)** to route gradients
from action tokens and argument tokens to their corresponding parameter
subspaces.

The implementation supports central-only training and joint multi-agent
training. StackPlanner provides the production agent harness, while slime
provides distributed rollout, SGLang serving, Megatron training, checkpointing,
and weight synchronization.

## 从这里开始训练（DCC 分支）

`DCC` 统一维护原 `tmp`、三任务混训、CLAUSE 引用／取消／语法修复和 NBA／FinRE 奖励修复。新训练默认异步；公共训练器、原生 Harness 和数据集入口直接共享同一份代码。

当前链路：任务数据 → 原生 SP2.0 Central／子 agent → 数据集奖励 → SLIME／Qwen 参数更新。
DeepSeek 官网 API 用于独立评测，Qwen 本地权重用于训练。

| 数据集 | 训练操作手册 | 额外依赖 |
|---|---|---|
| CLAUSE | [CLAUSE 训练](docs/clause_training.md) | 本地评分资源，自定义训练奖励 |
| FinAuditing | [FinAuditing 训练](docs/FinAuditing_training.md) | RAGFlow；FinMR 需 Qwen judger |
| NBA | [NBA 训练](docs/NBA_training.md) | 本地规则与题目，不需要 RAGFlow／训练 judger |

按下面顺序操作，不要直接 `make train`：

1. **取得代码**：按下方 Installation 克隆 DCC 分支。
2. **准备环境和模型**：按下方 Installation 构建环境并准备 Qwen3 HF 权重及 Megatron 转换基座；模型与数据不在 Git 中。
3. **准备数据**：依照所选手册准备固定训练划分，保留的 test 分区不进入训练。FinAuditing 的 882／220 内部划分来自上游 test；训练后不能将其结果称为官方 held-out 成绩。CLAUSE 新部署先参考 [数据和资源准备](StackPlanner2-DCCv2/docs/clause_quickstart.md)，再运行 `scripts/prepare_benchmark_training.py --help` 中的数据转换入口。
4. **按手册顺序执行**：加载环境 → 选空闲 GPU → 检查冻结模型服务及 Ray 绑卡 → 配置数据／评分服务 → 生成 `TRAIN_ARGS` → `--dry-run` → `--no-dry-run`。
5. **验收后扩大**：先跑 2 条／2 步；检查 `completion_audit.json` 的参数更新次数和 HF 权重。奖励、梯度均为零只代表链路执行，不代表有效学习。

三份手册中的路径与地址均为占位示例；运行前须按当前机器替换账号、仓库、环境、模型、数据、GPU 和端口。默认先 Central-only；`--mode shared-all-agents` 切换共享策略。默认仅保留本次训练最新 HF 权重；需要完整断点续训则选择 `--checkpoint-save-mode full`。

三个数据集共用一个 Central LoRA 的入口见 [NBA / CLAUSE / FinRE 混训与统一评测](experiments/dcc_mixed_20261111/README.md)。其中固定 21 题属于历史评测协议；NBA／FinRE 的新实验使用独立验证与完整保留测试集，见 [两任务训练与评测](experiments/dcc_nba_finre_20261129/README.md)。

训练默认使用异步流水线，训练与 rollout 分卡；卡数配置、LoRA 混训开关和监控指标见 [异步训练说明](docs/async_training.md)。

**验收边界**：文档给出的是小规模试跑流程，不代表 FinAuditing／NBA 全量训练、有效非零奖励、64K、最大 batch 或多模型训练已经完成。运行中不应全局停止共享 Ray 或其他人的 GPU 进程。

## Repository layout

The [generic training entry](docs/generic_training.md) forwards native arguments
to the existing slime trainers through `train_harness.py`. Harnesses use the same
optional generation and reward hooks; selecting StackPlanner is explicit.

Rollout queue correctness and the distinction between batch prefetch, continuous
in-flight episodes, and token-prefix partial rollout are documented in
[Partial rollout](docs/partial_rollout.md). Scheduling applies equally to custom
Harnesses; an unfinished episode is not a rewarded training group.

[Validation workflow](docs/validation_20261212.md) describes regression,
rollout comparison, training and restoration checks. Actual run evidence stays
in private records outside the repository.
[Publication privacy](docs/publication_privacy.md) applies to all branches,
files, commit messages and pull requests.
[Multi-node training](docs/multinode_training.md) covers existing Ray clusters,
node placement and visibility requirements.

```text
.
├── StackPlanner2-DCCv2/              # Native SP; independent Git checkout
├── slime/                            # Distributed RL training framework
├── slime/slime_plugins/stackplanner/ # Harness-RL integration and CAPO
├── configs/                          # Portable example configurations
├── scripts/                          # Data, probing, service, and evaluation tools
└── train_stackplanner.py             # Training entry point
```

The only SP runtime is the nested `StackPlanner2-DCCv2/` checkout.
The GitHub DCC branch includes its complete source snapshot, so a normal clone
has everything needed without submodule initialization. Local development may
keep a separate nested Git checkout; the published tree contains source files,
not that checkout's `.git` or ignored datasets/model weights.
The old `StackPlanner-DCC` checkout and embedded `StackPlanner2.0` copy
are retired; do not restore either to run this project.

## Installation

The supported setup is Linux x86_64 with NVIDIA GPUs, a compatible CUDA driver,
Git, Make, and Python 3.12.

```bash
git clone --branch DCC https://github.com/jiangxinke/Harness-RL.git
cd Harness-RL

make doctor
make setup
source scripts/training_env.sh
```

The setup is stored under `$HOME/.cache/harness-rl` by default. To use another
location, set `SP_ENV_PREFIX`, `SP_SOURCE_ROOT`, or `SP_BUILD_CACHE` when running
`make setup`.

## Joint GRPO and LoRA

Use the BENCHMARK experiment with shared policies for joint GRPO. The [LoRA guide](docs/peft.md)
describes the optional Bridge dependency and the portable
`configs/qwen3_8b_joint_lora.yaml` example. For DCC benchmarks, keep
`--lora-sync merged` and use `--checkpoint-save-mode full` for compact Bridge
checkpoints. Match the data-parallel size to the actor layout.

## Current training and evaluation workflow

Use [the concise CLAUSE terminal guide](docs/clause_training.md). It covers
loading the environment, preparing services, preflight, training and auditing.
Select `configs/clause_central.yaml` for Central-only or
`configs/clause_joint.yaml` for shared-policy training. `make preflight` and
`make train` default to the Central-only CLAUSE profile.

The native SP source, dataset plugins and benchmark evaluation commands live in
`StackPlanner2-DCCv2/`; see its `docs/dcc_harness.md` for DeepSeek evaluation.
Harness-RL supplies the external SLIME training adapter. Dataset-specific tools
and rewards are injected through the native plugin/provider interfaces.

Episode shutdown propagates as cooperative cancellation through native model
error handling. An elapsed episode deadline keeps its original failure status
while active requests and child tasks drain; shutdown cannot create provider
error fallbacks or start further recovery attempts. This does not extend an
episode budget or turn an incomplete delivery into a successful result.

Evaluation sampling can be set independently with `eval_temperature`,
`eval_top_p`, and optional `eval_top_k` / `eval_min_p`. Defaults retain the
legacy `0.0` / `1.0` protocol and omit optional filters. For Qwen3 thinking,
the [official recommendations](https://huggingface.co/Qwen/Qwen3-30B-A3B#best-practices)
are `0.6`, `0.95`, `20`, and `0.0`; its model card warns that greedy decoding
can cause endless repetition. Evaluation uses the configured `seed` for model
sampling; training sampling remains independent. The paired evaluator records
actual settings and rejects differences across shards and model arms. See the
[experiment guide](experiments/dcc_20261104/README.md) for configuration.
The paired evaluator also accepts `--diagnose-delivery` to retain bounded ordinary
public final candidates and native completion gaps per attempt. Observation
preserves inference results, sampling, source/schema checks and retry policy;
provider reasoning, request prompts and tool-result bodies are omitted.

The original A/B/C presets and CAPO/OLE helpers remain as historical code and
unit-test coverage. Their old generation hook is rejected by preflight: native
SP does not implement `sp_training_model_factory`. The old executable
`scripts/generate_evaluation_predictions.py` also stops before contacting model
services. Use the native benchmark evaluator instead; the old commands are not
supported native workflows.

Search-R1 is optional historical tooling, not a CLAUSE dependency. Its tool
implementation is supplied by `dcc_harness.search_r1` in DCCv2. A change of
provider path changes experiment identity; do not resume old evaluation results
as though the configuration were identical. `make configure-runtime` copies the
native benchmark template and still refuses to overwrite an existing config.

## CLAUSE with native DCCv2

CLAUSE can use the nested DCCv2 dataset plugin and native SP through an external
training adapter. The `BENCHMARK` profile supports `central-only` and
`shared-all-agents`, using the native model-provider interface instead of the retired A/B/C hook.
The custom alignment/ROUGE-L training reward is separate from the unchanged
seven-metric offline evaluation. See [CLAUSE training](docs/clause_training.md)
for the concise manual terminal sequence. CLAUSE defaults to retaining only the
latest HF weights after a validated staged save; `--checkpoint-save-mode full`
keeps optimizer checkpoints for resumption. Existing A/B/C defaults remain full.
The guide covers frozen Qwen serving, model paths, scope switching, preflight
and the rollout/update acceptance gates. Source/API tests do not establish GPU
updates, checkpoint recovery, 64K support or improved task scores.

The bundled native RAGFlow tool preserves chunk filename provenance through a
normalized `document_name` field, accepting existing names before the
`document_keyword` API alias. XML/content, sample scope and pagination retain
their existing behavior.

## Citation

```bibtex
@article{jiang2026harnessrl,
  title   = {Harness-RL: Black-Box Reinforcement Learning with Action-Args
             Decoupling for Central-Agent Multi-Agent Harnesses},
  author  = {Jiang, Xinke and Zhang, Zhixin and Yang, Zhibang and Gao, Jiaran
             and Qiu, Rihong and Chen, Shijin and Chu, Xu and Zhao, Junfeng
             and Wang, Yasha},
  journal = {arXiv preprint arXiv:2608.29641},
  year    = {2026}
}
```

The vendored DCCv2 harness now shares explicit bounded recovery settings between Central schemas and Reporter dispatch, validates published public FinAuditing output shapes inside native recovery, and preserves raw retrieval bytes while previewing chunk evidence with exact read-line references. Recovery exhaustion remains incomplete and is reported explicitly. No private task metadata, gold, machine settings or outputs enter these shared configurations.

Native audit completion now requires observed full public source coverage: successful native reads and complete sample-scoped document pages. Truncation, zero-match semantic queries, previews and model-authored receipts cannot satisfy this gate. CLAUSE retains Reporter/clause and JSON artifact filenames; FinAuditing can enumerate each public scoped document with the existing retrieval tool. Paging loop identities distinguish actual source progress. Missing coverage recovers within the same bounded budgets and remains incomplete if unresolved.

The native CLAUSE harness has a default-disabled single-request syntax grammar
repair (`SP_CLAUSE_SYNTAX_GRAMMAR=1`). Frozen model builders may explicitly declare
`syntax_grammar_backend="sglang"`; the lazy benchmark proxy forwards only the
provider capability and preserves ordinary cancellation and request settings.
The declaration alone enables nothing. Native scope, exact current-source,
context, partial/blocked and existing format-budget guards remain mandatory.
See [native backend usage and service probe](StackPlanner2-DCCv2/backend/README.md#opt-in-clause-syntax-decoding).

### Actor and critic checkpoint directories

PPO runs that save checkpoints require distinct effective actor and critic
`save` directories in the existing Megatron role configuration. Shared initial
`load` checkpoints remain supported. The launcher rejects save-directory aliases
before creating training actors; it does not migrate an existing layout.

### Rollout health-monitor shutdown

Health-monitor shutdown waits for a bounded interval. A check that outlives that
wait retains its thread and events until it exits; restarting cannot overlap
that thread, and resuming cannot re-enable a stopping monitor. A health failure
observed after stop is requested does not shut down or kill an engine. Active
failure handling and the existing offload pause policy remain unchanged. The
bounded wait does not guarantee that a remote request has completed, or make
concurrent shutdown and engine termination atomic.

### Optional HF checkpoint export

Full-model training exports Hugging Face weights by default. Bridge LoRA
saves compact checkpoints and requires `--lora-export-hf` to export a merged
model. Leave global HF export enabled when requesting that extra copy. Set `export_hf_checkpoint: false`
or pass `--no-export-hf-checkpoint` to omit the additional HF copy when saving
full native checkpoints. This does not change native optimizer, RNG, or source
save settings, or disk-based rollout weight publication.
The `weights_only` mode requires `export_hf_checkpoint: true`.


### Optional local prompt budgets

DCC benchmark applications can explicitly declare local tokenizer/template pairs
for frozen roles in their private app configuration:

```yaml
benchmark_prompt_tokenizers:
  researcher: {tokenizer: ./local-tokenizer, template: qwen3}
  summarizer: {tokenizer: ./local-tokenizer, template: qwen3}
```

This remains disabled for undeclared roles and rejects actor declarations. The
initial implementation supports text-only Qwen3 chat-completions through the
native Vllm provider, with an explicit boolean thinking setting and an unchanged
default chat template. The declaration must match the service; it does not
authenticate the remote tokenizer or template. Tokenizer loading is local only.

The optional history counter can trigger summarization earlier. Before a declared
role sends a request, a separate check counts the serialized messages and tool
schemas, including the bounded protocol-correction variant, and preserves the
configured answer reserve and safety margin. Unsupported inputs or an oversized
request end the episode without replaying tools or retrying the same request.
They never truncate tool bodies or reduce the answer budget. Compaction cannot
guarantee that an indivisible tool batch will fit. Real task cancellation still
propagates.

Async final preflight uses the existing executor for declared local counting and
rechecks episode abort before creating the model request. Cancellation can return
while that local counter finishes; it cannot force-stop the CPU thread. Native
history counting and synchronous calls keep their existing execution behavior.
