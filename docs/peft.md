# SLIME 原生训练入口的 LoRA 配置

DCC 分支使用 Bridge 时请显式选择 `--checkpoint-save-mode full` 和
`--lora-sync merged`，并将 actor 的 TP、PP、EP 均设为 1。
仅导出权重的模式无法保留 Bridge 续训所需的状态。使用多卡时，按实际 actor 规模调整
`--data-parallel-size`。冻结服务、模型与 CLAUSE 数据的准备方法见
[训练指南](clause_training.md)。

## 七、切换训练范围和训练方式

DCC 使用 `--experiment BENCHMARK`。选择 `--mode central-only` 可只训练 Central，
选择 `--mode shared-all-agents` 可让 Central 和子代理共享可训练参数。
两种模式都支持 `--finetune-method full`（默认）或 `lora`。切回全参时也要调整学习率。

```bash
python train_stackplanner.py --config configs/qwen3_8b_joint_lora.yaml \
  --hf-checkpoint models/Qwen3-8B --reference-checkpoint models/Qwen3-8B-torch-dist \
  --data-path data/clause_train.jsonl --run-id d-lora --dry-run
```

在仓库根目录执行，按实际位置设置 `--megatron-path`。预检不更新参数。

## 八、选择 LoRA 注入方式

| `--lora-type` | 默认投影 | 额外可选的稠密 MLP 投影 |
| --- | --- | --- |
| `canonical`（LoRA 默认） | `linear_q linear_k linear_v linear_proj` | `linear_fc1_gate linear_fc1_up linear_fc2` |
| `fused` | `linear_qkv linear_proj` | `linear_fc1 linear_fc2` |
| `legacy` | 旧版自研融合 QKV 和输出投影 | 无 |

前两种使用 Megatron Bridge。`--lora-target-modules` **替换**目标列表，canonical 的 Q/K/V 和 gate/up 各自成组。示例：

```yaml
finetune_method: lora
lora_type: canonical
lora_rank: 16
lora_alpha: 32
lora_dropout: 0.0
lora_target_modules: [linear_q, linear_k, linear_v, linear_proj, linear_fc1_gate, linear_fc1_up, linear_fc2]
lora_sync: merged
lora_export_hf: false
```

在 Linux 训练环境的副本里检查可选依赖，保留项目锁定的 Megatron-LM、CUDA、Transformer Engine 和 SGLang。若解析计划会替换这些依赖，先处理冲突。缺 Bridge 时预检会报错，不会静默回退。

```bash
python -m pip install --dry-run -r requirements/peft-bridge.txt
# 仅在依赖兼容的环境副本里安装
python -m pip install -r requirements/peft-bridge.txt
python -m pip check
```

目前限训练侧 TP=PP=EP=1；暂不支持 CAPO、PPO、FP8、FP4、MoE 专家 MLP。多卡数据并行和实际硬件兼容性需单独验证。

## 九、传递策略权重给 SGLang

- `--lora-sync merged`（默认）：临时合并底模和增量再按普通权重同步，仍传完整权重。先用它跑基线。
- `--lora-sync adapter`（实验）：适用于单机同步 SP、canonical、非量化 Qwen、受管 SGLang、每个引擎 TP=1、相同 HF 底模与参考模型路径。保留默认 SLIME 传输选项。各进程必须能访问同一个运行目录。每次发布只写本轮完整 Adapter；所有引擎确认后才切换 `rollout_adapters/active.json`。采样请求指定 Adapter 名称并核对返回版本。失败后停止使用该次发布，排查引擎后用新运行目录恢复。

## 十、保存与恢复

Bridge 路径每次保存都写入 `outputs/<run-id>/checkpoints/`：

- `adapter_step_N/`：PEFT 格式的 `adapter_config.json` 和 `adapter_model.safetensors`，需配合原底模推理。
- `iter_XXXXXXX/`：Megatron 续训用的 Adapter、优化器、调度器和随机状态。新断点保存成功后，才清理本运行上一个由插件标记且配置相同的续训目录。保留原底模，勿覆盖原路径的权重。
- `hf_step_N/`：只有加 `--lora-export-hf` 才额外导出合并模型。`legacy` 仍按旧版保存完整断点和 HF 权重。

续训使用相同底模、类型、投影、rank、alpha 和 dropout，在原命令上更换 `--run-id` 并添加 `--resume-from outputs/d-lora/checkpoints`。不要指向 `adapter_step_N`，也不要额外传 `--finetune`。参考模型加载时清零增量，策略快照由 SLIME 管理。

**GPU 验收**：在配置好 Megatron-LM 的独立进程中运行下面的单卡测试，检查子 Agent 梯度、冻结底模、合并前后 logits 和恢复。分别用 `canonical`、`fused`、`legacy` 运行。此测试不启动真实 SGLang；增量同步还需用两轮真实 rollout 核验版本和输出。

```bash
SLIME_TEST_LORA_GPU=1 SLIME_TEST_LORA_TYPE=canonical python -m pytest -q tests/test_actor_lora_gpu.py
```
