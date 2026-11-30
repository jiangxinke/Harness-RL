# 异步训练

通用训练配置和新生成的混训配置默认启用异步。训练与 rollout 使用不同的
GPU，在当前批次反向传播、更新参数时，提前生成下一批轨迹。此前已完成的
实验仍按其实际运行方式记录；更新代码不会将历史同步运行改成异步运行。

训练、混训及 NBA／FinRE 的后续修复统一在 `DCC` 分支；直接更新该分支即可
取得共享训练器和 Harness 修复，不需要再检出已退役的专项开发分支。

## 通用 SLIME 入口

`TrainingConfig` 和五份公开训练 preset 默认使用：

```json
{"fully_async": true, "colocate": false, "offload": false}
```

`train_stackplanner.py` 据此选择 `slime/train_async.py`。异步模式要求训推分卡；
`fully_async=true` 与 `colocate=true` 的组合会在启动前报错。

`num_nodes * gpus_per_node` 是训练卡数，`rollout_num_gpus` 是另行分配的
rollout 卡数，两者相加才是总用卡数。后者未指定时默认与训练卡数相同，
且必须能被 `tensor_parallel_size` 整除。请按当前可用算力为训练和 rollout
分别分配独立 GPU 池；按数据集手册配置模型和数据后先 dry-run 检查命令：

```bash
python train_stackplanner.py --config configs/clause_central.yaml \
  --num-nodes 1 --gpus-per-node <TRAIN_GPUS> --data-parallel-size <TRAIN_GPUS> \
  --rollout-num-gpus <ROLLOUT_GPUS> --fully-async --no-colocate --no-offload --dry-run
```

检查 dry-run 的完整配置后，用 `--no-dry-run` 启动。若要恢复同步共卡模式，
同时指定 `--no-fully-async --colocate`，再按需要设置 offload。

## Qwen3 LoRA / 三数据集混训入口

`experiments/dcc_20261104/train_lora.py` 的 `--fully-async` 显式开启流水线，
`--no-fully-async` 关闭。命令行优先于配置文件；配置未声明 `fully_async`
时默认开启。旧的 resolved config 若明确写了 `false`，仍保持同步，启动
新一轮时传入 `--fully-async` 即可覆盖。混训 `prepare.py` 新生成的配置会
明确写入 `true`。

每次更新仍使用 8 道题、每题 8 条轨迹，共 64 条。后台最多预取一个完整批次：

1. 首批使用初始策略，同步收齐。
2. 当前批次收齐后，在反向传播前启动下一批 rollout。
3. 下一批全部完成后，才卸载旧 LoRA、发布更新后的 LoRA，然后继续流水线。

同批的 Central 调用使用同一个 LoRA 版本，冻结的 specialists 保持原有路由。
预取批次相对 learner 最多滞后一次更新，PPO 比率继续使用实际 rollout
策略记录的 log-probabilities。多个推理副本发布相同权重后才开始对应批次。
这些约束依赖训练 GPU 与推理 GPU 已经分开分配；本入口不会替服务重新绑卡。

除原有 reward、loss、KL、梯度等指标，`metrics.jsonl` 还记录：

- `fully_async`：实际选择的模式。
- `rollout_policy_version`、`rollout_policy_name`、`policy_lag`：轨迹所属策略，
  版本从 0 开始；lag 应为 0 或 1。
- `rollout_seconds`、`rollout_wait_seconds`、`rollout_overlap_seconds`：完整
  采集用时、当前轮等待采集用时、与上一轮更新及保存重叠的采集用时。
- `backward_seconds`：当前轮反向传播及更新耗时；异步时不能再用
  `round_seconds - rollout_seconds` 推算。

本机 `progress/<run_id>-prefetch.json` 单独记录后台采集进度，避免覆盖主训练
进度；未来批次不会增加 `completed_updates`。采集错误会传播至所有训练
rank，奖励零方差仍按原有上限重采样，持续失败则停止并要求诊断。

恢复 checkpoint 时仅恢复已消费批次之后的采样状态。未消费的预取批次可重新
生成，使用恢复后的策略；不会因后台采样已前进而跳题，也不会将未更新的
批次计为完成。checkpoint、轨迹、日志仍遵循原有外部存储规则。

CPU 测试覆盖预取重叠、策略卸载前等待、单批容量、版本检查、异常传播、
采样恢复和同步回退。实际 GPU 吞吐提升需在下一次训练中根据上述指标确认。

## 离线绘制异步时序

只有训练时序、没有硬件采样时，可从完整的 `metrics.jsonl` 区间导出图表：

```bash
python scripts/plot_async_timing.py \
  --source /path/to/run/metrics.jsonl --output /path/to/local/figures \
  --run "My async training run" --title "Async pipeline timing"
```

该工具不访问模型、服务或 GPU，仅生成 CSV、JSON、PNG 和 PDF。输入须显式
记录 `fully_async=true`，步数必须连续、唯一且有序；可以从恢复后的实际首步
开始，不会补造更早的数据。全部实测更新都保留，`policy_lag=1` 的加权摘要
单独给出；没有这类更新时摘要为 `null`，图中明确标为不可用。副本数与步骤
范围均由输入推导，支持同一连续区间内副本配置变化。

更新阶段占比和被隐藏的 rollout 时间比例是墙钟时序，不能称为 GPU/SM
利用率，也不构成同步／异步的受控加速对照。已有硬件遥测时，使用
`experiments/dcc_nba_finre_20261129/plot_utilization.py` 的独立遥测入口。
