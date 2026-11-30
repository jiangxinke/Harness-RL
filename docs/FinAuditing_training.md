# FinAuditing / Qwen3-8B 训练手册

默认先做 Qwen3-8B、Central-only、16K 上下文、rollout-n=4、2 条题目／2 步试跑。
本文可从头独立执行；所有命令在 Linux 服务器的训练终端执行，标注“另一终端”的除外。
GPU 按当前空闲情况选择，训练两卡和冻结服务卡不能重叠。先通过服务和显存检查，再启动训练。

## 阶段 0 · 登录与环境

### 0.1 登录进目录
```bash
ssh <user>@<ray-head-ip>
cd /path/to/Harness-RL
```
✅ 通过：`pwd` 显示 `/path/to/Harness-RL`

### 0.2 基础路径变量（7 个）
```bash
export DCC_WORK_ROOT=/path/to/workspace
export SP_NATIVE_ROOT="$PWD/StackPlanner2-DCCv2"
export SP_ENV_PREFIX="$DCC_WORK_ROOT/envs/dcc-train"
export SP_SOURCE_ROOT="$DCC_WORK_ROOT/dcc-training-sources"
export DCC_TRAIN_ROOT="$HOME/dcc-training"
export MODEL_DIR=/data/models/qwen/Qwen3-8B
export CONVERTED_MODEL="$DCC_TRAIN_ROOT/checkpoints/Qwen3-8B-torch-dist"
```
✅ 通过：`echo $DCC_TRAIN_ROOT $MODEL_DIR` 有值

### 0.3 加载训练环境 + PYTHONPATH
```bash
source scripts/training_env.sh
export PYTHONPATH="$SP_NATIVE_ROOT/backend/packages/harness:$SP_NATIVE_ROOT:$PWD/slime:$SP_SOURCE_ROOT/Megatron-LM"
```
✅ 通过：`which python` 指向 `dcc-train` 环境

### 0.4 自检 harness 两个包
```bash
python -c 'import deerflow,dcc_harness; print(deerflow.__file__); print(dcc_harness.__file__)'
```
✅ 通过：**两个路径都在 `StackPlanner2-DCCv2` 下**

### 0.5 选训练卡（看实时 GPU 再输）
```bash
nvidia-smi --query-gpu=index,memory.free,memory.total,utilization.gpu --format=csv
```
看输出，挑 **2 张 free 大、util 低、互不相同、且避开冻结服务卡**的卡，然后：
```bash
read -r -p "训练物理 GPU 编号（两张，例如 1,5）：" TRAIN_GPUS
export TRAIN_GPUS CUDA_VISIBLE_DEVICES="$TRAIN_GPUS"
```
✅ 通过：`echo $CUDA_VISIBLE_DEVICES` = 你输入的两张卡

预检的 `GPU topology` 只检查卡数量和总显存，不检查所选卡的剩余显存，也不会替你重绑定 Ray。即使显示 `[OK]`，仍需完成 1.3，并在启动前再看实时显存。

> 例：`1,5`，仅作示例，不代表这两张卡当前空闲。**别选冻结服务卡**；端口和物理 GPU 没有固定对应关系，用 `nvidia-smi` 的进程列表核对服务 PID。

### 0.6 端口 / Ray / 代理
```bash
export SP_FROZEN_PORT=18002
export SP_RAY_PORT=26379
export RAY_ADDRESS="<ray-head-ip>:$SP_RAY_PORT"
export RAY_AUTH_MODE=token
export no_proxy=localhost,127.0.0.1,::1,<ray-head-ip>
export NO_PROXY="$no_proxy" no_grpc_proxy="$no_proxy"
```
✅ 通过：`echo $RAY_ADDRESS` = `<ray-head-ip>:26379`

### 0.7 磁盘检查（保存权重需要空间）
```bash
df -h "$DCC_TRAIN_ROOT"
```
✅ 通过：**剩余 ≥ 32 GiB**（`weights_only`）；若要 `full` 保存需 ≥ 123 GiB

---

## 阶段 1 · 检查两个服务

### 1.1 冻结服务
```bash
curl --noproxy '*' --fail "http://127.0.0.1:$SP_FROZEN_PORT/v1/models"
```
✅ 通过：返回 `"id":"Qwen3-8B"` 的 JSON

### 1.2 Ray 状态
```bash
ray status --address "$RAY_ADDRESS"
```
✅ 通过：目标 Ray 有 1 个活动节点、2 张逻辑 GPU，且当前没有 GPU 分配或待调度任务。`ray status` 不显示其他程序占用的显存，仍需结合 `nvidia-smi` 检查。

### 1.3 关键：Ray 绑的卡是否 = TRAIN_GPUS
```bash
python - <<'PY'
import os
from pathlib import Path

target = f"--gcs-address={os.environ['RAY_ADDRESS']}".encode()
matches = []
for proc in Path('/proc').glob('[0-9]*'):
    try:
        if proc.stat().st_uid != os.getuid():
            continue
        argv = (proc / 'cmdline').read_bytes().split(b'\0')
        if Path(os.fsdecode(argv[0])).name == 'raylet' and target in argv:
            visible = next((v.split(b'=', 1)[1].decode() for v in
                            (proc / 'environ').read_bytes().split(b'\0')
                            if v.startswith(b'CUDA_VISIBLE_DEVICES=')), None)
            matches.append((proc.name, visible))
    except (OSError, ProcessLookupError):
        continue
assert len(matches) == 1, f'目标 Ray 的本用户 raylet 数量异常：{matches}'
pid, visible = matches[0]
print(f'Ray={os.environ["RAY_ADDRESS"]} PID={pid} CUDA_VISIBLE_DEVICES={visible}')
assert visible == os.environ['TRAIN_GPUS'], 'Ray 训练卡不一致，请执行 2B'
PY
```
✅ 通过：脚本退出码为 0，输出的地址与 `RAY_ADDRESS` 一致，卡号与 0.5 输入一致。脚本只读取匹配集群的本用户进程，输出 GPU 配置，不输出其他环境变量。

> - 若一致 → **跳阶段 3**
> - 若不一致（如 `0,1`）→ **进阶段 2**

---

## 阶段 2 · 按需换冻结服务 / Ray

> **只有阶段 1 不通过才做。** 都通过就跳阶段 3。

### 2A 换冻结服务（**另一终端**，不激活训练环境）
```bash
nvidia-smi --query-gpu=index,memory.free,memory.total,utilization.gpu --format=csv
read -r -p "冻结服务物理 GPU 编号（一张，避开训练卡）：" SP_FROZEN_CUDA_DEVICES
read -r -p "冻结服务端口（与训练终端一致，必须空闲）：" SP_FROZEN_PORT
ss -ltn | grep -E ":${SP_FROZEN_PORT} " || true
```
- **有输出 = 端口被占 → 停，换端口**
- 无输出 → 启动：
```bash
env -u LD_LIBRARY_PATH -u LD_PRELOAD -u PYTHONPATH -u PYTHONHOME \
  CUDA_VISIBLE_DEVICES="$SP_FROZEN_CUDA_DEVICES" /path/to/workspace/envs/dcc-vllm/bin/python \
  -m vllm.entrypoints.openai.api_server \
  --model /data/models/qwen/Qwen3-8B --served-model-name Qwen3-8B \
  --host 127.0.0.1 --port "$SP_FROZEN_PORT" --max-model-len 16384 \
  --gpu-memory-utilization 0.30 --enable-auto-tool-choice --tool-call-parser hermes
```
✅ 通过：日志出现 `Application startup complete.`
**回训练终端**：若换了端口，`export SP_FROZEN_PORT=新端口`，重跑 1.1 的 curl。

### 2B 启动 Ray 或更换训练卡（**目标 Ray 不存在或 1.3 卡不一致时**）
先确认**没有本实验训练在跑**，再：
```bash
read -r -p "新 Ray 主端口（该端口至+199范围须空闲）：" SP_RAY_PORT
export SP_RAY_PORT RAY_ADDRESS="<ray-head-ip>:$SP_RAY_PORT"
ss -ltn | awk -v lo="$SP_RAY_PORT" -v hi="$((SP_RAY_PORT + 199))" \
  'NR>1 {p=$4; sub(/^.*:/,"",p); if (p>=lo && p<=hi) print}'
```
- **有输出 = 端口段被占 → 换端口**
- 无输出 → 启动（**禁止全局 `ray stop`**）：
```bash
CUDA_VISIBLE_DEVICES="$TRAIN_GPUS" ray start --head --node-ip-address=<ray-head-ip> \
  --port="$SP_RAY_PORT" --ray-client-server-port="$((SP_RAY_PORT + 1))" \
  --min-worker-port="$((SP_RAY_PORT + 100))" --max-worker-port="$((SP_RAY_PORT + 199))" \
  --num-gpus=2 --num-cpus=8 --object-store-memory=2147483648 \
  --include-dashboard=false --disable-usage-stats --temp-dir="/tmp/zym-ray-finauditing-$SP_RAY_PORT"
```
✅ 启动后重新执行 **1.2 和 1.3**，确认新地址可用且绑定所选训练卡；不能用 `pgrep ... | head -1`，它可能取到另一个 Ray 的进程。

---

## 阶段 3 · 准备 FinAuditing 训练数据

服务器已安装原 Release 并导出固定内部 80/20 划分。FinAuditing 为训练 882／测试 220 条；共享待审文档的题目整组分配。
本划分没有 validation；这是内部划分，不能当作官方 train/test，也不能手动把 test 改成 train。
训练侧包括 FinRE 352、FinMR 266、FinSM 264 条。

```bash
export DCC_BUNDLE="$SP_NATIVE_ROOT/.benchmark-data/finauditing-80-20-v1/train"
export TRAIN_JSONL="$DCC_WORK_ROOT/dcc-data/finauditing_train.jsonl"
test -f "$DCC_BUNDLE/public/tasks.jsonl" && test -f "$DCC_BUNDLE/../test/public/tasks.jsonl"
if [ ! -f "$TRAIN_JSONL" ]; then
  python scripts/prepare_benchmark_training.py \
    --tasks "$DCC_BUNDLE/public/tasks.jsonl" --bundle "$DCC_BUNDLE" --output "$TRAIN_JSONL"
fi
wc -l "$TRAIN_JSONL"
```

通过标准：训练 JSONL 为 **882 条**，路径指向 train。已有文件直接复用；来源不明时换新输出路径重新生成，禁止覆盖旧文件。
JSONL 含宿主侧私有标签，不能作为模型附件、prompt 或 RAGFlow 文档上传。
运行时仍需保留原训练 bundle 和同级 test 分区；数据搬家后在新位置重新生成 JSONL。
原数据包缺失时先按 [FinAuditing 数据说明](../StackPlanner2-DCCv2/docs/DCC_FINAUDITING_SPLIT.md) 下载并导出固定划分，不跳过这一步。

## 阶段 4 · 配置 RAGFlow 和 Qwen judger

FinRE／FinSM／FinMR 共用原有 RAGFlow 配置和每题专属知识库。分区 index 是只读视图，不要对分区重建索引。
服务地址、权限或原知识库不可用时先修复数据服务，不能仅凭 GPU 预检通过就开始训练。

```bash
export DCC_CONFIG="$SP_NATIVE_ROOT/.benchmark-data/finauditing-v1/config.json"
export RAGFLOW_API_KEY_FILE="$HOME/.config/dcc-ragflow.key"
mkdir -p "$HOME/.config"
if [ ! -f "$RAGFLOW_API_KEY_FILE" ]; then
  ( umask 077; read -r -s -p "RAGFlow API key：" RAG_KEY; printf '\n';
    printf '%s' "$RAG_KEY" > "$RAGFLOW_API_KEY_FILE"; unset RAG_KEY )
fi
python "$SP_NATIVE_ROOT/scripts/dcc_preprocess.py" doctor --config "$DCC_CONFIG"
SAMPLE_ID="$(python -c 'import json,os; print(json.loads(open(os.environ["DCC_BUNDLE"]+"/public/tasks.jsonl").readline())["id"])')"
python "$SP_NATIVE_ROOT/scripts/dcc_preprocess.py" retrieve \
  --config "$DCC_CONFIG" --bundle "$DCC_BUNDLE" --sample-id "$SAMPLE_ID" \
  --question "Find the evidence needed to answer the supplied question." --page-size 3

```

通过标准：`doctor` 通过认证，`retrieve` 确实返回当前题目的证据；它们不验证 Qwen 判分。
FinRE 评分依赖的 scikit-learn 已在服务器 dcc-train 补齐；新环境缺少时执行：

```bash
python -m pip install scikit-learn==1.9.1 narwhals==2.28.0 threadpoolctl==3.7.0
```

FinMR 使用官方 A/S/E/C prompt，可复用阶段 1 检查过的冻结 Qwen3-8B 服务：

```bash
export SP_JUDGE_BASE_URL="http://127.0.0.1:$SP_FROZEN_PORT/v1"
curl --noproxy '*' --fail "$SP_JUDGE_BASE_URL/models"
export REWARD_CONFIG="$(python - <<'PY'
import json, os
print(json.dumps({"bundle": os.environ["DCC_BUNDLE"], "datasets": {
    "finauditing_finmr": {"judge": {
        "use": "slime_plugins.stackplanner.benchmark_data:make_qwen_judge",
        "model": "Qwen3-8B", "revision": "unknown", "base_url": os.environ["SP_JUDGE_BASE_URL"],
        "api": "chat", "api_key_env": None, "max_tokens": 128, "timeout": 120
    }}
}}))
PY
)"
```

上例用于无认证的本机服务，callback 关闭 Qwen thinking，保留官方判分 prompt。`/models` 只检查服务存活，真实 FinMR 判分仍须从运行轨迹验收。
需要认证时，将 `api_key_env` 改为 `DCC_JUDGE_API_KEY`，并设置 `export DCC_JUDGE_API_KEY_FILE=/绝对路径/judge.key`。
密钥写私有文件，不写进 REWARD_CONFIG；Ray 仅新增传递配置及密钥文件路径。版本未核实时保留 `revision: unknown`。

奖励：FinRE 用官方单题正确率；FinSM 用官方未舍入 Macro-F1@5；FinMR 为 A=1、S/E/C=0。
缺少 judger、网络错误、截断或无法解析的判分属于基础设施失败，不当作模型答错。

## 阶段 5 · 生成参数、预检、两步试跑

复用 `configs/clause_central.yaml` 中已验证的 Qwen3-8B 架构和硬件配置；下面明确覆盖数据和奖励，因此不会运行 CLAUSE。
每次重跑或切换 GPU、端口、模型、数据都重新生成本段，避免参数数组保留旧值。

```bash
RUN_ID="$(date +%Y%m%d-%H%M%S)-finauditing-central"
RUN_DIR="$DCC_TRAIN_ROOT/runs/$RUN_ID"
TRAIN_ARGS=(
  --config configs/clause_central.yaml --run-id "$RUN_ID"
  --stackplanner-path "$SP_NATIVE_ROOT"
  --deer-flow-config-path "$SP_NATIVE_ROOT/configs/stackplanner_benchmarks.yaml"
  --megatron-path "$SP_SOURCE_ROOT/Megatron-LM"
  --hf-checkpoint "$MODEL_DIR" --tokenizer "$MODEL_DIR"
  --reference-checkpoint "$CONVERTED_MODEL"
  --data-path "$TRAIN_JSONL"
  --reward-function slime_plugins.stackplanner.benchmark_data:dcc_reward
  --reward-config "$REWARD_CONFIG"
  --output-root "$DCC_TRAIN_ROOT/runs"
  --frozen-model Qwen3-8B --frozen-base-url "http://127.0.0.1:$SP_FROZEN_PORT/v1"
  --ray-address "$RAY_ADDRESS"
  --mode central-only --checkpoint-save-mode weights_only
  --data-limit 2 --train-steps 2 --samples-per-prompt 4
  --rollout-num-gpus-per-engine 1
  --optimizer-cpu-offload --use-precision-aware-optimizer
  --optimizer-offload-fraction 1 --use-torch-optimizer-for-cpu-offload
  --recompute-granularity full --recompute-method uniform --recompute-num-layers 1
)
```

```bash
python -u train_stackplanner.py "${TRAIN_ARGS[@]}" --dry-run
```

通过标准：所有预检项 `[OK]`，训练数据路径是当前数据集。预检不保证剩余显存或数据服务可用。
本命令保持训练 TP2，rollout 为两个单卡 TP1 引擎；不是关闭显存保护，每张训练卡仍须容纳完整 8B 推理权重。

```bash
python -u train_stackplanner.py "${TRAIN_ARGS[@]}" --no-dry-run
echo "训练退出码=$?"
```

成功退出码应为 0。非 0 时看 `$RUN_DIR/logs/train.log`，保留失败记录，回本阶段生成新 RUN_ID 再试。

## 阶段 6 · 检查结果与结束

```bash
cat "$RUN_DIR/metrics/summary.json"
cat "$RUN_DIR/metrics/completion_audit.json"
cat "$RUN_DIR/checkpoints/hf_latest.json"
export TRAINED_MODEL=$(python -c 'import json,sys; from pathlib import Path; p=Path(sys.argv[1]); print(p/json.loads((p/"hf_latest.json").read_text())["directory"])' "$RUN_DIR/checkpoints")
echo "$TRAINED_MODEL"

```

通过标准：`completion_verified=true`、`successful_optimizer_updates=2`，HF 权重目录存在。
每个完成评分的 episode 有 `benchmark-episodes/*/reward.json`；同时查看 metrics.jsonl 中的奖励、loss、grad_norm。
全零仅表示链路执行，不能证明有效学习；这些训练奖励也不能替代独立的官方评测。
前两题可能都属于 FinRE，不能据此认定 FinSM、FinMR 和真实 Qwen judger 已验收。

```bash
nvidia-smi
ray status --address "$RAY_ADDRESS"
```

训练返回提示符后检查本次 GPU 进程。若冻结服务不再需要且由你本次前台启动，回它的终端按 Ctrl+C，再检查显存。
不要停止共享服务或全局 `ray stop`；正常退出的 Ray head 可以保留。需要提前停止训练时在训练终端按 Ctrl+C，退出后仍检查残留进程，保留日志。

## 阶段 7 · 扩大实验或切换模式

- 使用所有训练题：把参数中的 `--data-limit 2` 改成 `--data-limit 0`，再按实验计划修改 `--train-steps`。
- 训练范围：`--mode central-only` 切到 `--mode shared-all-agents`；先验收 Central-only。
- rollout-n：`--samples-per-prompt 4` 可改为 8；`--rollout-batch-size` 控制每轮题数，显存和吞吐需另测。
- 当前仍为 16K；64K、最大 batch 和其他 Qwen 架构不能仅靠本次两步测试认定通过。
- `weights_only` 只保留当前 run 最近一份完整发布的 HF 权重，不保存优化器，不能原样断点续训；保存时需容纳两份权重。

改完重新生成本数据集的 RUN_ID 和 TRAIN_ARGS，再预检。不要用 test 分区挑选参数或 checkpoint。
