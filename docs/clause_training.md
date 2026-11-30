# CLAUSE / Qwen3-8B 训练手册 · 逐步执行版

> 把原文的「一大段 export + read 混在一起」拆成**每一步只做一件事、做完能验证**。按顺序做，**每步的"✅ 通过标准"不满足就别进下一步**。
>
> 约定：所有命令在**训练终端**执行，标注「另一终端」的在**新 SSH 窗口**做。`$ ` 是提示符，不复制。

---

## 阶段 0 · 登录与环境（原第 1 节，拆 5 步）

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

## 阶段 1 · 检查两个服务（原第 2 节前半）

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

## 阶段 2 · 按需换冻结服务 / Ray（原第 2 节后半）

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
  --include-dashboard=false --disable-usage-stats --temp-dir="/tmp/zym-ray-clause-$SP_RAY_PORT"
```
✅ 启动后重新执行 **1.2 和 1.3**，确认新地址可用且绑定所选训练卡；不能用 `pgrep ... | head -1`，它可能取到另一个 Ray 的进程。

---

## 阶段 3 · 配参数 + 预检（原第 3 节）

### 3.1 生成 RUN_ID 与 TRAIN_ARGS
```bash
RUN_ID="$(date +%Y%m%d-%H%M%S)-clause-central"
RUN_DIR="$DCC_TRAIN_ROOT/runs/$RUN_ID"
TRAIN_ARGS=(
  --config configs/clause_central.yaml --run-id "$RUN_ID"
  --stackplanner-path "$SP_NATIVE_ROOT"
  --deer-flow-config-path "$SP_NATIVE_ROOT/configs/stackplanner_benchmarks.yaml"
  --megatron-path "$SP_SOURCE_ROOT/Megatron-LM"
  --hf-checkpoint "$MODEL_DIR" --tokenizer "$MODEL_DIR"
  --reference-checkpoint "$CONVERTED_MODEL"
  --data-path "$DCC_WORK_ROOT/dcc-data/clause_train.jsonl"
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
✅ 通过：`echo $RUN_DIR` 有值

### 3.2 预检（dry-run）
```bash
python -u train_stackplanner.py "${TRAIN_ARGS[@]}" --dry-run
```
✅ 通过：**全部 `[OK]`**，无 `[FAIL]`
重点看这几项 `[OK]`：
- `GPU topology: ... required_on_this_node=2`
- `benchmark checkpoint disk floor: free=... > estimate=...`
- `training data: ...clause_train.jsonl` + `@[0:2]`
- `SGLang/router port: 127.0.0.1:30000 available`

本手册的 Qwen3-8B 命令显式使用 **训练 TP2 + 两个单卡 rollout 引擎（各 TP1）**，仍只使用所选两张训练卡；冻结服务独立。现有入口默认将 rollout 每引擎卡数设为训练 TP，这里通过已有透传参数覆盖为 1。直接只用 YAML、漏掉这一行，仍可能采用 rollout TP2。

这样不用把剩余显存不同的两张卡组成同一个推理 TP 组；SGLang 显存检查保持开启。每个单卡引擎各加载一份完整 8B 权重，所需总显存比单个 TP2 引擎多，0.35 的静态显存预算也不能保证所有负载都够用。其他更大 Qwen 模型不要直接照搬此项，需另核实单卡容量。

> ⚠️ 每次重新训练都**重新生成 RUN_ID**（3.1 自动带时间戳，不用改）。

---

## 阶段 4 · 正式训练（原第 4 节）

```bash
python -u train_stackplanner.py "${TRAIN_ARGS[@]}" --no-dry-run
echo "训练退出码=$?"
```
✅ 通过：**`训练退出码=0`**
❌ 若非 0，先查看 `$RUN_DIR/logs/train.log`。本次已修复 `use_critic` 初始化顺序错误；若仍出现该报错，先确认运行的是更新后的代码，见「已知坑」。

**失败后重试：回阶段 3.1 生成新 `RUN_ID` 和 `TRAIN_ARGS`，再预检、启动。** 已存在的运行目录会被拒绝复用；保留失败记录，不直接重复阶段 4。

> 执行期间**保持 SSH 在线**。链路：训练题 → SP 多 agent rollout → CLAUSE 奖励 → Qwen 更新 → 保存 HF 权重。
> 默认 16K 上下文、rollout-n=4、**2 条数据 / 2 步**（这是验证，不是全量）。

---

## 阶段 5 · 看结果（原第 5 节）

```bash
cat "$RUN_DIR/metrics/summary.json"
cat "$RUN_DIR/metrics/completion_audit.json"
cat "$RUN_DIR/checkpoints/hf_latest.json"
export TRAINED_MODEL=$(python -c 'import json,sys; from pathlib import Path; p=Path(sys.argv[1]); print(p/json.loads((p/"hf_latest.json").read_text())["directory"])' "$RUN_DIR/checkpoints")
echo "$TRAINED_MODEL"
```
✅ 通过：
- `completion_verified = true`
- `successful_optimizer_updates = 2`
- `echo $TRAINED_MODEL` 打印出权重目录

> ⚠️ **奖励/梯度/loss 全 0 只说明链路跑通，不代表学到东西**。保留日志与轨迹再分析。

---

## 阶段 6 · 结束训练、释放 GPU、退出 SSH

### 6.1 正常训练结束

等阶段 4 返回终端提示符，再完成阶段 5 的权重与审计检查。**不要在保存权重期间 kill 进程。** 随后检查：

```bash
nvidia-smi
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory --format=csv
ray status --address "$RAY_ADDRESS"
```

正常结束后，训练进程应已退出；检查本次训练的 GPU 进程是否消失、Ray 的 GPU 分配是否归零。`0.0/2.0 GPU` 只代表 Ray 资源分配，不代表实际显存全部释放，以 `nvidia-smi` 为准。共享卡上其他任务仍会占显存，不要求整张卡归零。

**冻结服务另算**：它是在另一终端独立启动的 Qwen 服务，不会随训练自动退出；保留它就仍占用对应 GPU。Ray head 可以保留供下次复用，无需为了释放模型显存停止整个 Ray。

### 6.2 本次新启动的冻结服务，不再需要时停止

若你在阶段 2A 的另一终端前台启动了服务，回到**那个服务终端按一次 `Ctrl+C`**，等进程退出、提示符返回。若是复用已有服务，先确认没有其他任务使用它，不因本次训练结束就直接关闭。

回到训练终端检查端口和 GPU：

```bash
ss -ltnp "sport = :$SP_FROZEN_PORT"
nvidia-smi
```

端口应不再监听，服务及其 GPU worker 应退出。停止失败或仍有 GPU 进程时，按 6.4 逐个核对；端口消失本身不能证明显存已经释放。

### 6.3 训练没结束，但你想提前停止

在**正在执行阶段 4 的训练终端按一次 `Ctrl+C`**，等待退出，通常需要几十秒。当前入口会向训练子进程转发 SIGINT，等待最多 30 秒；超时后发送 SIGTERM，但没有保证回收全部 Ray/SGLang 后代进程，因此仍需执行 6.1 检查。

提前停止不保证保存当前 step；`weights_only` 只能使用已经完整发布的 HF 权重，不能恢复未保存的优化器进度。保留本次日志，后续重试从 3.1 创建新运行。需要关闭本次冻结服务时，再做 6.2。

### 6.4 异常退出后的残留进程

先用 6.1 的 `nvidia-smi` 找出残留 GPU PID，并核对它确实属于本次训练或冻结服务。**仅凭 GPU 编号、用户名或 `python` 名称不足以判断归属。** 在当前用户、父子进程关系以及本次 Ray 地址/session 或服务监听 PID 都确认一致后，才发送停止信号：

```bash
read -r -p "已确认属于本次运行的残留 PID（单个正整数）：" STOP_PID
if [[ "$STOP_PID" =~ ^[1-9][0-9]*$ ]]; then
  ps -p "$STOP_PID" -o user,pid,ppid,etime,comm
  pstree -p "$STOP_PID"
else
  echo "PID 无效，不继续操作"
  unset STOP_PID
fi
```

再次确认显示的是本次进程且所有者为自己，再单独执行：

```bash
if [[ "${STOP_PID:-}" =~ ^[1-9][0-9]*$ ]] && \
   [[ "$(ps -p "$STOP_PID" -o uid= | tr -d ' ')" == "$(id -u)" ]]; then
  kill -TERM -- "$STOP_PID"
else
  echo "未指定有效的本用户 PID，不发送信号"
fi
```

等待后重新执行 6.1 检查；若仍未退出，重新核对同一 PID 的归属和进程状态后，才将上面命令中的 `kill -TERM` 改为 `kill -KILL`。强制停止不会保存当前进度，也不保证一并停止所有子进程；若 worker 仍在，分别确认归属再处理。

不要用 `pkill python`、`killall`、`fuser -k /dev/nvidia*` 或全局 `ray stop`。`ray.shutdown()` 也只是断开调用它的客户端，不能关闭已有 Ray 集群。无法确定进程归属时，保留输出先排查，不猜 PID。

### 6.5 最后退出 SSH

本次训练进程已退出、已决定是否保留冻结服务，并完成 GPU 检查后：

```bash
exit
```

关闭 SSH 不等于清理后台 Ray、冻结服务或残留 worker；下次登录仍需按阶段 1 重新检查。

---

## 阶段 7 · 扩展（原「保存与切换」，按需）

| 目的 | 改哪里 |
|------|--------|
| 完整断点续训 | `--checkpoint-save-mode weights_only` → `full`（需 ≥123 GiB，旧版不自动删） |
| 联合训练 | `--mode central-only` → `shared-all-agents`（先验收 central-only） |
| 扩大训练 | 加 `--data-limit` / `--train-steps`；`--samples-per-prompt 8` 切 n=8；`--rollout-batch-size` 调每轮题数。当前入口用每轮题数 × n 生成 `--global-batch-size`，无需另加同名参数；多 Agent 产生的训练片段数另行记录。 |
| 换模型 | 需**匹配架构配置 + 转换基座**，不能只换路径 |

> `weights_only` **不存 Adam 状态** → 退出后**不能原样断点续训**。安全替换需容纳**两份权重**空间。
> 改完扩展参数后，**从阶段 3.1 重新生成 `RUN_ID` + `TRAIN_ARGS` 并预检**，不能复用旧数组。
