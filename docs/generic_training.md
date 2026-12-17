# Generic training entry

`train_harness.py` is a standard-library wrapper around the existing `slime/train.py` and
`slime/train_async.py`. It adds no trainer, model factory, reward policy, scheduler, or tool loop.
It does not import StackPlanner/DeerFlow or install dependencies. Native single-agent training uses
the same entry as an explicitly selected custom agent hook.

Run the examples from the repository root with the Python environment that already contains the
native slime/Megatron/SGLang runtime. Model weights, converted Megatron checkpoints, datasets, and
any services required by custom hooks must already exist. The commands below are illustrative launch examples.

When using a source-built environment, expose the matching Megatron checkout
after sourcing the training environment. Set `MEGATRON_SOURCE_ROOT` to the root
of that checkout; do not assume an editable MCore install exposes `megatron.training`.

```bash
source scripts/training_env.sh
export PYTHONPATH="${MEGATRON_SOURCE_ROOT:?Set the Megatron checkout root}${PYTHONPATH:+:$PYTHONPATH}"
```

The wrapper adds slime's path; it does not locate a separate Megatron checkout
or install training modules.

## Wrapper options and checks

```bash
python train_harness.py --harness-help
python train_harness.py --harness-preflight
python train_harness.py --harness-trainer async --harness-print-command -- \
  --rollout-batch-size 2 --n-samples-per-prompt 2
```

`--harness-trainer sync` selects `slime/train.py` and is the default. `async` selects the existing
`slime/train_async.py` driver. `--harness-print-command` shows the trainer and option names, then exits.
`--harness-preflight` checks whether a short list of native dependency modules can be discovered,
reports each missing module, and exits nonzero if any are missing. Neither option starts a trainer.
They may be combined to print the command and perform the check.

Discovery is not an environment-ready certificate: it does not import the complete native runtime,
validate CUDA/ABI compatibility, connect to Ray, inspect model/data files, load custom hooks, or check
SP dependencies. A package can be discoverable and still fail to import. Run it in the intended
training environment and resolve reported missing dependencies there.

Put wrapper options before `--`. Everything after that separator is forwarded verbatim, including
native `--help`, hook paths, repetitions, JSON values, and unknown options. Without a separator,
only the exact four `--harness-*` option names are consumed. Native validation and errors remain
the native trainer's responsibility. In particular, native help can require installed dependencies;
`--harness-help` works with Python's standard library alone.

On dispatch, the wrapper replaces its process with the current Python interpreter executing the
selected native script. It preserves the working directory and environment, prepending only this
checkout's `slime` directory to `PYTHONPATH`. Existing `PYTHONPATH`, `RAY_ADDRESS`, NCCL settings,
and custom-hook environment variables remain available. It does not add a DeerFlow path. The preview
omits the local interpreter, checkout path, and environment. It masks argument values,
including custom hook parameters. Use the original arguments to launch training.

For an existing Ray cluster, its daemons may predate the job's environment.
The native actor helper forwards runtime paths and the optional local metrics
settings `SLIME_METRICS_JSONL` and `SLIME_RUN_ID`. The StackPlanner launcher
sets both from its run configuration and keeps the existing `SP_METRICS_JSONL`
and `SP_TRAINING_RUN_ID` aliases for its hooks. For direct native launches,
use the generic names for metrics and select the variables your hooks need.

```bash
export SLIME_RAY_INHERITED_ENV_VARS=HARNESS_STATE_DIR,HARNESS_PROJECT_ROOT,TMPDIR
```

The selector reaches nested actors. Use comma-separated shell variable names.
Only nonempty driver values are copied. Explicit actor `env_vars` overrides
take precedence. The helper no longer forwards every variable prefixed with
`SP_`. The StackPlanner launcher declares its own worker settings and adds any
names you select. Use shared file paths for credentials and keep raw secrets
out of the selector. Worker hosts must already have access to the files.

## Native single-agent example

This example uses the repository's Qwen2.5-0.5B architecture arguments, native SGLang generation,
and the native `deepscaler` rule-based reward. It expects two prepared checkpoint directories and
the dapo-math-17k JSONL dataset at the paths below. Keep architecture arguments matched to the actual
checkpoint. The example uses one colocated GPU; available memory and kernel support must suit it.

```bash
source slime/scripts/models/qwen2.5-0.5B.sh
export CUDA_DEVICE_MAX_CONNECTIONS=1
python train_harness.py --harness-trainer sync -- \
  "${MODEL_ARGS[@]}" \
  --hf-checkpoint "$PWD/models/Qwen2.5-0.5B-Instruct" \
  --ref-load "$PWD/models/Qwen2.5-0.5B-Instruct-torch-dist" \
  --tokenizer-type HuggingFaceTokenizer \
  --tokenizer-model "$PWD/models/Qwen2.5-0.5B-Instruct" \
  --prompt-data "$PWD/data/dapo-math-17k.jsonl" \
  --input-key prompt --label-key label --apply-chat-template \
  --rm-type deepscaler \
  --actor-num-nodes 1 --actor-num-gpus-per-node 1 \
  --rollout-num-gpus 1 --rollout-num-gpus-per-engine 1 --colocate \
  --num-rollout 1 --rollout-batch-size 2 --n-samples-per-prompt 2 \
  --num-steps-per-rollout 1 --global-batch-size 4 \
  --rollout-max-response-len 256 --rollout-temperature 1 --rollout-top-p 1 \
  --advantage-estimator grpo --kl-coef 0 --entropy-coef 0 \
  --eps-clip 0.2 --eps-clip-high 0.28 \
  --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1 \
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 \
  --context-parallel-size 1 --expert-model-parallel-size 1 --expert-tensor-parallel-size 1 \
  --seq-length 4096 --use-dynamic-batch-size --max-tokens-per-gpu 2048 \
  --attention-dropout 0 --hidden-dropout 0 --attention-backend flash --bf16 \
  --sglang-mem-fraction-static 0.4 \
  --save "$PWD/outputs/generic-native/checkpoints" --save-interval 1
```

Insert `--harness-print-command` before the separator to review the command without launching it.
Neither the wrapper nor this native recipe requires SP/DeerFlow. A custom single-agent implementation
can replace generation with `--custom-generate-function-path your_package.agent.generate`, or scoring
with `--custom-rm-path your_package.reward.score`, using slime's existing function signatures and
Sample contract. Those example module names are supplied by the caller, not by this repository.
Rollout, sample, and training hook options likewise pass through without interpretation.

## SP custom-hook example using the same entry

SP is optional. This example explicitly selects the existing SP generation and reward-normalization
hooks. It expects the prepared Experiment A preset, its Qwen2.5-3B checkpoints and task JSONL,
the existing DeerFlow runtime dependencies, and the frozen-model/Search-R1 services configured by
`configs/deerflow_search_r1_only.yaml`. The local endpoints in that preset must be reachable from the
rollout-manager host. The wrapper does not start those services or run SP's specialized preflight.

```bash
export PYTHONPATH="$PWD/StackPlanner2.0/backend/packages/harness${PYTHONPATH:+:$PYTHONPATH}"
export SP_TRAINING_RESOLVED_CONFIG="$PWD/configs/experiment_a_central.yaml"
export SP_TRAINING_RUN_ID=generic-sp-a
export SLIME_RAY_INHERITED_ENV_VARS="SP_TRAINING_RESOLVED_CONFIG,SP_TRAINING_RUN_ID,DEER_FLOW_CONFIG_PATH${SLIME_RAY_INHERITED_ENV_VARS:+,$SLIME_RAY_INHERITED_ENV_VARS}"
export DEER_FLOW_CONFIG_PATH="$PWD/configs/deerflow_search_r1_only.yaml"
export CUDA_DEVICE_MAX_CONNECTIONS=1
source slime/scripts/models/qwen2.5-3B.sh
python train_harness.py --harness-trainer sync -- \
  "${MODEL_ARGS[@]}" \
  --hf-checkpoint "$PWD/models/Qwen2.5-3B-Instruct" \
  --ref-load "$PWD/models/Qwen2.5-3B-Instruct-torch-dist" \
  --tokenizer-type HuggingFaceTokenizer --tokenizer-model "$PWD/models/Qwen2.5-3B-Instruct" \
  --prompt-data "$PWD/data/asearcher_train.jsonl" \
  --input-key prompt --label-key label --apply-chat-template \
  --custom-generate-function-path slime_plugins.stackplanner.generate.generate \
  --custom-reward-post-process-path slime_plugins.stackplanner.rewards.normalize_by_episode \
  --actor-num-nodes 1 --actor-num-gpus-per-node 1 \
  --rollout-num-gpus 1 --rollout-num-gpus-per-engine 1 --colocate \
  --num-rollout 1 --rollout-batch-size 4 --n-samples-per-prompt 4 \
  --num-steps-per-rollout 1 --global-batch-size 16 \
  --rollout-max-context-len 16384 --rollout-max-response-len 1024 \
  --rollout-temperature 0.8 --rollout-top-p 1 \
  --advantage-estimator grpo --kl-coef 0 --optimizer adam --lr 1e-6 \
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 \
  --context-parallel-size 1 --expert-model-parallel-size 1 --expert-tensor-parallel-size 1 \
  --seq-length 16384 --use-dynamic-batch-size --max-tokens-per-gpu 16384 \
  --attention-dropout 0 --hidden-dropout 0 --attention-backend flash --bf16 \
  --sglang-tool-call-parser qwen \
  --save "$PWD/outputs/generic-sp-a/checkpoints" --save-interval 1
```

The SP hook loads the config named by `SP_TRAINING_RESOLVED_CONFIG` itself; the supplied preset is a
valid hook config. The wrapper neither resolves that file nor translates its fields into native CLI
options, so the caller must keep both consistent. The hook produces its own episode rewards, so this
example does not add a second custom reward model. Its existing exact-logprob contract requires
`top_p=1.0`. This is a Central-only hook example, not an automatic installation of CAPO/OLE loss,
gradient, or selection hooks. Use the existing SP CLI when those managed configuration/preflight
features are required. The preset's SP CLI `dry_run` field does not control this launcher;
use `--harness-print-command` before the separator for a preview.

## Batch prefetch and the continuous scheduler

Driver choice and scheduler choice are independent:

| Driver | Native rollout function | Behavior |
| --- | --- | --- |
| `--harness-trainer sync` | Default `slime.rollout.sglang_rollout.generate_rollout` | Generate a training batch, then train it. |
| `--harness-trainer async` | Default native rollout | Existing one-batch prefetch overlap in `train_async.py`. |
| Either driver | `slime.rollout.fully_async_rollout.generate_rollout_fully_async` | Continuous background group scheduler; completed groups stay warm across training rounds. |

Selecting `async` alone does not select the continuous scheduler. To select both, use the same
prepared native argument list as above with separate actor and rollout GPUs, remove `--colocate`,
and pass the explicit native scheduler hook. For example, this previews the scheduler selection:

```bash
python train_harness.py --harness-trainer async --harness-print-command -- \
  --rollout-function-path slime.rollout.fully_async_rollout.generate_rollout_fully_async \
  --fully-async-group-prefetch-factor 1 \
  --actor-num-nodes 1 --actor-num-gpus-per-node 1 \
  --rollout-num-gpus 1 --rollout-num-gpus-per-engine 1 \
  --rollout-batch-size 4 --n-samples-per-prompt 4
```

This short preview only illustrates the selection flags; a launch also needs its architecture,
checkpoint, dataset, optimizer, and hook arguments. The prefetch factor enlarges the bounded group
pool; it does not enlarge the per-sample generation semaphore. Native `train_async.py` disallows
colocation. Dataset-checkpoint steps deliberately stop driver-level next-batch prefetch until the
matching model/datasource save boundary completes. Weight updates pause and drain complete in-flight
episodes, preserve completed groups, and then restore admission. Save/update barriers can therefore
wait for long-tail episodes; the wrapper adds no throughput or live-process recovery guarantee.

Samples explicitly marked `remove_sample=True` are terminal, including failed episodes whose
sandboxes have closed. They keep their group position and zero loss mask; the scheduler does not
resume their tools. Before publishing training tensors, the manager checks each planned global
step for at least one valid loss token across all DP ranks. An empty step raises after any configured
raw rollout dump is saved. The in-memory source cursor may already have advanced; this failure does
not roll back tools or commit a new checkpoint. Nonempty steps with equal rewards retain the
configured algorithm's behavior; the check does not add zero-advantage filtering or resampling.

## Partial rollout and restart contracts

For non-SP generators, `--partial-rollout` and `--mask-offpolicy-in-partial-rollout` retain their native meaning. Native
single-agent generation can resume supported token prefixes. A custom generator handling interrupted
samples must explicitly declare `resume_mode = "token_prefix"` or `"turn_boundary"` and implement
that promise, preserving tokens, response-aligned logprobs/masks, request identity, and tool state
as applicable. Merely adding the attribute does not make a generator resumable.

Segmented SP/tool episodes cannot be reconstructed by replaying their inputs after their live
sandbox has closed. The existing SP hook is not declared prefix-resumable. The continuous scheduler
preserves live episode tasks across ordinary batch boundaries and drains them for task checkpoints.
For SP, `--partial-rollout` always selects [bounded publication](partial_rollout.md#opt-in-bounded-sp-rollout):
it can interrupt individual actor requests at publication while keeping the episode alive.
Checkpoints save completed task/queue state, not live Ray threads, external tool
processes, or sandbox sessions. See [partial rollout](partial_rollout.md) and
[async checkpoint boundaries](async_checkpoint.md) for the existing contracts and limits.

## Multiple nodes

Use the existing Ray cluster and native dimensions. The following preview uses
caller-supplied resource variables rather than a deployment inventory:

```bash
RAY_ADDRESS="${RAY_HEAD_IP:-192.0.2.10}:${RAY_HEAD_PORT:?Set the Ray port}" \
python train_harness.py --harness-print-command -- \
  --actor-num-nodes "${ACTOR_NODES:?Set actor host count}" \
  --actor-num-gpus-per-node "${ACTOR_GPUS_PER_NODE:?Set actor capacity}" \
  --rollout-num-gpus "${ROLLOUT_GPUS:?Set rollout capacity}" \
  --num-gpus-per-node "${GPUS_PER_NODE:?Set host capacity}" \
  --rollout-num-gpus-per-engine "${ROLLOUT_TP:?Set engine parallelism}" \
  --tensor-model-parallel-size "${ACTOR_TP:?Set actor tensor parallelism}" \
  --pipeline-model-parallel-size "${ACTOR_PP:?Set actor pipeline parallelism}" \
  --context-parallel-size "${ACTOR_CP:?Set actor context parallelism}" \
  --expert-model-parallel-size "${ACTOR_EP:?Set actor expert parallelism}" \
  --rollout-batch-size "${ROLLOUT_BATCH_SIZE:?Set rollout batch size}" \
  --n-samples-per-prompt "${SAMPLES_PER_PROMPT:?Set samples per prompt}"
```

Add the same prepared architecture/model/data/optimizer arguments for a real launch. `RAY_ADDRESS`
selects an already-running cluster; `ray job submit --address ... -- python train_harness.py ...`
is also the native job-submission route. Stage the same compatible Python environment, code,
custom-hook packages, checkpoint/data paths, and shared checkpoint output on the participating hosts;
configure NCCL/Gloo networking for the deployment. The wrapper supplies no cluster startup,
node-affinity policy, distributed environment certification, or automatic SP dependency installation.

## CPU verification

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=slime python -m pytest \
  -p no:cacheprovider -o addopts= -q --tb=short tests/test_generic_training_entry.py
```

The suite uses isolated `python -I -S` processes for import/help/preview/preflight
without SP or third-party site packages. Subprocess fixtures exercise `os.execve`
dispatch into the existing trainers and their native `__main__`/`train` methods,
replacing dependency, model, and Ray boundaries with CPU doubles. Assertions cover
the selected script, unchanged hook arguments, training and weight-update ordering,
missing dependencies/scripts, shell-sensitive values, inherited environment variables,
and option-separator handling. These control-flow checks do not certify a deployment
or establish GPU training correctness.
