# Generic training entry

`train_harness.py` is a standard-library wrapper around the existing `slime/train.py` and
`slime/train_async.py`. It adds no trainer, model factory, reward policy, scheduler, or tool loop.
It does not import StackPlanner/DeerFlow or install dependencies. Native single-agent training uses
the same entry as an explicitly selected custom agent hook.

Run the examples from the repository root with the Python environment that already contains the
native slime/Megatron/SGLang runtime. Model weights, converted Megatron checkpoints, datasets, and
any services required by custom hooks must already exist. The commands below are launch examples;
no training run was launched while implementing this wrapper.

When using this repository's source-built environment, expose the matching
Megatron checkout after sourcing `scripts/training_env.sh`:

```bash
source scripts/training_env.sh
export PYTHONPATH="${SP_SOURCE_ROOT:-$HOME/.cache/harness-rl/sources}/Megatron-LM${PYTHONPATH:+:$PYTHONPATH}"
```

The editable MCore package alone may expose `megatron.core` without its sibling
`megatron.training`. The wrapper adds slime's path; it does not locate a separate
Megatron checkout or install training modules.

## Wrapper options and checks

```bash
python train_harness.py --harness-help
python train_harness.py --harness-preflight
python train_harness.py --harness-trainer async --harness-print-command -- \
  --rollout-batch-size 2 --n-samples-per-prompt 2
```

`--harness-trainer sync` selects `slime/train.py` and is the default. `async` selects the existing
`slime/train_async.py` driver. `--harness-print-command` prints a shell-quoted native command and exits;
`--harness-preflight` checks whether a short list of native dependency modules can be discovered,
reports each missing module, and exits nonzero if any are missing. Neither option starts a trainer.
They may be combined to print the command and perform the check.

Discovery is not an environment-ready certificate: it does not import the complete native runtime,
validate CUDA/ABI compatibility, connect to Ray, inspect model/data files, load custom hooks, or check
SP dependencies. A package can be discoverable and still fail to import. Run it in the intended
training environment and resolve reported missing dependencies there. For example, the isolated CPU
development environment reported missing `sglang`, `sglang_router`, `megatron.core`, `torch_memory_saver`,
and `omegaconf`; the wrapper did not install substitutes or claim readiness.

Put wrapper options before `--`. Everything after that separator is forwarded verbatim, including
native `--help`, hook paths, repetitions, JSON values, and unknown options. Without a separator,
only the exact four `--harness-*` option names are consumed. Native validation and errors remain
the native trainer's responsibility. In particular, native help can require installed dependencies;
`--harness-help` works with Python's standard library alone.

On dispatch, the wrapper replaces its process with the current Python interpreter executing the
selected native script. It preserves the working directory and environment, prepending only this
checkout's `slime` directory to `PYTHONPATH`. Existing `PYTHONPATH`, `RAY_ADDRESS`, NCCL settings,
and custom-hook environment variables remain available. It does not add a DeerFlow path. The preview
includes the same `PYTHONPATH` prefix so its printed command can be reused directly.

For an existing Ray cluster, its daemons may predate the job's environment.
The native actor helper forwards runtime paths and existing `SP_*` settings.
Any Harness can explicitly select additional variables without adding its names
to the core:

```bash
export SLIME_RAY_INHERITED_ENV_VARS=HARNESS_STATE_DIR,HARNESS_PROJECT_ROOT,TMPDIR
```

Only selected, nonempty values present in the driver environment are copied;
the selector also reaches nested actors. Names must be comma-separated shell
variable names. Explicit actor `env_vars` overrides take precedence. An unset
selector retains existing behavior. Selected filesystem paths must already be
usable on the worker hosts; forwarding a name does not copy files or create
directories. The helper does not print environment values.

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

`--partial-rollout` and `--mask-offpolicy-in-partial-rollout` retain their native meaning. Native
single-agent generation can resume supported token prefixes. A custom generator handling interrupted
samples must explicitly declare `resume_mode = "token_prefix"` or `"turn_boundary"` and implement
that promise, preserving tokens, response-aligned logprobs/masks, request identity, and tool state
as applicable. Merely adding the attribute does not make a generator resumable.

Segmented SP/tool episodes cannot be reconstructed by replaying their inputs after their live
sandbox has closed. The existing SP hook is not declared prefix-resumable. The continuous scheduler
preserves live episode tasks across ordinary batch boundaries and drains them for task checkpoints
and weight updates. Checkpoints save completed task/queue state, not live Ray threads, external tool
processes, or sandbox sessions. See [partial rollout](partial_rollout.md) and
[async checkpoint boundaries](async_checkpoint.md) for the existing contracts and limits.

## Multiple nodes

Use the existing Ray cluster and native dimensions, not SP topology/config options. For example,
with two actor hosts of four GPUs each and eight separate rollout GPUs, the resource-selection
portion can be reviewed with:

```bash
RAY_ADDRESS=10.0.0.1:6379 python train_harness.py --harness-print-command -- \
  --actor-num-nodes 2 --actor-num-gpus-per-node 4 \
  --rollout-num-gpus 8 --num-gpus-per-node 4 --rollout-num-gpus-per-engine 4 \
  --tensor-model-parallel-size 4 --pipeline-model-parallel-size 1 \
  --context-parallel-size 1 --expert-model-parallel-size 1 \
  --rollout-batch-size 4 --n-samples-per-prompt 4
```

Add the same prepared architecture/model/data/optimizer arguments for a real launch. `RAY_ADDRESS`
selects an already-running cluster; `ray job submit --address ... -- python train_harness.py ...`
is also the native job-submission route. Stage the same compatible Python environment, code,
custom-hook packages, checkpoint/data paths, and shared checkpoint output on the participating hosts;
configure NCCL/Gloo networking for the deployment. The wrapper supplies no cluster startup,
node-affinity policy, distributed environment certification, or automatic SP dependency installation.

## CPU verification

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=slime /tmp/sprl-1212-cpu/bin/python -m pytest \
  -p no:cacheprovider -o addopts= -q --tb=short tests/test_generic_training_entry.py
```

The suite passes 17 cases. Isolated `python -I -S` processes verify import/help/preview/preflight
without SP or any third-party site packages. Two subprocess tests perform actual `os.execve`
dispatch into the existing trainers and execute their native `__main__`/`train` methods, replacing
only dependency, model, and Ray boundaries with CPU doubles. They verify the selected script,
unchanged native hook arguments, one training step, and native sync/async weight-update ordering.
Other cases cover missing dependencies, missing native scripts, shell-sensitive values,
unmodified environment variables, and option-separator handling. These are control-flow tests;
no real model, GPU training, or Ray runtime was started.

Ruff 0.14.11 checks and formatting pass with line length 120. The new entry tests also passed
together with the unchanged async checkpoint regressions: **58 passed** in 3.03 seconds.
