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
├── StackPlanner2.0/                  # Multi-agent harness and runtime
├── slime/                            # Distributed RL training framework
├── slime/slime_plugins/stackplanner/ # Harness-RL integration and CAPO
├── configs/                          # Portable example configurations
├── scripts/                          # Data, probing, service, and evaluation tools
└── train_stackplanner.py             # Training entry point
```

## Installation

The supported setup is Linux x86_64 with NVIDIA GPUs, a compatible CUDA driver,
Git, Make, and Python 3.12.

```bash
git clone --branch Harness-RL https://github.com/jiangxinke/Harness-RL.git
cd Harness-RL

make doctor
make setup
source scripts/training_env.sh
```

The setup is stored under `$HOME/.cache/harness-rl` by default. To use another
location, set `SP_ENV_PREFIX`, `SP_SOURCE_ROOT`, or `SP_BUILD_CACHE` when running
`make setup`.

## Prepare data

Download and convert the pinned ASearcher training split:

```bash
make prepare-data
```

Prepare the evaluation manifest:

```bash
make prepare-eval
```

Generated datasets are written to `data/` and are not tracked by Git.

## Prepare models

Place the Hugging Face checkpoint and its Megatron torch-distributed conversion
at locations of your choice. slime includes the conversion utility:

```bash
python slime/tools/convert_hf_to_torch_dist.py --help
```

Update `hf_checkpoint`, `reference_checkpoint`, `tokenizer`, the distributed
topology, and the model architecture arguments in the selected file under
`configs/`.

## Configure retrieval

Harness-RL uses the Search-R1 retriever through the standard StackPlanner
`web_search` interface.

Connection failures and malformed retriever responses invalidate the whole
training episode, including errors handled inside frozen specialists. Such
episodes receive zero loss masks and retryable infrastructure metadata;
ordinary empty search results remain valid tool outcomes.

```bash
make search-setup
python scripts/prepare_search_r1_assets.py \
  --asset-dir "$HOME/.cache/harness-rl/search-r1"
make search-start
make configure-runtime
```

Set `SP_SEARCH_R1_ROOT`, `SP_SEARCH_R1_CUDA_DEVICES`, or `SP_SERVICE_HOST` to
match your deployment. The committed configuration contains no credentials and
uses loopback service addresses by default.

Central-only runs also require a frozen OpenAI-compatible specialist endpoint:

```bash
SP_FROZEN_MODEL_PATH=/path/to/model make frozen-start
```

## Train

Three portable templates are provided:

| Configuration | Training policy | CAPO scope |
|---|---|---|
| `configs/experiment_a_central.yaml` | Central agent only | Disabled |
| `configs/experiment_b_all_agents.yaml` | Central and specialist policies | Action/argument routes across actor roles |
| `configs/experiment_c_capability_decoupled.yaml` | Central agent only | Action/argument routes for the central policy |

For experiment D (joint GRPO without CAPO), reuse A's model, data and sampling
settings. Use a new run ID. B and C retain their existing CAPO contracts.

```bash
python train_stackplanner.py --config configs/experiment_a_central.yaml \
  --experiment D --mode shared-all-agents --run-id d-baseline \
  --no-colocate --no-offload --partial-rollout --dry-run
```

Registered policy roles share the actor; non-policy helpers stay frozen.
SP `--partial-rollout` uses [bounded publication](docs/partial_rollout.md#opt-in-bounded-sp-rollout)
on separate actor and rollout GPUs. A full batch can train while other groups
remain live. Publication gives outstanding actor requests 10 seconds by default,
then interrupts only remaining requests. For ordinary colocated training omit
`--partial-rollout`, `--no-colocate` and `--no-offload` from the example.

Only for a configured MoE model: use `--use-routing-replay` (R2, records
routes during a training forward) **or** `--use-rollout-routing-replay`
(R3, requires full SGLang expert IDs for each request). R3 uses a separate
sample per model call with the original rollout ID; repeated prompt tokens
are context only. Budget for additional prompt processing. Neither replay
flag is needed for a dense model. A dry run does not verify GPU routing.

### LoRA or full training

For the optional Bridge dependency, target modules, checkpoint layout and
validation commands see [LoRA on the SLIME actor](docs/peft.md).

Qwen3-8B preflight with the bundled smoke tasks (no training or GPU reservation):

```bash
QWEN=models/Qwen3-8B
python train_stackplanner.py --config configs/qwen3_8b_joint_lora.yaml \
  --hf-checkpoint "$QWEN" --reference-checkpoint "$QWEN" --dry-run
```

This example loads HF weights directly and expects Megatron-LM under `third_party/Megatron-LM`.
Override `--megatron-path` if needed. Use `--data-path` for real training data;
the smoke fixture is only for checking the pipeline. Live runs still need the
configured Search-R1 service and Ray environment.

Use the same `train_stackplanner.py` entry and SLIME trainer for both.
With model, data and hardware paths configured in template A, preview a
shared Central + subagent LoRA run:

```bash
python train_stackplanner.py --config configs/experiment_a_central.yaml \
  --experiment D --mode shared-all-agents --run-id d-lora \
  --finetune-method lora --lora-rank 16 --lora-alpha 32 \
  --learning-rate 0.00005 --dry-run
```

- **Start:** replace `--dry-run` with `--no-dry-run` after preflight passes.
  Template A describes Qwen2.5-3B; when changing models, also match the
  architecture flags, tokenizer and checkpoints to the new model.
- **Central only:** omit `--experiment D --mode shared-all-agents`,
  choose another run ID and configure A's frozen specialist service.
- **Full training:** omit the LoRA options and use the full-training LR
  from the template. `--finetune-method full` is the default.
- **Resume Bridge LoRA:** use a new run ID, the original base and matching
  LoRA settings, plus `--resume-from outputs/d-lora/checkpoints`.
  Each save exports `adapter_step_*` and keeps the latest compact Megatron
  training checkpoint in that run. Request merged HF files with `--lora-export-hf`.
- **Older checkpoints:** select `--lora-type legacy` for the original custom
  fused attention implementation and its full checkpoint format.

The default LoRA backend is Megatron Bridge `canonical` (separate Q/K/V
and output adapters); `fused` uses Bridge's fused QKV. Start with BF16
Qwen and actor TP=PP=EP=1. CAPO and PPO are unsupported in this mode.
`--lora-sync merged` transfers merged weights by default. Adapter-only sync
is experimental and requires a compatible managed SGLang setup.

The templates use relative repository paths and start in dry-run mode. Edit the
model paths and hardware topology, inspect the resolved command, then set
`dry_run` to `false`.

```bash
python train_stackplanner.py \
  --config configs/experiment_a_central.yaml \
  --print-command

python train_stackplanner.py \
  --config configs/experiment_a_central.yaml
```

Resume from a slime checkpoint with:

```bash
python train_stackplanner.py \
  --config configs/experiment_a_central.yaml \
  --resume-from /path/to/torch-dist-checkpoint
```

## Optional OLE sample selection

OLE is disabled by default in all three templates. Enable it for A, B, or C
with `ole_enabled: true` in the configuration or the CLI switch:

```bash
python train_stackplanner.py \
  --config configs/experiment_a_central.yaml \
  --ole-enabled --ole-threshold-percent 0.4 --ole-k 1.0 \
  --ole-init-threshold 0.0
```

Use `--no-ole-enabled` to override an enabled configuration. The existing
`dry_run` setting still applies. OLE adds two slime plugin hooks only when
enabled; the disabled launch command and training behavior are unchanged.

Following the reference implementation in `../OLE`, each prompt group is
scored as `mean(episode_reward) + ole_k * std(episode_reward)` using the
population standard deviation. Scores strictly below the **previous rollout
batch's threshold** have their policy advantages set to zero after advantage
computation and whitening. The current batch sets the next threshold to the
`1 - ole_threshold_percent` quantile (0.4 targets the upper 40%; ties and
batch-to-batch changes can change the actual retained fraction).

Each episode counts once even when it produces many agent/session segments
or CAPO children. Infrastructure failures and episodes without actor tokens
are excluded from scoring. Rewards, critic returns, entropy/KL terms, loss
masks, CAPO routes, and batch scheduling retain their existing behavior.
Scores use the original episode rewards before GRPO normalization.

Thresholds and discard counts are stored in the standard rollout data-source
checkpoint under `checkpoints/rollout/`, and `--resume-from` restores them.
Keep these files together with the model checkpoint. Evaluation bypasses OLE.
Training-only replay with OLE requires rollout dumps collected with OLE enabled;
it reuses their recorded selection decisions. The rollout log includes
`ole/threshold`, `ole/next_threshold`, `ole/discarded_groups`,
`ole/discarded_episodes`, and cumulative `ole/discarded_total`.

## Build CAPO routing artifacts

Experiments B and C require routing metadata generated from successful rollout
records. These files are runtime inputs and remain outside version control.

```bash
torchrun --nproc-per-node 1 scripts/probe_stackplanner_capabilities.py \
  --model /path/to/hugging-face-checkpoint \
  --model-digest <sha256> \
  --rollout-glob "outputs/<run-id>/trajectories/*.jsonl" \
  --output-dir outputs/capability/central \
  --taxonomy central-capability
```

Use `--taxonomy all-agent-action-output` for joint multi-agent training, then
point the capability fields in the corresponding configuration to the generated
directory.

## Evaluate

slime's in-training evaluation uses greedy sampling (`temperature=0`,
`top_p=1`) for both actor and frozen roles. Training keeps the configured
temperature. The built-in StackPlanner rollout requires `top_p=1`: its adapter
does not yet retain the exact nucleus-token metadata required by slime's
training converter. Other values are rejected during configuration, before
generation. Custom generators can supply their own top-p replay support.
The upstream branch review and regression commands are
recorded in [the bug-fix review](docs/upstream-bugfix-review.md).

Generate predictions with the production StackPlanner graph:

```bash
python scripts/generate_evaluation_predictions.py \
  --manifest data/evaluation_630.jsonl \
  --output-dir outputs/evaluation \
  --checkpoint /path/to/checkpoint \
  --checkpoint-digest <sha256> \
  --actor-base-url http://127.0.0.1:18001/v1 \
  --actor-model Qwen2.5-3B-Instruct \
  --frozen-base-url http://127.0.0.1:18002/v1 \
  --frozen-model Qwen2.5-3B-Instruct
```

Score the generated predictions with an OpenAI-compatible judge:

```bash
python scripts/evaluate_predictions.py \
  --manifest data/evaluation_630.jsonl \
  --predictions outputs/evaluation/predictions.jsonl \
  --output-dir outputs/evaluation/report \
  --judge-base-url http://127.0.0.1:18002/v1
```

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
