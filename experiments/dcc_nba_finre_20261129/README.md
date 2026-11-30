# NBA / FinRE repair and reward experiment

CLAUSE is excluded from this experiment. One shared Central-only Qwen3-30B-A3B
LoRA policy trains on both tasks; specialists remain frozen. This directory
defines an experiment, not a claim that the new policy has improved. Publish
measured results separately after complete evaluation.

## Repairs and objective

The native binary rewards now include completion and empty-answer diagnostics.
Previously, an enabled empty-answer quality gate could reject successful NBA
and FinRE rollouts because their diagnostics were absent. Official evaluation
parsers and scoring code are unchanged.

The optional `classification_reward` objective uses private native labels only
on the host. A valid official success receives 1. Ambiguous multi-answer NBA
outputs, multiple FinRE labels, negation, and duplicate JSON answer keys receive
0 even when the official substring parser might accept them. No gold fields,
class strata or correctness feedback enter model messages.

| Task | Incorrect-answer shaping | Maximum |
|---|---|---:|
| NBA | Correct Boolean decision, then original operation/team fields, each worth one third of the partial budget. Field credit requires the correct violating decision. | 0.3 |
| FinRE | Wrong class within the presentation/hierarchy family (`Reversal` versus `Inappropriateness`). No partial credit for confusing dimensional `CombinationErr` with that family. | 0.1 |

There is no reward for length, tool counts, a plausible explanation or a judge's
opinion. Partial credit is a candidate learning signal: compare it with native
accuracy on the same training rollouts and judge checkpoints by native
validation accuracy. Higher shaped reward alone is not an improvement.

Use the native trainer's `advantage_protocol: classification-components-v1`.
Let `f = 1[shaped_reward == 1]` denote strict success after the ambiguity guard,
and `p = partial_credit` include the 0.3/0.1 budget. For each eight-trajectory
question group, the update uses:

```text
A = (f - mean(f)) / (std(f) + 1e-6) + (p - mean(p))
```

Do not standardize the partial term or normalize the combined advantage again.
Scalar GRPO normalization would turn an all-wrong group's `0.1/0` differences
into a full-strength unit-variance update, cancelling the intended small
weight. The decomposed rule keeps primary correctness strong and all-wrong
progress weak. If a group has any strict success, correct answers have positive
advantages and every wrong answer has a negative advantage at these caps.
The saved rollout and training metrics report the actual primary/partial
advantage magnitudes, strict successes and partial-only groups.

Legacy configs retain `scalar-zscore-v1`. Recovery refuses a changed advantage
protocol; start an explicit new trial. NBA/FinRE weight limits are checked
before loading GPUs. The native trainer honors configured PPO clipping and
rejects nonzero reference KL regularization, which it does not implement;
its reported KL measures old-versus-new policy differences.

New trainer snapshots also report `ppo_diagnostics` from the existing masked
response log ratios, with no additional model forward. They distinguish ratios
outside the PPO interval from surrogate terms actually clipped given the
advantage sign, and report raw log-ratio bins and the separate numerical
`[-20, 20]` exponential clamp. Counts are summed globally before division;
FSDP padding, masked tokens and zero-advantage episodes do not enter the
denominators. `objective_weighted_clip` weights tokens by the reciprocal of
their full episode token count, matching the episode-normalized loss. Its
denominator is active episode mass, whereas the other clipping fractions use
active tokens. Advantage magnitude is not an extra diagnostic weight. Counters
are returned from checkpointed loss chunks and consumed once, so backward
replay does not duplicate them. These metrics do not appear retroactively in
the running immutable v3 source.

The original `classification_reward` entry remains the v1 guard, including for
the running v3 trial. The optional `classification_reward_v2` entry adds a
narrow fallback for an officially correct NBA output that repeats the same
complete answer tuple. It rejects conflicting decisions/fields, incomplete True
blocks, lists of alternatives and mixed tuples. It does not add partial credit
or change FinRE scoring. Select it with `prepare.py --reward shaped-consistent`
or `--reward strict-consistent` in a **new trial**. The unsuffixed modes keep
v1. Recovery records the reward entry and refuses v1/v2 switches; mixed dataset
configs must also use the same entry. Historical recovery metadata without a
reward entry cannot adopt v2 implicitly. This compatibility repair has no measured policy gain yet.

Each update uses four NBA and four FinRE questions, eight trajectories each.
`coverage-stratified-v2` traverses every task in each dataset before repeating
it, spreading NBA complexity/decision and FinRE classes across the whole epoch
in proportion to their true counts. Equal stratum round-robin can exhaust rare
strata early and create a majority-only tail; v2 avoids that curriculum. Private
strata remain host-only. Recovery stores the consumed
sampler queue and RNG, independent of the next asynchronous prefetch. Changed
task contents or configuration invalidate recovery. Metrics expose question
exposures and effective dataset epochs, separately from optimizer updates.
The legacy v1 sampler remains explicitly supported for old checkpoints. A v1
state cannot silently resume as v2; a changed protocol requires a new run.

The trainer supports one-batch overlap with policy lag at most one update.
Endpoint configurations are immutable and fingerprinted so identically named
files and edited reward settings cannot alias in the routing cache. Only owned
GPU processes may be launched or stopped.

When SGLang supplies independent `output_ids` and `completion_tokens`, the
rollout adapter cross-checks both against the logprob token stream before
recording a trajectory. A missing optional field remains compatible with older
servers; a contradictory field is an infrastructure failure. Text is not
re-tokenized, so hidden EOS/stop tokens retain their original identities.
Session `seed` defaults are normalized to SGLang's `sampling_seed`; null seeds
are omitted and contradictory defaults fail locally before a server request.
Likelihood-outlier diagnostics identify the update, rollout policy, segment,
masked response positions and sequence hashes without exporting prompts.

`experiments/dcc_20261104/patch_sglang_lora.py` now also initializes the first
Triton LoRA CUDA-graph segment pointer to zero in SGLang 0.5.5.post3. It validates
the target installation and all source changes before writing, preserves
backups and supports upgrading the prior replicated-KV-only patch. Follow-up
repository repairs do not change already-running immutable source snapshots
or serving processes. Apply service patches only through an explicit owned
service restart with recorded source/configuration identities.

## Data and evaluation

Create native, group-disjoint train/validation splits entirely within the old
training region. The original held-out sets remain untouched. This run uses:

| Task | Training | Train-side validation | Full held-out test |
|---|---:|---:|---:|
| NBA | 147 | 26 | 43 |
| FinRE | 299 | 53 | 88 |

Validation accuracy uses the full 26/53 native task IDs. A public-input audit
found 26 unique NBA inputs across 23 evidence groups, and 45 unique FinRE
inputs across nine groups. FinRE contains eight same-group duplicate-input
pairs. Different inputs can also share XML/evidence, so neither the native
task count nor the unique-input count is an independent-sample count.

Those training counts describe the `inventory-v1` recipe used by the running
v3 trial. A training-only audit found 146 unique effective public NBA inputs
and 183 FinRE inputs. The full native input hash includes the original context,
XML/rules, ordered filenames, prompt and public metadata. Every duplicate has
the same training gold and native group; there are no conflicting labels.
Unique public inputs can still share evidence groups and are not statistically
independent examples.

The explicit `prepare.py --training-unit unique-public-input-v1` candidate
retains the smallest native ID for each complete public input. It validates
the full original training inventory against the other partitions before
dropping aliases. Conflicting gold is rejected in both modes; the unique mode
also refuses identical inputs crossing native groups. Private 0600 manifests
preserve every source ID, retained ID, input hash and source-task hash outside
Git. `inventory-v1` remains the default and preserves original rows and order.

This changes training weights. FinRE strata remain proportionally spread by
the retained inventory, with class counts 49 CombinationErr, 98
Inappropriateness and 36 Reversal, versus the original 138/98/63. The candidate
keeps four questions per dataset and eight trajectories per question; 300
updates correspond to about 8.22 NBA and 6.56 FinRE training-unit epochs.
Evaluation continues to score every original native task in its complete
validation/test selection. Changing the training unit is an explicit new
recipe, not a compatible recovery of the current sampler. It requires genuine
training calibration and subsequent native validation before any gain claim.

FinRE uses the existing native `dcc_files` plugin. Export **both** train-side
partitions with `dcc_preprocess.py export-files`, place them as siblings named
`train` and `test`, and retain their original `split-definition.json`. The
second partition is validation for this experiment. The exporter preserves
original XML, rules, labels and group identities; it changes evidence access
from RAGFlow to native file tools. It requires a fresh same-transport raw
baseline. Historical RAGFlow scores are not a paired comparison.

`prepare.py` accepts these exported bundles and the two original held-out
bundles. Its output is immutable and must be outside Git. It checks native
split binding and group separation, filters FinRE without admitting FinMR or
FinSM, validates the resolved config, and creates full validation/test
selections. Dataset-wide release sets containing training examples must never
be reported as held-out tests.

Example environment (set these paths for the machine):

```bash
export PYTHONPATH="$PWD:$PWD/slime:$PWD/StackPlanner2-DCCv2:$PWD/StackPlanner2-DCCv2/backend/packages/harness"
python experiments/dcc_nba_finre_20261129/prepare.py --help
python experiments/dcc_nba_finre_20261129/calibrate.py --help
python experiments/dcc_nba_finre_20261129/evaluate.py --help
```

Use `--reward strict` for the binary ablation with the same ambiguity guard,
`--reward shaped` for the candidate partial objective, or `--reward native` for
the unchanged official binary-reward comparison. Defaults are 300 updates, LR 3e-6, actor temperature
0.8, greedy evaluation, thinking enabled, context 73,728, response 8,192, LoRA
rank 16 on q/k/v/o, and 1,200-second episode deadlines. With four questions per
dataset per update, 300 updates expose NBA about 8.16 times and FinRE about
4.01 times, before any explicitly logged zero-variance rounds. These are
planned exposures, not completed training.

`calibrate.py` runs genuine training trajectories before optimizer allocation,
preserves every result, and compares native versus shaped within-question
variance on identical outputs. It does not update weights. Start FSDP with
`experiments/dcc_20261104/train_lora.py`, `--endpoints`, `--workers 32`,
`--fully-async`, `--cosine-lr`, `--steps 300`, and a fresh local output root
after calibration passes. Keep the 8-question × 8-trajectory batch contract.

`evaluate.py` shards **every** selected question across endpoint replicas.
Both raw and RL use the same public guidance, evidence transport, inference
budgets, sampling and native scorer. `--phase validation` is for selection;
`--phase test` is for the final complete 43/88 comparison. Only bounded
infrastructure retries are allowed. Policy deadlines and failed deliveries
stay in the original denominator. Summaries verify input identities, reject
missing/duplicate tasks, and include completion counts, NBA complexity and
FinRE confusion counts. Original predictions and native scores remain intact.

Pin the source snapshot/revision and model revision for every arm. Store
weights, raw trajectories, labels and per-question manifests outside Git;
commit only source, documentation and safe aggregate results. Keep local tool
state and session databases outside Git as well.

## Repeated validation and frozen full tests

Greedy sampling does not make the entire native workflow repeatable: native
run and memory identifiers enter Central's context. Two raw runs differed on
23/53 FinRE question outcomes despite totals of 27 and 28 correct. Compare
multiple complete runs, not just a one-question difference in total score.
New evaluation diagnostics also record Central input/output token hashes and
lengths, allowing actual prompt variation to be checked without exporting text.

The revised plan uses three raw validation runs and three complete validation
runs for **each** checkpoint at steps 10, 25, 50, 100, 150, 200, 250 and 300.
It was frozen on 2026-11-29 at 22:10:10 UTC, before the step-25 checkpoint or
summary existed and before any final held-out inference. It replaces the
original single-run/top-two filter, whose noisy screening could discard a
better checkpoint. The original plan remains archived. `selection.py`
groups repeats of the same checkpoint and ranks their **mean** native accuracy
gains by the weaker dataset first, then mean gain. It rechecks original native
artifacts, source/protocol binding and train/validation separation. It never
chooses the best single repeat. Set `required_repeats` explicitly. The following
illustrates one candidate entry; the production configuration includes all
eight candidates, each with its three full validation summaries:

```json
{
  "required_repeats": {"raw": 3, "candidate": 3},
  "baselines": ["raw1/summary.json", "raw2/summary.json", "raw3/summary.json"],
  "candidates": [{
    "trial": "v3", "step": 100,
    "training_source": "prepared/shaped-v3/mixed-train.jsonl",
    "summaries": ["val100-r1/summary.json", "val100-r2/summary.json", "val100-r3/summary.json"]
  }]
}
```

`select --config CONFIG --output FROZEN` freezes one shared adapter's weights
and config hashes. Before each test arm, run
`prepare-test --selection FROZEN --arm raw|rl --output TEST_DIR`. Then use the
normal evaluator with `--phase test`, passing `FROZEN/selected-adapter` for RL.
Finally, `aggregate --selection FROZEN --raw RAW_SUMMARY --rl RL_SUMMARY
--output REPORT` verifies all 43/88 questions, preserves policy failures as
zero, checks the pre-inference selection receipts, and reports paired wins,
losses and exact McNemar diagnostics. The frozen selection cannot be replaced
after seeing test scores. Repeated test questions remain the same 43/88 tasks;
do not treat repeated runs as extra independent benchmark questions.

`diagnostics.py` supports **validation only**. It reports class recalls with
failed deliveries, macro recall, the original training-pool prior weighted
diagnostic, document-group summaries and repeat flips without changing native
scores. FinRE validation has nine document groups and only one CombinationErr
group; these diagnostics supplement the predeclared accuracy selection rule.

Run candidate validation evaluations across the configured inference replicas
with matching shard workers. Every run covers NBA 26 and FinRE 53 questions;
failed deliveries remain zero in those denominators. With the three raw runs,
there are 27 validation evaluations across eight candidate steps.
Repeated measurements do not add independent questions or FinRE document groups.

## Observed hardware utilization

`plot_utilization.py --help` generates a standalone HTML report, PNG curves,
per-card heatmap and step-timing plot from local telemetry and trainer metrics.
It discovers observed GPUs from the telemetry stream or uses an optional
private `--fleet-config` JSON file to group devices and exclude unrelated GPUs.
Board busy includes every process on each selected card. Verified experiment
process SM is reported separately, with unavailable measurements left missing.
The recorded asynchronous run is observational and has no synchronous control
arm from which to claim a measured speedup.

`experiments/dcc_20261104/benchmark_optimized_moe.py` defaults to a CPU-only
operator test plan. Its explicit `--run` mode loads one frozen real MLP and
checks BF16 outputs and input/router-logit gradients, including checkpoint
replay, skewed routing and repeat variation. It does not change trainer
dispatch. A single-layer numerical pass is insufficient to adopt grouped MoE;
check measured performance and full-model/FSDP behavior separately.
