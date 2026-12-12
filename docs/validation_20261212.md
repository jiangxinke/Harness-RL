# Qwen3-8B validation, 2026-12-12

## Continuous complete-group scheduling

The existing continuous worker reduced rollout wall time in this fixed workload.
This experiment measures generation, native reward calculation and delivery;
it contains no optimizer, simulated training delay or weight update.

One Qwen3-8B SGLang TP2 engine ran on two allocated A100 80 GB GPUs on node-1.
The driver and native router ran on node-0. This verifies cross-node HTTP serving,
not an optimizer distributed over two training nodes. Serving used frozen commit
`2ab0a647e1fa02a5688b073d310f42d44efbd4e7`; measurement code used
`4e121f9ec9438e67b2cbc09e4ec9be4a55d646bd`.

The finite dataset contains 32 training-only GSM8K questions, alternating the
lower and upper halves of their actual rendered prompt lengths. These are prompt
length categories, not assumed response durations. Each group has eight samples;
both arms use batch size 4, concurrency 32, prefetch factor 1, temperature 0,
top-p 1, response cap 512, native DAPO rewards and thinking disabled. Both arms
process all 32 groups and use the same local tokenizer and immutable data.

- Source 32-row JSONL SHA256:
  `643b74d446d7ef8fb03dbff7d0d31dc32d196739a829960a38ca2f1728393361`.
- Mixed measurement JSONL SHA256:
  `e005064580f8fbde5da4c96745917d206006334679bab666076f44e2db2d8713`.

One full-dataset warmup preceded four independent measurement processes, in
baseline/continuous/continuous/baseline order. No cache flush or concurrent
requests from another workload were issued to this endpoint.

| Arm, execution order | Wall seconds | Retained response tokens | Tokens/second |
| --- | ---: | ---: | ---: |
| Batch barrier, 1 | 19.282 | 52,491 | 2,722.35 |
| Continuous, 2 | 14.951 | 52,909 | 3,538.94 |
| Continuous, 3 | 14.895 | 52,797 | 3,544.67 |
| Batch barrier, 4 | 18.948 | 52,507 | 2,771.13 |

Mean wall time was 19.115 versus 14.923 seconds, a 21.9% reduction. The mean
retained-token rate increased 28.9%. Outputs differ slightly despite temperature
zero; these are equal-input/equal-budget measurements, not identical generated
token streams. Two measurements per arm do not establish a general speedup.

Every run delivered exactly 32 groups with no missing or duplicate root IDs,
16 short-prompt groups, 16 long-prompt groups and 22,496 initial prompt tokens
across their eight samples. The largest observed intermediate bucket-share
deviation was 5 percentage points for continuous scheduling and zero for the
fixed-order baseline; final bucket counts matched. Complete-to-delivery mean
wait increased from approximately 0.709 to 0.803 seconds, while P95 decreased
from approximately 1.938 to 1.685 seconds. Faster total scheduling does not make
every waiting-time statistic smaller or remove intermediate selection effects.

GPU memory snapshots were approximately 57,428–57,430 MiB per serving GPU in
both arms. They are snapshots, not sampled peak memory. Server-observed versions
were the unchanged label `default`; this is not evidence of optimizer publication
numbering or policy lag. Recompute tokens and retry counts remain unknown/null.

Artifacts on the execution host are under
`/home/aiscuser/zzx/SP/sprl-1212-runs/gpu/partial-fixed-workload-v2`:
`01-baseline.json`, `02-fully_async.json`, `03-fully_async.json`,
`04-baseline.json`, their logs, GPU snapshots and input provenance. The native
endpoint log is in the sibling `partial-endpoint-2ab0a64` directory. Data and
runtime artifacts are not committed. See [the measurement protocol](partial_benchmark.md)
for portable commands and interpretation.

## Real optimization and checkpoint checks

A separate native GRPO baseline ran frozen commit `2ab0a64` on node-0 GPU 0–3,
Qwen3-8B BF16, TP2/DP2, two rollout/update steps, learning rate 1e-6,
four prompts per batch and eight samples per prompt. It exited successfully.
Both steps logged `optimizer_update_successful=1`, finite losses and gradient
norms 2.00662 and 1.47189. These are short-run correctness checks, not convergence.

Compared with the initial HF weights, exported layer-0 query projection and
layer-35 output projection each contain 16,777,216 elements; respectively
287,061 and 283,542 changed. Their difference L2 norms are 0.00122484 and
0.00125164. The native full checkpoint at iteration 1 contains optimizer state;
all 2,486 DCP storage references across eight files passed existence/length
checks. A HF export alone is not a full optimizer/RNG/data recovery checkpoint.

Baseline artifacts are in
`/home/aiscuser/zzx/SP/sprl-1212-runs/gpu/baseline-main-2ab0a64-v2`, including
`command.sh`, `driver.log`, `checkpoint`, `hf-1` and
`checkpoint-verification.json`. The baseline's first failed attempt omitted
native DAPO's `--reward-key score`; it completed rollout but no optimization,
and is excluded from successful results.

The first resume attempt loaded the native model, optimizer and source cursor
but failed an intentional equality diagnostic:
the SGLang snapshot was initialized from the original HF model while the actor
restored trained weights. The rerun initializes SGLang from the matching `hf-1`
export and still loads the full training checkpoint, preserving the strict
comparison. Do not count this first attempt as a successful resumed update.

The corrected resume used the generic `train_harness.py` entry, loaded the full
native checkpoint at iteration 1 and completed update 2, then saved both a full
iteration-2 checkpoint and `hf-2`. It exited 0 at 12:24:25 UTC. The resumed step
logged loss -1.862645149230957e-08, gradient norm 2.7199697279648025 and
`optimizer_update_successful=1`. Compared with `hf-1`, the same two full tensors
changed in 197,281 and 197,234 elements; delta L2 norms were 0.00115718 and
0.00115321. All 2,486 DCP references across eight files again passed bounds checks.

Baseline groups 0–7 contain sample indices 0–63; the resumed batch has groups
8–11 and indices 64–95, without overlap. Saved source counters advance from
offset/group/sample 8/8/64 to 12/12/96. This verifies this unshuffled native run's
data continuation and a real subsequent update. It does not verify bitwise
sampling replay, equality of all optimizer tensors, or custom-tool/continuous
consumer restoration. Artifacts and the independent CPU verification report
are under the sibling `resume-main-2ab0a64-v2` directory.

This frozen version's publication counter restarts: served labels are `1`, `2`
before restart and `1` after it, despite the continued data cursor and changed
weights. Those are observed response labels, not globally comparable policy
steps. Neither checkpoint paths nor rollout IDs repair that missing provenance.
The subsequent [publication-state change](publication_state.md) persists actual
allocator/completed-publication state in native checkpoints, with CPU regression
coverage. The DCC run below verifies a real saved publication state; actual cold
GPU continuation of that state remains a separate check. This change does not
retroactively repair the older frozen-run labels or provide a crash-safe journal.

## Native DCC NBA attempt

The DCC NBA run at frozen commit `0a5db9d` used the existing continuous worker,
four actor GPUs (TP2/DP2), two separate rollout GPUs and the unchanged two-GPU
frozen research-role endpoint. It completed two native steps and full/HF saving,
then exited 0 at 12:49:22 UTC. Both batches had reward min/max/mean 0, advantages
0 and gradient norm 0. `optimizer_update_successful=1` records a successful
optimizer call here; it does not establish effective learning.
An independent CPU comparison of the exported layer-0 query and layer-35 output
projections found zero changed elements in both complete 16,777,216-element
tensors, with identical byte hashes. This check covers those tensors, not the
entire model.

All 24 persisted episodes, including drained surplus, ended in
`recovery_exhausted`, without accepted delivery. Several frozen research calls
failed the real context check after repeated long-rule reads: for example,
40,199 input tokens plus 2,048 completion tokens exceed the model's 40,960-token
context. A prior attempt also exposed an overlong Unix IPC path in TMPDIR;
another was stopped before optimization after discovering that the configured
six subagent turns were six graph nodes, below the middleware-to-first-model
path. Failed attempts are retained and excluded from successful learning claims.

Artifacts are in
`/home/aiscuser/zzx/SP/sprl-1212-runs/gpu/dcc-nba-0a5db9d-v3` and the private
native run directory recorded there. Failed runs remain available alongside the
following corrected run.

## Native DCC NBA updates with full source checks

The subsequent run used immutable DCC commit
`51ea93a9f7c53f95e05c96204bb7bf59c9aa21af`, the same native NBA training split,
four actor GPUs (TP2/DP2), two resident rollout GPUs, the frozen TP2 research
endpoint, and two batches of eight episodes. It exited 0 at 13:20:12 UTC after
full native iteration-1 and matching `hf_step_1` saves.

This configuration enables the existing full-source prefetch, raises the native
read-result cap to 100,000 characters, and uses a 32,768-token training context
with the existing 40,960-token model context. Summarization is disabled for this
bounded run. The DCC-only token-count correction reads actual input IDs instead
of counting two BatchEncoding keys. Representative production-tokenizer CPU
checks find 27,077 tokens after source-ready tool suppression; adding 2,048
reply and 2,048 safety tokens gives 31,173. Full-source, native delivery and
accuracy checks remain unchanged; no zero-variance resampling is enabled.

The 16 consumed episodes include six accepted deliveries: four correct and two
incorrect. Ten episodes end in policy failure. Each eight-episode training batch
has two reward-1 episodes and six reward-0 episodes. Eight additional completed
episodes are surplus prefetch, excluded from these training counts. This short
run establishes neither a population accuracy estimate nor convergence.

Both optimizer calls report success, finite losses and nonzero gradient norms
4.6280344726 and 6.3141906287. An independent CPU comparison of every element in
the exported layer-0 query and layer-35 output projections finds respectively
282,869 and 308,232 changed BF16 elements out of 16,777,216 per tensor. Difference
L2 norms are 0.00121735 and 0.00131762. This confirms changes in those two complete
tensors, not an audit of every model or optimizer tensor.

Failures remain material: nine distinct frozen-provider requests exceed the real
40,960-token context after later tool activity, and one research run reaches the
128-node recursion cap. A prefetch admission check does not bound every later
model request. Native background memory is enabled by the omitted default and
attempts its default service after episode scope exits; those requests receive
401 and do not provide useful work. This run's timing is not a controlled
training-speed comparison. Subsequent isolated runs explicitly disable that
unneeded background service in their private native configuration.

Artifacts are under
`/home/aiscuser/zzx/SP/sprl-1212-runs/gpu/dcc-nba-51ea93a-v4`.
The reused CPU tensor checker writes `zero-update-verification.json`; its result
is `selected_tensors_entirely_unchanged=false`, with 591,101 changed elements.
The saved common checkpoint has publication schema1, next version3, last
completed version2 and no published tag for the newly trained saved model. The
actual native reader returns the same state. It was saved before the final live
publication, whose log cannot rewrite the saved snapshot. All 2,486 DCP storage
references across eight files pass bounds/coverage checks. Two optimizer control
objects contain step2 and both RNG objects decode with required fields; large
optimizer tensors were not compared numerically.

Source inspection accounts for 16 consumed roots/32 segments and eight saved
ready roots/17 segments, without duplicate or missing roots. The latter comprise
seven two-segment episodes and one three-segment episode; segment rows are not
extra independently sampled episodes. Real source load/register/snapshot and
worker queue take methods were exercised on CPU without starting a worker thread.
That snapshot check is not a GPU training continuation. Full recovery remains
separate from successful checkpoint/HF export and CPU decoding.

## Main SP native optimization

Frozen main `203102df` ran the generic async entry with the existing optional SP
hook, native local tools, real train-only GSM8K, a Central-only TP2/DP2 actor,
two separate rollout GPUs and the frozen research-role endpoint. The corrected
v2 launch supplies the Tensorboard directory required by the native command;
its model/data/sampling/budget match v1, which exited before optimization on
that missing logging setting. V2 completed two updates, full/HF saving and
exited0 at 13:25:20 UTC. Gradient norms are 3.3934012443 and 3.0784935126.

Independent CPU comparison finds 288,684 and 290,619 changed elements in the
same two complete projection tensors. All DCP references and HF headers pass
validation on node-1, where actor rank0 saved them. Source evidence on node-0
accounts for 16 consumed and eight saved ready roots with sample index24.
Only necessary small metadata and two HF shards were copied for this inspection;
that partial evidence copy is not a recoverable full checkpoint or HF export.
Artifacts are `gpu/sp-local-python-203102d-v2`; the separate report is under
the private sidecar `sp-v2-artifact-prep` directory on the execution host.

Coder startup/completion and token-F1 rewards do not independently establish a
bash or Python call. The later [optional tool observer](stackplanner_tool_observer.md)
uses native paired calls/returns for a new run; it does not retroactively add
tool evidence to this frozen version or infer Python execution from text.

## Remaining integration checks

End-to-end training speed, independent live-tool evidence for main's SP training,
DCC continuation and two training nodes remain separate acceptance checks.
The existing two-node Ray cluster registration does not satisfy those checks.
The available blobfuse2 mount passed bidirectional marker reads but failed an
immediate two-rank CPU DCP load and coherent rename/delete probes; it is not
accepted as checkpoint storage. An explicitly staged local-filesystem experiment
must gather every completed rank's files, validate and replicate a full checkpoint
before recovery; that is offline recovery, not crash-safe shared storage.
