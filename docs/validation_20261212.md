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

## Real streaming token-prefix interruption and continuation

One authorized client probe used the existing original-model endpoint-v2 at
`http://100.64.173.39:31422`. Native client code was pinned at
`9d76660f48843b6a46323602412eac83851e8e7a`; the endpoint's frozen serving code
was `2ab0a647e1fa02a5688b073d310f42d44efbd4e7`. The client reused real
`GenerateState`, `generate_and_rm`, `generate_streaming` and Sample metadata
handling, with the local Qwen3-8B tokenizer and one genuine GSM8K train prompt.
It exited 0 with `LIVE_PREFIX_RESUME_PASSED` in 19.249 seconds.

The probe issued exactly two sequential client `POST /generate` requests and
zero admin-abort requests, without retries or replacement roots:

| Phase | Input tokens | Requested new-token budget | Observed result |
| --- | ---: | ---: | --- |
| Initial request | 38 | 128 | Accepted 8 response tokens, then request-task cancellation retained an ABORTED prefix |
| Same-root continuation | 46, exactly 38+8 | 120, exactly 128-8 | Added 91 tokens and reached COMPLETED at 99 total response tokens |

Both HTTP streams closed. The retained token, finite logprob and text prefix
remained aligned; native partial-rollout masking set its eight loss-mask entries
to zero and the 91 new entries to one. The same Sample object and single root
identity continued, and terminal re-entry issued no third request. The original
sampling parameters and total response budget of 128 were preserved.

Actual observed version spans were `[0,8): "default"` and
`[8,99): "default"`. These are per-call server labels mapped to response-token
ranges, not optimizer publication versions or a native per-token version array.
This tool-free probe has one root, no reward evaluation and no optimizer call;
it provides no weight-change, cross-version publication or recovery evidence.
Client stream closure does not establish immediate backend KV release or
isolation of unrelated real requests. Backend work generated but not received
before disconnect cleanup is not bounded by the retained 99-token count.

The earlier 45 streaming CPU tests passed in 5.72 seconds using synthetic SSE
fixtures. They are separate from this actual endpoint interruption/continuation
and do not supply its model-output evidence. Live counts, hashes, masks and
versions are recorded in
[`live-result.json`](/home/aiscuser/.cache/harness-rl/sprl-1212-sidecar/streaming-prefix-real-prep/live-result.json)
and [`live-probe.log`](/home/aiscuser/.cache/harness-rl/sprl-1212-sidecar/streaming-prefix-real-prep/live-probe.log).
The two private Sample snapshots are mode0600. A separate
[`LIVE-MANIFEST.json`](/home/aiscuser/.cache/harness-rl/sprl-1212-sidecar/streaming-prefix-real-prep/LIVE-MANIFEST.json)
seals those four live artifacts and records both code SHAs; the original
preparation manifest and original run roots remain unchanged. Raw prompt,
response and token values were not printed.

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
coverage. The DCC and joint runs below verify real saved publication states;
actual cold GPU continuation of those states remains a separate check. This
change does not retroactively repair the older frozen-run labels or provide a
crash-safe journal.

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

## Joint two-host continuous training and CPU artifact checks

Frozen main `203102df307029e50313b5f1b471c47044415c02` completed the joint
continuous-worker run at
`gpu/multinode-continuous-203102df`. Its actual `launcher.exit` records
`2026-12-12T13:32:21Z exit=0`, after native iteration-1 full-save and `hf-1`
export completion. Actual placement and saved topology establish a two-host
actor with world size12, TP2/DP6, plus four separate rollout GPUs:

| Host | Actor GPUs | Rollout GPUs |
| --- | --- | --- |
| `100.64.173.39` | 8 | 0 |
| `100.64.254.204` | 4 | 4, local GPU IDs 4–7 |

Two successful optimizer calls do **not** mean two effective GRPO updates:

| Native step | Gradient norm | Optimizer successful | Saved rollout reward evidence |
| --- | --- | --- | --- |
| 0 | 4.01344186536811 | 1 | Groups 0 and 1 have reward variance 0.75 and 0.4375; group5 is uniformly -1 |
| 1 | 0 | 1 | Groups 4, 8 and 9 are all uniformly -1, with zero variance |

Only step0 has a nonzero effective GRPO gradient. The uniform failed samples in
step1 remain in the evidence; neither its optimizer-success flag nor possible
Adam momentum/weight decay establishes a second reward-learning step. Both
logged policy losses are 0, which alone does not determine the gradient norm.

Independent head-side CPU inspection compares every element of two finite
BF16 `[4096,4096]` tensors against original Qwen3-8B: layer-0
`self_attn.q_proj.weight` has 271,359 changed elements and layer-35
`self_attn.o_proj.weight` has 273,585, out of 16,777,216 each. Their delta L2
norms are 0.0009483788432 and 0.0009491487252. These cumulative changes cover
only the selected tensors and cannot attribute learning to step1.

The saved source snapshot accounts for 48 consumed roots and 64 ready roots,
with no buffered roots: exactly 112 unique IDs 0–111, eight per prompt group.
Consumed group IDs are `[0,1,5]` and `[4,8,9]`; the eight persisted ready groups
retain saved order `[6,7,2,12,13,3,11,10]`. Cursors are `sample_offset=14`,
`sample_group_index=14`, `sample_index=112`, `epoch_id=0`, and consumer
`next_group_id=14`. Each root has one observed segment and literal historical
`weight_versions=["1"]`; no per-token version arrays are present. These labels
are preserved, not retagged to a later publication.

Actual native common-state/publication readers agree at saved iteration1:
schema1, `next_publication_version=3`, `last_completed_publication=2`,
`saved_model_version=null`, world12/TP2/DP6, `no_save_optim=false` and
`no_save_rng=null` (unset). The final live publish cannot rewrite this disk
snapshot. Two small head-resident optimizer control records decode to step2;
scheduler `num_steps=48` is a sample counter, not 48 optimizer updates. An unset
RNG flag alone does not establish RNG payload completeness.

Real native source load/register/snapshot and queue-take methods restore all
eight ready groups once, preserving identities, historical versions and cursors
in a CPU memory copy. No worker thread, model, GPU, Ray runtime or endpoint was
started. This is queue restoration evidence, not a training resume. Original
run files and selected model shards were unchanged by inspection.

Evidence is frozen separately in the private sidecar directories
[`joint-head-artifact-evidence/REPORT.md`](/home/aiscuser/.cache/harness-rl/sprl-1212-sidecar/joint-head-artifact-evidence/REPORT.md),
[`report.json`](/home/aiscuser/.cache/harness-rl/sprl-1212-sidecar/joint-head-artifact-evidence/report.json)
and the multinode log audit
[`final-summary.json`](/home/aiscuser/.cache/harness-rl/sprl-1212-sidecar/multinode-continuous-log-evidence/final-summary.json),
[`report.json`](/home/aiscuser/.cache/harness-rl/sprl-1212-sidecar/multinode-continuous-log-evidence/report.json).
The subsequent offline gathering, full two-host replication and GPU cold
continuation are documented below. This initial head-only check did not verify
large optimizer tensor values or RNG restoration, and did not classify missing
peer files as corruption.

## Joint two-host cold continuation

The offline completed-run gather produced 118 files/131,103,504,967 bytes and
validated 2,510 DCP storage references across 24 files, plus the 399-tensor,
38-shard HF export. Both hosts received complete independent local copies and
passed whole-file SHA checks and native CPU input acceptance. Their complete
parsed recovery manifests are equal; JSON formatting differs, so each original
raw manifest digest remains bound to its own host report, while the launch gate
compares the canonical complete JSON content. This is explicit offline recovery,
not shared or crash-safe storage.

The continuation retained world12/TP2/DP6, the same observed 8+4 actor placement,
four separate rollout GPUs, sampling and saved ready queue. It used the generic
async entry with `--start-rollout-id 2 --num-rollout 4 --save-interval 2`, loading
native iteration1 and matching `hf-1`, with optimizer/RNG loading enabled.
`--use-checkpoint-opt-param-scheduler` restores the saved constant schedule:
without it, the real native CPU scheduler rejects the saved48/new96 sample
horizons. Both hosts reproduced that failure and passed complete scheduler-state
loading before GPU launch; no finetuning or load-skip fallback was used.

Actual artifacts are `gpu/multinode-continuous-203102df-resume`; the launcher
records `2026-12-12T14:27:10Z exit=0`, after full native iteration3 and `hf-3`
saving. Steps2/3 report gradient norms 1.4555085025749988 and
2.1964081443164605, finite policy losses, LR1e-6 and successful optimizer calls.
The two restored batches each contain groups with nonzero reward variance.
Queue reads consumed8→5→2 ready groups immediately; token/s derived from that
cached consumption time is not fresh-generation throughput or an end-to-end
speedup measurement.

Independent post-exit CPU inspection compares every element of the same two
finite BF16 projection tensors against the exact restored-input `hf-1`, finding
338,979 and 352,476 changed elements. Delta L2 norms are 0.0016821102343 and
0.0016848713137. Both decoded optimizer control records have step4; scheduler
`num_steps=96` retains the saved constant LR/WD configuration. Actual iteration3
common/publication readers agree on `next_publication_version=5`,
`last_completed_publication=4`, `saved_model_version=null`; the later live
publish does not rewrite this saved state.

Source inspection accounts for48 original consumed roots +48 resumed consumed
roots +64 final ready roots =160 unique allocated IDs, without missing,
duplicated or buffered roots. The original ready order
`[6,7,2,12,13,3,11,10]` supplies FIFO groups `[6,7,2]` then `[12,13,3]`;
native PT dumps sort each selected batch by sample index. Final ready order is
`[11,10,17,18,19,14,16,15]`: the unconsumed historical suffix remains first.
Historical112 roots retain literal version1;48 new roots carry observed version3.
Payload/token/logprob/version hashes are preserved for restored samples.

The bounded audit starts no worker thread, GPU, Ray runtime or process group.
Selected-tensor changes and small optimizer control records do not establish
whole-model optimizer numerical equivalence or bitwise RNG replay against an
uninterrupted control. Evidence is
[`joint-resume-postrun-prep/postrun-report.json`](/home/aiscuser/.cache/harness-rl/sprl-1212-sidecar/joint-resume-postrun-prep/postrun-report.json)
and the two-host acceptance under
[`multinode-continuous-resume-v2-prep/acceptance/two-host-accepted.json`](/home/aiscuser/.cache/harness-rl/sprl-1212-sidecar/multinode-continuous-resume-v2-prep/acceptance/two-host-accepted.json).

## Main SP native optimization and independent CPU acceptance

Frozen main `203102df` ran the generic async entry with the existing optional SP
hook, native local tools, real train-only GSM8K, a Central-only TP2/DP2 actor,
two separate rollout GPUs and the frozen specialist endpoint. The corrected
v2 launch supplies the Tensorboard directory required by the native command;
its model/data/sampling/budget match v1, whose actual launcher records
`2026-12-12T13:09:30Z exit=1` before optimization because the native
TensorboardAdapter lacked `TENSORBOARD_DIR`. That failed attempt remains
retained at `gpu/sp-local-python-203102d`. V2 completed two optimizer calls,
full native iteration-1/HF saving and its actual launcher records
`2026-12-12T13:25:20Z exit=0`. Both calls report successful updates and nonzero
gradient norms 3.3934012442827486 and 3.0784935125518342. These are native logged
values, not an independent gradient recomputation.

Independent CPU comparison finds 288,684 and 290,619 changed elements in the
same two complete finite BF16 projection tensors, comparing all 16,777,216
elements per tensor. On node-1, where actor rank0 saved them, all 2,486 DCP
storage references across eight files and the 38-shard HF headers pass
validation. Saved common/iteration trackers agree at iteration1, world4/TP2/DP2;
12 optimizer metadata entries and two RNG entries are present. Their presence
does not validate optimizer tensor values or RNG equivalence.

Source evidence on node-0 accounts for 16 consumed roots/32 segments and eight
saved ready roots/20 segments, with no buffered roots or missing/duplicate root
identities. Cursors are offset/group index3, sample index24, epoch0 and consumer
next group3. A threadless native source/queue round trip preserves ready
identities, per-session segments, historical versions and cursors; it is not GPU
continuation. All 16 consumed roots carry `termination=completed` and none is
marked removed/infrastructure failure in the saved PT files. Their whole-answer
token-F1 rewards span 0.0266666667–0.2222222222, with no reward1 episode; a
completed status and partial token overlap do not establish answer correctness
or successful tool execution.

Only necessary small metadata and two HF shards were copied for inspection;
that partial evidence copy is not a recoverable full checkpoint or HF export.
Original artifact observations/hashes remained unchanged. The independent CPU
reader initialized no CUDA, Ray or process group. Its frozen acceptance report
is [`READY.json`](/home/aiscuser/.cache/harness-rl/sprl-1212-sidecar/sp-v2-artifact-prep/verification-20261212T132950Z-800c732e/READY.json),
with `driver-training-metrics.json`, `tensor-comparisons.json`,
`source-conservation.json` and `peer-original-checkpoint-validation.json` in the
same directory. Actual run artifacts remain at `gpu/sp-local-python-203102d-v2`.

Coder startup/completion and token-F1 rewards do not independently establish a
bash or Python call. The later [optional tool observer](stackplanner_tool_observer.md)
uses native paired calls/returns for a new run; it does not retroactively add
tool evidence to this frozen version or infer Python execution from text.
The separate file-tool/observer attempt is documented below. SP's failed v1 and
the DCC zero-gradient, policy-failure and provider-error cases above are not
excluded from this validation record.

## Main SP file-tool attempt: observed returns before failure

Frozen main `9d76660f48843b6a46323602412eac83851e8e7a` ran the separate
`gpu/sp-file-tool-9d76660` attempt. Its actual launcher records
`2026-12-12T13:54:04Z exit=1`. Main's failure diagnosis identifies 27 singleton
segments in the first batch, while the DP2 schedule requires 28. It failed
before the first optimizer call: zero optimizer updates and no successful
training claim. The original failed run is retained unchanged.

The post-exit [final observer report](/home/aiscuser/.cache/harness-rl/sprl-1212-sidecar/sp-file-tool-observation-evidence/final-report.json)
contains eight snapshots/eight episode hashes, nine task hashes and 22 paired
native requests/returns: 11 `bash`, nine `read_file` and two `write_file` calls.
All 22 have `native_status=unknown` and `exit_code=null`; actual tool returns do
not establish OS success or Python execution. Saved snapshots have no pending
requests, unmatched returns or hash/count conflicts. This does not account for
unfinished prefetch episodes that never published a snapshot. Observer files
were stable across post-exit scans and remained unchanged after both hosts had
no RolloutManager process; directory/file permissions were 0700/0600.

Episode/task/call hash consistency was checked within these observations.
Session hashes are not emitted, and correspondence to consumed/ready training
roots was not verified. The source cursor may already have advanced; there is
no recovery or replay guarantee for this failed run. No tool arguments,
commands or outputs were inspected to infer status.

A configuration-only v2 candidate changes the actor to two GPUs, TP2/DP1,
retains two rollout GPUs and the existing budgets, and targets all 27 segments
exactly once without duplication or dropping. It still requires a new run;
neither this candidate nor successful file-tool training is validated here.

## Main SP file-tool training with CPU artifact acceptance

The subsequent v3 run retains actor4/TP2/DP2 and separate rollout2/TP2,
explicitly uses the physical eight GPUs per host, and raises the native dynamic
microbatch cap8192→16384. Model, eight train questions/labels, sampling, seed and
two-step budget are retained from the failed file-tool attempt. Only public
question files are mounted read-only; the training prompt gives an opaque file
path. The optional native observer remains enabled. The unstarted DP1 candidate
above is preserved; no DP reshaping, reward filtering or sample replacement is
used by v3.

Frozen code `9d76660f48843b6a46323602412eac83851e8e7a` completes
`gpu/sp-file-tool-9d76660-v3` with actual
`2026-12-12T14:41:08Z exit=0`. Both actual batches schedule successfully:
27 and26 trajectory segments, eight roots each. Steps0/1 report finite losses,
successful optimizer calls and nonzero gradient norms3.8286045319075677 and
3.832366835339215. Native iteration1 and `hf_step_1` save successfully on node1.
The logged51.6s weight-update interval includes the admission/drain barrier;
this cost remains in the result. A rank0 memory snapshot shows used72.72,
allocated46.68 and reserved68.7GiB; it is not peak memory or a controlled
comparison. These results do not turn the separate fixed-workload rollout
speedup into an end-to-end training-speed claim.

Native rollout metrics retain reward ranges0–0.25 and0–0.0444444444, means
0.0343915344 and0.0034188034, with infrastructure-failure/removed/truncated
counters0 for both batches. These are native segment-level metrics, not an
independent root-normalized accuracy estimate; no reward1 result is reported.
Unfiltered root outcomes separately retain six reward0/two partial rewards in
batch0 and seven reward0/one partial reward in batch1. Episode termination is
six completed/two `loop_capped` in batch0 and four completed/four `loop_capped`
in batch1. Saved segment `Sample.Status=completed` does not erase those six
episode-level policy failures.

Independent post-exit CPU inspection validates DCP references/bounds and HF
headers, decodes optimizer controls at step2 and scheduler sample count16, and
records two RNG metadata entries. Every element of the two finite BF16
projection tensors is compared against original Qwen3-8B:295,029 and296,230
elements change out of16,777,216 per tensor. The audit copies only two exported
HF shards and small metadata; this partial evidence copy is not a recoverable
full checkpoint. It does not validate all optimizer values or RNG equivalence.

The actual source accounts for16 consumed roots/53 segments plus8 ready roots/
29 segments, no buffer:24 allocated roots/82 segments without missing or
duplicate identities. Cursors are offset/group index3, sample index24, epoch0;
a threadless native source/queue round trip preserves saved identities and
historical version sequences. Segment counts are measured, not fixed to the
failed run's27. Original artifacts remain unchanged.

Two stable observer scans establish50 paired native tool calls/returns:
25 `bash`,18 `read_file`, six `write_file` and one `str_replace`. Three are
explicit errors and47 have unknown native status; none supplies an explicit
exit code, so OS success and Python execution remain unknown. No pending,
unmatched or conflicting calls are present in saved snapshots. Twenty-four
episode snapshots link to actual consumed/ready roots through saved episode
metadata; call/task-to-specific-session correspondence remains unknown.
Of the50 paired returns,33 belong to the16 consumed roots(two errors/31unknown)
and17 to the eight surplus ready roots(one error/16unknown). Surplus observations
are not counted as additional training episodes.
One caught read-before-write `PermissionError` is retained in the driver record.
Native common-args warnings for ranks2/3 are retained; their exact argument
differences were not inspected, and no corruption was inferred from the warning.
Tool returns, completed episode flags and token-F1 rewards do not establish
answer correctness, and snapshots do not cover attempts that never published.

The CPU audit initializes no GPU, Ray runtime, process group or endpoint.
Evidence is
[`sp-file-tool-v3-postrun-prep/verification-20261212T144136Z-0ff2c441/READY.json`](/home/aiscuser/.cache/harness-rl/sprl-1212-sidecar/sp-file-tool-v3-postrun-prep/verification-20261212T144136Z-0ff2c441/READY.json),
with native, tensor, source and observer reports in the same directory.
The final outcome/termination supplements and their hashes are listed in
[`sp-file-tool-v3-postrun-prep/FINAL-MANIFEST.json`](/home/aiscuser/.cache/harness-rl/sprl-1212-sidecar/sp-file-tool-v3-postrun-prep/FINAL-MANIFEST.json).

## Current DCC full continuation and CPU acceptance

Frozen DCC code `4af1d8705f78d3dc571491a83e95221f74e3487e` completed
`gpu/dcc-resume-current-4af1d87` with actual
`2026-12-12T14:38:01Z exit=0`. It restores v4 native iteration1, matching
`hf_step_1`, optimizer/RNG and saved source state, with checkpoint scheduler
restoration and memory disabled. Actor4/TP2/DP2 and separate rollout2/TP2 retain
the saved actor topology; actual placement is entirely on node0. This DCC run
does not establish a second actual two-host actor experiment.

The saved eight-root group has17 segments. The existing native schedule rejects
DP2/cap4096 because17 singleton microbatches cannot align to18. Explicitly using
cap16384 packs the exact same segments into10 microbatches/five per DP rank,
without dropping, duplicating, resampling or changing rewards. Real training
step2 reports gradient norm7.338525869994605, finite loss2.9802322387695312e-08,
LR1e-6 and successful optimizer update. Native iteration2 and `hf_step_2` save
successfully. This is packing correctness and a completed update, not a
controlled throughput or peak-memory comparison.

Independent CPU inspection decodes all four optimizer param-group step values3,
scheduler sample count24 with saved constant horizon16, and two RNG objects
containing all five expected state fields. Actual common/native publication
readers agree on `next_publication_version=4`,
`last_completed_publication=3`, `saved_model_version=null`. Full comparison of
the two selected BF16 tensors against the exact v4 `hf_step_1` finds188,216 and
195,104 changed elements, out of16,777,216 per tensor. This does not compare all
optimizer values or prove bitwise RNG equivalence.

Saved roots16–23/all17 segments are consumed once with unchanged token,
logprob, loss-mask and historical-version fingerprints. The16 original consumed
roots +8 additionally consumed roots +8 new ready roots account for32 unique
allocated IDs; the new ready group has19 segments. The consumed group has seven
reward0/one reward1; new background ready episodes have six reward0/two reward1.
Neither population is filtered. New native results are eight completed episodes
without recorded removed/infrastructure failures. No provider-error event or
fail-marker was observed, so this run does not positively exercise the new
provider-error branch; its dedicated CPU regression remains separate evidence.

The CPU audit initializes no CUDA, Ray or process group and copies no checkpoint.
Its frozen report is
[`dcc-resume-current-postrun-cpu/results/20261212T143833Z/report.json`](/home/aiscuser/.cache/harness-rl/sprl-1212-sidecar/dcc-resume-current-postrun-cpu/results/20261212T143833Z/report.json),
SHA256 `325495084baf87cfe9cf483424889f14bd005c2ed4ca99ba7fa238798171738d`.

## Remaining integration checks

Joint two-host continuous training, full offline gathering/replication, actual
GPU cold continuation and the bounded CPU checks above have completed.
Current-DCC full continuation and its bounded CPU acceptance have also completed.
SP file-tool training, selected-tensor changes, source conservation and paired
native tool returns have completed their bounded checks. End-to-end training
speed, OS/Python success and answer correctness remain unproven by these short
runs; paired tool returns alone do not establish them.
The available blobfuse2 mount passed bidirectional marker reads but failed an
immediate two-rank CPU DCP load and coherent rename/delete probes; it is not
accepted as checkpoint storage. An explicitly staged local-filesystem experiment
must gather every completed rank's files, validate and replicate a full checkpoint
before recovery; that is offline recovery, not crash-safe shared storage.
