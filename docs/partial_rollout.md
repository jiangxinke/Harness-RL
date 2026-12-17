# Partial rollout and complete-group retention

The existing slime trainer and its data source own training and buffering.
Harness-specific generation remains a `--custom-generate-function-path` hook;
the scheduler does not inspect StackPlanner roles, tools, or topology.

## Opt-in bounded SP rollout

Enable SP partial rollout with `--partial-rollout` or `partial_rollout: true`
in the training config. It is off by default. Unsupported configurations fail
instead of silently waiting.

Preview one actor GPU plus one **separate** resident rollout GPU. Substitute
the actual paths. Use an existing Ray cluster for training. The example uses
the smoke fixture and does not start a job.

```bash
python train_stackplanner.py --config configs/qwen3_8b_joint_lora.yaml \
  --megatron-path "$MEGATRON_PATH" --hf-checkpoint "$QWEN_PATH" --reference-checkpoint "$QWEN_PATH" \
  --no-colocate --no-offload --partial-rollout \
  --partial-rollout-grace-seconds 10 --max-policy-lag 1 \
  --sglang-server-concurrency 8 --train-steps 5 --save-interval 5 --dry-run
```

Use `--no-dry-run` with a fresh `--run-id` for actual training. The SP launcher
selects native `train.py`, continuous collection, partial rollout and
`--use-rollout-logprobs`. It supports GRPO A/D and full NCCL publication
(full parameters or merged LoRA). Do not combine with `--fully-async`,
adapter-only publication, TIS, CAPO, OLE, evaluation or offloading. With one
node per role the launcher reserves separate GPU bundles on one host by default;
specify distinct actor and rollout IPs to split across two hosts.

1. A batch contains `rollout_batch_size` complete prompt groups, each with
   `samples_per_prompt` roots. Their product is one GBS. No partial groups
   or extra subagent segments count toward GBS. Allow concurrency for at least
   two groups; the pool caps active plus ready groups at twice the batch.
2. During training, the previous policy can keep generating. Just before
   publication, stop admitting groups and actor requests. The grace timer is
   **per publication**, not per request. After it expires, abort remaining
   managed request IDs only. A separate 30 s acknowledgement timeout fails
   the update if requests don't leave. Weight transfer time is additional.
3. Keep live SP graphs and tools. After all actor ranks and engines confirm the
   version, continue the unfinished call with its verified prefix, logprobs,
   token versions, remaining budget and R3 routes when enabled. Without a
   usable prefix retry only the uncommitted chunk. Never deliver a partial
   tool call to SP. A failed publication leaves admission closed.
4. Consume finished groups FIFO, possibly later than the next step. Lag 1
   trains current and previous policy tokens. Older tokens remain context
   with zero loss. A removed root or one with no eligible token invalidates
   the group; refill with another complete group. Excessive drops fail the
   batch. The outer episode timeout excludes publication pauses; independent
   tool and subagent deadlines still apply.

Data checkpoints and shutdown still drain live sessions. Saving every step can
eliminate the overlap. No live sandbox is restored after a process crash.
Review `bounded/` metrics: `policy_version`, `interrupt_requests`,
`continued_chunks`, `retried_chunks`, `grace_seconds`, `publication_seconds`,
`max_lag`, `stale_fraction`, `dropped_groups`. Publication counters appear
on the next collection. Verify real GPU performance and weight transfer
separately from the CPU tests.

## Complete-group ownership

- The standard `slime.rollout.sglang_rollout.generate_rollout` path retains
  surplus complete groups returned by the same completion poll in the existing
  data-source buffer, including when `--partial-rollout` is off. These groups
  retain their IDs, tokens, logprobs, masks, and rewards without regeneration.
- The optional `slime.rollout.fully_async_rollout.generate_rollout_fully_async`
  worker consumes only the number of complete groups requested by a batch.
  Surplus results remain FIFO queued. Publishing results never blocks its
  event-loop thread; backpressure limits active plus queued groups to the
  existing configured group concurrency.
- Short complete groups can reach training while long episodes stay in flight
  in that optional worker. Keeping an episode alive does not re-execute its
  already completed tool calls. This is distinct from cancelling an episode
  and reconstructing its state.

`train_async.py` prefetches one complete batch; using it alone does not select
the continuous worker. The default SGLang rollout aborts unfinished requests at
a batch boundary; `--partial-rollout` recycles those samples through its buffer.
`sglang_streaming_rollout.generate_streaming` captures token prefixes of a
single SGLang request. It does not provide arbitrary Harness episode resumption.

After dynamic filtering, the standard scheduler refills only the missing
prompt groups when the configured custom generator has no resumption mode
and the sampling size equals the target. This avoids starting surplus tool
calls just to cancel them at the batch boundary. Larger explicit sampling
sizes, native generation and resumable generators keep fixed-size refills.
For mixed per-sample overrides, admission follows the configured default.
The scheduler keeps a group with queued prompts and completed siblings even
when partial rollout is off. It can prove that a queued prompt never reached
the generator. Completed siblings keep their rewards and will not run again.
An interrupted generator still needs an explicit resumption contract, even
if a tool has run without producing any response tokens.

Resumed standard requests subtract the captured response length from their
original token budget without changing the caller's sampling configuration.
Exhausted requests truncate without another model call. Native standard and
streaming requests can resume a **text** prefix using its exact token IDs.
For images, the server processes placeholders from the original text. A native
request with a retained multimodal response and remaining budget fails before
sending another request, since reprocessing the original prompt would omit the
generated prefix. Use uninterrupted generation or a custom generator with a
verified multimodal continuation protocol.

Data-source checkpoints
now preserve the existing buffered Sample trees alongside their dataset cursor,
including IDs, prefixes, masks, logprobs, policy versions and tool metadata.
The upstream consumer snapshot interface pauses and drains registered background
consumers before taking the cursor/ready-queue snapshot, then restores admission
to its previous state. The continuous worker now registers with its data source,
so these snapshots include its FIFO ready queue and next group ID. Restoration
happens before the worker starts. Each data source owns its worker; an errored
worker is surfaced rather than silently replaced. Disposal drains live work and
reports a timeout if episodes cannot finish. No live sockets or sandbox processes
are serialized. HF model export alone is not full resume; driver-held prefetched
training batches require an additional checkpoint boundary in `train_async.py`.

The group pool uses `max(1, sample_concurrency // n_samples_per_prompt)`, multiplied
by `--fully-async-group-prefetch-factor` (default `1`), following pinned upstream.
The per-sample semaphore still bounds live episodes. Active plus queued
groups share one bounded pool. Increasing the prefetch factor is explicit and may
increase policy lag and retained memory; choose it using real measurements.

For tool-using agents, an episode can spend most of its time waiting for
a tool. The StackPlanner adapter reuses connections and can cap concurrent
actor generations independently. Set `--actor-request-concurrency` below
the number of live episodes to let another episode use a free slot while a
tool runs. Zero leaves this cap disabled. This limit is per adapter process.
With isolated workers, also account for the engine's own running-request
limit. Cancellation of a queued request does not issue an upstream abort.

For expensive agent tools, `--fully-async-max-ahead-groups` caps how many
extra prompt groups the worker can start beyond the current batch request.
The default leaves the pool free to fill up to the end of training. At zero,
the async driver can still request its next batch during optimization, and
the worker waits for that request before starting new tools. This reduces
speculative work at weight publication but puts the slowest group on each
batch's critical path. A small positive limit lets shorter groups overtake
live ones. Ready groups, including restored results, already count toward
the window. No group is discarded at a weight change. Compare total step
time, prefetch wait, weight drain and policy lag together when tuning.

The continuous consumer runs `--dynamic-sampling-filter-path` once per
dequeued group in FIFO order. It preserves segmented outputs, so filters
must accept the generator's group shape. A rejected group frees capacity
within the current training horizon and prefetch window, after accounting
for restored groups. With `keep_when_insufficient`, optional rejections can
use only the surplus ready at the first poll with results. A strict filter
must eventually accept a group to fill the batch, as in standard rollout.

The consumer calls `--rollout-sample-filter-path` once on the sorted accepted
batch. Both hooks run outside the worker thread. A filter exception stops
admission and propagates to the caller while live episodes drain.
`--rollout-all-samples-process-path` requires the standard scheduler because
the continuous worker owns the live data source.

Complete nested Harness outputs use their leaf Sample identities for ordering.
Incomplete nested outputs fail with a resume-contract error rather than restarting
a closed sandbox and replaying tools. Flat native text requests retain their prefix;
custom generators returning interrupted flat Samples must explicitly declare
`resume_mode = "token_prefix"` or `"turn_boundary"` and honor that contract.
`abort_mode = "request"` alone only declares cancellation, not resumability.
The continuous worker keeps resumable flat groups active until completion,
including during weight drains. With off-policy prefix masking enabled, only
tokens present on admission are masked. Retrying a live request preserves
this policy's model-token masks and the zeros for tool observations.
The worker backs off only the stalled group and fails
after three consecutive retries without token or sample progress. Generators
that advance tool state without emitting tokens should keep their episode
live until a response is available. A failed sample must be explicitly
removed or handled by its generator before it can enter a training batch.

Do not enable token-prefix or episode replay for a custom Harness unless its
resume contract preserves state and side effects. Continuous-worker weight
updates and live GPU cancellation require separate validation; queue retention
alone does not establish those guarantees.

## Generic continuous workers outside SP

For other generators, the Megatron actor pauses admission and drains live complete groups
before its weight updater publishes a new policy. The manager hooks reuse pinned
upstream `pause_rollout_admission` / `resume_rollout_admission`, with `drain=True`
for the local worker. Its existing engine pause/flush/continue and distributed
barriers remain responsible for the transfer. Queued groups retain their historical
versions; they are not relabeled or discarded. Already-paused consumers remain
paused, including nested publication scopes. For full HF updates through disk,
the actor-group scope covers both checkpoint export and the subsequent engine
reload; resuming immediately after export would be too early.

This conservative boundary waits for the longest live episode on update steps.
It preserves warm-queue overlap between updates and avoids silently generating
one group across a publication boundary. It does not claim an uninterrupted GPU
request can safely span arbitrary weight replacement. CPU tests exercise real
worker threads and synthetic policy changes/tool effects, plus production actor
and disk-coordinator methods with RPC doubles. Real GPU/Ray/NCCL validation remains
separate. Existing training/rollout logprob and explicit TIS settings still govern
off-policy learning from queued older-policy groups.

## Verification

```bash
PYTHONPATH=slime python -m pytest tests/test_bounded_partial_rollout.py tests/test_async_weight_barrier.py -q
PYTHONPATH=slime python -m pytest slime/tests/test_rollout_queue_retention.py -q
PYTHONPATH=slime python -m pytest slime/tests/test_partial_rollout_state.py -q
PYTHONPATH=slime python -m pytest slime/tests/test_fully_async_lifecycle.py -q
```

The CPU regressions exercise real scheduling/buffering with deterministic fake
generation boundaries: simultaneous surplus completions, FIFO consumption,
backpressure, nonblocking publication, and a long episode carried across short
complete-group batches without duplicate execution. They do not measure Qwen
throughput or optimizer updates and do not establish two-node GPU correctness.
Multinode training must use existing Ray/Megatron placement and globally shared
rollout ownership; no per-node duplicate prompt consumer is introduced here.

Reference: [THUDM/slime #2238](https://github.com/THUDM/slime/pull/2238),
reviewed against upstream main `8ec3d9edd9d19ac08e989770dad502f9e3d4db89`.
The local change additionally bounds active plus queued groups as one budget
and fixes surplus retention in the standard rollout path. Straw and external
storage services are not required.
The continuation token budget and data-source `state_dict`/`load_state_dict`
consumer snapshot interface are adapted from the same upstream revision's
`slime/rollout/sglang_rollout.py` and `slime/data/data_source.py`, preserving the
local `slime.rollout.data_source` import path and global-dataset compatibility.
Worker ownership, pause/drain and group-pool sizing reuse that revision's
`slime/rollout/fully_async_rollout.py`. Local adaptations preserve the monotonic
queue group ID on restore, keep the combined active/ready bound, fail explicitly
on background errors and require declared resume capability instead of replaying
segmented Harness inputs. No distributed transport service is introduced.
