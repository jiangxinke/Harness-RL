# Partial rollout and complete-group retention

The existing slime trainer and its data source own training and buffering.
Harness-specific generation remains a `--custom-generate-function-path` hook;
the scheduler does not inspect StackPlanner roles, tools, or topology.

## First queue-correctness slice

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

Resumed standard requests subtract the captured response length from their
original token budget without changing the caller's sampling configuration.
Exhausted requests truncate without another model call. Data-source checkpoints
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
The existing per-sample semaphore remains the request limit. Active plus queued
groups share one bounded pool. Increasing the prefetch factor is explicit and may
increase policy lag and retained memory; choose it using real measurements.

Complete nested Harness outputs use their leaf Sample identities for ordering.
Incomplete nested outputs fail with a resume-contract error rather than restarting
a closed sandbox and replaying tools. Flat native requests retain their prefix;
custom generators returning interrupted flat Samples must explicitly declare
`resume_mode = "token_prefix"` or `"turn_boundary"` and honor that contract.
`abort_mode = "request"` alone only declares cancellation, not resumability.
The preferred path for a stateful Harness remains keeping its live episode in
flight while shorter complete groups reach training.

Do not enable token-prefix or episode replay for a custom Harness unless its
resume contract preserves state and side effects. Continuous-worker weight
updates and live GPU cancellation require separate validation; queue retention
alone does not establish those guarantees.

## Weight publication boundary

The existing Megatron actor now pauses admission and drains live complete groups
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
