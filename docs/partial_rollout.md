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
to its previous state. Restored consumer queues remain available until their
owner registers again. This interface is separate from persisting live sockets
or sandbox processes; the legacy continuous worker must opt into it before its
background work is checkpoint-safe. HF model export alone is not full resume.

Do not enable token-prefix or episode replay for a custom Harness unless its
resume contract preserves state and side effects. Continuous-worker weight
updates, checkpoint persistence, cancellation and nested custom outputs require
separate validation; queue retention alone does not establish those guarantees.

## Verification

```bash
PYTHONPATH=slime python -m pytest slime/tests/test_rollout_queue_retention.py -q
PYTHONPATH=slime python -m pytest slime/tests/test_partial_rollout_state.py -q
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
