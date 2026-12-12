# Async training checkpoint boundary

`slime/train_async.py` keeps its existing one-batch overlap except when a step saves the global dataset.
At that boundary it finishes training, synchronously saves the applicable actor and critic checkpoints,
saves the datasource, and only then requests the next training batch. No manager hook is required.

## The lost-batch window

Previously, step `k` submitted `generate(k + 1)` before training and saving step `k`. The serial rollout
manager could execute that generation before `save(k)`. Its datasource cursor had therefore advanced
past a batch which training had never consumed. That batch existed only as a driver-held Ray reference,
outside the datasource's registered-consumer snapshots. Restarting from the model checkpoint and
saved cursor skipped it, even when the worker's internal ready queue was saved correctly.

The fix distinguishes these ownership boundaries:

| Data | Owner at the checkpoint boundary |
| --- | --- |
| Current batch | Already consumed by the actor/critic training calls that have completed |
| Next driver training batch | Not requested on dataset-save steps, so absent from the driver |
| Worker-prefetched groups | Owned by registered datasource consumers and included in their snapshots |
| Unread prompts | Described by the saved datasource cursor and dataset state |

The local datasource contract pauses/drains consumers before copying the cursor and consumer state,
then restores their prior admission state. Consumers restore their saved ready queues through
`register_consumer` before beginning new work. This driver change relies on that contract and does not
edit the datasource or worker implementation.

## Ordering and compatibility

The existing save scheduler still selects interval, epoch, final-step, and `release_train` checkpoints.
For global-dataset checkpoints, the driver passes `force_sync=True` to both applicable model saves
before calling datasource save. During critic-only warmup, the unchanged actor is not saved; the critic
checkpoint and datasource still cover the same completed step. A model-save exception prevents the
datasource-save call.

After consuming a pending generation, the driver clears its future. At a weight synchronization it
waits for any next generation already submitted and retains that future for the next iteration.
It neither replaces the batch nor requests it a second time. This also handles empty training ranges
without requesting an unused batch, and avoids retaining the last consumed future at the final step.

Initial actor weight publication, later publication intervals, critic-only behavior, evaluation,
and `release_train` ordering otherwise remain unchanged. A batch generated before a publication keeps
its actual generation weights and historical `weight_versions`; the driver does not relabel old
samples with the latest publication. Worker-prefetched samples restored after a restart likewise
retain their recorded history even though startup republishes the loaded actor's weights.

The cost is deliberate: steps saving the global dataset lose driver-level one-batch overlap and wait
for model saves. Ordinary steps retain overlap. Model-only checkpoints retain their existing async-save
behavior. With `release_train` and a global dataset, every step is a checkpoint boundary.

## Provenance

This is a bounded local correction to the retained async driver. The official THUDM/slime
[`8ec3d9edd9d19ac08e989770dad502f9e3d4db89`](https://github.com/THUDM/slime/commit/8ec3d9edd9d19ac08e989770dad502f9e3d4db89)
tree no longer contains `train_async.py`: upstream removed the legacy entry point in
[PR #2391](https://github.com/THUDM/slime/pull/2391), commit
`3b406b9fc2aa0df2696523b94b19146434be0ab8`. The immediately preceding
[`b90b5e3` driver](https://github.com/THUDM/slime/blob/b90b5e3967389e1d40977bfc8a1190b13d32808d/train_async.py)
contains the same early-prefetch/save sequence. The fix preserves the local trainer and uses its
existing actor-group save API and datasource consumer-snapshot design. It does not import upstream's
entry-point removal, alternate trainer, or storage transport.

## CPU evidence

The initial 20-case suite ran before the production edits: **10 failed, 10 passed** in 2.69 seconds.
Eight failures showed the cursor one prompt-group ahead of consumed plus saved-prefetched groups;
one showed `force_sync=False` at a dataset checkpoint; one showed an empty training range requesting
an unnecessary batch. The same 20 cases passed after the fix in 2.35 seconds.

The extended suite passes **41 tests** in 2.63 seconds:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=slime \
  /tmp/sprl-1212-cpu/bin/python -m pytest -p no:cacheprovider -o addopts= -q --tb=short \
  tests/test_async_checkpoint_cpu.py
```

It calls the production `train(args)`, datasource cursor/buffer/snapshot methods, and `torch.save/load`.
Ray actor mailboxes, actor/critic execution, and the sample-generating consumer are deterministic CPU
doubles. Both immediately completed and queued generation schedules are exercised. Snapshot recovery
uses new runtime/model/source objects; the original training loop is never reimplemented in the test.

Coverage includes:

- Exact consumed/restored sample IDs, no overlap with ready groups, no skipped or duplicated IDs,
  and matching final CPU model counters after a checkpoint restart.
- Consumer ready queues and historical weights preserved by datasource snapshots, including cases
  where restored samples were generated before the checkpoint's actor weights were published.
- Weight intervals 1, 2, and 3, with publication labels checked against the CPU tensor actually exported
  by the actor double. Non-checkpoint prefetch stays ahead of training and crosses updates once.
- Actor and critic-only warmup, failure of either model save, both `release_train` modes,
  epoch-triggered saves, and model-only checkpoint compatibility.
- The final rollout is trained once, the final model and datasource are saved once even when the save
  interval does not divide the run length, and resuming that final checkpoint consumes nothing further.

The new tests also passed together with existing initial weight-export, partial-rollout state,
and fully-async lifecycle regressions: **74 passed** in 6.05 seconds:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=slime \
  /tmp/sprl-1212-cpu/bin/python -m pytest -p no:cacheprovider -o addopts= -q --tb=short \
  tests/test_async_checkpoint_cpu.py tests/test_megatron_initial_weight_sync.py \
  slime/tests/test_partial_rollout_state.py slime/tests/test_fully_async_lifecycle.py
```

Ruff 0.14.11 checks and formatting pass with line length 120 for both Python files;
`git diff --check` passes. No inline comments were added.

## Scope of the guarantee

This is a task checkpoint at a completed save boundary, with matching model and datasource files.
It is not a live-process checkpoint: threads, Ray references, live sandboxes, GPU state, and external
tool processes are not serialized. Restarting uses a newly initialized driver and the saved task state.

The model files and datasource file are not one atomic filesystem transaction. A failure during saving
can leave an incomplete checkpoint; recovery must select a matching completed checkpoint. Old
checkpoints that already skipped a driver-prefetched batch cannot reconstruct that missing Ray object.
Custom data sources must implement the stated cursor/consumer contract. Runs without global dataset
state have no dataset-recovery guarantee from this change.

The CPU suite checks control ordering and data ownership, not a real GPU/Ray training run, network
weight transfer, OS process recovery, or bitwise reproduction of future sampling and optimization.
Worker-level weight publication remains governed by the existing engine pause/flush/continue protocol;
this driver does not add a worker drain hook or promise that all queued samples use the newest policy.
External effects performed after a saved checkpoint can still execute again after rollback; no general
exactly-once guarantee for live external tool processes is claimed.
