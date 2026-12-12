# Publication state at a model checkpoint

Persistent Megatron `torch_dist` actor checkpoints now carry an explicit publication snapshot in
`checkpoint_args.publication_state`. Cold restore reads it from the checkpoint corresponding to the
model actually loaded. Training iteration, rollout ID, and the maximum version in a source ready queue
are never used to infer publication history. Existing model, optimizer, RNG, and source save boundaries
remain those of the native trainer; this adds no trainer or service.

The motivating evidence is the main coordinator's frozen `2ab0a64` run, recorded in
`/home/aiscuser/zzx/SP/sprl-1212-runs/gpu/resume-main-2ab0a64-v2/resume-verification.json` and `.log`.
Baseline rollout 0 used version `1`, rollout 1 used `2`, and resumed rollout 2 used `1` despite contiguous
sample indices `0..63` then `64..95`, successful training step 2, and changed HF weights. Those are
observations of the older frozen build. This patch has CPU regression coverage; it has no live GPU
validation.

## Snapshot fields

`schema_version` is `1`. Each version field is an integer or `null` for unknown.

| Field | Meaning |
| --- | --- |
| `next_publication_version` | Next number to allocate from the actual weight updater counter at this snapshot |
| `last_completed_publication` | Last allocation whose update completed for every participating engine |
| `saved_model_version` | Confirmed publication tag for this model's weights, or unknown |

Actor training clears `saved_model_version` before any possible optimizer change. A checkpoint saved
after training and before publication therefore normally has a null model tag even when its allocator
and previous completed publication are known. With `next=3`, `last=2`, and training iteration `1212`,
the next actual updater allocation after restore is `3`. It is independent of rollout ID and update
frequency. No historical sample metadata is rewritten.

The three existing full-weight updaters keep allocating at their native boundary. An allocated attempt
advances `next` even if it fails; failure never advances `last_completed_publication` or assigns a new
model tag. Tensor/NCCL completion uses the existing updater's all-rank completion barrier. In full-disk
mode, actor export returns its actual allocated number and is not publication. The existing group
coordinator uses that number for the export directory and confirms publication only after all engine
reloads and their existing completion calls return. A no-engine skip does not claim completion.

## Restore and lifecycle

Cold restore uses MCore's `get_load_checkpoint_path_by_args` without rewriting `args.load`. In the
inspected MCore pin, a truthy `ckpt_step` overrides the tracker iteration but preserves its release flag.
Only a selected `iter_N` path matching the native load result, with a matching common-state iteration,
can provide publication state. Missing resolver support or a path/iteration mismatch remains unknown;
the reader never substitutes a sibling directory just because its common file matches an iteration.
After schema validation it seeds the updater to `next - 1`. All actor states must agree
at group creation, before save, and after publication. A disagreement is rejected rather than choosing
a rank's counter. The save check runs before issuing any actor's native save RPC, so state disagreement
causes zero model/common-state writes. Save does not change publication state and needs no second
post-save check. Auxiliary reference/teacher loading and critic state do not supply actor history.

For `release_train`, the surviving actor group retains the current state across actor destruction.
Its state takes precedence over the older on-disk snapshot when recreating actors. This relies on the
existing release contract that the recreated training model is the model saved before its export;
it does not authorize loading an unrelated model under the surviving state. Full-disk reload failure
retains the consumed allocation without claiming successful publication.

Old checkpoints without this field, HF initialization, finetuning, malformed/unreadable state,
unsupported checkpoint formats, release checkpoints, and configurations enabling non-persistent
checkpoint selection report unknown history and retain compatible local allocation. Non-persistent
selection is conservatively unknown even if native loading falls back to a persistent file. Delta
weight updates do not restore or advertise this full-weight publication state. Legacy/custom actors
without the optional state RPC continue through their existing group path.

Unknown history is not repaired from rollout IDs, training steps, ready-queue maxima, or an arbitrary
numeric start setting. A subsequent successful local publication can establish its own recorded tag;
it cannot establish a relationship to unknown historical publications. With an old checkpoint the new
process can restart local numbering at `1` while a preserved ready queue still contains labels such as
`2` or `999`. Its first new publication establishes the subsequent local allocator; it does not
retroactively recover or validate those source labels. A later non-null state does not mean the earlier
history has been restored. Neither cross-resume lag nor global monotonicity can be proved by comparing
these old and new numbers. Queue entries retain their original references, IDs, and labels.

## Failure boundary

This is a task checkpoint snapshot, not a live-process checkpoint or an authoritative publication
journal. It records allocation and completion only as of its save boundary. An allocation, successful
publication, or partially applied update after that snapshot may be absent from it. Restarting or
forking from that older snapshot can reuse numbers that appeared after the snapshot, including after
a failed attempt. There is no global monotonic-allocation or uniqueness guarantee across rollback,
crash, forks, or concurrent publishers. A service-side publication lineage or authoritative durable
journal would need a separate protocol review.

Model files and source snapshots are still separate native checkpoint artifacts. This patch neither
makes their writes atomic nor validates that the serving process currently holds the saved model.
`last_completed_publication` records an observed completed update, not a query of current serving
consensus after an external failure or mutation. Existing admission barriers and engine error handling
are reused without globally aborting or replaying episodes.

## Source provenance and checks

The official reference is THUDM/slime
[`8ec3d9edd9d19ac08e989770dad502f9e3d4db89`](https://github.com/THUDM/slime/tree/8ec3d9edd9d19ac08e989770dad502f9e3d4db89).
Its [checkpoint implementation](https://github.com/THUDM/slime/blob/8ec3d9edd9d19ac08e989770dad502f9e3d4db89/slime/data/checkpoint.py)
persists/restores an actual serving weight version, but also has step-derived compatibility fallbacks.
This slice reuses the explicit-state approach without those fallbacks or its wider recovery framework.
The local pinned Megatron source, `1dcf0dafa884ad52ffb243625717a3471643e087`, already saves `args` in
`generate_state_dict` and exposes `load_common_state_dict`; its native loader does not automatically
restore arbitrary custom argument attributes. Its `torch_dist` common-state write is synchronous even
when tensor shards are saved asynchronously. The actor stores a separate dictionary copy before the
native save, preserving the snapshot while later in-memory counters advance.

Only `slime/slime/backends/megatron_utils/actor.py`,
`slime/slime/backends/megatron_utils/checkpoint.py`, and `slime/slime/ray/actor_group.py` change production
behavior. Backends, model code, trainers, queues, and loss/math are unchanged.

The first CPU run against unchanged production code failed **20 tests with 5 passing**. Subsequent
coverage uses production actor init/train/save/update method bodies, the checkpoint wrapper, the
actual actor-group implementation, CPU serialization, and path-resolver/RPC/collective doubles. Native
path-selection semantics were checked against the pinned MCore source. It checks cold
restore, the observed `next=3` boundary, model-tag invalidation, failed attempts, all-engine reload
completion, consistent actor states, unknown legacy loads, and release recreation. It does not execute
Megatron tensor-shard loading or GPU/NCCL transport.

The combined command below passed **137 tests in 7.40s**, including the initial **47 publication tests**.
The final save-order review then added six compatible save-path cases and strengthened the inconsistent
state case to check both zero save RPCs and zero output files. Focused verification with
`tests/test_publication_state_cpu.py -k save` passed **9 tests, 44 deselected, in 2.06s**. Consistent,
unknown, and legacy states preserve saving with and without `release_train`, and known-state reads
occur once before all saves. Ruff 0.14.11 and the new test file's format check passed. Existing
regression files were run without modification; the combined suite was not repeated for this final
test-only addition.

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=slime \
  /tmp/sprl-1212-cpu/bin/python -m pytest -p no:cacheprovider -o addopts= -q --tb=short \
  tests/test_publication_state_cpu.py tests/test_megatron_initial_weight_sync.py \
  tests/test_async_weight_barrier.py tests/test_disk_weight_admission.py \
  tests/test_async_checkpoint_cpu.py

/tmp/sprl-1212-cpu/bin/ruff check --no-cache --line-length 120 \
  slime/slime/backends/megatron_utils/actor.py \
  slime/slime/backends/megatron_utils/checkpoint.py slime/slime/ray/actor_group.py \
  tests/test_publication_state_cpu.py
```
