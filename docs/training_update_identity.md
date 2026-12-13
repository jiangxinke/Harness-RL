# Training update identity

Actor update records carry `train/rollout_id`, `train/step_in_rollout`, and
`train/steps_in_rollout`. Critic records use the corresponding `train/critic-`
prefix, including optimizer success. The existing `train/step` value is retained.
When rollout sizes vary, that legacy plotting value can repeat; count updates by
the explicit `(rollout_id, step_in_rollout)` pair.

Completion audits compare the checkpoint iteration with the latest rollout ID,
deduplicate exact update identities, and check the scheduler's consumed samples
against known per-update global batch sizes. Legacy single-step records remain
supported. Mixed legacy and explicit multi-step histories are ambiguous and are
rejected. Incomplete or conflicting explicit identities also fail the audit.

The audit checks every rollout and its declared steps for gaps. Managed runs
record the selected first rollout in launch metadata. Full checkpoints must
agree with the post-update `train/scheduler_samples` counters when all batch
sizes are known. Legacy histories can supply only a lower bound.

The managed StackPlanner launcher fixes one optimizer update per rollout, so its
`train_steps` is also the expected update count. For a direct native multi-update
run, pass the actual expected optimizer count to the audit explicitly.

A successful optimizer operation and a matching checkpoint do not establish
useful learning. Inspect finite loss, `train/nonzero_grad_step`, reward group
variance, valid token masks, and actual model parameter changes separately.
FP32 optimizer master changes can round to unchanged BF16 model weights.

A weights-only HF export validates model files and their rollout boundary. It
is distinct from a checkpoint containing optimizer, scheduler, and task state.
Store all actual validation evidence outside the worktree.
