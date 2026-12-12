# Validation workflow

This document describes portable validation steps. Deployment details and actual
run evidence belong in private records outside the Git worktree. Public
documentation must contain only generic instructions and sanitized examples.

## Regression checks

Use the project's test environment and run the suites relevant to the change:

```bash
PYTHONPATH=slime python -m pytest -q \
  tests/test_async_checkpoint_cpu.py \
  tests/test_async_weight_barrier.py \
  tests/test_publication_state_cpu.py \
  tests/test_generic_training_entry.py
```

Test results must distinguish real trainer behavior from CPU fixtures and
dependency substitutes. An import check does not prove that GPU execution,
distributed restoration, or a provider error branch ran successfully.

## Rollout comparisons

Use [the finite workload benchmark](partial_benchmark.md) to compare batch
admission with continuous admission. Keep input identity, sampling settings,
sample budget, and concurrency equal. Record complete-group conservation,
completion-to-consumption wait, token counts, queue occupancy, failures, and
length-bucket composition in private records.

A rollout-only comparison does not establish end-to-end training speed.
Unsupported retry or recomputation measurements remain unknown.

Use [streaming partial rollout](streaming_partial.md) to validate cancellation
and continuation separately. Check prefix tokens, log probabilities, masks,
request identity, remaining generation budget, and stream closure. A successful
token-prefix probe does not establish tool replay safety or cache release.

## Training and restoration

The [generic entry](generic_training.md) forwards native trainer arguments.
[Multi-node training](multinode_training.md) documents portable cluster and
visibility checks without describing a particular deployment.

For each private run, distinguish:

- An optimizer call from an effective update with finite gradients.
- A Hugging Face export from a complete native checkpoint.
- Historical queued samples from newly generated samples.
- A source snapshot load from actual training continuation.
- Metadata presence from numerical optimizer or RNG restoration.
- A publication acknowledgement from an observed publication version.

Compare selected complete tensors before and after training, retain zero-reward
and failed episodes, and verify source identities and queued groups without
dropping or duplicating samples. State the scope of every comparison; selected
tensors do not prove a whole-model or bitwise replay claim.

## Harness evidence

StackPlanner is optional and uses the same scheduling contracts as other
Harnesses. The [tool observer](stackplanner_tool_observer.md) records paired
native events without publishing tool arguments or outputs.

A paired tool return with unknown exit status is not proof of successful
Python execution. Completed segments are not equivalent to completed episodes,
correct answers, or convergence. Keep policy failures, infrastructure failures,
and prefetched surplus separate from consumed training data.

DCC-specific validation remains in its branch documentation. Preserve task
splits, native reward contracts, provider failure handling, and complete
checkpoint restoration when integrating shared fixes.

## Publication

Before publishing, follow [the privacy rules](publication_privacy.md). Keep
commands containing deployment values, raw logs, measurements, checkpoint
inventories, dataset identities, host information, and credentials outside the
repository. Publish only sanitized instructions and examples.
