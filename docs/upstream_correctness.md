# Bounded upstream correctness reuse

Reference official THUDM/slime main at
[`8ec3d9edd9d19ac08e989770dad502f9e3d4db89`](https://github.com/THUDM/slime/commit/8ec3d9edd9d19ac08e989770dad502f9e3d4db89).

## Source provenance and adaptation

| Official source | Local reuse |
| --- | --- |
| [PR #2591](https://github.com/THUDM/slime/pull/2591), merge `7df01ea056d34e0e04fbb43a575bff7608d8bc11`; `slime/backends/megatron_utils/loss.py`, `tests/test_mismatch_metrics_loss.py` | Guard both built-in callbacks' loss weighting with `args.use_tis`. Adapt callback and policy loss/gradient tests into `slime/tests/test_upstream_tis_metrics.py`. |
| [PR #2114](https://github.com/THUDM/slime/pull/2114), merge `045310b2b490dc6ca22ddbc60cf29b21fc3b42aa`; `slime/backends/megatron_utils/loss.py`, `tests/test_ppo_kl_metric.py` | The local PPO branch already constructs a separate masked reward tensor with out-of-place multiplication. Add regression coverage for raw KL and independently calculated GAE; retain local masking and terminal-token CP placement. |
| [PR #2236](https://github.com/THUDM/slime/pull/2236), merge `b91f59e2816339e6787181f42bb4cc20a1ce4331`; `slime/utils/arguments.py`, `tests/test_megatron_argument_validation.py` | Default `start_rollout_id` only when it is `None`. Adapt tests into `slime/tests/test_upstream_start_rollout.py`, covering explicit zero/100, unspecified IDs, missing/HF/Megatron checkpoints, and raw/bridge inputs. The local loader now shares one validation path for both inputs. |
| [Pinned main arguments](https://github.com/THUDM/slime/blob/8ec3d9edd9d19ac08e989770dad502f9e3d4db89/slime/utils/arguments.py#L366-L375), [positive validation](https://github.com/THUDM/slime/blob/8ec3d9edd9d19ac08e989770dad502f9e3d4db89/slime/utils/arguments.py#L2023-L2033) | Add `--fully-async-group-prefetch-factor` with upstream integer type, default `1`, and help. Reject nonpositive values. Use `getattr(..., 1)` during validation to preserve existing programmatic namespaces. |

The local implementation uses `slime/slime/backends/megatron_utils/loss.py`
and `slime/slime/utils/arguments.py`. Existing CAPO/OLE callbacks, rollout
denominators, masks and numerical implementations retain their local behavior;
no alternate trainer or upstream helper refactor is required.

## CPU verification

Run the targeted regression suites from the repository root. Fixtures cover
metrics-only loss/gradient invariance, explicit rollout starts, raw KL, and
positive prefetch-factor validation. Store actual results and timings privately.

```bash
PYTHONDONTWRITEBYTECODE=1 TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
PYTHONPATH=slime python -m pytest \
  -p no:cacheprovider -o addopts= -q --tb=short \
  slime/tests/test_upstream_tis_metrics.py slime/tests/test_upstream_start_rollout.py
```

The policy tests use real logits, log-probabilities, PPO loss, entropy/reference-KL terms, reducers,
and autograd. For each built-in callback, both stored-training and rollout log-probability modes,
and both rollout-mean and per-token reduction, metrics toggling must preserve loss, all pre-existing
reported metrics, and every logits gradient exactly (`rtol=0`, `atol=0`). The batch includes actor
masking and two samples sharing a rollout denominator. Mismatch metrics must still be present,
finite, and detached. Valid TIS-enabled configurations must still change loss and gradients,
and their metrics toggle must also preserve the weighted result exactly.

Raw-KL tests cover k1/k3, zero/nonzero KL coefficients, both log-probability sources,
masked/tool tokens, fully masked samples, and empty responses. Returns and advantages are checked
against an independent scalar GAE recurrence.

Run related regressions to check argument and loss compatibility:

```bash
PYTHONDONTWRITEBYTECODE=1 TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
PYTHONPATH=slime python -m pytest \
  -p no:cacheprovider -o addopts= -q --tb=short \
  slime/tests/test_megatron_argument_validation.py slime/tests/test_cispo_loss.py \
  slime/tests/test_per_token_mask_normalization.py slime/tests/test_opsm_mask_metrics.py \
  slime/tests/test_ppo_masked_kl_cp.py slime/tests/test_ppo_terminal_reward_cp.py
```

Use the repository's lint and formatting checks for the affected Python modules.
These commands and fixture descriptions are validation procedures, not recorded
runtime results.

## Limits

Tests run on CPU with compilation disabled. The existing Megatron metadata adapter and argument-test
dependency stubs replace unavailable runtime imports; loss, reward shaping, GAE, and autograd stay real.
Existing PPO CP tests use real Gloo collectives for CP sizes 1 and 2. New TIS invariance tests use CP size 1.
Checkpoint presence/support is simulated rather than loading model weights.
CPU fixtures do not certify model loading, GPU/Ray training or a complete CAPO workflow.
