# DCC provider observation and fail propagation

The native `BenchmarkTrainingModel` proxy uses `EpisodeModelFactory`. Its built-in
builder attaches the episode-local observer directly to `ChatOpenAI` or the native
Qwen model. The observer records the actual role route, provider run ID, typed
error and status even when a native executor catches an exception.
Without explicit ancestry, `parent_run_id` remains `None`; it does not identify
an action, task, retry or recovery relationship.

The proxy preserves its callback, usage and cache-hit behavior. Forwarding every
outer callback to an inner provider can create two model run IDs for one physical
response. The native token collector deduplicates by run ID, so the observer is
attached through the built-in builder without duplicating collector attribution
or introducing collector-specific filtering.

The common `_finish_policy_failure` outlet seals the ledger, aborts the episode's
actor sessions and applies `infrastructure_failure_policy`. With `fail`, it raises
`FrozenProviderInfrastructureError`. DCC's outer exception handler and nested
policy-exception handler persist `failure.json` with sanitized `provider_errors`
and re-raise that marker. This does not bypass native delivery, scoring,
deadline, cancellation, staging or alias-cleanup contracts.

The default policy is `remove`. Both `remove` and `retry` preserve the existing
zero-mask removed sample; neither reruns the graph or tools. Accepted native
deliveries keep their reward, including a policy zero after an earlier service
error. An ordinary HTTP 400 remains unknown and cannot alone exclude a policy-zero
episode. Infrastructure removal and non-removed task zeroes must be reported
separately.

The ledger contains no prompt, credentials, exception object/text or response
body. Persisted marker diagnostics use the same whitelist. Unknown parent IDs
and cross-call recovery relationships remain unknown. Missing persisted error
events do not prove that no provider call occurred or that the error-handling
branch was exercised. Successful callback events are not reconstructed from
absence or from checkpoint/publication identifiers.

## Synthetic CPU contracts

```bash
python -m pytest -q tests/test_dcc_provider_callbacks.py
```

The fixtures use the real proxy, builder, LangChain callbacks, OpenAI SDK, native
token collector and delivery extraction with HTTPX in-memory transports.
A scripted graph drives the DCC generate entry and cleanup. Cases cover marker
propagation, the remove/retry boundary, accepted delivery, unknown HTTP errors,
callback attribution and cleanup. Fixture requests, responses, tokens and
service failures are synthetic; they are not model generation, deployment,
GPU training, task success or external-scoring evidence.

Real-run validation separately requires actual provider/marker observations,
native delivery and reward evidence, source continuity, successful optimizer
updates and parameter changes. No fixed endpoint, hardware topology, local model
path or local CPU environment is implied by this document.
