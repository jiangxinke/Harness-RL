# DCC provider observation and fail propagation

This slice builds on DCC merge `e2f3123c70c1ffd89fa85db982d24a6d8e0783da`
and the common episode-local provider ledger from main `c3567c3`.
Only `benchmark_training.py` changes in production.

The real `BenchmarkTrainingModel` proxy calls `EpisodeModelFactory`, whose
built-in builder already installs its observer directly on the real
`ChatOpenAI` or native Qwen model. The observer sees the actual role route,
provider model run ID, typed error, and status even when a native executor
catches the exception. No proxy callback forwarding is needed for that
observation. Without explicit ancestry, `parent_run_id` stays `None`; it does
not identify a retry or a native action/task.

The proxy keeps its existing callback and usage behavior. Forwarding all outer
callbacks to the inner provider would expose two distinct model run IDs for one
physical response. A CPU experiment with the real `SubagentTokenCollector`
confirmed that it counts both, since it deduplicates by run ID. Its fixture
response with five tokens became two records totaling ten tokens. The final
implementation leaves the native collector on its existing outer invocation,
preserves the returned message's usage and cache-hit metadata, and introduces
no collector-specific filtering.

The common `_finish_policy_failure` outlet already seals the ledger, aborts
this episode's actor sessions, and applies `infrastructure_failure_policy`.
For `fail`, it raises `FrozenProviderInfrastructureError`. DCC's outer generic
exception handler and its nested policy-exception handler previously caught
that marker and returned a removed sample instead of stopping. Both now
persist the existing `failure.json` with sanitized `provider_errors` and
re-raise the same marker. Native delivery validation, scoring, deadlines,
cancellation, staging, alias cleanup, and model construction are unchanged.

The existing default remains `remove`. `remove` and `retry` return the existing
zero-mask removed sample; neither reruns the graph or tools. Accepted native
deliveries retain their real reward, including zero after an earlier service
error. Ordinary HTTP400 stays unknown and cannot alone exclude a policy-zero
episode. The ledger contains no prompt, credentials, exception text/object, or
response body; persisted marker diagnostics use that same whitelist. Unknown
parent IDs and cross-call recovery relationships remain unknown.

CPU evidence uses the real proxy, built-in builder, LangChain callbacks, OpenAI
SDK, native token collector, and native delivery extraction. HTTPX in-memory
transports replace HTTP endpoints. A scripted graph drives the real DCC
`generate` entry and its cleanup; this is not a GPU/native-model training run.
The two fail-marker cases failed before the production fix because neither
propagated the exception. The no-child observation and usage conservation cases
verify why the production proxy remains unchanged.

Run the isolated tests and existing native benchmark contracts from the DCC
checkout, substituting its absolute path for `$DCC_ROOT`:

```bash
SP_DCC_PROVIDER_TEST_CHILD=1 SP_NATIVE_TEST_CHILD=1 \
PYTHONPATH="$DCC_ROOT/slime:$DCC_ROOT/StackPlanner2-DCCv2:$DCC_ROOT/StackPlanner2-DCCv2/backend/packages/harness" \
/tmp/sprl-1212-cpu/bin/python -m pytest --noconftest -q \
  tests/test_dcc_provider_callbacks.py tests/test_sp_benchmark_training.py

/tmp/sprl-1212-cpu/bin/ruff check --line-length 120 \
  slime/slime_plugins/stackplanner/benchmark_training.py \
  tests/test_dcc_provider_callbacks.py
```

The new test file also runs itself in an isolated child process during ordinary
pytest collection. Tested CPU packages: langchain-core 1.9.4,
langchain-openai 1.8.9, and openai 3.68.0. No frozen checkout, running service,
GPU, or native source file is modified.

Final targeted result: 21 new cases plus 44 existing native benchmark cases,
65 passed in 7.42s. Ruff 0.14.11 with line length 120 passed. Pytest reports
the environment's existing unset asyncio fixture loop-scope warning.
