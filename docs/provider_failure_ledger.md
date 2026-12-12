# Episode-local provider failure ledger

Native executors can catch a frozen model service error and return an ordinary
policy termination. Previously, the common `_finish_policy_failure` outlet
then rewarded the actor trajectory with zero, including it in group reward
normalization even when the frozen service had failed.

`EpisodeModelFactory` now supplies the built-in OpenAI model builder with an
episode-local LangChain callback. It observes `on_chat_model_start`,
`on_llm_end`, and `on_llm_error` on the real provider, including the inherited
callbacks of the native Qwen provider. Existing callback lists/managers and
`bind_tools` remain supported. Imports stay lazy; custom builders keep their
existing arguments and are not assumed to provide observation coverage.

Each immutable record contains the actual `RoleRoute`, LangChain model run ID,
optional parent run ID, completion state, exception class name, and HTTP status.
It retains no prompt, response, URL, credentials, exception text, or exception
object. The callback runs inline and updates records under the factory lock.
The first terminal event wins. Policy finalization, normal finish, and abort
seal the ledger; pending or late events cannot change its final snapshot.

Confirmed service outcomes are typed OpenAI connection/timeout exceptions,
HTTPX network/timeout exceptions, and typed HTTP errors with status 408, 429,
or 500–599. Other errors remain unknown. In particular, an ordinary HTTP400
is diagnostic only: its status cannot distinguish service configuration from
actor/request errors. No exception string or response body is parsed.
Cancellation and a generic episode deadline are not provider service errors.

Only the existing common **policy failure** outlet checks this ledger. If its
sealed snapshot contains a frozen route's terminal service error:

| Existing `infrastructure_failure_policy` | Result |
| --- | --- |
| `remove` (configuration default) | Abort this episode's actor sessions and return the existing removed, zero-mask sample, with sanitized `provider_errors` diagnostics. |
| `retry` | Preserve the same removed, retryable sample behavior; this hook does not replay the graph or tools. |
| `fail` | Abort this episode's actor sessions and propagate `FrozenProviderInfrastructureError`; its `provider_errors` attribute contains the sanitized records. |

The normal scoring path is unchanged, including an accepted delivery with
reward zero after an earlier service error. Source read/format failures without
a confirmed frozen provider error keep the existing policy-zero behavior.
This change does not add a delivery validator or infer invalidity from reward.
Existing handling of errors outside the common policy outlet is unchanged.

SDK retries hidden inside one invocation produce only its final callback
outcome. The ledger does not count their HTTP attempts. Different model run IDs
are separate calls: neither a later success on the same model/role nor a shared
parent ID proves a retry relationship or clears an earlier error. There is no
cross-run recovery inference. Pending, unobserved, and untyped failures do not
trigger this filter. A terminal service error is evidence of a failed provider
call, not proof that every subsequent policy mistake was caused by it.

The DCC integration retains the observer installed directly on the real provider
and allows the dedicated fail exception to escape both its outer exception
handler and its policy-exception cleanup handler. It preserves native delivery
validation and the proxy's existing callback boundary. Forwarding all proxy
callbacks to the provider would make the native token collector count one
response twice; the observer already works without that forwarding. Its parent
run ID remains unknown when native ancestry is unavailable. No frozen checkout
was changed. See DCC's `docs/dcc_provider_callbacks.md` for its separate tests.

CPU verification, without an endpoint or GPU:

```bash
PYTHONPATH=slime /tmp/sprl-1212-cpu/bin/python -m pytest -q \
  tests/test_sp_training_provider_failures.py \
  tests/test_sp_training_model_factory.py \
  tests/test_sp_training_generate.py \
  tests/test_sp_training_generate_lifecycle.py
```

Before implementation, the four swallowed-connection-error cases failed:
both policy outlets returned trainable policy-zero samples for `fail` and
`remove`. The regression uses the real LangChain invocation/callback boundary
with an in-process provider replacement. Additional tests cover asynchronous
calls, typed status errors, unknown400, actual routes and overrides, valid
deliveries, callback preservation, cancellation, thread safety, and sealing.
An in-memory HTTPX transport separately verifies a real SDK retry produces one
completed ledger record. These are CPU contract tests, not live service or
training validation.

Result: 95 passed in 4.57s; Ruff 0.14.11 with line length 120 passed. The
pytest run reports the environment's existing unset asyncio fixture loop-scope
deprecation warning.
