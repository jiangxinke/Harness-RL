# StackPlanner rollout and exact Token-In / Token-Out

Reference snapshots: StackPlanner main `629a180`, HarnessSFT `1e5bb18`,
DCCv2 `8979923`. The SFT builder is in HarnessSFT, not DCCv2. Do not replace
an embedded backend with another branch: training injection and benchmark
provider aliases have different lifetimes and safety checks.

## Capture and rendering

A non-interactive episode excludes human clarification and empty-memory
preflight. The graph recursion guard is not the action limit. DCC uses its
native dataset input, public-source checks and bounded post-read verification;
the generic actor keeps episode-local routing and its own rollout clock.
A delegated duplicate query longer than 500 characters is elided only on the
wire when the two strings are equal. Original task inputs are unchanged.

Set `SP_RECORD_INTERFACE_CALLS=1` and `SP_INTERFACE_CALLS_DIR` to a private
output directory to inspect successful model exchanges. Leave recording off
for normal training. Raw inputs and responses are sensitive. Do not commit
these files. The native recorder assigns session and call indices; a provider
error or an invalid answer is not a successful interface record. Keep the
provider outcome ledger for failures. Session IDs in the offline recorder are
logical role/action keys, not actor routing identifiers. Do not equate them
across independent retries. Only actor turns feed online training.

The `enable_thinking: false` actor profile matches the SFT rendering contract.
Use the same tokenizer, template, tools, inputs and role assignments for a
comparison. DCC retains its configurable thinking and frozen-model defaults.
Enabling reasoning is not an exact comparison with the non-thinking SFT data.

## Ownership of supervision

`slime.agent.sp_tito` is a pure Python module. Make this checkout's `slime/`
directory importable when running the updated HarnessSFT builder. The builder
prints its selected implementation; standalone SFT retains its old fallback.
SFT re-renders a completed exchange, checks its prefix and length, and dedups
identical offline rows. RL never reconstructs sampled output tokens from text.
For each session the shared planner appends A before B only if A is earlier
and A's entire prompt plus response is an exact prefix of B's prompt. A
shared response belongs to one path. Other branches carry it in context only.
Rewrites fork, independent actor draws survive even if equal, and routing
replay stays per invocation. The generic non-SP trajectory manager is unchanged.

Online samples expose session_call_indices, supervised_spans (absolute,
half-open token offsets before downstream training masks), and finish_reasons.
Prompt gaps have zero loss and logprob padding. Behavior probabilities, token
annotations and generation versions stay attached to the sampled tokens.
Samples retain the episode reward and original rollout/group identity.
Missing logprobs, incomplete turns and context overflow fail closed rather
than creating targets from fabricated or clipped tokens.

## Offline verification

Run from the RL repository. Select one native harness per process. For DCC set
`SP_ROOT` to its embedded StackPlanner2-DCCv2 and `MODE=dcc`; for SFT use its
own root and `MODE=sft`. Provide local assets only.

```sh
export PYTHONPATH="$PWD/slime:$SP_ROOT/backend:$SP_ROOT/backend/packages/harness"
python scripts/check_sp_alignment.py "$MODE" --sft-builder "$SFT_ROOT/harness_sft/scripts/build_blackbox_prefix_tree_sft.py" --tokenizer "$LOCAL_TOKENIZER"
python "$SFT_ROOT/harness_sft/scripts/build_blackbox_prefix_tree_sft.py" --self-test
python -m pytest -q slime/tests/test_agent/test_sp_tito.py tests/test_sp_tito_recording.py
```

Compare emitted JSON and token counts across processes. The graph uses a
scripted model, not an inference server. The tokenizer comparison checks IDs,
not only length. These checks are not GPU training or benchmark scores.
