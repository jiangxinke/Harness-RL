# Streaming partial generation

Use `slime.rollout.sglang_streaming_rollout.generate_streaming` as the custom
generate function. Cumulative SSE is the default. For incremental SSE, set
`sglang_incremental_streaming_output=True` on the rollout arguments and enable
the corresponding SGLang server option. The modes must match.

`max_new_tokens` is the total response budget. Each streaming call copies the
sampling parameters and subtracts the existing `sample.response_length` once.
Resumed text requests send the retained token prefix as input IDs.
Both native generation paths reject [multimodal prefix continuation](partial_rollout.md)
before issuing a request that would lose the generated context.

Each complete SSE event is validated before its state is published to the
sample. Cumulative tokens, log probabilities, and text must preserve their
observed prefixes. Both modes validate cumulative reported lengths. EOF,
`[DONE]`, or a transport failure without a terminal `finish_reason` cannot
produce a finished reward sample. Errors and task cancellation retain the
last accepted prefix and mark it `ABORTED`; cancellation still propagates.

Top-p replay accepts per-chunk data and full call snapshots, including encoded
terminal metadata. Offsets cover all retained response tokens. Empty spans
represent unreceived metadata, including a canceled call's missing terminal
snapshot. A later snapshot fills only its own call's spans. Observed weight
versions are recorded once per call, including canceled calls; a version change
within a request is rejected. Unreceived versions cannot be inferred.

The generator declares `abort_mode = "request"` and closes only its own HTTP
stream on cancellation. The outer `sglang_rollout.py` now dispatches this contract
and distinguishes intentional rollout cancellation from external cancellation.
Legacy server cancellation applies only while a server-mode generator is active.
The separate `resume_mode = "token_prefix"` declaration accepts retained flat
Samples; cancellation alone never authorizes replaying a custom tool episode.
Completed groups arriving during abort remain buffered even when partial rollout
is disabled; a safe zero-token continuation retains its prompt and group identity.

The semantic source is [THUDM/slime PR #2272](https://github.com/THUDM/slime/pull/2272),
head `4d39b5a606a410c80dd74475a2467b9a94a137fa`, merged as
`4c1ab40203952b3dcc8582b653f3a83f2c6e8128`. The streaming generator and accumulator
were also inspected at [main `8ec3d9e`](https://github.com/THUDM/slime/tree/8ec3d9edd9d19ac08e989770dad502f9e3d4db89).
The accumulator remains inside the streaming module.
Local adaptations add atomic sample updates, cumulative prefix validation,
version retention, and top-p placeholders across resumed calls.

CPU verification uses real HTTPX SSE decoding with `MockTransport` and fragmented
fake byte streams. No server, tokenizer download, or GPU is needed:

```bash
PYTHONPATH=slime CUDA_VISIBLE_DEVICES='' python -m pytest -q -o addopts='' -p no:cacheprovider slime/tests/test_streaming_partial_cpu.py
```

This bounded port retains snapshot rebuilding per accepted chunk. It does not
include upstream's long-stream performance optimization, live server testing,
or recovery of top-p/routing metadata emitted only after disconnection.
