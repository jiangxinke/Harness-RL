# Optional native tool observation

`slime_plugins.stackplanner.tool_observer.ToolObserver` is a pure observer for
one episode. It consumes raw native `task_running` custom events containing the
serialized `AIMessage` or `ToolMessage` from `capture_new_step_messages`. It has
no file/network I/O, framework imports, tool execution, reward logic or automatic
activation. The existing generate hook optionally invokes it; model routing and
`model_factory.py` are unchanged.

Enable only for a new run by setting `SP_TRAINING_TOOL_OBSERVATION_DIR` to its
private observation directory. An absent or empty value preserves the existing
`graph.ainvoke` path and writes no observations. The StackPlanner launcher includes this
variable in its Ray worker environment. For a direct native launch, include
its name in `SLIME_RAY_INHERITED_ENV_VARS` as well.

```bash
export SP_TRAINING_TOOL_OBSERVATION_DIR="${TOOL_OBSERVATION_DIR:?Set a private output directory}"
```

The native integration points are
[DR2SPExecutorProvider.observe_step](../StackPlanner2-DCCv2/backend/packages/harness/deerflow/sp/runtime.py),
[SubagentExecutor](../StackPlanner2-DCCv2/backend/packages/harness/deerflow/subagents/executor.py)
and [step capture](../StackPlanner2-DCCv2/backend/packages/harness/deerflow/subagents/step_events.py).
Consume the raw custom event before any compact UI conversion: that conversion
discards call IDs and status information needed for pairing. The native JSONL
RunEventStore and tracing backends are separate interfaces; enabling them does
not connect this helper to the training entry.

Both StackPlanner and native benchmark rollouts use the same observer.
The benchmark hook reads its existing event stream once, including on
cancellation. It does not run tools again.

For native benchmark training, `--isolate-benchmark-episodes` allows Ray to
run separate CPU tasks concurrently on the manager node. Keep the adapter port
at zero and reserve spare CPU slots for these tasks. Limit outstanding work
with the rollout concurrency setting. Workers load their own runtime and
tokenizer, increasing cold start time and host memory. Each process retains
the native session lock. Failed tasks are never automatically resubmitted.
Cancellation waits for submitted episodes to drain under their episode budgets.

With local metrics enabled, compare `perf/episode_total_time` and
`perf/episode_execution_time` for the same `phase/sample_index`. Their
difference includes waiting, scheduling, worker setup and result transfer.

Each snapshot keeps hashed identities, approved tool names, native status,
structured exit codes, counts and elapsed seconds. Calls pair by task ID and
tool-call ID within an episode. The observer discards raw IDs, arguments,
command output, error text and arbitrary metadata. No timestamps are written.

`observed_seconds` spans the first native request and result events. It
includes queueing and scheduling between those events. Buffered events use
their source times. Missing, reversed or conflicting pairs have no duration.
`observed_tool_seconds` measures the union of valid intervals, counting
overlapping tools once. An episode without a measured pair reports null.
This interval can overlap model execution and cannot be added to model time.

The default tool allowlist includes `bash`, `read_file`, `write_file`,
`str_replace`, `ls`, `glob`, `grep`, `web_search`, `web_fetch` and
`ragflow_retrieve`. Callers can supply a trusted `allowed_tools` collection. Unknown
names are not copied. Replayed chunks with the same call identity do not increase
distinct-call counts. IDs must uniquely identify a call within one task; missing
IDs are not synthesized or matched by position/name. An unmatched result cannot
increase the success count. A result arriving before its request can pair later.
Conflicting names, statuses or exit codes make that call unknown. A terminal task
event cannot convert a pending request into a successful result.

Status handling deliberately preserves an evidence gap in current native bash:

| Native signal | Observer treatment |
| --- | --- |
| `ToolMessage.status == "error"` | Explicit negative status |
| `additional_kwargs.deerflow_tool_meta.status` with `source == "tool_return"` | Accept error/partial status; success still requires integer exit code 0 |
| Same metadata with `source == "exception"` | Accept only `error` |
| Integer `exit_code` at message top level, `artifact.exit_code`, or `additional_kwargs.deerflow_tool_meta.exit_code` | Zero is success; nonzero is error; bool/string/float are rejected |
| Metadata exit code with a source other than absent, `tool_return` or `exception` | Ignore |
| Default/serialized `ToolMessage.status == "success"` | Unknown without an accepted integer exit code 0 |
| Metadata from `content_analysis` or `progress_middleware` | Does not establish success |
| Text/JSON string containing status, `Exit Code`, traceback or Python claims | Never inspected |
| Other nested objects, including `execution_verification` | Never searched recursively |

The snapshot's `native_status` is the accepted, paired status after these rules,
not an unfiltered copy of the message's default field. Summary `success`, `error`,
`partial_success` and `unknown` counts cover paired calls only; `pending` and
`unmatched_results` remain separate. `conflicts` counts call identities with
contradictory or disallowed naming/evidence, including incomplete pairs.

Current native bash commonly returns plain text and synthesizes success through
content analysis. Such a paired call is observable as requested/returned while
its outcome remains unknown here. A paired native ToolMessage establishes that
the tool call returned, without establishing successful process execution.
A missing native file is not proof of no bash
execution, and a coder completion/F1 reward is not proof of bash execution.
Even an explicitly successful `bash` result does not establish that Python ran
or that a task answer is correct. The helper does not examine commands or modify
native tool semantics to manufacture stronger evidence.

When enabled, `generate._invoke_episode` consumes the existing stream once,
keeps the last `values` payload without copying or modifying it and sends only
`custom` payloads to the observer. It does not also call `ainvoke`. The existing
episode timeout, recursion limit, policy checks, provider ledger and reward
handling remain in place. A stream without any final values state fails through
the existing infrastructure-failure path instead of producing a reward sample.
The core wiring is:

```python
state = await asyncio.wait_for(
    _invoke_episode(
        graph,
        inputs,
        invoke_config=invoke_config,
        context=episode_context,
        episode_id=episode_id,
    ),
    timeout=config.episode_timeout_seconds,
)
```

The stream is explicitly closed on success, failure and cancellation. The
sanitized snapshot is written in a `finally` block, so interrupted episodes
retain pending-call observations while the original cancellation/error reaches
the existing factory cleanup. There is no episode replay. Snapshot files use
episode-hash plus a random suffix to keep attempts separate, atomic publication
and permissions 0600; newly created observation directories use 0700. No raw
episode/task/call ID is used in a filename. Only `ToolObserver.snapshot()` fields
are serialized. The observer stops consuming after an observation error; snapshot
and filesystem failures give a generic warning without exception text and do
not alter the episode outcome. Observations may therefore be incomplete when
that warning appears. This is diagnostic output, not a durable execution audit.
Do not write raw custom chunks or enable a generic content tracer to obtain
these counters.

CPU coverage uses real LangChain messages serialized through the native capture
helper, plus explicit producer-metadata/exit-code fixtures. Entry tests include
an actual CPU LangGraph values/custom stream, final-state identity/reward
equivalence, cancellation/timeout cleanup, atomic-write failure and environment
inheritance. It executes no tools
and makes no model/network/GPU/Ray calls. Positive fixtures exercise protocol
handling; they are not evidence that a production bash call succeeded.

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=slime \
  python -m pytest -q \
  tests/test_stackplanner_tool_observer.py tests/test_stackplanner_tool_observation_generate.py
```
