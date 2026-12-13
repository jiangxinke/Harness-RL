# AGENTS.md

This file provides guidance to AI coding agents (Claude Code, Codex, and others) when working with code in this repository. It is the source of truth; the sibling `CLAUDE.md` imports it via `@AGENTS.md`.

## Project Overview

DeerFlow is a LangGraph-based AI super agent system with a full-stack architecture. The backend provides a "super agent" with sandbox execution, persistent memory, subagent delegation, and extensible tool integration - all operating in per-thread isolated environments.

**Architecture**:
- **Gateway API** (port 8001): REST API plus embedded LangGraph-compatible agent runtime
- **Frontend** (port 3000): Next.js web interface
- **Nginx** (port 2026): Unified reverse proxy entry point
- **Provisioner** (port 8002, optional in Docker dev): Started only when sandbox is configured for provisioner/Kubernetes mode

**Runtime**:
- `make dev`, Docker dev, and production all run the agent runtime in Gateway via `RunManager` + `run_agent()` + `StreamBridge` (`packages/harness/deerflow/runtime/`). Nginx exposes that runtime at `/api/langgraph/*` and rewrites it to Gateway's native `/api/*` routers.
- Scheduled-task executions must reuse that same Gateway run lifecycle. The scheduler may decide *when* work runs, but it must dispatch through the existing run path rather than introducing a parallel execution stack.

The execution-debug trace exposes an explicit `stop_reason`, `stop_detail`,
`last_stage`, `last_action_id`, and `last_event_type`. These are safe execution
diagnostics rather than hidden chain-of-thought, and distinguish normal
completion, stalled perception, timeouts, action validation failures, recursion
limits, provider errors, and cancellation. The local SWE-bench runner writes the
same fields into each result so partial patches and no-progress timeouts cannot be
mistaken for passes.

**Project Structure**:
```
deer-flow/
├── Makefile                    # Root commands (check, install, dev, stop)
├── config.yaml                 # Main application configuration
├── extensions_config.json      # MCP servers and skills configuration
├── backend/                    # Backend application (this directory)
│   ├── Makefile               # Backend-only commands (dev, gateway, lint)
│   ├── langgraph.json         # LangGraph Studio graph configuration
│   ├── packages/
│   │   └── harness/           # deerflow-harness package (import: deerflow.*)
│   │       ├── pyproject.toml
│   │       └── deerflow/
│   │           ├── agents/            # LangGraph agent system
│   │           │   ├── lead_agent/    # Main agent (factory + system prompt)
│   │           │   ├── middlewares/   # middleware components (see Middleware Chain section)
│   │           │   ├── memory/        # Memory extraction, queue, prompts
│   │           │   └── thread_state.py # ThreadState schema
│   │           ├── sandbox/           # Sandbox execution system
│   │           │   ├── local/         # Local filesystem provider
│   │           │   ├── sandbox.py     # Abstract Sandbox interface
│   │           │   ├── tools.py       # bash, ls, read/write/str_replace
│   │           │   └── middleware.py  # Sandbox lifecycle management
│   │           ├── subagents/         # Subagent delegation system
│   │           │   ├── builtins/      # general-purpose, bash agents
│   │           │   ├── executor.py    # Background execution engine
│   │           │   └── registry.py    # Agent registry
│   │           ├── tools/builtins/    # Built-in tools (present_files, ask_clarification, view_image)
│   │           ├── mcp/               # MCP integration (tools, cache, client)
│   │           ├── models/            # Model factory with thinking/vision support
│   │           ├── skills/            # Skills discovery, loading, parsing
│   │           ├── config/            # Configuration system (app, model, sandbox, tool, etc.)
│   │           ├── community/         # Community tools (search/fetch/scrape, image search, AIO sandbox)
│   │           ├── reflection/        # Dynamic module loading (resolve_variable, resolve_class)
│   │           ├── utils/             # Utilities (network, readability)
│   │           └── client.py          # Embedded Python client (DeerFlowClient)
│   ├── app/                   # Application layer (import: app.*)
│   │   ├── gateway/           # FastAPI Gateway API
│   │   │   ├── app.py         # FastAPI application
│   │   │   └── routers/       # FastAPI route modules (models, mcp, memory, skills, uploads, threads, artifacts, agents, suggestions, channels)
│   │   └── channels/          # IM platform integrations
│   ├── tests/                 # Test suite
│   └── docs/                  # Documentation
├── frontend/                   # Next.js frontend application
└── skills/                     # Agent skills directory
    ├── public/                # Public skills (committed)
    └── custom/                # Custom skills (gitignored)
```

## Important Development Guidelines

### SP Acceptance Checks

Text-analysis tasks must not be forced to FINISH merely because a specialist
completed an incidental file/report; preserve explicit artifact delivery and
independent source-change verification. For explicit data-processing Coder work,
business CHECK/FAIL findings are not program regressions. Real exceptions,
nonzero status, masked exits and unresolved evidence gaps still block acceptance.
Regression anchors are `test_sp_agent_tools.py` and `test_sp_dr2_subagent_adapter.py`.

SP acceptance invariants: use `subagents.status_contract.model_response_stop_reason`
for the final assistant response's provider truncation signal, and preserve it as
`token_capped`; earlier truncated attempts do not invalidate a later successful
response. Malformed output contracts and recovered tool previews remain partial.
Language checks distinguish prose from citation labels under source headings.
Report identifier provenance excludes URL tokens and uses source evidence independently
of mandatory literal preservation; report revisions must not whitelist themselves.
The shared `allows_human_interaction` policy in action-handler context is also
enforced by ASK_HUMAN, using the latest visible user instruction. Host-bash syntax
exemptions require negative tests for real paths and executable awk strings.

### Documentation Update Policy

**CRITICAL: Always update README.md and AGENTS.md after every code change**

When making code changes, you MUST update the relevant documentation:
- Update `README.md` for user-facing changes (features, setup, usage instructions)
- Update `AGENTS.md` for development changes (architecture, commands, workflows, internal systems). `CLAUDE.md` imports it via `@AGENTS.md`, so editing `AGENTS.md` updates both.
- Keep documentation synchronized with the codebase at all times
- Ensure accuracy and timeliness of all documentation

## Commands

**Root directory** (for full application):
```bash
make check      # Check system requirements
make install    # Install all dependencies (frontend + backend)
make dev        # Start all services (Gateway + Frontend + Nginx), with config.yaml preflight
make start      # Start production services locally
make stop       # Stop all services
```

**Backend directory** (for backend development only):
```bash
make install            # Install backend dependencies
make dev                # Run Gateway API with reload (port 8001)
make gateway            # Run Gateway API only (port 8001)
make test               # Run all backend tests
make test-blocking-io   # Run strict Blockbuster runtime gate on tests/blocking_io/
make lint               # Lint with ruff
make format             # Format code with ruff
make migrate-rev MSG="..."  # Autogenerate a new alembic revision (see Schema Migrations section)
```

`make test` includes both the backend and its enclosing project root on
`PYTHONPATH` so DCC backend regressions can import the sibling `dcc_harness`
dataset adapters directly from source.

The `detect-blocking-io` target parses `app/`, `packages/harness/deerflow/`,
and `scripts/` with AST. By default it reports only blocking IO candidates that
are inside async code, reachable from async code in the same file, or reachable
from sync-only `AgentMiddleware` before/after hooks that LangGraph can execute
on the async graph path. It prints a concise summary and writes complete JSON
findings to `.deer-flow/blocking-io-findings.json` at the repository root
(both `make detect-blocking-io` from the repo root and `cd backend && make
detect-blocking-io` resolve to the same repo-root path). JSON findings include
`priority`, `location`, `blocking_call`, `event_loop_exposure`, `reason`, and
`code` for model-assisted or manual review. `priority` is a deterministic
review ordering from operation type, not proof of a bug. Bare-name same-file
calls are resolved by function name, so duplicate helper names in one file can
conservatively over-report async reachability. It is intentionally
informational and is not run from CI in this round.

For a diff-scoped view of the same findings, `scripts/scan_changed_blocking_io.py`
(repo root) reports findings on the added lines of `git diff <base>...HEAD`
plus findings new versus the merge base (so a new async caller exposing an
untouched sync helper in the same file is still reported) — used by the
`blocking-io-guard` skill (`.agent/skills/blocking-io-guard/`) as the
deterministic scope step before routing each candidate to a fix and/or a
`tests/blocking_io/` runtime anchor.

Regression tests related to Docker/provisioner behavior:
- `tests/test_docker_sandbox_mode_detection.py` (mode detection from `config.yaml`)
- `tests/test_provisioner_kubeconfig.py` (kubeconfig file/directory handling)
- `tests/test_provisioner_request_threading.py` (keeps provisioner sandbox CRUD
  endpoints as sync FastAPI handlers so synchronous K8s client calls run in the
  Starlette worker pool instead of on the ASGI event loop)

Blocking-IO runtime gate (`tests/blocking_io/`):
- Wraps every item under `tests/blocking_io/` with a strict Blockbuster
  context scoped to `app.*` and `deerflow.*` (see
  `tests/support/detectors/blocking_io_runtime.py`). Any sync blocking IO
  call whose stack passes through DeerFlow business code while running on
  the asyncio event loop raises `BlockingError` and fails the test.
- Regression anchors live there: `test_skills_load.py` (locks the
  `asyncio.to_thread` offload around `LocalSkillStorage.load_skills`, fix
  for #1917); `test_sqlite_lifespan.py` (locks the offload around
  SQLite path resolution plus `ensure_sqlite_parent_dir`, fix for #1912);
  `test_jsonl_run_event_store.py` (locks `JsonlRunEventStore`'s async
  API offloading its file IO via `asyncio.to_thread`);
  `test_uploads_middleware.py` (locks `UploadsMiddleware.abefore_agent`
  offloading the uploads-directory scan off the event loop); and
  `test_uploads_router.py` (locks Gateway upload/list/delete endpoints
  offloading upload directory creation, staged writes, chmod/cleanup,
  directory scans/deletes, and remote sandbox sync off the event loop).
- `test_gate_smoke.py` is a meta-test asserting the gate actually catches
  unoffloaded blocking IO and that the `@pytest.mark.allow_blocking_io`
  opt-out works.
- Coverage boundary: the gate only sees code that test execution actually
  touches. Static AST coverage is a separate concern (out of scope for
  this PR).
- CI: runs on every PR via `.github/workflows/backend-blocking-io-tests.yml`,
  hard-fail.

Boundary check (harness → app import firewall):
- `tests/test_harness_boundary.py` — ensures `packages/harness/deerflow/` never imports from `app.*`

CI runs these regression tests for every pull request via [.github/workflows/backend-unit-tests.yml](../.github/workflows/backend-unit-tests.yml).

## Architecture

### SP data-task recovery contracts

- Role repair must not turn a read-plus-write/execute delegation into read-only Perception; preserve Coder for data generation and execution. Pure report synthesis may still use Reporter.
- Incomplete report recovery distinguishes explicit missing external evidence (Researcher), missing data execution (Coder), and presentation/file assembly (Reporter). Carry the draft and newly completed evidence refs back to Reporter. A still-partial specialist keeps its original task type and acceptance checks; a prior software patch must not be reclassified as data processing when report recovery needs test evidence.
- Preserve bounded retry budgets and incomplete artifact status. For visible user requests explicitly forbidding questions, exhausted report recovery produces a labelled incomplete draft and its reference, without ASK_HUMAN or accepted FINISH. Interactive requests retain human escalation; benchmark scoring still requires accepted native delivery.
- Recovery counters belong to the current unresolved chain, not every delegation ever made to a role in the run. `DelegateHandler` computes `recovery_attempt` from `TaskMemoryStack` and overwrites model-supplied counters; complete observations close the chain, whereas stage changes and intervening roles do not. Artifact/observation metadata retains the counter. Compaction snapshots run-scoped `delegate_recovery_attempts` including retained recent work, so restoring a summary neither resets nor double-counts attempts. Central action, token, and loop caps remain independent.
- `evidence_gaps` means unmet acceptance requirements and remains blocking. `disclosed_limitations` records non-blocking caveats permitted by the original contract and must also be disclosed in the artifact. Do not strengthen source requirements to official-only, or interpret an allowed missing-value marker as permission to skip research or rows. The existing grounded no-data-report acceptance path moves only its accepted missing-input gaps to limitations; unrelated missing deliverables or failed checks remain partial. Preserve the distinction in model prompts, normalized results, artifacts, and bounded observations.
- The best-effort local bash path scan may mask Python operator tokens and constant regex arguments only in recognized Python commands/script writes. Keep file-path strings and shell substitutions checked; unknown syntax remains conservative. Simple sed address-print patterns may be treated as data, but sed execution/read/write commands must remain visible. Regression anchors: `tests/test_sp_agent_tools.py` and `tests/test_sandbox_tools_security.py`.

### Harness / App Split

The backend is split into two layers with a strict dependency direction:

- **Harness** (`packages/harness/deerflow/`): Publishable agent framework package (`deerflow-harness`). Import prefix: `deerflow.*`. Contains agent orchestration, tools, sandbox, models, MCP, skills, config — everything needed to build and run agents.
- **App** (`app/`): Unpublished application code. Import prefix: `app.*`. Contains the FastAPI Gateway API and IM channel integrations (Feishu, Slack, Telegram, DingTalk).

**Dependency rule**: App imports deerflow, but deerflow never imports app. This boundary is enforced by `tests/test_harness_boundary.py` which runs in CI.

**Import conventions**:
```python
# Harness internal
from deerflow.agents import make_lead_agent
from deerflow.models import create_chat_model

# App internal
from app.gateway.app import app
from app.channels.service import start_channel_service

# App → Harness (allowed)
from deerflow.config import get_app_config

# Harness → App (FORBIDDEN — enforced by test_harness_boundary.py)
# from app.gateway.routers.uploads import ...  # ← will fail CI
```

Package import hygiene: the `deerflow.agents` and `deerflow.subagents` package
roots expose heavyweight graph/executor entrypoints lazily. Internal modules
that only need lightweight types, config, or registries should import the
concrete submodule instead of adding eager package-root imports that pull in the
tool graph or subagent executor during state/schema imports.

### Agent System

**Lead Agent** (`packages/harness/deerflow/agents/lead_agent/agent.py`):
- Entry point: `make_lead_agent(config: RunnableConfig)` registered in `langgraph.json`
- Dynamic model selection via `create_chat_model()` with thinking/vision support
- Tools loaded via `get_available_tools()` - combines sandbox, built-in, MCP, community, and subagent tools
- System prompt generated by `apply_prompt_template()` with skills, memory, and subagent instructions

**ThreadState** (`packages/harness/deerflow/agents/thread_state.py`):
- `sp_task_contract` is a declared reducer-safe channel for caller-owned public acceptance requirements. The DCC benchmark input adapter supplies it without labels/private metadata; the existing handler allowlist preserves these requirements across delegation. Full documents remain in native uploads, outside this bounded contract.
- Extends `AgentState` with: `sandbox`, `thread_data`, `title`, `artifacts`, `todos`, `uploaded_files`, `viewed_images`, `goal`, `promoted`, `delegations`, `skill_context`, `summary_text`, plus the `sp_*` StackPlanner orchestration state.
- Uses custom reducers: `merge_artifacts` (deduplicate), `merge_viewed_images` (merge/clear), `merge_goal` (preserve the active goal across ordinary state updates unless the goal writer replaces it), `merge_promoted` (catalog-hash-scoped deferred tool promotions), `merge_delegations` (append task delegation entries, same id latest wins, terminal status never downgraded, capped to the most recent entries), and `merge_skill_context` (dedupe active-skill references by path, keep the most recently read entries; entries store a name/path/description reference, not the SKILL.md body). `summary_text` is a LastValue channel updated by summarization and projected into model requests as durable context data instead of being stored as a `messages` item.
- StackPlanner action branches use reducer-safe `sp_*` channels instead of LangGraph last-value channels. Parallel delegation results union task-memory entries, artifact history, idempotency records, and consumed-observation tombstones; summary `parent_ids` remain tombstones so a stale sibling branch cannot push compacted entries back onto the task-memory stack. Handler results retain all sibling outcomes and let any non-terminal/error action outrank a simultaneous `FINISH`; the control middleware also rejects `FINISH` beside a non-terminal sibling before LangGraph can preserve its `goto=END`.
- StackPlanner chooses direct, bounded-execution, or deliberate control profiles. Deliberate tasks can produce a normalized perception brief, one batch of decision-critical clarification questions, a minimum-node dependency-aware outline, staged execution/research, verification, and versioned human review without imposing that pipeline on simple requests. `PromptContextBuilder.workflow_status` exposes deduplicated artifact-stage counts, pinned feedback, and partial/blocked state to prevent redundant stages.
- Coder delegations use `metadata.coder_task_kind="data_processing"` for data extraction, filtering, calculations, and validation; software changes use `software_change` and retain the existing default acceptance rules. Data work requires execution evidence, but not a repository patch or software test command. Runtime stage policy must preserve the data task's validated tool allowlist: `requires_implementation=false` does not imply read-only data processing. Software inspection stages retain their read-only policy. Preserve the task kind in artifact/observation metadata and bounded recovery; do not inherit an unrelated software-change requirement. Execution-evidence pipe detection excludes quoted/escaped literals, comments, and data heredoc bodies; nested shell execution, command substitution, or ambiguous syntax retains conservative detection. Do not relax the existing masked-exit checks. Reporter language checks evaluate narrative text rather than source tables, fenced/inline code, or URLs.
- SP-to-subagent delegation uses an additive internal A2A envelope at the Central/DR2 boundary. `SPSubagentTask` sends a `delegate` message with protocol version, stage, receiver, bounded input references, child-tool allowlist, acceptance criteria, and positive integer budgets; `SPSubagentResult` returns a `task_result` with completion status, retry recommendation, observable changed files/tests, and bounded artifact metadata. `context_refs.original_query` and `latest_user_input` preserve the complete latest visible user message, including formatting and trailing output requirements; the first historical user message and task-memory bodies remain bounded. Hidden protocol feedback cannot replace the current task. Large evidence belongs in readable native file references rather than inline user messages. Progress and terminal events carry the same A2A task ID so the UI/debug trace can correlate dispatch, Skill/tool steps, and result. This is a message/context/artifact protocol adapter inspired by the original Stack-Planner A2A design; it does not expose ordinary tools to Central, and it deliberately excludes provider-private chain-of-thought.
- `SPCentralResilienceMiddleware` is installed only on the Central control-plane model. For the initial perception/planning decision it applies a bounded request timeout, one lower-token retry (both request deadlines default to 240 seconds), and at most one synthetic `sp_think` recovery per run; it emits observable timeout/fallback events and never grants ordinary tools or changes subagent policy. This addresses provider stalls without turning the outer graph watchdog into the primary recovery mechanism. Central resilience rejects unrecovered tool envelopes (including bare `name=sp_*`/`arguments` JSON) before implicit THINK/text termination. It retries once with request-local protocol feedback and the existing output budget, then uses the existing bounded THINK fallback. Invalid sibling calls cannot be hidden by another valid call. This does not bypass FINISH availability or execute text as tools; `sp/control_protocol.py` supplies the same rejection predicate to offline native-text delivery extraction.
- StackPlanner keeps large evidence out of `ThreadState`: `DelegateHandler` passes a separately bounded `mandatory_requirements.human_feedback` channel to every specialist, materializes perception/research bodies for Outline, outline/perception/evidence bodies for Researcher, and the full bounded evidence/parent-report bundle for Reporter. A revision also promotes the current run's cleaned user request (without the injected `<uploaded_files>` inventory) into Reporter's mandatory feedback. Source artifact IDs are retained across all materialized stage artifacts; report versions additionally retain parent and feedback lineage. `sp_finish` accepts `final_artifact_ref` plus `required_artifact_type` and rejects a mismatched artifact family. Repeated Reporter delegation without a revision reason is recoverable rather than silently terminating the run.
- Opt-in execution debugging travels as `context.debug_trace_enabled`. `services.start_run` marks the run metadata, `TaskMemoryMiddleware` records the exact bounded task-context block sent to CentralAgent, SP action events retain their original `ts`, and subagent `task_*` events carry `occurred_at`, role, prompt, stop reason, and aggregate usage before batch persistence. `app.gateway.debug_trace` pages and aggregates those events for `GET /api/threads/{thread_id}/runs/{run_id}/debug-trace`, pairs action/subagent start and terminal events, computes latency/offsets, and redacts credential-shaped values. It deliberately drops provider-private reasoning fields; the debug contract is observable output plus explicit action reasons and context, not hidden chain-of-thought.
- The no-Docker SWE-bench pilot uses `scripts/run_swebench_sp2.py`. It records the last observable stage/action and applies a per-instance `--no-progress-timeout` watchdog (default 180 seconds) in addition to the overall `--timeout`, so a graph that emits no further events is cancelled and reported as `no_progress_timeout` instead of consuming the full wall-clock budget. It subscribes to both graph values and custom subagent lifecycle events, so diagnostics distinguish a parent stall from a child that only reached `task_started`. The Qwen vLLM adapter must normalize both `reasoning` and `reasoning_content`; the current endpoint emits text-protocol `<tool_call>` blocks in the latter, which are recovered into LangChain tool calls without exposing the private reasoning stream. The benchmark explicitly disables CentralAgent and subagent extended thinking because the current Qwen endpoint can hang on the long tool-bound reasoning request; this is isolated to the benchmark runner, not the normal web configuration.
- `sp-reporter` loads the `stackplanner-reporting` Skill and may create a unique Markdown file with `write_file`; it remains unable to search or run shell commands. Transport-wrapper cleanup prevents nested JSON or outer Markdown fences from becoming the persisted report body. Report acceptance recognizes both backticked and bare identifier-shaped preservation lists, accepts a current action's full ID or unique opaque suffix in a created filename, and enforces explicit user-supplied percentage-point boundary adjustments instead of accepting implied table arithmetic.
- A user correction forces at most one targeted REFLECT/BACKTRACK per run before corrected work resumes; the reservation prevents a deep prior stack from being peeled in repeated batches. For REFLECT/REVISE/BACKTRACK, a unique one-character typo in a long opaque `spmem_...` target is normalized and traced as `sp.action.target_normalized`; ambiguous or larger mismatches still fail closed.
- Non-report specialist recovery is bounded to three attempts per unresolved role chain within the run. After the cap, `SPFinishAvailabilityMiddleware` removes SP control actions and requires an honest direct gap report instead of allowing a recursion-limit/token loop. Its post-model guard also converts a plain-text success claim for a still-partial requested artifact into a recovery `sp_delegate`; at the cap, it replaces the claim with a deterministic incomplete response. A complete current-run non-report deliverable is forced directly through `sp_finish`. A blocked consecutive same-role delegation is recorded as an effective `THINK` policy checkpoint, so it delays one retry without permanently deadlocking that role. `ActionRouter` normalizes a mistaken Researcher delegation for self-contained exact arithmetic or exhaustive assignment/combinatorial work to Coder and emits `sp.delegate.target_normalized`; requests that explicitly need web/source/current evidence remain Researcher work. Coder delegations default to `read_file`, `write_file`, `str_replace`, and `bash`; Central must explicitly request network tools. A narrowed allowlist retains those local tools, and reporter narrowing always retains both `read_file` and `write_file` so a safe revision retry can inspect an existing candidate before changing it. Common interpreter aliases (`python`, `python3`, `node`, shells) normalize to `bash` before validation. The coder contract forbids redirecting program stdout into a source path, requires source creation and execution as separate operations, uses canonical backtracking instead of factorial full permutations for combinatorial enumeration, and requires assertion/exact-comparison tests for supplied expected outputs instead of accepting printed examples. `DR2SubagentExecutorAdapter` downgrades a coder's `complete` claim to `partial` when an execution/test/verification task has no successful `bash` result after the latest source edit. Registered structured result files retain a bounded `finalization_preview`; `FinishHandler` uses it for the finish memory entry and visible terminal response and emits `sp.finish.summary_grounded`, so stale model prose cannot contradict an authoritative generated result.

StackPlanner execution-contract invariants:
- `metadata.task_kind` separates software changes, data processing, and inspection
  from the orchestration `stage`. Preserve explicit `requires_implementation=false`;
  verification alone must not demand a source edit. Data work retains bash/output
  tools outside the read-only perception/planning/research stages.
- Source recovery in both `ActionRouter` and `SPFinishAvailabilityMiddleware`
  requires an established software contract. Carry `task_kind`,
  `requires_implementation`, and `verification_only` into observation metadata;
  never inherit a source-write requirement from an unrelated prior delegation.
- `ToolCallBudgetMiddleware` is always installed for subagents, independently of
  loop detection. It runs last after the model and admits only the remaining
  prefix of a parallel batch, capped at 50 calls. Search middleware counts blank queries separately and reserves
  sibling provider slots before execution, capped at 8. A total-tool hard stop
  uses the existing `loop_capped` stop-reason channel. Recursion and repeated-tool
  guards may terminate earlier; they are separate constraints, not tool budgets.
- `RunToolBudgetMiddleware` admits at most `max_tool_calls_per_run` (default
  200) dispatches across the complete run. `runtime/tool_budget.py` owns the
  locked counter; Gateway, embedded client, generic task tool and SP provider
  propagate the same opaque `__run_tool_budget` object to every child. Never
  copy counts or allocate a new budget on retry. Failed tools consume a slot;
  provider HTTP retry attempts are not additional tool dispatches. A new run
  gets a distinct counter. Both graph-admission and dispatch-denial caps must
  surface an incomplete result. Use scalar serializable counters for events;
  the live budget object belongs only in runtime context, never checkpoints.
- Built-in graph budgets are 480 steps, default entrypoint recursion is 512,
  and repeated identical-call detection retains its configured thresholds.
  The independent fifty-call ceiling replaces graph-derived per-tool caps.
  Reserve frequency slot 51 only for the default threshold 50; never raise a
  custom lower frequency threshold or overwrite per-tool overrides.
  Repetition history and frequency counters are keyed by (thread_id, run_id),
  bounded by LRU, and cleared for that run after completion. Parallel runs
  sharing a thread must never share frequency counters.
- `sp_action_count` derives the canonical Central count from the unioned
  idempotency ledger, correcting parallel absolute-counter merges without
  sacrificing reducer idempotence. The action middleware normalizes the scalar
  projection and trims oversized sibling batches before dispatch.
- Summarization resolves its capacity from the main model, not its compressor.
  `models[].context_window` is harness-only metadata (excluded by the model
  factory). Fractional thresholds require known main-model capacity; absolute
  thresholds also clamp to it. Reserve output/formatting headroom and clamp
  token retention below the effective trigger. The compressor must independently
  reserve its own output and formatting space. Template defaults: trigger
  64000, retain 16000, trim-for-summary 32768. An empty/blank model response or
  unbuildable summary prompt must return None and preserve checkpoint history.
  Forward explicit null trimming limits to LangChain; omitting the argument
  restores LangChain's 4000-token default and violates the configuration.
- Background task registry IDs must be unique even when providers reuse tool-call
  IDs across runs. Scheduler closures retain their own result holder, not a
  registry lookup that can be replaced or removed. Public task progress events
  continue to use the original tool-call ID; internal IDs are only for polling.
  Usage caches use (thread_id, run_id, tool_call_id), and ordinary task delegation
  forwards the parent abort event just like SP delegation. Queued cancellation
  finalizes immediately; active waits check cancellation every 250ms. Mirror
  completed-model usage into the result holder before cancellation can finalize
  it, retain first-terminal-wins semantics, and propagate asyncio cancellation.
- Context reservations include output caps from both thinking-mode configurations
  and runtime Central output overrides. Use `utils/token_estimation.py` for
  CJK-aware, network-free history sizing and fallback budget accounting. Keep
  retention-slice estimates unscaled by usage metadata so trimming can converge;
  preserve image overhead without counting base64 payloads as prose.
- Supported A2A `budgets`: `max_tool_calls`, `max_searches`, `max_turns`,
  `timeout_seconds`, `max_tokens`, `max_input_tokens`, `max_output_tokens`.
  Tool/search/global resource ceilings can only be narrowed. Token ceilings are
  checked at model boundaries, so the final model response may exceed a ceiling.
- Verification records tool-call emission positions as well as result positions.
  A check must be emitted after the latest source-write result, so parallel
  siblings cannot establish a post-edit verification dependency. Shell parsing
  preserves newline separators, quoted expressions and here-document bodies;
  unconditional suffixes and failure-recovery OR clauses cannot certify success.
  Collection-only/version/help/listing preflights cannot satisfy test execution.
- Evidence validation consumes structured tool status and exit codes, recognizes
  executed test commands, Python syntax checks and assertions, and rejects data
  files/no-op replacements as source changes. Latest failed tests invalidate
  older successes, and common `.spec.ts`/`.test.ts` layouts are tests. A rerun supersedes the same check's
  old failure, not unrelated failures. Language acceptance excludes Markdown data
  tables, fenced/inline code and links and respects negated English requests.
- Regression coverage: `test_sp_review_regressions.py`,
  `test_tool_call_budget_middleware.py`, `test_run_tool_budget.py`,
  `test_harness_parameter_regressions.py`, and `test_web_search_budget_middleware.py`.

**Runtime Configuration** (via `config.configurable`):
- `thinking_enabled` - Enable model's extended thinking
- `non_interactive` - Trusted caller execution policy. SP removes human-question tools, persists `sp_non_interactive` per run, and guards direct ASK_HUMAN plus Perception/recovery paths. Unresolved gaps stay incomplete; later interactive runs explicitly reset the flag. Benchmark callers enable this by default.
- `model_name` - Select specific LLM model
- `is_plan_mode` - Enable TodoList middleware
- `subagent_enabled` - Enable task delegation tool
- `debug_trace_enabled` - Opt a run into enhanced execution-context capture for the Web UI trace page

### Middleware Chain

Lead-agent middlewares are assembled in strict order across three functions: the shared base in `packages/harness/deerflow/agents/middlewares/tool_error_handling_middleware.py` (`_build_runtime_middlewares`, exposed via `build_lead_runtime_middlewares`), then the lead-only middlewares appended in `packages/harness/deerflow/agents/lead_agent/agent.py` (`build_middlewares`). Items marked *(optional)* are appended only when their config/runtime condition holds, so the live chain length varies.

**Shared runtime base** (`build_lead_runtime_middlewares`; subagents reuse most of this via `build_subagent_runtime_middlewares`):

1. **InputSanitizationMiddleware** - First, so it is the outermost `wrap_model_call` wrapper; every inner middleware (including LLM retries) sees sanitized messages
2. **ToolOutputBudgetMiddleware** - Caps tool output size (per app config) before it re-enters the model context
3. **ToolResultSanitizationMiddleware** - Neutralizes framework/injection tags (e.g. `<system-reminder>`) and boundary markers in *remote-content* tool results (`web_fetch`/`web_search`/`image_search`) so attacker-controlled fetched pages cannot forge trusted framework context. Mirrors `InputSanitizationMiddleware`'s user-input guardrail for the other untrusted-content entry point; sits inner of `ToolOutputBudgetMiddleware` (neutralizes the raw output, then the budget truncates). Local tool output (bash/read_file) is left untouched. Scope is a name-based allowlist, so MCP remote-content tools registered under other names (e.g. `fetch_url`) are not yet covered — a metadata-tagging follow-up is tracked in the middleware source
4. **UploadedFileSearchGuardMiddleware** - Detects when the current task already has uploaded files and tells delegated agents to inspect local evidence before spending time on redundant web searches
5. **WebSearchBudgetMiddleware** - Enforces search policy where subagents actually execute tools: exact-query reuse, duplicate-batch suppression, at most 4 parallel searches per model turn, at most 8 completed searches per visible user turn, and a deterministic stop after 2 consecutive failures
6. **ThreadDataMiddleware** - Creates per-thread directories under the user's isolation scope (`backend/.deer-flow/users/{user_id}/threads/{thread_id}/user-data/{workspace,uploads,outputs}`); resolves `user_id` via `get_effective_user_id()` (falls back to `"default"` in no-auth mode)
7. **UploadsMiddleware** - Tracks and injects newly uploaded files into conversation (lead agent only)
8. **SandboxMiddleware** - Acquires sandbox, stores `sandbox_id` in state
9. **DanglingToolCallMiddleware** - Injects placeholder ToolMessages for AIMessage tool_calls that lack responses (e.g., user interruption), preserving raw provider tool-call payloads in `additional_kwargs["tool_calls"]`
10. **LLMErrorHandlingMiddleware** - Normalizes provider/model invocation failures into recoverable assistant-facing errors before later stages run
11. **GuardrailMiddleware** - *(optional, if `guardrails.enabled`)* Pre-tool-call authorization via pluggable `GuardrailProvider`; returns an error ToolMessage on deny. Providers: built-in `AllowlistProvider` (zero deps), OAP policy providers (e.g. `aport-agent-guardrails`), or custom. See [docs/GUARDRAILS.md](docs/GUARDRAILS.md)
12. **SandboxAuditMiddleware** - Audits sandboxed shell/file operations for security logging before tool execution
13. **ReadBeforeWriteMiddleware** - *(optional, if `read_before_write.enabled`, default on)* Outermost write gate (issue #3857): `read_file` stamps a content hash onto its ToolMessage; `write_file` (append/overwrite-existing) and `str_replace` are blocked unless the newest mark for that path matches the file's current hash. Sits outside ToolProgressMiddleware and ToolErrorHandlingMiddleware so a blocked write returns immediately without consuming a ToolProgress slot. Blocked results call `normalize_tool_result` directly to stamp `deerflow_tool_meta` (`recoverable_by_model=True`) before returning, keeping the result well-formed for any outer consumer. Marks live on messages, so summarization dropping the read result invalidates the gate automatically; writes never refresh marks, forcing a re-read between consecutive edits. Gate check + tool execution are serialized per (thread, path) so same-turn parallel writes cannot reuse one stale mark; on sandboxes whose `read_file` reports failures as `"Error: ..."` strings instead of raising (AIO/E2B), uninspectable targets fail open (creation proceeds, no mark stamped)
    Async gate acquisition polls the shared `threading.Lock` non-blockingly,
    yielding between attempts. Never queue blocking acquisitions on the default
    executor: the holder also needs that pool for file inspection, mark stamping
    and tool work, so concurrent waiters can exhaust it and deadlock the holder.
    Cancellation while waiting leaves no background lock acquisition; acquired
    gates retain `try/finally` release and the same sync/async serialization.
14. **ToolProgressMiddleware** - *(optional, if `tool_progress.enabled`)* State-machine-based stagnation guard (RFC #3177). Outer wrapper around ToolErrorHandlingMiddleware so its `wrap_tool_call` receives results already stamped with `deerflow_tool_meta`. Tracks per-(thread, tool) consecutive "no-new-info" calls across three error categories: (a) `recoverable_by_model=True` (no_results, not_found, permission, Jaccard-duplicate success): ACTIVE → WARNED (terminal — hint re-injected on each subsequent problem); (b) `recoverable_by_model=False, action≠stop` (rate_limited, transient): ACTIVE → WARNED → BLOCKED after `warn_escalation_count` more problems; (c) `recoverable_by_model=False, action=stop` (auth, config, internal): immediately BLOCKED on first occurrence. **Division of labor with LoopDetectionMiddleware:** ToolProgressMiddleware is a result-quality guard — fires after tool execution and blocks specific tools that stop producing new information; LoopDetectionMiddleware is a call-pattern guard — fires after the model responds and hard-stops the whole turn when the model repeatedly issues identical tool_calls. Both can inject HumanMessage hints in the same model call without conflict; neither reads the other's internal state.
15. **ToolErrorHandlingMiddleware** - Receives `AppConfig`, converts tool exceptions into error `ToolMessage`s so the run can continue instead of aborting, stamps every result with `deerflow_tool_meta` (status / error_type / recoverable_by_model / recommended_next_action / source) via `tool_result_meta.normalize_tool_result`, stamps structured metadata for task exception wrappers, and stamps skill-read metadata for downstream durable-context capture. Task tool result text is generated from the same status/result/error inputs as the structured metadata so callers do not hand-write a second protocol string.

**Lead-only middlewares** (`build_middlewares`, appended after the base):

16. **DynamicContextMiddleware** - Injects the current date (and optionally memory) as a `<system-reminder>` into the first HumanMessage, keeping the base system prompt fully static for prefix-cache reuse
17. **SkillActivationMiddleware** - Detects strict `/skill-name task` syntax on the latest real user message, resolves only enabled and runtime-allowed skills, injects the `SKILL.md` body as hidden current-turn context, and records a `middleware:skill_activation` audit event
18. **DurableContextMiddleware** - Captures `task` delegations into `ThreadState.delegations` (including in-progress dispatches and terminal result summaries) and loaded skill-file references (name/path/description, parsed in-memory - not the body) into `ThreadState.skill_context` before summarization can compact the paired tool-call/result messages, then projects durable context into each model request. Static authority rules are injected as a `SystemMessage`; untrusted field values (`summary_text`, delegation results, skill descriptions) are injected separately as a hidden `HumanMessage` data block so compressed history, delegated work, and which skills are active stay visible without being stored as `messages` or promoted to system-role instructions.
19. **SummarizationMiddleware** - *(optional, if enabled)* Context reduction when approaching token limits
20. **TodoListMiddleware** - *(optional, if `is_plan_mode`)* Task tracking with the `write_todos` tool
21. **TokenUsageMiddleware** - *(optional, if `token_usage.enabled`)* Records token usage metrics; subagent usage is merged back into the dispatching AIMessage by message position
22. **TitleMiddleware** - Auto-generates the thread title after the first complete exchange and normalizes structured message content before prompting the title model. If a first-turn run is interrupted before this middleware can write a title, `runtime/runs/worker.py` keeps the run in a finalizing state, persists a local fallback title from the latest checkpoint or original run input, and then syncs it to `threads_meta.display_name`. Replacement runs admitted by `multitask_strategy="interrupt"` / `"rollback"` wait for older same-thread finalization before entering the graph; the interrupted run only skips the fallback title write once a later run has started and may have advanced the checkpoint.
23. **MemoryMiddleware** - Queues conversations for async memory update (filters to user + final AI responses)
24. **ViewImageMiddleware** - *(optional, if the model supports vision)* Injects base64 image data before the LLM call
25. **DeferredToolFilterMiddleware** - *(optional, if `tool_search.enabled`)* Hides deferred (MCP) tool schemas from the bound model until `tool_search` promotes them (reads per-thread promotions from `ThreadState.promoted`, hash-scoped)
26. **SystemMessageCoalescingMiddleware** - Merges every SystemMessage into a single leading SystemMessage per request; provider-agnostic fix for strict backends (vLLM/SGLang/Qwen/Anthropic) that reject non-leading system messages. Touches the per-request payload only (checkpoint state unchanged); on midnight crossings only the latest `dynamic_context_reminder` SystemMessage survives
27. **SubagentLimitMiddleware** - *(optional, if `subagent_enabled`)* Truncates excess `task` tool calls to enforce the `MAX_CONCURRENT_SUBAGENTS` limit
28. **LoopDetectionMiddleware** - *(optional, if `loop_detection.enabled`)* Detects repeated tool-call loops; hard-stop clears both structured `tool_calls` and raw provider tool-call metadata before forcing a final text answer; stamps `loop_capped` via `consume_stop_reason` (#3875 Phase 2), symmetric to `TokenBudgetMiddleware`
    `read_file` repetition keys preserve exact inclusive line ranges, including
    omitted-end EOF semantics. Do not bucket different chunks together: reading
    successive parts of one document is progress, not an identical-call loop.
    Repeated identical ranges and independent tool-frequency/total caps remain
    enforced.
29. **TokenBudgetMiddleware** - *(optional, if `token_budget.enabled`)* Enforces per-run token limits
30. **Custom middlewares** - *(optional)* Any `custom_middlewares` passed to `build_middlewares` are injected here, before the safety/clarification tail
31. **SafetyFinishReasonMiddleware** - *(optional, if `safety_finish_reason.enabled`)* Suppresses tool execution when the provider safety-terminated the response (e.g. `finish_reason=content_filter`); registered after custom middlewares so LangChain's reverse-order `after_model` dispatch runs it first
32. **ClarificationMiddleware** - Intercepts `ask_clarification` tool calls, writes a readable `ToolMessage.content` fallback plus structured `ToolMessage.artifact.human_input` request payload, and interrupts via `Command(goto=END)` (must be last). Because this middleware can short-circuit tool execution before LangChain emits `on_tool_end`, `RunJournal` performs a root-run final reconciliation for allowlisted clarification `ToolMessage`s whose `tool_call_id` was produced by the current run, so human-input request cards remain recoverable from `run_events` after checkpoint compaction. Human Input Card replies are submitted as `hide_from_ui` `HumanMessage`s with `additional_kwargs.human_input_response`; `RunJournal` persists only allowlisted hidden response sources (currently `ask_clarification`) as `llm.human.input`, which preserves answered-card state after compaction without exposing generic internal hidden context.

### Configuration System

**Main Configuration** (`config.yaml`):

Setup: Copy `config.example.yaml` to `config.yaml` in the **project root** directory.

**Config Versioning**: `config.example.yaml` has a `config_version` field. On startup, `AppConfig.from_file()` compares user version vs example version and emits a warning if outdated. Missing `config_version` = version 0. Run `make config-upgrade` to auto-merge missing fields. When changing the config schema, bump `config_version` in `config.example.yaml`.

**Config Caching**: `get_app_config()` caches the parsed config, but automatically reloads it when the resolved config path or file content signature changes. The signature includes file metadata and a content digest, so Gateway and LangGraph reads stay aligned with `config.yaml` edits even on object-store or network mounts where mtime can remain stale.

**Config Hot-Reload Boundary**: Gateway dependencies route through `get_app_config()` on every request, so per-run fields like `models[*].max_tokens`, `summarization.*`, `title.*`, `memory.*`, `subagents.*`, `tools[*]`, and the agent system prompt pick up `config.yaml` edits on the next message. `AppConfig` is intentionally **not** cached on `app.state` — `lifespan()` keeps a local `startup_config` variable for one-shot bootstrap work and passes it to `langgraph_runtime(app, startup_config)`.

Infrastructure fields are **restart-required**. The authoritative list lives in `packages/harness/deerflow/config/reload_boundary.py::STARTUP_ONLY_FIELDS` and is mirrored by the standardised `"startup-only:"` prefix on the corresponding `Field(description=...)` in `AppConfig`, so IDE hover on those fields surfaces the reason inline (no need to context-switch into this table). Currently registered: `database`, `checkpointer`, `run_events`, `stream_bridge`, `sandbox`, `log_level`, `logging`, `channels`, `channel_connections`. Adding a new restart-required field requires updating the registry; drift is pinned by `tests/test_reload_boundary.py`.

**Persistence backend resolution**: the unified `database` section selects the
Gateway's LangGraph checkpointer, LangGraph Store, and DeerFlow SQL repositories.
The deprecated `checkpointer` section remains backward compatible and, when
present, overrides `database` for the LangGraph checkpointer and Store only;
application repositories continue to use `database`.

Configuration priority:
1. Explicit `config_path` argument
2. `DEER_FLOW_CONFIG_PATH` environment variable
3. `config.yaml` in current directory (backend/)
4. `config.yaml` in parent directory (project root - **recommended location**)

Config values starting with `$` are resolved as environment variables (e.g., `$OPENAI_API_KEY`).
`ModelConfig` also declares `use_responses_api` and `output_version` so OpenAI `/v1/responses` can be enabled explicitly while still using `langchain_openai:ChatOpenAI`.

**Extensions Configuration** (`extensions_config.json`):

MCP servers and skills are configured together in `extensions_config.json` in project root:

Docker development mounts the project directory at `/app/project` and points
`DEER_FLOW_CONFIG_PATH` / `DEER_FLOW_EXTENSIONS_CONFIG_PATH` into that directory.
Keep mutable config files behind a directory bind mount: single-file bind mounts
can become stale or inaccessible when a host editor replaces a file on save.

Configuration priority:
1. Explicit `config_path` argument
2. `DEER_FLOW_EXTENSIONS_CONFIG_PATH` environment variable
3. `extensions_config.json` in current directory (backend/)
4. `extensions_config.json` in parent directory (project root - **recommended location**)

### Gateway API (`app/gateway/`)

FastAPI application on port 8001 with health check at `GET /health`. Set `GATEWAY_ENABLE_DOCS=false` to disable `/docs`, `/redoc`, and `/openapi.json` in production (default: enabled).

CORS is same-origin by default when requests enter through nginx on port 2026. Split-origin or port-forwarded browser clients must opt in with `GATEWAY_CORS_ORIGINS` (comma-separated exact origins); Gateway `CORSMiddleware` and `CSRFMiddleware` both read that variable so browser CORS and auth-origin checks stay aligned.

**Routers**:

| Router | Endpoints |
|--------|-----------|
| **Models** (`/api/models`) | `GET /` - list models; `GET /{name}` - model details |
| **Features** (`/api/features`) | `GET /` - report config-gated feature availability (currently `agents_api.enabled`) for frontend UI gating |
| **Console** (`/api/console`) | Read-only cross-thread observability for the current user (the data layer for an operations dashboard or external monitoring): `GET /stats` - headline counters (runs/threads/agents/tokens/cost); `GET /runs` - paginated run history joined with thread titles (per-run cost); `GET /usage` - zero-filled daily token series + per-model breakdown with spend. Queries `runs`/`threads_meta` directly as a reporting layer (no new `RunStore` methods); requires a SQL database backend — returns 503 on `database.backend: memory`. Real-cost estimation reads optional `models[*].pricing` (`currency`, `input_per_million`, `output_per_million`, `input_cache_hit_per_million`; `ModelConfig` is `extra="allow"`, so no schema change) and prices each run from its `token_usage_by_model` input/output split. Pricing is **cache-aware**: `RunJournal` accumulates prompt-cache hits from `usage_metadata.input_token_details.cache_read` into a sparse `cache_read_tokens` bucket key (also threaded through `SubagentTokenCollector` → `record_external_llm_usage_records`), and cache-hit input tokens are billed at `input_cache_hit_per_million` (omitted → billed at the miss price, a conservative upper bound). Legacy rows fall back to run-level totals at `model_name`; unpriced models yield `cost: null` and cost fields are null when no pricing is configured |
| **MCP** (`/api/mcp`) | `GET /config` - get config; `PUT /config` - update config (saves to extensions_config.json) |
| **Skills** (`/api/skills`) | `GET /` - list skills; `GET /{name}` - details; `PUT /{name}` - update enabled; `POST /install` - install from .skill archive (accepts standard optional frontmatter like `version`, `author`, `compatibility`) |
| **Memory** (`/api/memory`) | `GET /` - memory data; `POST /reload` - force reload; `GET /config` - config; `GET /status` - config + data |
| **Uploads** (`/api/threads/{id}/uploads`) | `POST /` - upload files (auto-converts PDF/PPT/Excel/Word); `GET /list` - list; `DELETE /{filename}` - delete |
| **Threads** (`/api/threads/{id}`) | `DELETE /` - remove DeerFlow-managed local thread data after LangGraph thread deletion; `POST /branches` - create a new main-thread branch from a completed assistant turn checkpoint. Workspace files are not checkpointed, so the branch only best-effort copies the current workspace when branching from the **latest** turn (`workspace_clone_mode="current_thread_best_effort"`); branching from an older/historical turn skips the copy (`workspace_clone_mode="skipped_historical_turn"`) so the branch never inherits files that only exist in a later timeline; `GET /goal`, `PUT /goal`, `DELETE /goal` - read, set, and clear the active thread goal; `POST /compact` - manually summarize older active context into `summary_text` and retain the recent message window, blocked while a run is in flight; unexpected failures are logged server-side and return a generic 500 detail |
| **Artifacts** (`/api/threads/{id}/artifacts`) | `GET /{path}` - serve artifacts; active content types (`text/html`, `application/xhtml+xml`, `image/svg+xml`) are always forced as download attachments to reduce XSS risk; `?download=true` still forces download for other file types |
| **Suggestions** (`/api/suggestions`) | `GET /config` - returns global suggestions config boolean; `POST /threads/{id}/suggestions` - generate follow-up questions; rich list/block model content is normalized and inline reasoning (`<think>...</think>`, including unclosed/truncated blocks from reasoning models like MiniMax-M3) is stripped before JSON parsing |
| **Input Polish** (`/api/input-polish`) | `POST /` - rewrite a composer draft before it is sent. This is a short authenticated `runs:create` LLM request using `input_polish` config; it does not create a LangGraph run, persist a message, or modify thread state. Shares the non-graph one-shot LLM path (`deerflow.utils.oneshot_llm.run_oneshot_llm`) with the suggestions route so model build + Langfuse metadata + invoke stay in one place; validates the same stripped view of the draft it sends to the model, and preserves literal `<think>` substrings in the rewrite (`strip_think_blocks(truncate_unclosed=False)`) |
| **Thread Runs** (`/api/threads/{id}/runs`) | `POST /` - create background run; `POST /stream` - create + SSE stream; `POST /wait` - create + block; `POST /regenerate/prepare` - prepare clean input + checkpoint metadata for regenerating the latest assistant answer; `GET /` - list runs; `GET /{rid}` - run details; `POST /{rid}/cancel` - cancel; `GET /{rid}/join` - join SSE; `GET /{rid}/messages` - paginated messages `{data, has_more}`; `GET /{rid}/events` - full event stream; `GET /{rid}/workspace-changes` - workspace/output file change summary and optional diffs; `GET /../messages` - thread messages with feedback; `GET /../token-usage` - aggregate tokens |
| **Feedback** (`/api/threads/{id}/runs/{rid}/feedback`) | `PUT /` - upsert feedback; `DELETE /` - delete user feedback; `POST /` - create feedback; `GET /` - list feedback; `GET /stats` - aggregate stats; `DELETE /{fid}` - delete specific |
| **Runs** (`/api/runs`) | `POST /stream` - stateless run + SSE; `POST /wait` - stateless run + block; `GET /{rid}/messages` - paginated messages by run_id `{data, has_more}` (cursor: `after_seq`/`before_seq`); `GET /{rid}/feedback` - list feedback by run_id |
| **GitHub Webhooks** (`/api/webhooks/github`) | `POST /` - receive GitHub App / repo webhook deliveries. Verifies `X-Hub-Signature-256` against `GITHUB_WEBHOOK_SECRET`; exempt from auth + CSRF because authenticity is enforced by HMAC. The route is fail-closed: mounted only when `GITHUB_WEBHOOK_SECRET` is set, or when explicit dev opt-in `DEER_FLOW_ALLOW_UNVERIFIED_GITHUB_WEBHOOKS=1` is set. Recognized events include `ping`, `issues`, `issue_comment`, `pull_request`, `pull_request_review`, and `pull_request_review_comment`; unknown events return 200 with `handled=false`. Fan-out runtime failures return 503 so GitHub retries; permanent/non-retryable conditions such as `channels.github.enabled: false`, unknown events, malformed payloads, or unavailable channel service return 200 with a skipped/handled response. |
| **GitHub Event-Driven Agents** | Custom agents can declare a `github:` block in their `config.yaml` to bind to repos and event triggers. Webhook fan-out publishes one `InboundMessage` per matching binding to the channel bus; `GitHubChannel` routes those messages through `ChannelManager`. The response `dispatch` summarizes matched/fired/skipped agents. |

**Workspace change review**: `packages/harness/deerflow/workspace_changes/`
captures a pre-run and post-run snapshot of the thread-owned `workspace` and
`outputs` directories. `runtime/runs/worker.py` performs the filesystem scan via
`asyncio.to_thread` and writes a `workspace_changes` event with category
`workspace` when changes exist. Uploads are intentionally excluded. Text diffs
are size-limited; binary, large, and sensitive-looking paths are persisted as
metadata only.

**RunManager / RunStore contract**:
- `RunManager.get()` is async; direct callers must `await` it.
- When a persistent `RunStore` is configured, `get()` and `list_by_thread()` hydrate historical runs from the store. In-memory records win for the same `run_id` so task, abort, and stream-control state stays attached to active local runs.
- `cancel()` and `create_or_reject(..., multitask_strategy="interrupt"|"rollback")` persist interrupted status through `RunStore.update_status()`, matching normal `set_status()` transitions.
- Store-only hydrated runs are readable history. If the current worker has no in-memory task/control state for that run, cancellation APIs can return 409 because this worker cannot stop the task.
- `POST /wait` (both thread-scoped and `/api/runs/wait`) drains the stream bridge via `wait_for_run_completion()` instead of bare `await record.task`, so it honours the run's `on_disconnect` setting and cancels the background run on real client disconnect rather than returning a stale checkpoint (issue #3265).
- Redis `StreamBridge` keys use a rolling retained-buffer TTL (`stream_bridge.stream_ttl_seconds`, refreshed on `publish()` / `publish_end()`) as a leak safety net, not as a run timeout. Startup orphan recovery publishes `END_SENTINEL` and schedules stream cleanup for recovered runs; do not broaden this into a shared-database multi-pod reaper without adding worker ownership/liveness first.
- Thread-scoped run creation accepts `checkpoint` / `checkpoint_id`; Gateway validates the checkpoint belongs to the request thread before writing `checkpoint_id` / `checkpoint_ns` into `config.configurable` for LangGraph branching.
- Thread-scoped Gateway runs evaluate an active `ThreadState.goal` after the visible turn completes. `runtime/goal.py` asks a non-thinking evaluator model to judge only visible conversation evidence and return a typed blocker; the evaluator model is created once per run and reused across hidden continuation checks. Satisfied goals are cleared; every non-satisfied evaluation — continuable or stand-down — is persisted with `last_evaluation` (the blocker, reason, and evidence summary; outcomes that stop the loop additionally record a `stand_down_reason` for observability), but only `goal_not_met_yet` evaluations are streamed as hidden `HumanMessage` continuations, and only when a durable assistant end-of-turn checkpoint exists, the run has not been aborted, the thread did not change during evaluation, and the no-progress breaker has not fired. The continuation cap is 8 — a hard maximum in the `0`–`8` range; callers requesting more are clamped (`set_goal`/TUI) or rejected with 422 (`PUT /goal`). The no-progress breaker keys on the latest visible assistant evidence (not the evaluator's free-text reason, which an LLM rewords every turn), so two consecutive continuations that add no new visible assistant output stop the loop after 2 attempts. Model-response cleanup helpers such as think-block stripping and code-fence stripping live in `deerflow.utils.llm_text` so `runtime/goal.py` and Gateway suggestion parsing share the same JSON-prep behavior.

Proxied through nginx: `/api/langgraph/*` → Gateway LangGraph-compatible runtime, all other `/api/*` → Gateway REST APIs.

### Sandbox System (`packages/harness/deerflow/sandbox/`)

**Interface**: Abstract `Sandbox` with `execute_command(command, env=None)`, `read_file`, `write_file`, `list_dir`. The optional `env` injects per-call environment variables (request-scoped secrets — see Request-Scoped Secrets below); `LocalSandbox` merges it via `subprocess.run(env=...)` and `AioSandbox` routes env-bearing commands through the `bash.exec(env=...)` API on a fresh session.
**Provider Pattern**: `SandboxProvider` with `acquire`, `acquire_async`, `get`, `release` lifecycle. Async agent/tool paths call async sandbox lifecycle hooks so Docker sandbox creation, discovery, cross-process locking, readiness polling, and release stay off the event loop.

SP researcher continuation merging must retain full successful-pass artifact bodies; apply the 24K context budget only when building continuation prompts, and keep Central summaries/previews bounded. Never use the prompt budget to slice persisted tables. The host-bash scan recognizes HTML closing/self-closing regex syntax in supported Python calls and single `sed -n` print ranges (regex, numeric, or end-of-file endpoint). File operands, arbitrary sed commands, and Python file path literals remain subject to the existing path checks.
**Environment policy** (`sandbox/env_policy.py`): `execute_command` no longer inherits the full `os.environ`. `build_sandbox_env()` scrubs secret-looking names (`*KEY*`/`*SECRET*`/`*TOKEN*`/`*PASSWORD*`/`*CREDENTIAL*`) from the inherited environment before layering injected request secrets on top, so platform credentials (e.g. `OPENAI_API_KEY`) never leak into skill subprocesses. Benign vars (`PATH`, `HOME`, `LANG`, `VIRTUAL_ENV`, ...) are preserved.
**Implementations**:
- `LocalSandboxProvider` - Local filesystem execution. `acquire(thread_id)` returns a per-thread `LocalSandbox` (id `local:{thread_id}`) whose `path_mappings` resolve `/mnt/user-data/{workspace,uploads,outputs}` and `/mnt/acp-workspace` to that thread's host directories, so the public `Sandbox` API honours the `/mnt/user-data` contract uniformly with AIO. `acquire()` / `acquire(None)` keeps the legacy generic singleton (id `local`) for callers without a thread context. Per-thread sandboxes are held in an LRU cache (default 256 entries) guarded by a `threading.Lock`. Legacy global-custom mounts are gated by the same user-scoped skill discovery rule used for prompt/list visibility; providers must not infer visibility from raw directory presence alone.
- `AioSandboxProvider` (`packages/harness/deerflow/community/`) - Docker-based isolation. Active-cache and warm-pool entries are checked with the backend during acquire/reuse; definitively dead containers are dropped from all in-process maps so the thread can discover or create a fresh sandbox instead of reusing a stale client. Backend health-check failures are treated as unknown, not dead; local discovery likewise treats an unverifiable container as not adoptable and falls through to create rather than failing acquire. `get()` remains an in-memory lookup for event-loop-safe tool paths. Legacy global-custom mounts follow the same shared visibility helper as local and remote providers.
- `BoxliteProvider` (`packages/harness/deerflow/community/boxlite/`) - BoxLite micro-VM isolation. The `boxlite` runtime is optional (`deerflow-harness[boxlite]`) and lazy-imported only when this provider is selected. The provider owns one private asyncio event loop on a daemon thread because BoxLite handles are loop-affine; sync `Sandbox` calls marshal onto that loop with `run_coroutine_threadsafe`.
  Boxes are named deterministically from `user_id:thread_id`, released into an in-process warm pool after each agent turn, and reclaimed only by the same user/thread. Warm-pool health checks use a short explicit timeout and forward that timeout through both BoxLite `exec(timeout=...)` and the private-loop `.result(timeout)` bridge so a hung VM cannot pin the per-thread acquire lock indefinitely.
  `sandbox.replicas` caps active + warm VMs per gateway process; if capacity is exhausted, only warm-pool VMs are evicted. `sandbox.idle_timeout` stops idle warm VMs after the configured seconds. `reset()` is intentionally a lightweight registry clear for `reset_sandbox_provider()` and does not close boxes, stop the idle reaper, or close the private loop; full teardown remains `shutdown()`.


**Shared warm-pool lifecycle:** community sandbox providers that keep released sandboxes alive for fast reuse share `deerflow.community.warm_pool_lifecycle.WarmPoolLifecycleMixin`. The mixin owns the common `DEFAULT_IDLE_TIMEOUT=600`, `IDLE_CHECK_INTERVAL=60`, `DEFAULT_REPLICAS=3`, idle-checker loop, warm-pool expiry, oldest-warm eviction, replica counting, and soft-cap logging. Providers remain responsible for their own active registries, creation/discovery, health checks, and destroy hook (`_destroy_warm_entry`): AIO destroys `SandboxInfo` through its backend; Boxlite closes loop-affine `BoxliteBox` handles. AIO keeps active-idle cleanup outside the mixin and delegates only warm-pool expiry to the shared helper.

**Virtual Path System**:
- Agent sees: `/mnt/user-data/{workspace,uploads,outputs}`, `/mnt/skills`
- Physical: `backend/.deer-flow/users/{user_id}/threads/{thread_id}/user-data/...`, `deer-flow/skills/`
- Translation: `LocalSandboxProvider` builds per-thread `PathMapping`s for the user-data prefixes at acquire time; `tools.py` keeps `replace_virtual_path()` / `replace_virtual_paths_in_command()` as a defense-in-depth layer (and for path validation). AIO has the directories volume-mounted at the same virtual paths inside its container, so both implementations accept `/mnt/user-data/...` natively.
- Detection: `is_local_sandbox()` accepts both `sandbox_id == "local"` (legacy / no-thread) and `sandbox_id.startswith("local:")` (per-thread)

**Sandbox Tools** (in `packages/harness/deerflow/sandbox/tools.py`):
- `bash` - Execute commands with path translation and error handling. For `LocalSandbox` (host bash), POSIX output is captured through bounded pipe-drain threads and stdin is `/dev/null`, so a backgrounded long-lived server (`server &`) returns immediately instead of blocking the turn on an inherited pipe, while unredirected background output is drained without growing anonymous temp files. Commands that read stdin get immediate EOF. The command runs in its own process group with a wall-clock timeout (`sandbox.bash_command_timeout`, default 120s); on timeout the whole group is killed. At the tool boundary, an unquoted background operator is rejected for calculations, scripts, tests, and verification, preventing finite work from escaping timeout/exit-code observation and leaving orphan processes; only an explicit long-lived server may run in the background. The parser does not misclassify `&&`, `2>&1`, `&>`, escaped ampersands, or ampersands inside quotes. See `LocalSandbox.execute_command` / `_run_posix_command`, `_background_execution_error`, and `bash_tool`'s docstring.
- `ls` - Directory listing (tree format, max 2 levels)
- `read_file` - Read file contents with optional line range
- `write_file` - Write/append to files, creates directories; overwrites by default and exposes the `append` argument in the model-facing schema for end-of-file writes; subject to the read-before-write gate when `read_before_write.enabled` (see Middleware Chain)
- `str_replace` - Substring replacement (single or all occurrences); same-path serialization is scoped to `(sandbox.id, path)` so isolated sandboxes do not contend on identical virtual paths inside one process; subject to the read-before-write gate when `read_before_write.enabled` (see Middleware Chain)

### Subagent System (`packages/harness/deerflow/subagents/`)

The task tool uses the executor's existing `step_observer` to record monotonic
capture times separately from parent-poll delivery timestamps. The additive
`message_observed_at` event field measures capture spans, including scheduling;
it does not measure exact tool execution time. Keep actual timing records private.

**Built-in Agents**: `general-purpose` (all tools except `task`) and `bash` (command specialist)
**Execution**: Dual thread pool - `_scheduler_pool` (3 workers) + `_execution_pool` (3 workers)
**Concurrency**: `MAX_CONCURRENT_SUBAGENTS = 3` enforced by `SubagentLimitMiddleware` (truncates excess tool calls in `after_model`); default subagent timeout `subagents.timeout_seconds=1800` (30 min) and built-in `general-purpose` `max_turns=150` (raised from 100/15-min so deep-research subtasks stop hitting `GraphRecursionError` out of the box)
**Flow**: `task()` tool → `SubagentExecutor` → background thread → poll 5s → SSE events → result
**Events**: `task_started`, `task_running`, `task_completed`/`task_failed`/`task_timed_out`
**Guardrail caps & `stop_reason` (#3875 Phase 2)**: three independent axes can end a subagent run early, and all now surface *why* through one additive field rather than a new status enum. **Turn axis**: `recursion_limit` on the subagent `run_config` equals `max_turns`, so exhausting the turn budget raises `GraphRecursionError` from `agent.astream`; `executor.py::_aexecute` catches it specifically (before the generic `except Exception`). **Token axis**: `TokenBudgetMiddleware` is attached per-agent via `build_subagent_runtime_middlewares` from `subagents.token_budget` (default 2,000,000 tokens, warn at 0.7, hard-stop at 1.0 — a backstop against a subagent that burns tokens on trivial work). It does *not* raise: at the hard-stop threshold it strips the in-flight turn's tool calls, forces `finish_reason="stop"`, and lets the run complete naturally with a final answer. **Loop axis**: `LoopDetectionMiddleware` (attached at the same point) catches repeated identical tool-call sets — or one tool *type* called many times with varying args — and its hard-stop likewise strips `tool_calls` and forces a final answer without raising, recording `loop_capped`. Each guard exposes its cap on a per-`run_id` `consume_stop_reason(run_id)` accessor; `_aexecute` collects **every** middleware with that method (duck-typed via `hasattr`, so the executor has no import coupling to the guard classes) and surfaces the first non-`None` reason — adding a future guard needs no executor change. **Surfacing**: whichever axis fired, `_aexecute` stamps a normal status plus an additive reason — `completed` + `stop_reason=token_capped|turn_capped|loop_capped` when a usable final answer (or partial recovered from the last streamed chunk via `_extract_final_result` → `utils/messages.py::message_content_to_text`, returning a `"No response Generated"` sentinel when no text survived) was produced; `failed` + `stop_reason=turn_capped` when nothing usable survived. `SubagentResult.stop_reason` flows through `task_tool.py::_task_result_command` → `format_subagent_result_message` (renders `Task Succeeded (capped: ...)` / `Task failed (capped: ...)`) and `make_subagent_additional_kwargs`, which stamps the additive `subagent_stop_reason` key alongside the normal `subagent_status`. **Why additive, not an enum**: a new status value would break v1 consumers; an optional field is ignored by older frontends and ledger readers, so the cross-language contract (`contracts/subagent_status_contract.json` v2 + `subagents/status_contract.py` + `frontend/.../subtask-result.ts`, pinned by `test_status_values_match_contract` / `test_stop_reason_values_match_contract`) stays backward-compatible. The durable delegation ledger captures `stop_reason` onto the entry and renders model-facing guidance ("hit a guardrail cap with a partial result; reuse it, retry tighter, or raise the per-agent budget (`max_turns` / `token_budget`)") so the lead reuses a capped completion knowingly instead of mistaking it for a clean one. (Phase 1 shipped this surfacing as a `MAX_TURNS_REACHED` status enum in #3949; Phase 2 replaced that enum with the additive `stop_reason` field per the agreed design — the `max_turns_reached` status value and `SubagentStatus.MAX_TURNS_REACHED` are gone.)
**Step capture & persistence (#3779)**: `executor.py` captures both assistant turns (`AIMessage`) **and** tool outputs (`ToolMessage`) via `subagents/step_events.py::capture_new_step_messages`, which walks the *newly-appended tail* of each `stream_mode="values"` chunk (not just `messages[-1]`) so a multi-tool-call turn — where LangGraph's `ToolNode` appends several `ToolMessage`s in one super-step — keeps every tool output instead of dropping all but the last. `runtime/runs/worker.py::_SubagentEventBuffer` additionally persists these `task_*` custom events to the `RunEventStore` as `subagent.start`/`subagent.step`/`subagent.end` (`category="subagent"`, `task_id` in `metadata`). It **batches** writes via `put_batch` (flushing on a terminal `subagent.end`, at `FLUSH_THRESHOLD` events, and in the worker's `finally`) rather than one `put()` per step, since `put()` is a documented low-frequency path (per-thread advisory lock per call) and a deep subagent (`max_turns=150`) emits hundreds of steps on the hot stream loop. `build_subagent_step` caps both the per-step `text` and each tool call's serialized `args` at `SUBAGENT_STEP_MAX_CHARS` (flagged `truncated` / `args_truncated`) so a large `write_file`/`bash` payload can't produce an unbounded row. The dedicated category keeps them out of `list_messages` (the thread feed) while `list_events` returns them for the frontend's fetch-on-expand backfill. `list_events` accepts `task_id` (filters on `metadata["task_id"]` — SQL-side in `DbRunEventStore` via `event_metadata["task_id"].as_string()`, in-memory in the JSONL/memory stores) plus an `after_seq` forward cursor, so the card pages through one subagent's steps without the run-wide `limit` truncating the tail (no schema migration: the filter rides the existing run-scoped index). `step_events.py` is a pure, unit-tested layer (`build_subagent_step` / `subagent_run_event`).
**Deferred MCP tools** (if `tool_search.enabled`): `SubagentExecutor._build_initial_state` assembles deferral after policy filtering via the shared `assemble_deferred_tools` (fail-closed), appends the `tool_search` tool, injects the `<available-deferred-tools>` section into the subagent's `SystemMessage`, and threads the setup to `_create_agent`, which attaches `DeferredToolFilterMiddleware` through `build_subagent_runtime_middlewares(deferred_setup=...)`. Subagents thus withhold full MCP schemas until promotion, same as the lead agent; each task run gets a fresh `ThreadState` so promotion is isolated per run
**Specialist context compaction**: When `summarization.enabled=true`, the subagent chain uses the same context-window-aware compressor as the lead, reserves `max_tokens_per_step` output capacity, and reinjects compressed evidence through `DurableContextMiddleware`. Initial SystemMessages stay verbatim because subagents store their control contract in state instead of `system_prompt`. Failed/blank summaries preserve the original history.
**Checkpointer isolation**: Subagent graphs are compiled with `checkpointer=False` to avoid inheriting the parent run's checkpointer, since subagents are one-shot and never resume.

### Tool System (`packages/harness/deerflow/tools/`)

`get_available_tools(groups, include_mcp, model_name, subagent_enabled)` assembles:
1. **Config-defined tools** - Resolved from `config.yaml` via `resolve_variable()`
2. **MCP tools** - From enabled MCP servers (lazy initialized, cached with mtime invalidation)
3. **Built-in tools**:
   - `present_files` - Make output files visible to user (only `/mnt/user-data/outputs`)
   - `ask_clarification` - Request clarification (intercepted by ClarificationMiddleware, which preserves text fallback and adds `artifact.human_input` for Web UI Human Input Cards)
   - `view_image` - Read image as base64 (added only if model supports vision)
   - `setup_agent` - Bootstrap-only: persist a brand-new custom agent's `SOUL.md` and `config.yaml`. Bound only when `is_bootstrap=True`.
   - `update_agent` - Custom-agent-only: persist self-updates to the current agent's `SOUL.md` / `config.yaml` from inside a normal chat (partial update + atomic write). Bound when `agent_name` is set and `is_bootstrap=False`.
4. **Subagent tool** (if enabled):
   - `task` - Delegate to subagent (description, prompt, subagent_type)

Scheduled-task runtime note:
- Scheduled background runs set `context.non_interactive=true` and therefore exclude `ask_clarification` from the lead-agent tool list. This keeps scheduler-triggered runs from stalling on human confirmation mid-execution. `non_interactive` is an internal-only context key: it is merged from `body.context` only when the request authenticated as the process-internal user (the scheduler path), never from arbitrary HTTP/IM clients.

**Community tools** (`packages/harness/deerflow/community/`): optional integrations, each in its own subpackage and wired through `config.yaml`. Documented examples:
- `tavily/` - Web search (5 results default) and web fetch (4KB limit)
- `jina_ai/` - Web fetch via Jina reader API with readability extraction
- `firecrawl/` - Web scraping via Firecrawl API
- `image_search/` - Image search via DuckDuckGo
- `aio_sandbox/` - Docker-based isolation (`AioSandboxProvider`)

Additional providers also live here (`boxlite`, `brave`, `browserless`, `crawl4ai`, `ddg_search`, `e2b_sandbox`, `exa`, `fastcrw`, `groundroute`, `infoquest`, `searxng`, `serper`); see each subpackage for specifics.

**ACP agent tools**:
- `invoke_acp_agent` - Invokes external ACP-compatible agents from `config.yaml`
- ACP launchers must be real ACP adapters. The standard `codex` CLI is not ACP-compatible by itself; configure a wrapper such as `npx -y @zed-industries/codex-acp` or an installed `codex-acp` binary
- Missing ACP executables now return an actionable error message instead of a raw `[Errno 2]`
- Each ACP agent uses a per-thread workspace at `{base_dir}/users/{user_id}/threads/{thread_id}/acp-workspace/`. The workspace is accessible to the lead agent via the virtual path `/mnt/acp-workspace/` (read-only). In docker sandbox mode, the directory is volume-mounted into the container at `/mnt/acp-workspace` (read-only); in local sandbox mode, path translation is handled by `tools.py`

### MCP System (`packages/harness/deerflow/mcp/`)

- Uses `langchain-mcp-adapters` `MultiServerMCPClient` for multi-server management
- **Lazy initialization**: Tools loaded on first use via `get_cached_mcp_tools()`
- **Cache invalidation**: Detects config file changes via mtime comparison
- **Transports**: stdio (command-based), SSE, HTTP
- **OAuth (HTTP/SSE)**: Supports token endpoint flows (`client_credentials`, `refresh_token`) with automatic token refresh + Authorization header injection
- **Stdio file outputs**: Persistent stdio sessions are scoped by `user_id:thread_id`. For stdio transports only, DeerFlow pins the subprocess default `cwd` to the thread workspace and `TMPDIR`/`TMP`/`TEMP` to `workspace/.mcp/tmp/`, unless the operator explicitly configured `cwd` or temp env values. SSE/HTTP transports skip this filesystem prep entirely.
- **Stdio path translation**: MCP-returned local file references are not copied. If a `ResourceLink` or conservative free-text path resolves to an existing file inside the thread's mounted user-data tree, it is translated deterministically to `/mnt/user-data/...`; paths outside that tree remain unchanged.
- **Runtime updates**: Gateway API saves to extensions_config.json; the Gateway-embedded runtime detects changes via mtime

### Skills System (`packages/harness/deerflow/skills/`)

- **Location**: `deer-flow/skills/{public,custom}/`
- **Format**: Directory with `SKILL.md` (YAML frontmatter: name, description, license, allowed-tools, required-secrets)
- **Loading**: `load_skills()` recursively scans `skills/{public,custom}` for `SKILL.md`, parses metadata, and reads enabled state from extensions_config.json
- **Injection (legacy / default)**: Enabled skills are listed in the agent system prompt with full metadata and container paths (`<available_skills>` block). Controlled by `skills.deferred_discovery: false` (default).
- **Deferred discovery** (`skills.deferred_discovery: true`): Skills are listed by name only in a compact `<skill_index>` block, keeping the system prompt prefix-cache friendly. The agent calls the `describe_skill` tool at runtime to fetch full metadata for skills it wants to use, then loads the SKILL.md via `read_file`. Two new modules support this path:
  - `skills/catalog.py` — `SkillCatalog` (immutable, searchable; query forms: `select:a,b`, `+prefix`, free-text regex); `select:` returns all requested skills without a result cap; other modes cap at `MAX_RESULTS=5`.
  - `skills/describe.py` — `build_describe_skill_tool(catalog)` builds the `describe_skill` tool as a closure; `build_skill_search_setup(skills, enabled, ...)` produces a `SkillSearchSetup(describe_skill_tool, skill_names)` that is wired into both the LangGraph agent factory (`agent.py`) and the embedded client (`client.py`).
- **Slash activation**: `/skill-name task` loads that enabled skill's `SKILL.md` for the current model call only. The resolver rejects leading whitespace, missing separators, reserved channel commands (`/new`, `/help`, `/bootstrap`, `/status`, `/models`, `/memory`, `/goal`), disabled skills, and skills outside a custom agent's whitelist.
- **Installation**: `POST /api/skills/install` extracts .skill ZIP archive to custom/ directory
- **SkillScan**: `packages/harness/deerflow/skills/skillscan/` is the native deterministic scanner for `.skill` archives and agent-managed skill writes. It runs offline before the LLM scanner, emits structured findings (`rule_id`, `severity`, `file`, `line`, `message`, `remediation`, redacted `evidence` — category/analyzer are encoded in the `rule_id` prefix), blocks `CRITICAL`, and passes warning findings into `scan_skill_content()`. `scan_archive_preflight()` / `scan_skill_dir()` are pure sync functions (dispatch off the event loop); `enforce_static_scan()` applies the blocking policy and the `skill_scan.enabled` kill switch. Do not add Semgrep/OpenGrep or YAML rule-engine dependencies to the core path; Phase 1 rule specs live in Python constants next to their analyzers in `skillscan/orchestrator.py`.

#### Request-Scoped Secrets (`required-secrets`)

Lets a caller pass per-request, short-lived end-user credentials (e.g. an ERP token) to a skill's sandbox scripts without the value entering the prompt, tool arguments, the executed command string, or traces (issue #3861).

- **Declare**: a skill lists the secrets it needs in `SKILL.md` frontmatter — `required-secrets:` as a string list or `{name, optional}` mappings. `name` is both the lookup key and the env var name exposed to scripts. Parsed by `skills/parser.py::parse_required_secrets` into `Skill.required_secrets` (`SecretRequirement`); malformed entries are dropped with a warning.
- **Carry**: the caller sends values out-of-band in the run request's `context.secrets` mapping (never a message). `runtime/secret_context.py` owns the contract (`SECRETS_CONTEXT_KEY`, `extract_request_secrets`). The existing `context` passthrough carries it to `runtime.context` without mirroring into `configurable`. `build_run_config` still sets `configurable.thread_id` on the context path — the checkpointer requires it.
- **Bind (point A+)**: `SkillActivationMiddleware._resolve_secret_bindings` recomputes the injection set (`runtime.context[__active_skill_secrets]`) on every model call from two unioned sources, then REPLACES the key. (1) *Slash*: the run's most recent `/skill` activation, persisted as a source on the run context (only the activated skill's **canonical container path**, never its declared secrets) so the whole tool loop after the activation call keeps the binding; a new activation replaces it. Slash reads the genuine user text via `get_original_user_content_text`; `InputSanitizationMiddleware` preserves it (`ORIGINAL_USER_CONTENT_KEY`), so activation fires even after sanitization. (2) *In-context* (autonomous invocation): skills the model actually loaded in this thread — `ThreadState.skill_context` entries. **Both sources resolve the live registry skill by normalized container path on every call** (`_resolve_registry_skill`) and bind only that skill's own declared secrets — enabled + allowlist checked for both; the `secrets-autonomous: false` opt-out (malformed values fail closed to `false`) additionally gates the in-context path but exempts explicit slash. Resolving by registry — not by trusting the source's stored data — is what makes a caller-forged `__slash_skill_secret_source` harmless (`runtime.context` is caller-mergeable; the gateway also strips caller `__`-keys in `build_run_config`), #3938. Authorization is three-gated regardless of activation style: skill **enabled** by the operator × values **supplied per-request** by the caller (`context.secrets`) × names **declared** in frontmatter (∩ semantics). Because the set is recomputed per call, a skill evicted from `skill_context` (capacity) or a caller that stops supplying a value loses injection on the next call. The injected value always comes from the caller's request, never the host environment (scrubbed first — see below), so a declared name that also exists in the host env is safe: the caller's value wins and the host value is dropped (the #3861 per-user-key-overrides-shared-key case). Missing required secrets are logged once per binding change, not injected; binding changes are recorded as a `middleware:skill_secrets` journal event (skill and secret names only, never values).
- **Inject**: `bash_tool` reads the injection set and passes it as `execute_command(env=...)`. Scope is the activation turn/run only — a run without `/skill` activation injects nothing.
- **AIO image requirement**: on `AioSandbox` the env path uses the `bash.exec` API (`POST /v1/bash/exec`), which upstream all-in-one-sandbox only ships since `1.9.3` — older images (including a `latest` tag frozen on the `1.0.0.x` line) 404 the whole `/v1/bash/*` namespace. `AioSandbox` detects the 404, remembers the capability gap on the instance, and fails fast with an actionable upgrade error instead of letting the model retry raw 404s; there is deliberately **no** fallback through the legacy shell path because none keeps the secret values out of the command string (#3921). Regression tests: `tests/test_aio_sandbox.py::TestBashExecUnsupportedFailFast`.
- **Inherited-env scrub**: `execute_command` no longer leaks the Gateway's `os.environ` to skill subprocesses — `env_policy.build_sandbox_env` drops secret-looking names (`*KEY*`/`*SECRET*`/`*TOKEN*`/`*PASSWORD*`/`*CREDENTIAL*`/`*DSN*` + a connection-string denylist like `DATABASE_URL`/`REDIS_URL`/`GH_PAT`) so platform credentials never reach a skill; a skill that needs one must declare it.
- **Leak surfaces sealed** (verified by a real-gateway e2e run — secret reaches the sandbox but none of these): prompt (value never in a message), trace (`tracing/metadata.py` never copies `context`), checkpoint (secrets live on `runtime.context`, not graph state), audit (journal records names only), stdout (`tools.py::mask_secret_values` redacts injected values from bash output), and **run-record persistence + run API** (`services.py::start_run` stores `redact_config_secrets(body.config)` so `runs.kwargs_json` and `RunResponse.kwargs` never carry the secret).
- **Scope / non-goals**: no persistence/vaulting — values are request-scoped and never stored server-side, so long-lived use means the caller re-supplies `context.secrets` on each request while the skill stays in `skill_context`; subagents do not inherit the injection set; the MCP per-user-credential gap (#3322) is a sibling, not covered here. Tests: `tests/test_skill_request_scoped_secrets.py`.

### Model Factory (`packages/harness/deerflow/models/factory.py`)

- `create_chat_model(name, thinking_enabled)` instantiates LLM from config via reflection
- Supports `thinking_enabled` flag with per-model `when_thinking_enabled` overrides
- Supports vLLM-style thinking toggles via `when_thinking_enabled.extra_body.chat_template_kwargs.enable_thinking` for Qwen reasoning models, while normalizing legacy `thinking` configs for backward compatibility
- Supports `supports_vision` flag for image understanding models
- Config values starting with `$` resolved as environment variables
- Missing provider modules surface actionable install hints from reflection resolvers (for example `uv add langchain-google-genai`)

### vLLM Provider (`packages/harness/deerflow/models/vllm_provider.py`)

- `VllmChatModel` subclasses `langchain_openai:ChatOpenAI` for vLLM 0.19.0 OpenAI-compatible endpoints
- Preserves vLLM's non-standard assistant `reasoning` field on full responses, streaming deltas, and follow-up tool-call turns
- Recovers Qwen chat-template `<tool_call>{...}</tool_call>` blocks from content or reasoning into LangChain tool calls when the server lacks a compatible auto-tool parser. Tool-enabled streaming uses one bounded non-streaming provider request and returns a normal `AIMessageChunk`, while calls without tools keep native streaming.
- Designed for configs that enable thinking through `extra_body.chat_template_kwargs.enable_thinking` on vLLM 0.19.0 Qwen reasoning models, while accepting the older `thinking` alias
- `scripts/evaluate_sp_qwen_actions.py --async-mode` runs five live CentralAgent policy scenarios through the same async streaming shape used by Gateway; use `--thinking` and optional repeated `--scenario NAME` filters for focused compatibility checks.

### IM Channels System (`app/channels/`)

Bridges external messaging platforms (Feishu, Slack, Telegram, Discord, DingTalk, GitHub) to the DeerFlow agent via Gateway's LangGraph-compatible API.

**Architecture**: Channels communicate with Gateway through the `langgraph-sdk` HTTP client (same as the frontend), ensuring threads are created and managed server-side. The internal SDK client injects process-local internal auth plus a matching CSRF cookie/header pair so Gateway accepts state-changing thread/run requests from channel workers without relying on browser session cookies.

**Components**:
- `message_bus.py` - Async pub/sub hub (`InboundMessage` → queue → dispatcher; `OutboundMessage` → callbacks → channels)
- `store.py` - JSON-file persistence mapping `channel_name:chat_id[:topic_id]` → `thread_id` (keys are `channel:chat` for root conversations and `channel:chat:topic` for threaded conversations)
- `manager.py` - Core dispatcher: creates threads via `client.threads.create()`, routes commands including `/goal` (setting a goal persists it through Gateway and then routes the objective as a chat turn), keeps Slack/Discord on `client.runs.wait()`, uses `client.runs.stream(["messages-tuple", "values"])` for Feishu/Telegram incremental outbound updates, and switches to `client.runs.create()` (fire-and-forget, returns once the run is `pending`) for channels whose `ChannelRunPolicy.fire_and_forget=True` so long autonomous runs do not hit the SDK default 300s `httpx.ReadTimeout`
- `base.py` - Abstract `Channel` base class (start/stop/send lifecycle)
- `service.py` - Manages lifecycle of all configured channels from `config.yaml`
- `slack.py` / `feishu.py` / `telegram.py` / `discord.py` / `dingtalk.py` - Platform-specific implementations (`feishu.py` tracks the running card `message_id` in memory and patches the same card in place; `telegram.py` registers the "Working on it..." placeholder as the stream target and edits it in place via `editMessageText`; `dingtalk.py` optionally uses AI Card streaming for in-place updates when `card_template_id` is configured)
- `github.py` - Webhook-driven GitHub channel. Inbound messages come from `POST /api/webhooks/github`; outbound is log-only because GitHub agents post explicitly with `gh` from their sandbox when they choose to comment or create a PR
- `app/gateway/routers/channel_connections.py` - Browser-facing user connection and disconnect APIs
- `deerflow.persistence.channel_connections` - SQL-backed user-owned connection, optional credential, connect state, and conversation store

**Message Flow**:
1. External platform -> Channel impl -> `MessageBus.publish_inbound()`
   - For GitHub, the webhook router verifies the delivery then calls `fanout_event(bus, ...)`; matching agent bindings publish one `InboundMessage` each instead of a long-polling channel worker.
2. `ChannelManager._dispatch_loop()` consumes from queue
3. For user-owned channel connections, incoming messages carry `connection_id`, `owner_user_id`, and `workspace_id`; `owner_user_id` becomes the DeerFlow run `user_id`, while the raw platform user id remains `channel_user_id`. The Gateway forwards `channel_user_id` from `body.context` into the runtime context only (never `configurable`, which is checkpointed), and `bash_tool` exposes it to sandbox commands as the fixed env var `DEERFLOW_CHANNEL_USER_ID` — via a shell-quoted command-string prefix, NOT the `execute_command(env=...)` channel, which is reserved for request-scoped secrets and would switch `AioSandbox` onto the `bash.exec` path (image >= 1.9.3, fresh session per call). Per-call injection keeps group-chat identity correct (one thread/sandbox, many senders) **without depending on the AIO shell's session semantics**: every IM-channel command carries an explicit `export VAR=<id>; ` (valid id) or `unset VAR; ` (empty / non-str / over the 256-char cap, since `body.context` is client-writable). The AIO no-env path reuses a persistent shell session (the reason for the class lock, #1433), so a bare command could otherwise resolve a stale id an earlier sender exported; the `unset` closes the window the length/type guard would open (a dropped id would inherit the previous sender's value). Non-IM runs (no `channel_user_id` in context) are left untouched. Not injected on the Windows local sandbox (its PowerShell/cmd.exe fallback has no `export`/`unset`). Propagates across `task` delegation: `task_tool` captures the dispatching turn's id and the subagent executor forwards it into the subagent's runtime context, same as the guardrail attribution fields. The var is informational, never authorization-grade: any bash command can overwrite it (and web clients can set `body.context.channel_user_id`), so skills must not treat it as authenticated identity. Tests: `tests/test_channel_user_id_env.py`
4. For chat: look up/create thread through Gateway's LangGraph-compatible API
5. Feishu/Telegram chat: `runs.stream()` → accumulate AI text → publish multiple outbound updates (`is_final=False`) → publish final outbound (`is_final=True`)
6. Slack/Discord chat: `runs.wait()` → extract final response → publish outbound
6b. GitHub chat (`ChannelRunPolicy.fire_and_forget=True`): `runs.create()` returns once the run is `pending`; the manager does not wait for the final state and does not publish an outbound. The agent posts its own reply mid-run via `gh` from the sandbox. `ConflictError` on a busy thread still trips the standard `THREAD_BUSY_MESSAGE` path (log-only on GitHub).
7. Feishu channel sends one running reply card up front, then patches the same card for each outbound update (card JSON sets `config.update_multi=true` for Feishu's patch API requirement)
8. Telegram streaming: the "Working on it..." placeholder message is registered as the stream target; non-final updates `editMessageText` it in place (channel-side throttle: 1s in private chats, 3s in groups due to Telegram's 20 msg/min group cap; 4096-char truncation; rate-limited updates dropped); the final update performs the last edit and splits >4096 texts into follow-up messages
9. DingTalk AI Card mode (when `card_template_id` configured): `runs.stream()` → create card with initial text → stream updates via `PUT /v1.0/card/streaming` → finalize on `is_final=True`. Falls back to `sampleMarkdown` if card creation or streaming fails
10. For commands (`/new`, `/status`, `/models`, `/memory`, `/goal`, `/help`): handle locally or query Gateway API
11. Outbound → channel callbacks → platform reply
    - GitHub is the exception: the channel logs the final assistant message and does **not** auto-post it to GitHub. Agents use the sandbox `gh` CLI (`gh issue comment`, `gh pr comment`, `gh pr create`, etc.) for intentional writeback, so silence is cheap when several agents fan out on the same event.

**Owner-scoped file storage**: inbound files, uploads, and output artifacts are staged under the DeerFlow owner's bucket so they land where the agent run reads/writes (`users/{user_id}/threads/{thread_id}/user-data/{uploads,outputs}`). `ChannelManager._handle_chat` resolves the storage owner once via `_channel_storage_user_id(msg)` (sanitized owner id, falling back to `safe(msg.user_id)` for unbound auth-enabled channels — mirroring `_resolve_run_params`'s run identity; `None` only when no identity is available) and threads it as the `user_id=` kwarg through the file pipeline:
- `Channel.receive_file(msg, thread_id, user_id=...)` — owner-bound channels persist downloaded files under the owner's bucket instead of the default bucket
- `_ingest_inbound_files(...)` and the underlying `ensure_uploads_dir` / `get_uploads_dir` — owner-scoped via the same kwarg
- `_resolve_attachments` / `_prepare_artifact_delivery` — resolve output artifacts from the bound owner's bucket
The cached value is reused for both the blocking (`runs.wait`) and streaming (`_handle_streaming_chat`) paths, so uploads and artifact delivery always target the same bucket even if a channel returns a rewritten `InboundMessage` from `receive_file`. The bucket id matches the memory bucket resolved by `_resolve_memory_user_id` (both normalize through `make_safe_user_id`).

**Configuration** (`config.yaml` -> `channels`):
- `langgraph_url` - LangGraph-compatible Gateway API base URL (default: `http://localhost:8001/api`)
- `gateway_url` - Gateway API URL for auxiliary commands (default: `http://localhost:8001`)
- In Docker Compose, IM channels run inside the `gateway` container, so `localhost` points back to that container. Use `http://gateway:8001/api` for `langgraph_url` and `http://gateway:8001` for `gateway_url`, or set `DEER_FLOW_CHANNELS_LANGGRAPH_URL` / `DEER_FLOW_CHANNELS_GATEWAY_URL`.
- Per-channel configs: `feishu` (app_id, app_secret), `slack` (bot_token, app_token), `telegram` (bot_token), `dingtalk` (client_id, client_secret, optional `card_template_id` for AI Card streaming), `github` (operator kill-switch `enabled`, plus `default_mention_login` for mention-required GitHub triggers)

**User-owned channel connections** (`config.yaml` -> `channel_connections`):
- Disabled by default. It is a user-binding layer on top of the existing `channels.*` runtime config, not a replacement for provider bot credentials.
- No public IP, OAuth callback URL, or provider webhook route is required by the current implementation.
- Telegram uses a deep-link `/start <code>` flow over the existing long-polling worker. Slack, Discord, Feishu/Lark, DingTalk, WeChat, and WeCom use `/connect <code>` over their existing outbound channel workers.
- Frontend APIs: `GET /api/channels/providers`, `GET /api/channels/connections`, `POST /api/channels/{provider}/connect`, and `DELETE /api/channels/connections/{connection_id}`.
- Browser APIs remain protected by normal Gateway auth/CSRF. Provider messages arrive through the already-configured channel workers.
- Provider-level `connection_status` reflects the user's newest connection row. With no binding it is `not_connected`, except in auth-disabled local mode where a configured running channel reports `connected` because all channel messages already route to the default user.
- Slack replies use the configured operator bot token from `channels.slack` unless per-connection credentials are present; unreadable or corrupt stored credentials are treated as unavailable.
- Telegram, Slack, Discord, Feishu/Lark, DingTalk, WeChat, and WeCom workers resolve incoming platform identities to connection records before reaching `ChannelManager`.
- **Connect-code ordering vs `allowed_users`**: inbound workers consume a valid `/connect <code>` (or Telegram `/start <code>`) **before** applying the `allowed_users` filter, so a newly allowlisted-but-unbound user can bootstrap their first bind via the browser flow. Consequence: `allowed_users` is **not** a bind-time defense — any sender who possesses a valid code can consume it (not only allowlisted users). The bind security model rests on the code's confidentiality: `secrets.token_urlsafe(16)`, 600 s TTL, one-time `consume_oauth_state`, and codes surfaced only in the initiating browser (never echoed to chat). `allowed_users` still gates ordinary (non-bind) messages.
- **Single-active-owner transfer semantics**: an external identity is keyed by `(provider, external_account_id, workspace_id)`. The latest successful bind wins — `upsert_connection` revokes other owners' active rows for the same identity (ownership transfer). This invariant is enforced at the DB layer by the partial unique index `uq_channel_connection_active_identity` (`WHERE status != 'revoked'`), so concurrent connects from different owners cannot both end `connected`; the losing writer retries against the now-visible state. `find_connection_by_external_identity` therefore resolves deterministically.
- See `backend/docs/IM_CHANNEL_CONNECTIONS.md` for provider setup and operational notes.

**GitHub event-driven agents**:
- Configure agent-level bindings in a custom agent's `config.yaml` under `github:`. The global `config.yaml` `channels.github` block is only for the operator kill-switch (`enabled`) and the default mention login; per-agent `installation_id`, `bot_login`, repo bindings, and triggers live with the custom agent.
- Bindings are opt-in by event. `DEFAULT_TRIGGERS` only supplies per-event field defaults for events a binding declared. `GitHubAgentConfig` enforces a single binding per repo per agent; merge trigger maps instead of duplicating a repo.
- Threading is deterministic: fan-out sets `metadata["preferred_thread_id"]` from UUID5 over `(repo, PR/issue number, agent_name)`, and `ChannelManager._create_thread` passes it to `client.threads.create(thread_id=...)`. Different agents on the same PR intentionally get different LangGraph threads. ChannelStore uses `topic_id = f"{number}:{agent_name}"` so each agent's cached mapping is independent.
- Thread-create race recovery is narrow by design: only `langgraph_sdk.errors.ConflictError` (HTTP 409) is treated as a concurrent-create collision and followed by `threads.get(preferred_thread_id)` verification. Other create failures propagate so the delivery can fail/retry rather than caching an unverified mapping.
- Mention-handle precedence for `require_mention` triggers is `trigger.mention_login` → `github.bot_login` → `channels.github.default_mention_login` → `agent.name`. Whitespace-only defaults are treated as unset.
- Set `GITHUB_APP_ID` and `GITHUB_APP_PRIVATE_KEY_PATH` (or `GITHUB_APP_PRIVATE_KEY`) to enable installation-token minting. `ChannelManager` mints a short-lived installation token from the binding's `installation_id` on the bus-consumer side and passes the token string in `run_context["github_token"]`; the bash tool exposes it to sandbox commands as `GH_TOKEN` / `GITHUB_TOKEN` via per-call `extra_env`. No global `os.environ` mutation is used, so concurrent GitHub runs for different repos do not clobber each other.
- Tokens are not auto-refreshed past GitHub's 1h TTL. Long-running agents may need to finish GitHub writes before expiry until refresh is reintroduced. If minting fails, the agent still runs without push/write credentials.


### Memory System (`packages/harness/deerflow/agents/memory/`)

**Components**:
- `updater.py` - LLM-based memory updates with fact extraction, whitespace-normalized fact deduplication (trims leading/trailing whitespace before comparing), and atomic file I/O
- `queue.py` - Debounced update queue (per-thread deduplication, configurable wait time); captures `user_id` at enqueue time so it survives the `threading.Timer` boundary
- `prompt.py` - Prompt templates for memory updates
- `storage.py` - File-based storage with per-user isolation; cache keyed by `(user_id, agent_name)` tuple

**Per-User Isolation**:
- Memory is stored per-user at `{base_dir}/users/{user_id}/memory.json`
- Per-agent per-user memory at `{base_dir}/users/{user_id}/agents/{agent_name}/memory.json`
- Custom agent definitions (`SOUL.md` + `config.yaml`) are also per-user at `{base_dir}/users/{user_id}/agents/{agent_name}/`. The legacy shared layout `{base_dir}/agents/{agent_name}/` remains read-only fallback for unmigrated installations
- `user_id` is resolved via `get_effective_user_id()` from `deerflow.runtime.user_context`
- The `/api/memory*` endpoints resolve the owner through `_resolve_memory_user_id(request)`: trusted internal callers (IM channel workers carrying the `X-DeerFlow-Owner-User-Id` header, e.g. a bound `/memory` command) act for the connection owner; browser/API callers fall back to `get_effective_user_id()`. The header is only honored after `AuthMiddleware` validated the internal token, mirroring `get_trusted_internal_owner_user_id` used by the threads router
- In no-auth mode, `user_id` defaults to `"default"` (constant `DEFAULT_USER_ID`)
- Absolute `storage_path` in config opts out of per-user isolation
- **Migration**: Run `PYTHONPATH=. python scripts/migrate_user_isolation.py` to move legacy `memory.json`, `threads/`, and `agents/` into per-user layout. Supports `--dry-run` (preview changes) and `--user-id USER_ID` (assign unowned legacy data to a user, defaults to `default`).

**Data Structure** (stored in `{base_dir}/users/{user_id}/memory.json`):
- **User Context**: `workContext`, `personalContext`, `topOfMind` (1-3 sentence summaries)
- **History**: `recentMonths`, `earlierContext`, `longTermBackground`
- **Facts**: Discrete facts with `id`, `content`, `category` (preference/knowledge/context/behavior/goal), `confidence` (0-1), `createdAt`, `source`

**Workflow**:
1. `MemoryMiddleware` filters messages (user inputs + final AI responses), captures `user_id` via `get_effective_user_id()`, and queues conversation with the captured `user_id`
2. Queue debounces (30s default), batches updates, deduplicates per-thread
3. Background thread invokes LLM to extract context updates and facts, using the stored `user_id` (not the contextvar, which is unavailable on timer threads)
4. Applies updates atomically (temp file + rename) with cache invalidation, skipping duplicate fact content before append
5. **Staleness pass** (same LLM invocation as step 3, no extra API call): when `staleness_review_enabled` is `true` and at least `staleness_min_candidates` aged facts exist, `_select_stale_candidates` selects facts older than `staleness_age_days` that are not in `staleness_protected_categories` (default: `correction`), surfaces them in the prompt, and the LLM judges each as KEEP or REMOVE. `_apply_updates` enforces the guardrail unconditionally at apply time: it intersects the LLM-returned removal set with `_select_stale_candidates` output before applying the per-cycle cap (`staleness_max_removals_per_cycle`), so protected and non-aged facts can never be deleted regardless of model behavior or the feature flag setting.
6. Next interaction injects top 15 facts + context into `<memory>` tags in system prompt

**Token counting** (`packages/harness/deerflow/agents/memory/prompt.py`):
- `_count_tokens` budgets the injection. In default `tiktoken` mode, the encoding is loaded lazily and cached.
- Failed tiktoken loads are cached with a timestamp. During the fixed cooldown (`_TIKTOKEN_RETRY_COOLDOWN_S`, 600s), callers fall back to char estimation immediately instead of re-triggering the blocking BPE download; after the cooldown, transient outages can self-heal without a restart.
- In-flight loads are cached as a LOADING sentinel so concurrent callers fall back instead of spawning more blocking threads.
- Set `memory.token_counting: char` to skip tiktoken entirely and use the network-free CJK-aware char estimate.

Focused regression coverage for the updater lives in `backend/tests/test_memory_updater.py`.

**Configuration** (`config.yaml` → `memory`):
- `enabled` / `injection_enabled` - Master switches
- `storage_path` - Path to memory.json (absolute path opts out of per-user isolation)
- `debounce_seconds` - Wait time before processing (default: 30)
- `model_name` - LLM for updates (null = default model)
- `max_facts` / `fact_confidence_threshold` - Fact storage limits (100 / 0.7)
- `max_injection_tokens` - Token limit for prompt injection (2000)
- `token_counting` - Token counting strategy for the injection budget: `tiktoken` (default, accurate but may download BPE data from a public endpoint on first use — can block for a long time in network-restricted environments, see issues #3402/#3429) or `char` (network-free CJK-aware char estimate, never touches tiktoken)
- `staleness_review_enabled` - Enable proactive staleness pruning of aged facts (default: `true`; only triggers when aged candidates exist)
- `staleness_age_days` - Age in days before a fact becomes a staleness candidate (default: 180; range: 1–3650)
- `staleness_min_candidates` - Minimum aged candidates required to trigger a review cycle (default: 3; range: 1–50)
- `staleness_max_removals_per_cycle` - Maximum facts removed in a single cycle; lowest-confidence entries are kept when the LLM requests more (default: 5; range: 1–20)
- `staleness_protected_categories` - Fact categories that are never pruned by staleness review (default: `["correction"]`)

### Reflection System (`packages/harness/deerflow/reflection/`)

- `resolve_variable(path)` - Import module and return variable (e.g., `module.path:variable_name`)
- `resolve_class(path, base_class)` - Import and validate class against base class

### Schema Migrations (`packages/harness/deerflow/persistence/migrations/`)

DeerFlow's application tables (`runs`, `threads_meta`, `feedback`, `users`, `run_events`, plus the four `channel_*` tables) are owned by alembic via a **hybrid bootstrap** strategy. LangGraph's checkpointer tables (`checkpoints`, `checkpoint_blobs`, `checkpoint_writes`, `checkpoint_migrations`) live in the same database but are owned by LangGraph and excluded from alembic's view via `migrations/_env_filters.py::include_object`.

**Convention**: every ORM model change (new column, new table, new index) MUST ship as an alembic revision under `migrations/versions/`. The Gateway runs `alembic upgrade head` automatically on startup; users do not run `alembic` manually in production.

**Hybrid bootstrap** (`persistence/bootstrap.py::bootstrap_schema`, invoked from `persistence/engine.py::init_engine`):

| DB state                                  | Action                                  |
|-------------------------------------------|-----------------------------------------|
| empty (no DeerFlow tables)                | `create_all` + `alembic stamp head`     |
| legacy (DeerFlow tables, no `alembic_version`) | `create_all` (baseline tables only, backfill) + `alembic stamp 0001_baseline` + `upgrade head` |
| versioned (`alembic_version` row exists)  | `alembic upgrade head`                  |

The legacy branch handles pre-alembic databases that already have at least one DeerFlow-owned table. `create_all` runs first because stamping at `0001_baseline` makes alembic skip the baseline's own `create_table` DDL on the subsequent upgrade — so any baseline table introduced into `Base.metadata` after the user's DB was first provisioned (e.g. the `channel_*` tables from PR #1930 for users upgrading across multiple releases) would otherwise never be created, and the first request hitting that table would 500 with `no such table`. The backfill is **restricted to `_BASELINE_TABLE_NAMES`** so it does not also create tables that future revisions introduce — those revisions' own `op.create_table` would otherwise fail with `relation already exists`. A guard test pins `_BASELINE_TABLE_NAMES` against `0001_baseline.upgrade()`'s actual output, so editing 0001 to add or remove a table forces a matching update to the constant. Column-level shape (pre-#3658 vs post-#3658 vs manual-ALTER for `token_usage_by_model`) is answered by each `versions/*.py` revision via the idempotent helpers in `migrations/_helpers.py` (`safe_add_column` / `safe_drop_column`) which no-op when the change is already present and `logger.warning` on shape drift. **Adding a new ORM column / table only requires a new revision file — no edit to `bootstrap.py` is needed** *unless* the new revision adds a new baseline table (rare; only happens when a new model is part of the baseline rather than introduced by its own revision).

The empty-DB path keeps using `create_all` because `Base.metadata` is the only authoritative schema source — `create_all` renders both SQLite (JSON, type affinity) and Postgres (JSONB, partial indexes) correctly without anyone having to keep a hand-written baseline in lockstep. `0001_baseline.upgrade()` is therefore almost never executed in practice; it exists as a stamp target + chain root.

**Concurrency safety**: Postgres uses `pg_advisory_lock` to serialise concurrent Gateway instances. SQLite uses a per-engine `asyncio.Lock` for same-process startup and is best-effort across processes via SQLite's file-level write lock + `PRAGMA busy_timeout`; multi-instance deployments should use Postgres. Column revisions in `versions/` additionally use idempotent helpers (`_helpers.py::safe_add_column`, `safe_drop_column`) so repeated post-baseline changes and retries are no-ops when the change is already present.

**Authoring a new revision**:
```bash
cd backend && make migrate-rev MSG="add foo column to runs"
```
This invokes `alembic revision --autogenerate` against the live ORM models. Review the generated file under `migrations/versions/` and switch raw `op.add_column` / `op.drop_column` calls to the idempotent helpers from `_helpers.py` before committing. There is no `make migrate` / `make migrate-stamp` target on purpose — the only execution path is Gateway startup, which keeps operational mistakes off the table.

**Where things live**:
- `migrations/env.py` — alembic env, delegates filter to `_env_filters.py`, sets `render_as_batch=True` for SQLite ALTER support
- `migrations/_env_filters.py::include_object` — drops LangGraph checkpointer tables from alembic's view
- `migrations/_helpers.py` — `safe_add_column` / `safe_drop_column`
- `migrations/versions/0001_baseline.py` — chain root, matches the schema `create_all` produces from `Base.metadata`
- `migrations/versions/0002_runs_token_usage.py` — fixes issue #3682
- `persistence/bootstrap.py` — `bootstrap_schema(engine, backend=...)`, the three-branch decision + locking
- Tests: `tests/test_persistence_bootstrap.py` (branches), `tests/test_persistence_bootstrap_concurrency.py` (concurrency), `tests/test_persistence_bootstrap_regression.py` (issue #3682), `tests/test_persistence_migrations_env.py` (filter), `tests/blocking_io/test_persistence_bootstrap.py` (asyncio.to_thread anchor)

### Terminal Workbench / TUI (`packages/harness/deerflow/tui/`)

A terminal-native UI over the embedded harness, exposed as the `deerflow` console script (`[project.scripts]` in `packages/harness/pyproject.toml`). It is a UI shell over `DeerFlowClient` and does **not** fork agent behavior. `textual` is an optional dependency (`deerflow-harness[tui]`; also in the backend dev group); the console script degrades to headless help when it is absent. Full guide: [docs/TUI.md](docs/TUI.md).

**Module layout** (all layers except `app.py` are pure / Textual-free and unit-tested directly):
- `cli.py` — `plan_launch()` (pure launch-mode decision) + headless `--print` / `--json` + `main()` entry point. TTY → TUI, else headless help. Uses an **absolute** `from deerflow.tui.app import run_tui` so the `app.py` module name doesn't trip `test_harness_boundary.py` (which records relative import module names verbatim).
- `view_state.py` — `ViewState` + `reduce(state, action)`, the testable heart. Rows: user / assistant / tool / system. Title captured from `values` events.
- `runtime.py` — `translate(StreamEvent) -> [Action]` (pure) + `stream_actions()` which brackets a run with `RunStarted`/`RunEnded` and turns model errors into an `AssistantError` row.
- `message_format.py` / `command_registry.py` / `input_history.py` / `render.py` / `theme.py` — pure helpers (tool summaries, slash registry + `resolve()`, ↑/↓ history, Rich renderers).
- `app.py` — Textual `App`. Runs `DeerFlowClient.stream()` (sync) on a worker thread and marshals actions to the UI thread via `call_from_thread`. Slash palette with `/goal` management + model/thread modal pickers; priority key bindings gated by `check_action` so they never steal keys from overlays or the composer.
- `session.py` / `persistence.py` — builds the client + checkpointer and the `ThreadMetaWriter`.

**Web UI visibility**: the Web UI lists threads from the `threads_meta` SQL table (user-scoped), not the checkpointer. `persistence.py` writes a `threads_meta` row under the default user (`"default"`) into the same DB the Gateway reads — via the harness-only `deerflow.persistence.engine.init_engine_from_config()` — so TUI sessions appear in the Web UI sidebar **without** running the Gateway. Best-effort: a no-op on the `memory` backend. All DB work runs on one long-lived background event loop (a SQLAlchemy async engine is bound to its creating loop).

**Tests**: `tests/test_tui_*.py` — pure layers via plain pytest, the app/palette/overlays via Textual's pilot harness with a fake in-process session, and `test_tui_persistence.py` for the `threads_meta` round-trip.

### Request Trace Context (`packages/harness/deerflow/trace_context.py`)

Request trace correlation is controlled by `logging.enhance.enabled` at **both** entry points, gated through the shared helper `deerflow.config.app_config.is_trace_correlation_enabled` so the Gateway and embedded paths cannot drift:

- **Gateway HTTP**: `app.gateway.trace_middleware.TraceMiddleware` binds one request-level trace id per HTTP request, inheriting inbound `X-Trace-Id` when present or generating a new id otherwise. The middleware writes the final value to every HTTP response at `http.response.start`, which covers SSE / streaming responses without consuming the body.
- **Embedded / TUI / CLI**: `DeerFlowClient.stream()` mints (or inherits) a request-level trace id per turn only when the flag is on. When it is off, no fresh id is minted — a caller that explicitly wraps `stream()` in `request_trace_context(...)` still opts in, because the downstream `get_current_trace_id()` read propagates that value into Langfuse metadata regardless of the flag. Because `stream()` is a sync generator (which shares the caller's context), the id binding is set/reset around each `next()` step rather than around `yield from`: this keeps LangGraph node execution and its log records inside the binding, while returning control to the caller with the ContextVar restored — avoids cross-request leak between yields and `ValueError: <Token> was created in a different Context` on GC-driven close of an abandoned generator (regression pinned by `tests/test_client_langfuse_metadata.py::test_stream_does_not_leak_trace_id_to_caller_context_between_yields` and `::test_stream_abandoned_generator_close_does_not_raise_cross_context`).

The same ContextVar value is injected into enhanced log records as `trace_id` and into Langfuse metadata as `deerflow_trace_id`.

`logging` is registered as a **restart-required** field
(`STARTUP_ONLY_FIELDS["logging"]`): `configure_logging()` installs the trace-context
filter and enhanced formatter on root handlers only during app.py lifespan startup,
and `TraceMiddleware` captures `logging.enhance.enabled` once when the FastAPI app
is constructed (via `resolve_trace_enabled(get_app_config())` in `create_app()`,
itself a thin alias for `is_trace_correlation_enabled`). This keeps the response
`X-Trace-Id` header, log `trace_id` fields, and Langfuse `deerflow_trace_id`
coherent — a runtime `config.yaml` edit to `logging.enhance.*` needs a Gateway
restart to take effect. The `deerflow_trace_id` chain inherits this guarantee
transitively because every injection point ultimately reads the same
`trace_context` ContextVar that the middleware alone populates. `DeerFlowClient`
reads its own `self._app_config` snapshot (captured at `__init__`) through the
same helper for the embedded gate.

`deerflow_trace_id` is a DeerFlow correlation metadata key, not Langfuse's native
trace id and not a DeerFlow `run_id`. Keep the existing subagent `trace_id` field
separate: that short id is still only for subagent execution logs/status.

### Tracing System (`packages/harness/deerflow/tracing/`)

LangSmith and Langfuse are both supported. The wiring lives in two layers:

- `factory.py::build_tracing_callbacks()` — returns the LangChain `CallbackHandler` list for the providers currently enabled via env vars (`LANGSMITH_TRACING`, `LANGFUSE_TRACING`, etc.). The handlers are attached at the **graph invocation root** for in-graph runs (`make_lead_agent` and `DeerFlowClient.stream` both append them to `config["callbacks"]` before invoking the graph) so a single run produces one trace with all node / LLM / tool calls as child spans. Standalone callers — anything that invokes a model outside such a graph (e.g. `MemoryUpdater`) — keep `create_chat_model`'s default `attach_tracing=True`, which falls back to model-level callback attachment.
- `metadata.py::build_langfuse_trace_metadata()` — builds the Langfuse-reserved trace attributes for `RunnableConfig.metadata`. The Langfuse v4 `langchain.CallbackHandler` lifts these onto the root trace (see its `_parse_langfuse_trace_attributes`), but only when it sees `on_chain_start(parent_run_id=None)` — which is why the callbacks have to live at the graph root, not the model.

**Trace-attribute injection points**: both `runtime/runs/worker.py::run_agent` (gateway path) and `client.py::DeerFlowClient.stream` (embedded path) merge the metadata into `config["metadata"]` right before constructing the graph. `subagents/executor.py::_aexecute` does the same for every subagent run so subagent traces group under the parent thread's session card (carrying the parent `thread_id` → `langfuse_session_id`, the user_id captured at `task_tool` → `langfuse_user_id`, and a `subagent:<normalized-name>` trace name). Caller-supplied keys win via `setdefault`, so an external `session_id` override is preserved. Field mapping:

| Langfuse field         | Source                                       |
|-----------------------|----------------------------------------------|
| `langfuse_session_id` | LangGraph `thread_id`                         |
| `langfuse_user_id`    | `get_effective_user_id()` (`default` in no-auth); for subagents, captured from `runtime.context` at `task_tool` time via `resolve_runtime_user_id()` |
| `langfuse_trace_name` | `RunRecord.assistant_id` / client `agent_name` (defaults to `lead-agent`); for subagents, `subagent:<name>` (lowercased, `_` → `-`) |
| `langfuse_tags`       | `env:<DEER_FLOW_ENV>` + `model:<model_name>`  |
| `deerflow_trace_id`   | Current request/entry trace id from `deerflow.trace_context`; matches `X-Trace-Id` for enhanced Gateway HTTP requests. Gated by `logging.enhance.enabled` in both gateway and embedded paths via `is_trace_correlation_enabled` — off by default; embedded callers can still opt in per-turn by wrapping `stream()` in `request_trace_context(...)` |

Returns `{}` when Langfuse is not in the enabled providers — LangSmith-only deployments are unaffected. Set `DEER_FLOW_ENV` (or `ENVIRONMENT`) to tag traces by deployment environment. Tests live in `tests/test_tracing_factory.py`, `tests/test_tracing_metadata.py`, `tests/test_worker_langfuse_metadata.py`, `tests/test_client_langfuse_metadata.py`, and `tests/test_subagent_executor.py::TestSubagentTracingWiring`.

### Config Schema

**`config.yaml`** key sections:
- `models[]` - LLM configs with `use` class path, `supports_thinking`, `supports_vision`, provider-specific fields
- `logging.enhance` - Optional request trace correlation (`enabled`, `format`) for Gateway `X-Trace-Id`, log `trace_id`, and Langfuse `deerflow_trace_id`
- vLLM reasoning models should use `deerflow.models.vllm_provider:VllmChatModel`; for Qwen-style parsers prefer `when_thinking_enabled.extra_body.chat_template_kwargs.enable_thinking`, and DeerFlow will also normalize the older `thinking` alias
- `tools[]` - Tool configs with `use` variable path and `group`
- `tool_groups[]` - Logical groupings for tools
- `sandbox.use` - Sandbox provider class path
- `skills.path` / `skills.container_path` - Host and container paths to skills directory
- `skills.deferred_discovery` - When `true`, replaces the full-metadata `<available_skills>` prompt block with a compact `<skill_index>` (names only) and registers the `describe_skill` tool so the agent fetches metadata on demand. Defaults to `false` (legacy full-metadata injection)
- `title` - Auto-title generation (enabled, max_words, max_chars, model_name; null model_name uses fast local fallback, explicit model_name uses the prompt_template LLM path)
- `summarization` - Context summarization (enabled, trigger conditions, keep policy)
- `subagents.enabled` - Master switch for subagent delegation
- `memory` - Memory system (enabled, storage_path, debounce_seconds, model_name, max_facts, fact_confidence_threshold, injection_enabled, max_injection_tokens, staleness_review_enabled, staleness_age_days, staleness_min_candidates, staleness_max_removals_per_cycle, staleness_protected_categories)

**`extensions_config.json`**:
- `mcpServers` - Map of server name → config (enabled, type, command, args, env, url, headers, oauth, description)
- `skills` - Map of skill name → state (enabled)

Both can be modified at runtime via Gateway API endpoints or `DeerFlowClient` methods.

### Embedded Client (`packages/harness/deerflow/client.py`)

`DeerFlowClient` provides direct in-process access to all DeerFlow capabilities without HTTP services. All return types align with the Gateway API response schemas, so consumer code works identically in HTTP and embedded modes.

**Architecture**: Imports the same `deerflow` modules that Gateway API uses. Shares the same config files and data directories. No FastAPI dependency.

**Agent Conversation**:
- `chat(message, thread_id)` — synchronous, accumulates streaming deltas per message-id and returns the final AI text
- `stream(message, thread_id)` — subscribes to LangGraph `stream_mode=["values", "messages", "custom"]` and yields `StreamEvent`:
  - `"values"` — full state snapshot (title, messages, artifacts); AI text already delivered via `messages` mode is **not** re-synthesized here to avoid duplicate deliveries
  - `"messages-tuple"` — per-chunk update: for AI text this is a **delta** (concat per `id` to rebuild the full message); tool calls and tool results are emitted once each
  - `"custom"` — forwarded from `StreamWriter`
  - `"end"` — stream finished (carries cumulative `usage` counted once per message id)
- Agent created lazily via `create_agent()` + `build_middlewares()`, same as `make_lead_agent`
- Supports `checkpointer` parameter for state persistence across turns
- `reset_agent()` forces agent recreation (e.g. after memory or skill changes)
- See [docs/STREAMING.md](docs/STREAMING.md) for the full design: why Gateway and DeerFlowClient are parallel paths, LangGraph's `stream_mode` semantics, the per-id dedup invariants, and regression testing strategy

**Gateway Equivalent Methods** (replaces Gateway API):

| Category | Methods | Return format |
|----------|---------|---------------|
| Models | `list_models()`, `get_model(name)` | `{"models": [...]}`, `{name, display_name, ...}` |
| MCP | `get_mcp_config()`, `update_mcp_config(servers)` | `{"mcp_servers": {...}}` |
| Skills | `list_skills()`, `get_skill(name)`, `update_skill(name, enabled)`, `install_skill(path)` | `{"skills": [...]}` |
| Goals | `get_goal(thread_id)`, `set_goal(thread_id, objective, max_continuations=8)`, `clear_goal(thread_id)` | `{"goal": {...}}` or `{"goal": None}` |
| Memory | `get_memory()`, `reload_memory()`, `get_memory_config()`, `get_memory_status()` | dict |
| Uploads | `upload_files(thread_id, files)`, `list_uploads(thread_id)`, `delete_upload(thread_id, filename)` | `{"success": true, "files": [...]}`, `{"files": [...], "count": N}` |
| Artifacts | `get_artifact(thread_id, path)` → `(bytes, mime_type)` | tuple |

**Key difference from Gateway**: Upload accepts local `Path` objects instead of HTTP `UploadFile`, rejects directory paths before copying, and reuses a single worker when document conversion must run inside an active event loop. Artifact returns `(bytes, mime_type)` instead of HTTP Response. The new Gateway-only thread cleanup route deletes `.deer-flow/threads/{thread_id}` after LangGraph thread deletion; there is no matching `DeerFlowClient` method yet. `update_mcp_config()` and `update_skill()` automatically invalidate the cached agent.

**Tests**: `tests/test_client.py` (77 unit tests including `TestGatewayConformance`), `tests/test_client_live.py` (live integration tests, requires config.yaml)

**Gateway Conformance Tests** (`TestGatewayConformance`): Validate that every dict-returning client method conforms to the corresponding Gateway Pydantic response model. Each test parses the client output through the Gateway model — if Gateway adds a required field that the client doesn't provide, Pydantic raises `ValidationError` and CI catches the drift. Covers: `ModelsListResponse`, `ModelResponse`, `SkillsListResponse`, `SkillResponse`, `SkillInstallResponse`, `McpConfigResponse`, `UploadResponse`, `MemoryConfigResponse`, `MemoryStatusResponse`.

## Development Workflow

### Test-Driven Development (TDD) — MANDATORY

**Every new feature or bug fix MUST be accompanied by unit tests. No exceptions.**

- Write tests in `backend/tests/` following the existing naming convention `test_<feature>.py`
- Run the full suite before and after your change: `make test`
- Tests must pass before a feature is considered complete
- For lightweight config/utility modules, prefer pure unit tests with no external dependencies
- If a module causes circular import issues in tests, add a `sys.modules` mock in `tests/conftest.py` (see existing example for `deerflow.subagents.executor`)

```bash
# Run all tests
make test

# Run a specific test file
PYTHONPATH=. uv run pytest tests/test_<feature>.py -v
```

### Running the Full Application

From the **project root** directory:
```bash
make dev
```

This starts all services and makes the application available at `http://localhost:2026`.

**All startup modes:**

| | **Local Foreground** | **Local Daemon** | **Docker Dev** | **Docker Prod** |
|---|---|---|---|---|
| **Dev** | `./scripts/serve.sh --dev`<br/>`make dev` | `./scripts/serve.sh --dev --daemon`<br/>`make dev-daemon` | `./scripts/docker.sh start`<br/>`make docker-start` | — |
| **Prod** | `./scripts/serve.sh --prod`<br/>`make start` | `./scripts/serve.sh --prod --daemon`<br/>`make start-daemon` | — | `./scripts/deploy.sh`<br/>`make up` |

| Action | Local | Docker Dev | Docker Prod |
|---|---|---|---|
| **Stop** | `./scripts/serve.sh --stop`<br/>`make stop` | `./scripts/docker.sh stop`<br/>`make docker-stop` | `./scripts/deploy.sh down`<br/>`make down` |
| **Restart** | `./scripts/serve.sh --restart [flags]` | `./scripts/docker.sh restart` | — |

**Nginx routing**:
- `/api/langgraph/*` → Gateway embedded runtime (8001), rewritten to `/api/*`
- `/api/*` (other) → Gateway API (8001)
- `/` (non-API) → Frontend (3000)

### Running Backend Services Separately

From the **backend** directory:

```bash
# Gateway API
make gateway
```

Direct access (without nginx):
- Gateway: `http://localhost:8001`

### Frontend Configuration

The frontend uses environment variables to connect to backend services:
- `NEXT_PUBLIC_LANGGRAPH_BASE_URL` - Defaults to `/api/langgraph` (through nginx)
- `NEXT_PUBLIC_BACKEND_BASE_URL` - Defaults to empty string (through nginx)

When using `make dev` from root, the frontend automatically connects through nginx.

## Key Features

### File Upload

Multi-file upload with automatic document conversion:
- Endpoint: `POST /api/threads/{thread_id}/uploads`
- Supports: PDF, PPT, Excel, Word documents (converted via `markitdown`)
- Rejects directory inputs before copying so uploads stay all-or-nothing
- Reuses one conversion worker per request when called from an active event loop
- Files stored in thread-isolated directories under the resolving user's bucket (`users/{user_id}/threads/{thread_id}/user-data/uploads`). For IM channels the owner is threaded explicitly via the `user_id=` kwarg (see IM Channels → Owner-scoped file storage); HTTP/embedded callers resolve it from `get_effective_user_id()`
- Duplicate filenames in a single upload request are auto-renamed with `_N` suffixes so later files do not truncate earlier files
- Gateway HTTP uploads stage bytes as `.upload-*.part` files and atomically replace the destination only after size validation. These staging files are hidden from upload listings, agent upload context, and sandbox listing/search tools, and swept on Gateway startup if a hard crash leaves one behind.
- Gateway HTTP upload/list/delete handlers offload filesystem work through `deerflow.utils.file_io.run_file_io`, a dedicated ContextVar-preserving file IO executor. Non-mounted sandbox uploads acquire sandboxes with `SandboxProvider.acquire_async()` and offload `read_bytes()` plus `sandbox.update_file()` together.
- Agent receives uploaded file list via `UploadsMiddleware`

See [docs/FILE_UPLOAD.md](docs/FILE_UPLOAD.md) for details.

### Plan Mode

TodoList middleware for complex multi-step tasks:
- Controlled via runtime config: `config.configurable.is_plan_mode = True`
- Provides `write_todos` tool for task tracking
- One task in_progress at a time, real-time updates

See [docs/plan_mode_usage.md](docs/plan_mode_usage.md) for details.

### Context Summarization

Automatic conversation summarization when approaching token limits:
- Configured in `config.yaml` under `summarization` key
- Trigger types: tokens, messages, or fraction of max input
- Keeps recent messages while summarizing older ones
- Manual compaction uses `POST /api/threads/{id}/compact`, reuses the same
  `DeerFlowSummarizationMiddleware`, writes a new checkpoint with updated
  `messages` and `summary_text`, and bumps only those channel versions.
  The route shares the per-thread serialization gate used by `/goal` writes
  and run admission so compaction cannot race with goal updates or runs that
  read/write checkpoints.

See [docs/summarization.md](docs/summarization.md) for details.

### Vision Support

For models with `supports_vision: true`:
- `ViewImageMiddleware` processes images in conversation
- `view_image_tool` added to agent's toolset
- Images automatically converted to base64 and injected into state

## Code Style

- Uses `ruff` for linting and formatting
- Line length: 240 characters
- Python 3.12+ with type hints
- Double quotes, space indentation

## Documentation

See `docs/` directory for detailed documentation:
- [CONFIGURATION.md](docs/CONFIGURATION.md) - Configuration options
- [ARCHITECTURE.md](docs/ARCHITECTURE.md) - Architecture details
- [API.md](docs/API.md) - API reference
- [SETUP.md](docs/SETUP.md) - Setup guide
- [FILE_UPLOAD.md](docs/FILE_UPLOAD.md) - File upload feature
- [PATH_EXAMPLES.md](docs/PATH_EXAMPLES.md) - Path types and usage
- [summarization.md](docs/summarization.md) - Context summarization
- [plan_mode_usage.md](docs/plan_mode_usage.md) - Plan mode with TodoList

SP delegates use independent graph and tool budgets: built-in graph defaults are 480 (Reporter retains its DCC-specific override), each child has at most 50 tool calls and 8 web searches, and the whole run shares an atomic 200-call default. Explicit lower limits remain binding; repeated-tool and token guards remain active. These defaults supersede the earlier Researcher 256/40 and other-role 20-call policy.

Coder metadata uses `task_kind` canonically; legacy `coder_task_kind` is accepted at the boundary and host-authored metadata retains the alias for saved consumers. Task classification and verification flags come from the delegated contract, never child-declared artifact metadata. A successful data audit may report a negative business finding, but transport errors, tracebacks, nonzero exit codes and masked execution still fail. Software verification keeps the post-edit execution requirement.

Delegation observations retain handler-owned `tool_names` for bounded recovery.
Data-processing recovery preserves previously requested tools, including retrieval
tools, alongside the existing local defaults. Every retry still validates tool
availability, role restrictions, stage restrictions and Skill policy; never derive
recovery permissions from a specialist's self-declared artifact metadata.
At the action boundary, explicit `task_kind: data_processing` (or its legacy
`coder_task_kind` alias) keeps Coder and its validated execution tools. Never
reroute this contract to Perception or Reporter solely from task prose; implicit
read-only document inspection keeps its existing role normalization.
Delegate observations also retain runtime-owned `skill_names`. An unresolved
Reporter chain inherits omitted/empty tools and Skills only from its latest
same-run observation; explicit new selections still use normal runtime checks.
Never inherit a child's self-declared scope or a previous run's selection.
`SP_REPORT_RECOVERY_MAX_ATTEMPTS` is owned by the Delegate handler and shared
with Central's schema gate. Enforce it before executor dispatch even when no
artifact was created; an exhausted partial result and its gaps stay incomplete.
Router role heuristics respect explicit data-processing Coder metadata and
explicit Researcher retrieval scopes (`ragflow_retrieve`, `web_search`,
`web_fetch`). Numeric words alone do not make a retrieval task self-contained.
Scope names still pass the ordinary runtime availability and role checks.

Reporter defaults to Markdown for prose but honors explicit machine-readable file formats such as JSON. Keep control envelopes separate from delivered file bytes and preserve current-action filename ownership. This is also required by the optional CLAUSE RAG transport.

Reporter acceptance parses declared `.json` files in full, independently of
model-authored quality claims and bounded finalization previews. Invalid,
unreadable or over-limit JSON remains an unchanged partial artifact with syntax
diagnostics for the existing bounded revision flow. JSON-named inline fallbacks
receive the same check; recovery preserves the requested format. This validates
syntax only and must not infer answer content or benchmark labels.
Explicit JSON output contracts also apply to inline/Markdown fallbacks.
Ownership-filtered JSON paths remain format hints only: never read, overwrite or
register discarded paths, and never let discarding a path bypass syntax checks.
Reporter may use the existing `str_replace` tool for localized corrections to
its current-action file after reading it. Explicit `metadata.tool_names` can
request `read_file`, `grep`, `write_file`, and `str_replace`. Keep host bash,
web tools, nested delegation and presentation/clarification tools forbidden;
read-before-write, ownership, JSON parsing and bounded revision gates still apply.

Qwen compatibility merges serialized system instructions into one leading system message without changing stored history or tool pairings. Report literal-token checks do not treat encoding names as mandatory answer content unless explicitly requested as literals. Both fixes preserve the existing native acceptance guards; tests cover Qwen messages and report encoding requirements.

The tool-bound `VllmChatModel` compatibility path makes at most one same-model,
same-schema format correction for explicit invalid tool calls or a leading
unparsed `<tool_call>` envelope without valid calls. Ordinary JSON and native
calls do not trigger recovery. Sync, async and tool-bound streaming share this
path. Combine both requests' token usage, including nested details, before
callbacks and budget accounting. Never execute guessed or repaired malformed
text. A final structured `tool_protocol_recovery_exhausted` marker makes DR2
normalization partial; an earlier marker cannot poison a later clean final AI
step. Keep existing stop enums, tool budgets and artifact acceptance gates.

SP runtime passes the current Reporter action ID as a host-owned executor
parameter, exposed only for `sp-reporter` in reserved runtime context. Within
the existing file lock, `write_file` rejects only an append to that action's
`outputs/*.json` when the current full document parses but the proposed result
does not. Reuse native filename ownership matching. Return an explicit error
and leave bytes unchanged; never trim, repair or silently accept bad content.
Missing/incomplete documents, valid whitespace, `.jsonl`, other actions/roles,
overwrite and `str_replace` retain their existing behavior. Syntax validity
does not bypass native completion, ownership, read-back or JSON acceptance.

`write_file` accepts exactly one of legacy string `content` or optional structured
`json_content` (object/array). Structured writes require `.json` and append=false;
serialize with `json.dumps(ensure_ascii=False, allow_nan=False)` before the normal
size, lock and sandbox path. Do not repair malformed input, filter fields, infer
answers or bypass read-before-write/ownership/acceptance. Sync and async share
the implementation and schema; preserve original string and chunking behavior.
Public CLAUSE Skills prefer a complete structured array, with the original
bounded string fallback for large answers and unchanged evidence/output rules.

`read_file` accepts either inclusive line bound independently (missing start means 1, missing end means EOF), rejects invalid ranges, and explicitly reports total lines when a range starts past EOF. Character truncation still requires narrower ranges; never interpret a truncated requested range as fully read. Regression coverage: tests/test_read_file_ranges.py.

DCC benchmark delegation accepts absent task metadata; the benchmark profile explicitly sets subagent graph depth to 480. Central actions and per-case timeout are supplied by the benchmark CLI.
Host execution budgets: `sp/recovery.py` normalizes configurable Reporter,
ordinary and capped-delegate recovery limits (defaults 3/3/2, bounded 1–32).
`TaskMemoryMiddleware` writes the host-owned limits at graph entry; both
`SPFinishAvailabilityMiddleware` and `DelegateHandler` read the same state.
The runtime accepts `sp_max_actions` up to 256, rather than silently clamping
explicit increases to the default 20. Graph depth, token and loop guards remain
independent. Exhausted native work retains acceptance gaps in
`sp_recovery_exhausted`; the benchmark extractor reports `recovery_exhausted`
and never scores its incomplete prose as an answer. See budget, dispatch,
factory and native-text regressions.

Public output shape validation lives in `sp/output_contract.py` (JSON Schema,
no external references or answer repair). Preserve `output_schema` and
`output_parse_mode` through the bounded public task contract. Central plain
text, actual Reporter artifact contents and FINISH use this same contract;
invalid text triggers bounded Reporter repair, while an existing partial
specialist recovers its own evidence role. An already partial audit cannot end
as a format-valid `[]`. Strict JSON rejects duplicate keys, fences, non-JSON
constants and narrative; allowed zero strings and empty arrays are unchanged.
Fin mapping recognizes exact published public instruction bodies, never
private task metadata. Native extraction defensively rejects invalid shapes.

RAG externalization preserves raw JSON bytes. Its retrieval-specific preview
uses the existing head+tail budget for evenly distributed original chunk
excerpts, exact saved content-line references and explicit unread/paging
counts. Never infer absence or audit completion from those excerpts. Other
tools and failed persistence retain their existing preview/fallback behavior.

`sp/source_access.py` implements the public source-read gate. Only captured,
paired successful ToolMessages populate the host-only SPSubagentResult field;
model JSON cannot set it. Read ranges and fully observed document pages merge
across same-run delegations and Researcher continuations, with run isolation and
idempotent sibling merging. Reporter/Researcher acceptance, Central text, FINISH
and offline extraction all retain missing source coverage as blocking. Explicit
limitations cannot waive this gate. CLAUSE requires its complete public file and
preserves Reporter/clause; Fin requires public rule/context reads plus every
sample-scoped document page. No gold or nonempty-answer heuristic is involved.
`ragflow_retrieve(document_id=...)` uses scoped GET chunk enumeration and a
host-only first-snapshot cache. Its source coverage survives externalization in
a tool artifact; previews do not count as a full read. Read actual content lines.
The ragflow loop key includes document/page/page_size and semantic question only
when querying; changing descriptive text cannot evade identical-document caps.
Keep the gate's proof checks separate from semantic accuracy claims.
# Public schema delivery normalization

`sp/subagents/dr2_adapter.py` promotes a small direct Reporter or contract-designated auditor response only when
it is the actual final model content, has no early-stop/tool-call condition, and
matches an explicit public output schema. Preserve its bytes, do not extract or
repair answers from wrappers, and retain source-access gating. Structured
envelope `artifact_content` uses the artifact adapter's JSON serialization.
Regression coverage lives in `tests/test_sp_schema_delivery.py`.

`sp/source_prefetch.py` implements optional host prefetch at the subagent
executor boundary, before the first model call. Resolve its four
`sp_source_prefetch_*` settings from trusted run configuration, never task
metadata. `sp/runtime.py` enables it only for `source_requirements.audit_agent`.
Only the final policy/skill-filtered native read/RAG tools may execute; use the
same runtime tool interceptors and per-run budget. Append host-marked real
AI/Tool message pairs and capture them before streaming, so transport failure
cannot erase actual reads. Count the local tokenizer's full chat/tool template
and reply prefix, with explicit reply reserve plus 2,048 tokens. Normalize tokenizer
returns to one `input_ids` sequence: Transformers 5 may return a
`BatchEncoding`, whose length counts fields. Accept flat or singleton-batched
IDs and reject multiple sequences rather than undercounting. The optional
`SP_TEST_QWEN_TOKENIZER` regression uses an existing local tokenizer offline.
The backend dev group includes Transformers for the real `BatchEncoding`
container regression; no PyTorch extra or model download is needed for it.
Keep tokenizer paths outside serialized graph/model state. Native externalization preserves
raw results, and only actual visible full reads can establish source coverage.
An innermost model wrapper marks host pairs visible only after their complete
original content survives native summarization and input trimming; source access
ignores unobserved host results. Also honor the native summarizer's actual
trigger while filling the initial prompt. Do not treat host execution by itself
as observation by the model.
Do not infer audit quality or add generated findings during prefetch. Tests are
`test_sp_source_prefetch.py`, provider context tests and executor failure capture.

For explicit public output schemas, Reporter acceptance filters model-declared
current-action paths through actual readable artifact contents. Missing claims
are recorded in host `created_path_ownership.unreadable_paths` and cannot hide
real `artifact_content`. Native fallback may validate/persist that original
inline answer; a missing file plus absent/invalid inline content remains partial.
Do not treat model-authored file/readback receipts as actual filesystem evidence.
The host prefetch tool executor accepts the native lazy-sandbox
`Command(update={sandbox: ..., messages: [ToolMessage]})`, applies its state update
and preserves the real tool result. It must not swallow graph/goto/resume control
commands or replace their semantics with a fabricated successful result.

`public_schema_delivery_instruction` is shared by task rendering and runtime
system-prompt construction for Reporter/public audit roles. Replace the generic
`<output_contract>` outer envelope for successful schema-constrained finals with
the raw public value; keep the specialist execution policy. Failure envelopes
remain partial/blocked with concrete gaps. Never repair quotations or manufacture
an answer while converting transport. Normalization and source checks remain
authoritative for native acceptance and persistence.
`SPFinishAvailabilityMiddleware` also makes the public source prerequisite
explicit before model selection: while source coverage is missing and the
designated auditor has recovery budget, bind only `sp_delegate` and direct it
to that auditor's allowed read/RAG tools and public Skills. Keep duplicate-role
policy checkpoints and bounded recovery intact; do not broaden another role's
permissions or infer coverage from the model's completion claims.

An opt-in host-bound computational file audit designates Coder/data_processing
only for an authoritative, immutable benchmark inline contract with a supported
public output schema, nonempty files and no RAG document IDs. The shared
`is_computational_file_audit` predicate gates control binding, host task-kind
canonicalization before Coder inference, and actual final payload validation.
Ignore conflicting model-authored software/verification flags for this bound
data audit. Researcher tool prohibitions, native Coder execution verification,
full model-visible source coverage, bounded recovery and public-schema gates
remain in force. RL hosts separately verify original uploaded bytes before and
after execution. Test `tests/test_sp_computational_audit.py` alongside source,
schema, action-system, runtime-context and public-format recovery suites.
The host-designated Coder prompt explicitly requires a successful native bash
calculation/parsing/verification before the raw final value. Prefetched source
reads or grep alone do not meet the existing execution guard. Carry this
precondition in both Central's audit request and the subagent's public-schema
delivery instruction; schema-valid final text remains partial without actual
execution evidence. Do not execute a command on the host's behalf, relax the
guard, or echo a preselected answer to manufacture completion. Default auditors
and unbound metadata do not receive this computational-profile instruction.
Both computational prompts also recommend concise direct commands, one per bash
call, and quoted heredocs with actual decoded line breaks for multiline Python.
Read originals directly rather than embedding them through shell substitutions.
Prefer the Python standard library rather than assuming optional packages exist
in the native bash interpreter's environment.
Keep this as public execution guidance; do not rewrite generated commands or
relax masked-status, tool-result, source or final-payload checks. Normalizer
regressions cover a successful quoted heredoc and a rejected masked pipeline,
including tool messages marked successful whose bodies report an actual failure.

The absolute-path scanner must start at the beginning of a slash run rather
than its second slash: `.//link:definitionArc` is relative XPath syntax, while
`//etc/passwd` is still scanned as a leading absolute path. Do not blanket-mask
XPath arguments, Python bodies or awk programs. `test_sandbox_xpath_paths.py`
covers real native bash/ElementTree execution with unchanged original bytes,
leading multi-slash host paths, mixed XPath/host access, executable awk,
traversal and file URLs; retain the broader sandbox security suite as well.

Pass prior `sp_source_access` to prefetch through the host-only executor field,
never model/task metadata. Validate run isolation, use the same source coverage
checks to skip completed sources, and resume exact missing file ranges and old
native externalized page content lines. Prefer the most progressed genuine page
snapshot; do not re-fetch it under a new path and restart the prefix. New reads
still need the model-visibility observer before entering the source proof ledger.

`public_audit_completion_gaps` separately validates the designated auditor's
latest current-run native observation: require complete, no evidence gaps and no
stop reason; a newer delegation/error invalidates an older success. Do not fold
this into `source_access_gaps`, which also runs before observations are appended.
Apply both gates to accepted benchmark deliveries and bounded source recovery.
Recognize NBA source obligations from its unchanged published public template,
never private dataset metadata, and preserve its original text output format.
When FINISH is unbound, dynamically explain ordinary final assistant delivery;
strip Central controls only for clean completed public audits without artifact
obligations. Preserve native file finalization and duplicate-role checkpoints.

Public `delivery_mode` is authoritative over conversational file-request regexes
and propagates through bounded task context. FinAuditing/NBA stay inline even
after a specialist creates an incidental artifact; CLAUSE stays artifact-based.
The adapter records `SPSubagentResult.created_path_evidence` only from paired
successful native file-tool results, bound to the exact executor action ID.
Never deserialize that proof from model metadata. Reporter ownership accepts
these actual writes, then requires readable file bytes and the public schema.
Schema audit acceptance bypasses generic prose literal/threshold/no-data/language
heuristics; explicit schema constraints and real source/native-status gates
remain mandatory. A schema-valid artifact value can be usable without summary,
including `[]`; `None` and schema-invalid values never fill missing output.
Recovery prompts request the complete raw public value or an actual successful
write/readback, never a receipt alone. Tests cover failed, missing, mismatched,
forged, stale-action and unreadable write evidence.

For `document_ids=[]` only, prefetch re-reads required files when historical file
coverage is already complete: a fresh auditor instance cannot review original
content from proof counters or file metadata alone. New reads still require
the current model-visibility observer. Partial file reads and mixed RAG documents
keep the existing missing-range and old externalized-page continuation strategy.
File-only source-audit recovery must carry the actual prior draft reference and
native evidence gaps, requiring a materially different method and the complete
original audit. Do not mark an unperformed analysis complete. Duplicate-role
policy checkpoints retain priority over source-audit filtering; genuine partial
delegations may retry under the router's existing bounded recovery policy.

`sp/public_format_repair.py` provides two bounded native `jump_to=model`
corrections for invalid public final values. Artifact auditors retain their
source/draft context through executor middleware. For inline delivery, Central
uses this feedback only after both source coverage and actual auditor completion
are clean; it must not convert pure format repair into a new file Reporter task.
Host feedback markers retain candidate bytes, scope attempts to the native
run/action, and inject nonpersistent schema errors in the next model request.
The lead factory's `outer_middlewares` and the executor's outermost correction
middleware keep retry `after_model` hooks after native token/loop/safety guards.
Guard stop markers suppress correction; never jump past guard accounting.
Never host-wrap NDJSON, manufacture a missing answer, or relax the public schema.
Explicit partial/blocked envelopes, real successful file writes, native tool
calls, provider errors/truncation and guard stops keep their ordinary handling.
Keep the CLAUSE Skill's successful-final transport consistent with the raw
public-schema instruction; claims/receipts never prove an actual write.
Feedback must distinguish the actual output_parse_mode. Text-mode schema JSON
is metadata describing allowed text: request the raw required plain-text value,
without added JSON serialization quotes, while retaining literal quotation
marks, line breaks and other content required by the task/schema. Do not impose
a single-label or single-line restriction on generic text schemas. JSON mode
requires one valid JSON value, with serialization quotes for string schemas.
The model corrects its own output; never strip quotes, choose an enum value or
rewrite a candidate on the host. Existing two-repair budget, source/auditor gates
and stop handling remain unchanged. Tests: test_sp_text_format_repair.py uses
the actual native Central graph for text enums, required literal quotes,
multiline text and JSON-string controls, retaining the original candidates and
audit records. Also run test_sp_public_format_repair.py and agent-tools suites.

`artifact_array_token_cap_instruction` is prompt-only recovery for an explicit
artifact JSON array after the latest actual same-run Reporter observation is
partial/blocked with native `token_capped`. Central recovery and the next actual
Reporter task share the instruction, even when Central omits it. Require model
reconstruction from original sources, each distinct supported issue once,
complete verbatim evidence and a closed schema-valid array. Do not copy repeated
draft entries merely to preserve old content, remove distinct issues for token
savings, or modify any draft/answer on the host. A newer non-capped observation,
another run, inline/object/text delivery and non-Reporter tasks do not inherit
this guidance. Budgets, stop handling and success gates remain unchanged.
Tests: `test_sp_capped_array_recovery.py` and existing action/recovery suites.

`SourcePrefetchVisibilityMiddleware` may close repeated read_file/grep access
only for the host-bound designated Researcher, explicit inline schema, nonempty
uploaded file requirements and `document_ids=[]`. Reconstruct per-request proof
from this executor's captured native prefetch calls and exact current AI/tool
pairs (arguments, content, status); ignore parent ledgers and historical visible
flags. Every required line must be currently present. Count the resulting actual
request, tools and transient audit reminder against tokenizer/context/response
budgets; offload async token counting. Missing/compacted/altered/failed evidence
or unavailable/insufficient token verification keeps the original tools.
Recompute on every request. This only changes model tool binding and asks for
the complete original audit; never infer findings or promote partial status.
All native guards and source/public output acceptance still run. Fin mixed-RAG,
CLAUSE artifact, and other roles do not enter this policy. Tests:
`test_sp_prefetched_audit_completion.py`, source-prefetch and runtime-context suites.

For the same explicit inline/file-only designated Researcher contract,
`normalize_dr2_subagent_result` requires an actual final public payload before
accepting completion. Validate the final AI's matching original raw response or
its explicit artifact_content value, without extracting conclusions from prose,
cleaning nested wrappers into an answer, or trusting metadata/property claims.
A missing/invalid payload adds an honest original-audit/raw-final gap and keeps
partial/blocked, source, stop and bounded recovery handling. A schema-valid
payload alone cannot promote a partial audit. Mixed-RAG and artifact contracts
retain their existing behavior. Tests: `test_sp_schema_delivery.py` includes
native DelegateHandler-to-Central recovery after complete actual source reads.

The host-bound inline/file-only designated Researcher also uses the existing
two same-instance public-format corrections before normal partial recovery.
Propagate this eligibility from the actual task/contract, not model metadata;
mixed RAG and other inline roles remain excluded. Normalization retains actual
schema diagnostics alongside the missing-public-payload gap. Native guard stops
still suppress retries. During non-Central JSON corrections, temporarily remove
write_file/str_replace from that request, retain read tools, and request the
complete raw public value with single-layer JSON escaping. Never execute textual
tool envelopes, manufacture file evidence, or alter candidate bytes. Actual
successful native file delivery keeps its existing path and acceptance checks.
`collect_source_access` counts native ranged read output by its real newline
join semantics, preserving terminal blank lines (even an empty one-line read);
unbounded reads retain splitlines/EOF semantics and failure/truncation exclusions.
Tests: `test_sp_public_audit_format_recovery.py`, source-access, schema-delivery,
public-format and runtime-context suites.

`SPFinishAvailabilityMiddleware` adds transient feedback after an actual
recoverable FINISH rejection: preserve its native error, actual failed call's
reference/type fields, and bounded host-registered complete current-run
deliverable references. Ask the model to fix the control request or underlying
source/content work; never select an answer, fabricate a reference, promote
status, or bypass FinishHandler's real file/schema/source checks. Keep source
recovery and ordinary action budgets unchanged. No prior FINISH rejection means
no feedback. Tests: `test_sp_finish_control_feedback.py` exercises real rejected
and corrected FinishHandler calls, including a subsequently invalid artifact.

Source prefetch's `fits(..., extra)` applies the same requested reserve to the
exact tokenizer and native summarizer trigger. A lower summary threshold must
not admit a short placeholder without room for the actual native result/ref.
Budget pressure stops optional prefetch and returns control to the real audit;
never abort the executor merely because a result reference cannot fit. Use the
previously checked short unread marker as the final bounded representation. If
native tool context changed and even that marker no longer fits, remove only
the current unexposed host AI request, retain its actual execution in capture
with visibility=false, and leave all original model drafts/earlier source pairs
untouched. Tool charges, native summarization, source gaps, guard stops and
public-schema acceptance retain their ordinary behavior. Tests:
`test_sp_prefetch_budget_handoff.py` reproduces the former exception with the
real native summarizer and verifies model handoff and original-draft retention.

Reporter transient materialization checks the native report family, current
run, host-owned target_agent, partial/blocked status, and actual token_capped
stop (including the native alias). Only those draft bodies get a noncanonical
omitted-body marker with the unchanged artifact ID/path and actual status/stop;
never deduplicate, reconstruct, overwrite, or delete their stored content.
Valid noncapped partial and complete baselines, other runs, and other
specialists retain normal materialization. Reporter system guidance gives this
exception precedence over the generic preserve-baseline rule and requires
original-source reconstruction with optional native draft inspection, preserving
all distinct verified findings and quotations without a host-selected count.
Public artifact-array recovery follows current unfinished parent/source artifact
IDs through loop/error observations and memory compaction; a completed report
closes that ancestry. Observation-only legacy state retains its previous strict
latest-result scope. No source/format/FINISH acceptance or budget is changed.
`test_sp_capped_report_preview.py` exercises real persistence, byte/ref retention,
normal baseline controls, retry lineage, and complete/new-run boundaries.

RAG document results retain total/chunks/original content/source_coverage and
prepend a pagination header computed from the actual service total and requested
page_size. It reports actual returned_chunks, total_pages, has_more, next_page,
end_of_indexed_document, and out_of_range. These are transport facts only: an
empty out-of-range page does not certify earlier source visibility or a completed
audit. Cached wrappers receive the same header without rewriting their snapshot
or making another request. Shared source_audit_recovery_instruction exposes the
previous native gaps/result_ref for both file and RAG modes; only file mode
promises native file re-exposure. The next current-run designated RAG Researcher
also receives this instruction and reference directly, even if Central omits
them. Keep document scope, partial status, source/format/FINISH gates and budgets
unchanged. Regression tests: tests/test_dcc_native.py exercises real tool/cache
transport and the native source/audit gates; test_sp_agent_tools.py and
test_sp_rag_audit_recovery.py cover Central and actual delegated-task feedback.


Native public JSON format rejection also makes a current-run partial/blocked
Reporter draft noncanonical in its transient materialization. Use the actual
failed public_output_schema/json_artifact_syntax quality records and their gaps;
never infer malformed JSON by parsing a clipped preview. The next actual
Reporter task receives the native errors, unchanged draft references and
single-layer reconstruction guidance even when Central omits them. Preserve
verified distinct findings and complete source quotations; do not use damaged
escape sequences or merged fields as the mandatory baseline. Keep stored bytes,
references, schema, source gates, retry budgets and acceptance unchanged.
Schema-invalid textual tool-call envelopes cannot become public deliverables
through large-result fallback or explicit/nested artifact_content. Normalization
retains raw AI records, drops only the unexecuted-intent artifact promotion, and
keeps partial/blocked status with a concrete gap. Honest partial/blocked SP
failure envelopes still use ordinary native recovery. Public JSON that legitimately
quotes tool syntax remains valid. Bounded same-instance correction retains read
tools and requests the complete raw value; never execute/extract textual call
arguments, repair an answer on the host, or synthesize successful file evidence.
Tests: test_sp_malformed_public_draft_recovery.py covers real native persistence,
unchanged draft bytes/refs, failed validation previews, long/nested textual tool
intent, honest failure envelopes and same-instance bad JSON/tool-text/valid JSON
correction with the original AI history retained.

Loop detection must distinguish exact `read_file` start/end bounds, including
EOF vs a single line; coarse 200-line bucketing falsely rejects pagination.
The total-call ceiling admits exactly N calls, then caps excess calls. Preserve
real-repeat guards and incomplete-result surfacing. Regression anchors are
`test_loop_detection_middleware.py`; no planning or acceptance policy is changed.

Loop-call identity also preserves grep mode, limits and pagination arguments;
changing literal/regex mode or advancing a search page must not alias a repeat.

Offline callers may bind a trusted run-local action policy during graph execution. Explicit scoped delegation can supply a native stage and intermediate artifact type. Delegate and FINISH retain native tool permissions and ownership checks. Validated scoped artifact references may be exposed in control-tool results. Tool input and client state cannot install a policy.

The trusted optional run policy can return a rejected file-delivery decision to Central through recover_delivery_with_central. Its presence preserves Central role selection during artifact recovery. Native artifact identity, completion, schema validation and recovery limits still apply.

The DCC benchmark profile disables long-term memory updates and automatic injection; task-local MemoryStack remains enabled. Explicit recall actions are a separate control path.

`sp/evidence_quotes.py` provides optional diagnostic quotation feedback under
`SP_CLAUSE_QUOTE_REVIEW=1`. Scope it to the executor's validated `clause` Skill,
host-designated Reporter, exact two-string text/explanation array schema, artifact
JSON delivery, and the sole public uploads/document.txt requirement with no RAG
documents. Reconstruct only complete paired successful original read_file ranges
from this executor; hidden/unobserved prefetch, previews, truncation, missing lines
and conflicting snapshots yield `unavailable`. Existing source completion gates
are independent and unchanged. Whitespace normalization and permissive terminal
punctuation segmentation allow separate/reordered original sentences. This does
not establish sentence completeness, semantic truth, absence of false positives,
or official metric validity; abbreviation splits can under-detect alterations.
At most two same-instance model reviews follow ordinary native format checks and
guards. Never filter, repair, score or hard-reject a prediction using this heuristic.
Retain candidate bytes and host diagnostics under
AIMessage.additional_kwargs.sp_clause_quote_review, including in the exact matching
saved executor ai_messages entry (stream capture deduplicates by ID before hooks).
Review prompts are transient. Exhaustion keeps the original result and diagnostics;
native status/schema/source/stop gates remain authoritative. Tests:
`tests/test_sp_evidence_quotes.py` and `tests/test_sp_public_format_repair.py`.

Under the bound CLAUSE raw-final success transport, optional `write_file`
drafts do not trigger or consume quote feedback before the next model turn.
Reserve the existing two requests for eligible after_model final candidates,
including backed file receipts and explicit artifact_content finals. A final
file receipt still inspects successful native complete-array write arguments.
The independent before_model semantic draft pass is unchanged. Inspect only paired original tool messages, reuse native
write-success evidence, and never reread files on the host. A later append,
replacement or failed mutation invalidates the old candidate snapshot. File and
direct-final candidates share the same two-review scope/counter, including across
captured history. Feedback on file candidates asks the model to execute its own
full rewrite; the host never writes or replaces an artifact. Preserve native
partial/blocked, truncation, source, ownership, schema and stop handling.
`collect_quote_review_diagnostics` exports a status-only whitelist from saved
message annotations. Normalization discards model-authored claims for the reserved
artifact_metadata.clause_quote_review field and populates it only from this host
list. The outer raw-result observer emits `clause_quote_review` custom events with
action_id and diagnostic on specialist completion; no document, prediction or gold
text is included. This avoids relying on already-emitted step snapshots or final
Central messages. CPU graph tests cover format then quote feedback with original
source context, real tool execution/rewrite, bounded shared final attempts and metadata.
`tests/test_sp_quote_final_budget.py` covers raw/draft/raw and two-draft/raw
sequences, sync/async native graphs, final receipts/envelopes, unavailable source
and non-CLAUSE controls. Never add draft attempts to the final quote counter.

Memory-preflight prompts must follow the actual request's bound tools and defer
to required public-source audit, recovery and delivery workflows. Keep ordinary
new-conversation recall required when available; do not insert it after an audit
has begun. The audit-only binding and existing completion gates are unchanged.
Sync/async request coverage: `tests/test_sp_memory_preflight_availability.py`.

CLAUSE quote-review diagnostics may include `issues: [{index, reason}]` for
already-unmatched indices. Reasons are restricted to `unmatched_outer_wrapper`,
`unmatched_line_prefix`, and `not_verbatim_source`; classification reads only
the original observed public source. The first two require that the source
supports the text without that decoration. Keep feedback transient and export
only the reason whitelist, never replacement spans or arbitrary diagnostic text.
Native graph tests verify both feedback requests after an ignored first review.
Mock HTTP tests exercise sync/async `VllmChatModel` serialization through that
same native graph, retaining the source and both transient review requests.
For this same strictly bound CLAUSE quote-feedback path, require original source
evidence in text and the model's defect analysis in explanation. A repeated
mismatch asks the model to independently recheck the claim/context, select its
own supporting original evidence, or revise/withdraw a claim unsupported by its
own source-based judgment. A supplied contract's omission or defective definition
and a candidate quotation mismatch are not themselves missing required source or
mandatory evidence gaps. Preserve actual unavailable required sources and other
genuine unmet audit requirements as honest partial/blocked status. Do not provide
replacement passages, label a finding false, or delete/edit candidate bytes on
the host. Keep the failure schema, review counters and native acceptance unchanged.
tests/test_sp_clause_syntax_grammar.py exercises repeated ignored paraphrases via
real sync/async HTTP serialization, with the model's own correction, withdrawal,
partial/blocked outcomes and missing-source/other-scope controls preserved.

Initial public guidance is a distinct caller boundary from mid-run quote-review
feedback. `TaskMemoryMiddleware` anchors only the latest visible user message in
`user_request`; `build_handler_context_refs` uses that same complete message for
the delegated `original_query` and `latest_user_input`. Include required current
workflow guidance in that message. A separate first user prelude still reaches
Central's serialized HTTP request when `fresh_user_turn_after_terminal` is
omitted or false. Only a true flag invokes fresh-turn message isolation, which
removes the prelude from that request. The first state message may still reach
Reporter through `thread_first_user_input`, with whitespace compressed and a
2,400-character historical cap; do not describe it as entirely undelivered.
`tests/test_sp_public_guidance_boundary.py` covers sync/async native graph and
provider HTTP serialization with the flag omitted, false and true, plus actual
rendered Reporter task anchors and bounded historical guidance. These are
behavioral regression tests and do not change native production semantics.

`sp/semantic_review.py` adds an independently opt-in
`SP_CLAUSE_SEMANTIC_REVIEW=1` pass inside the already-installed
`PublicArtifactFormatRepairMiddleware`. Default is disabled. Share the existing
validated CLAUSE/Reporter/public array/single-source scope and unchanged ordinary
candidate/stop guards with quotation review. Run format correction first, one
semantic request next, then the existing independent two-request quotation
budget. Preserve the completed-Reporter Central tool restriction. Do not add a
second delegation, inference judge, gold lookup, category routing, finding cap,
host filtering or answer replacement.

The single semantic request must cover the public Skill's five alternative issue
families: ambiguity, inconsistency, misaligned terminology, omission and structural
flaws. Ground each in the document's readings, statements, terminology, internally
evidenced gaps or structure, respectively. Do not require every finding to be a
contradiction, import external checklists or force a category mix. Preserve model
judgment, all supported distinct findings and a genuine no-issue `[]` result.
Sync/async provider HTTP tests verify this scope reaches the same one-pass request
while empty/nonempty candidate bytes and the separate quote budget stay unchanged.

Host message annotations share one semantic budget per action across raw finals,
artifact_content, successful complete write_file and backed file receipts.
Parallel tool batches must anchor feedback after their last result without
changing any tool content. Actual file candidates retain internal write-call
lineage; an old receipt cannot claim a reviewed rewrite. Source reconstruction
uses paired complete successful original read_file ranges, including captured
native messages. Unavailable/conflicting source emits exhausted with attempt=0,
without a model request. A subsequent eligible candidate emits completed with
attempt=1; this is protocol completion, never a semantic correctness judgment.
Format recovery, reads and writes cannot reopen the once-per-action request.

`collect_semantic_review_diagnostics(..., finalize=True)` exports only status,
scope, attempt, candidate_kind, candidate_items and an enumerated reason. If a
requested review ends without a subsequent eligible candidate, append exhausted
with no_qualified_candidate_after_request. Normalization discards model-authored
artifact_metadata.clause_semantic_review and fills it only from host annotations;
the native raw-result observer emits matching content-free
type=clause_semantic_review events. Telemetry never changes acceptance, content
or status. Tests: test_sp_clause_semantic_review.py includes actual sync/async
native graphs, provider HTTP serialization, format/quote ordering, executed file
rewrites, source failures, reserved telemetry and default-disabled behavior.


Successful public-schema delivery selects the actual final assistant value,
including after an optional write_file or a conflicting artifact_content
property. normalize_dr2_subagent_result must retain those exact original bytes
and remove earlier created_paths only from the selected delivery metadata;
created_path_evidence still records the real executed writes. The ordinary
DelegateHandler fallback validates and persists that value at a new current-action
artifact path, leaving earlier optional files untouched. Do not select a raw
candidate from a receipt, unmatched final, pending tool call, invalid schema,
provider/native stop, or an unrelated role/contract. File receipts retain native
file ownership and registration priority, and source/partial/stop gates remain
independent. Tests: test_sp_public_final_delivery.py covers real sync/async native
review graphs, unchanged old files, malformed old files, exact final-byte
persistence, receipt controls and incomplete source evidence.

For an already-bound CLAUSE public-array Reporter with the validated clause
Skill, align the exact known legacy prepare_task file/envelope control block in
render_sp_subagent_prompt's detached model-facing fields with the raw-array
success transport. Cover both protocol.objective/task and original_issue (or
original_request) in the displayed task contract. File tools remain available
for source reads and optional drafts, followed by the complete current corrected
raw final. Do not mutate the host task/immutable contract, source artifact bodies,
findings, acceptance, review budgets or scoring. Do not heuristically rewrite
unknown similar user wording. Unbound, non-CLAUSE and other-role tasks preserve
their instructions. Tests: test_sp_clause_delivery_prompt.py checks exact-block
scope, unchanged source/host state, controls and sync/async real SubagentExecutor
builders through Vllm HTTP serialization.

SPFinishAvailabilityMiddleware also renders that exact CLAUSE control block in
the latest visible original user turn before any Central request branch, for
both initial and recovery calls. Authenticate the full original_issue (or
original_request fallback) suffix against the immutable contract and require the
same strict public CLAUSE schema/source/Skill scope. Preserve any workflow prefix
and message identity/metadata in a detached copy. Never rewrite arbitrary user
instructions, tool/source bodies, prior assistant messages or hidden task memory;
never mutate the authoritative contract, findings, acceptance or recovery budgets.
Tests: test_sp_clause_central_delivery_prompt.py covers real sync/async Vllm HTTP
serialization, initial/recovery delegation, exact scope and unchanged host state.
Its public Skill regression keeps all five discrepancy families supported;
only inconsistency requires comparing incompatible statements. Preserve the
Skill's whole-document review, verbatim evidence and delivery requirements.

`sp/syntax_grammar.py` is a default-disabled, executor-local final-request gate for
`SP_CLAUSE_SYNTAX_GRAMMAR=1`. Share the same gate instance between
`PublicArtifactFormatRepairMiddleware` and the innermost source-visibility
wrapper. Only a fresh native re-entry decision may register a private in-memory
nomination: format attempts 1/2 require a raw-array JSON syntax error; semantic
attempt 1 and quote attempts 1/2 require `candidate_kind=raw_final`. Do not infer
eligibility from serialized annotations, provider output or client metadata.
Bind each nomination to the actual candidate ID/content, consume it once and
reject changed candidates, unrelated later messages, old phase/attempts and stops.
The exact CLAUSE Reporter schema/Skill remains mandatory.
The innermost `SourcePrefetchVisibilityMiddleware` must
match all current source call args/results to captured native originals, reject
pending tools/conflicts/truncation, verify context headroom and obtain an explicit
`public_syntax_grammar_capability()=="sglang"` declaration. Never treat a prior
source-access ledger or a captured source absent from the current input as proof.
A skip preserves the existing request. A transient no-tools request reuses only
its already-budgeted final phase/attempt and permits the exact successful public
array or an ordinary partial/blocked envelope. File-write/receipt reviews and
ordinary tool continuations are not nominated; subsequent ordinary turns restore
their normal tools. Do not add calls or increase format/review budgets.
Preserve response bytes,
provider finish reasons, cancellation and all native budgets/acceptance gates.
`VllmChatModel` consumes the internal request marker and merges schema into SDK
`extra_body` so raw create is used instead of SDK.parse. Backend declaration is
separate from the opt-in flag and never inferred from URL/model names. Unsupported
providers, existing constraints and unverified source/context must retain the old
path. No host JSON repair, finding selection or gold lookup is permitted.
`syntax_repair_schema` copies the successful public schema and removes only the
known CLAUSE `text.pattern == r"\S"` from the provider copy. XGrammar 0.1.25
anchors that substring-search pattern to one serialized character and its pattern
branch can admit invalid JSON escaping. Use the standard string grammar instead;
do not normalize arbitrary patterns or alter the original contract/validator.
The syntax projection permits empty/blank strings, which the original host schema
must still reject after JSON decoding. Never equate grammar acceptance with a
valid artifact or substantive completion. CPU regression coverage uses the real
public contract, optional deployed XGrammar/local Qwen3 tokenizer, long-string
prefix masks, correct escaped/multiline/Unicode JSON and invalid raw quote/newline
rejection; set `SP_TEST_CLAUSE_GRAMMAR_TOKENIZER` to enable that compiler check.

Content-free `clause_syntax_grammar` observer events distinguish applied,
response_received and enumerated guard_skip, retaining both a response receipt and
a later skip on the same saved AI message. New records include only the host
request phase `format|semantic|quote`; old records without phase keep their
original shape. Provider receipt phase comes from the actual host request marker,
never model output. `stale_nomination` and `stopped` are safe enumerated skip
reasons. They never imply semantic validity or
actual deployed grammar compatibility. CPU/MockTransport regression coverage:
`tests/test_sp_clause_syntax_grammar.py`; explicit real-service entry:
`scripts/smoke_clause_syntax_grammar.py`. The probe starts from a synthetic malformed
fixture and uses the ordinary native format/review graph for real service outputs;
never call it a production model sample or a repair of an official prediction.
The probe's `model-responses.jsonl` must flush each real response immediately,
including its original content/finish reason and response_received diagnostic;
the final reviewed artifact alone cannot establish which grammar response was
received. Keep these runtime artifacts out of Git and raw text out of the
status-only report. Preserve existing calls and budgets; never add a retry just
to obtain a preferred probe outcome.

Portable native run-policy hooks remain inactive when `active_run_policy` is
unbound (`None`); neither tool metadata nor client state can bind the ContextVar.
Keep this integration independent of dataset strategies. Regression anchors in
`test_sp_native_run_policy.py` exercise context isolation, real delegate/FINISH
dispatch, and successful paired postwrite execution evidence; existing native
acceptance and loop-repeat guards remain required. Compare complete native Python
file inventories when synchronizing the embedded harness with its upstream.

Keep real synthetic service probes aligned with the prepared run
`enable_thinking` setting. `smoke_clause_syntax_grammar.py --enable-thinking`
and `run_probe(enable_thinking=True)` explicitly enable it; the default remains
false and the report records the actual boolean passed to the chat template.
CPU HTTP/CLI tests verify propagation only, not deployed grammar enforcement.

`source_character_fidelity_instruction` is prompt guidance only. Include it in
checked CLAUSE quote feedback and syntax-final requests that have independently
passed current-source verification. Source-internal fragments, punctuation and
OCR defects are audit content, not by themselves a missing-evidence decision.
Keep the matcher, schema, native acceptance and budgets unchanged; supply no
replacement quotation and retain genuine mandatory-gap partial/blocked exits.

`clause_audit_completion_instruction` is appended by the initial subagent renderer
only for the validated CLAUSE Skill, Reporter role and exact public-array/file
source contract. It defines completion of the requested audit of the supplied
document, including its defects, rather than completion or repair of that document.
Keep this outside the immutable task payload and source bodies. Missing source
access, task coverage and required execution still block completion; `[]` remains
valid after a completed audit finds no supported issue. Preserve all native
normalization, source-access, acceptance and status rules. Regression anchors:
`test_sp_clause_delivery_prompt.py` exercises initial real executor/provider HTTP
requests plus native empty-answer and unread-source/partial controls.

`sp/capped_repetition.py` is default-disabled by
`SP_CLAUSE_CAPPED_REPETITION_FEEDBACK`. Only the validated CLAUSE Reporter public
array/source contract qualifies. The native normalizer requires exact equality
of the raw result and captured final assistant content, actual provider
`length`/`max_tokens`, no final tool calls and the same bytes retained as a text
artifact without file-priority substitution. Counts live in the dedicated
host-derived `SPSubagentResult.capped_output_repetition` field, never in parsed
model artifact metadata. The delegate handler binds them to the actual written
artifact in its existing observe entry; recovery verifies current run, action,
artifact and unfinished status. Do not copy model claims into this field.
The scanner inspects at most 131072 raw characters and 128 samples, reporting
only high-variety 256-character fragments with eight non-overlapping repeats in
outputs of at least 8192 characters. Offsets/counts describe raw strings, not
findings or semantic duplicates. Preserve different issues sharing quotations.
Only append this bounded observation to the already-existing recovery guidance;
never repair/deduplicate an array, modify source/status/schema, alter canonical
previews, add a model call or increase any budget. No signal/provenance and the
disabled flag preserve the existing prompt. Regression anchor:
`tests/test_sp_capped_repetition.py` exercises captured cap provenance, spoofed
metadata, scope/no-signal controls and actual next-delegate artifact/byte/budget
preservation with synthetic outputs and no service requests.


`supplied_document_boundary_instruction` is shared prompt guidance for the
strictly bound CLAUSE initial audit, existing semantic review, and checked
quote/syntax-final source-fidelity paths. Inspect continuations across physical
newlines/page boundaries before judging a passage incomplete; preserve all source
characters, whitespace and intervening page text. Layout markers and file EOF
alone establish neither missing evidence nor substantive completion. Keep the
source matcher, real truncation/unread-range checks, partial/blocked exits,
acceptance and all review budgets unchanged; never infer or replace an answer.
`source_audit_recovery_instruction` labels prior `evidence_gaps` as reported
claims to revalidate against immutable task requirements and current original
native tool results, not host-verified missing source. This does not clear a gap
or override its existing status. Regression coverage in `test_sp_agent_tools.py`
checks the real next recovery with historical full coverage; native sync/async
HTTP tests in `test_sp_clause_syntax_grammar.py` preserve a synthetic cross-page
source and either a model-owned public array or honest partial final with the
same single semantic request. Initial/semantic prompt scope remains independently
covered by their existing renderer/provider tests.


`clause_current_source_visibility_note` shares `_exact_visible_source` and
`_complete_original` authentication with syntax-final gating, independently of
syntax opt-in. The innermost source-visibility middleware adds this transient
CLAUSE-only transport note when native prefetch settings exist and the final
request including the note fits the configured context/response budgets. Match
current call IDs, exact args, successful original result bodies and full 1..N
coverage against this executor's captured native pairs; never rely on a parent's
ledger or an old visibility flag. A matching complete original can coexist with
an out-of-range empty/error read beyond N; that read is not a missing required
range. Missing, changed, conflicting, failed, truncated, externalized or incomplete
proof cannot establish full visibility. Render the shared number-independent
`clause_source_ready_instruction` only after authentication and a successful
context check of the real input, including the separate system message, added
note and remaining tools for either read policy. Do not restate physical source
ranges or N+1 EOF claims in control notes; preserve actual native EOF ToolMessages.
The complete-source transport fact is independent of
`SP_CLAUSE_SOURCE_READY_NO_REREAD`: `0` retains native `read_file`/`grep`; `1` keeps
the existing suppression gates. If no source tool needs suppression, a verified
current-source fact may still render without claiming tools were removed.
Source defects and candidate-quote mismatches alone cannot establish missing
source, and source readiness does not establish substantive audit completion.
Keep source bodies, statuses, acceptance and all call/review budgets unchanged,
with no replacement quotations or automatic gap clearance.
For nominated syntax turns, append the same authenticated fact inside the existing
syntax-final note after tail validation; do not insert a new feedback name before
nomination checks. The existing final token count includes it. CPU sync/async
native HTTP and middleware controls in `test_sp_clause_syntax_grammar.py` cover
long physical lines, composed ranges plus real EOF, ordinary/semantic/quote/format
requests, genuine partial finals, unchanged tools/bodies/call counts, and invalid
current proof or unavailable context budgets. Fresh-process real native builder
tests in `test_sp_clause_delivery_prompt.py` cover both read-policy flags in
sync/async HTTP, a complete four-line original with its actual beyond-EOF result,
and unchanged model-owned complete/partial/blocked outputs.


Native SP `DR2SPExecutorProvider` step events include `message_observed_at`
from the same-process monotonic capture clock. Preserve the original message
payload, indices and UTC chronology. Test producer events in
`tests/test_sp_delegate_timing.py` without importing the training framework.

Disabled-memory cleanup must also run at the model-call boundary: resuming a
checkpoint at `model` skips `before_agent`. Reuse `_without_disabled_memory`
for both request messages and a copied request state. Publish persisted removals
through a separate `ExtendedModelResponse` command, after native history repair,
and repeat pure cleanup in sync/async `after_agent` for terminal error fallbacks.
Do not mutate caller state, model responses, structured output or other commands.
Unfinished graphs keep their checkpoint; every subsequent model attempt filters
it again. Regression tests use real checkpoint resume and denied transports.


Static detector tooling resolves the nearest complete backend workspace
(`backend/pyproject.toml`, `backend/packages/harness/pyproject.toml`, and
`backend/app`) before falling back to a Git root. Keep Git diff paths and
merge-base contents relative to that workspace, including when nested in a
larger repository. Regression tests assert that the supported workspace's
default scan directories exist and cover standalone Git, nested Git, worktree files and
source archives without invoking external services.


### Declared local prompt counting

Keep summarization's default estimator unless the selected main model explicitly
opts into `local_prompt_token_counting` and supplies
`local_prompt_token_counter()`. Reuse the counter for trigger and retention; do
not infer tokenizers from actor checkpoints or reuse an unverified wire format.
DCC's optional frozen-role declaration must remain local-only, text/Qwen3 scoped
and disabled by default. Final proxy checks include tools, reply reserve and
repair-prompt variants. Unsupported or oversized declared requests abort without
retry or tool replay, and real task cancellation takes priority over a local
budget marker. Keep tokenizer paths and live service evidence outside Git.
