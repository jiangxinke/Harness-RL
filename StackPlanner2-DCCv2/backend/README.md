# DeerFlow Backend

StackPlanner supports caller-controlled `non_interactive` execution. Automated
benchmarks disable human-question tools and keep unresolved evidence/verification
gaps as incomplete results; normal interactive callers retain their selected policy.

DeerFlow is a LangGraph-based AI super agent with sandbox execution, persistent memory, and extensible tool integration. The backend enables AI agents to execute code, browse the web, manage files, delegate tasks to subagents, and retain context across conversations - all in isolated, per-thread environments.

---

## Architecture

```
                        ┌──────────────────────────────────────┐
                        │          Nginx (Port 2026)           │
                        │      Unified reverse proxy           │
                        └───────┬──────────────────┬───────────┘
                                │
            /api/langgraph/*    │    /api/* (other)
            rewritten to /api/* │
                                ▼
               ┌────────────────────────────────────────┐
               │        Gateway API (8001)              │
               │        FastAPI REST + agent runtime    │
               │                                        │
               │ Models, MCP, Skills, Memory, Uploads,  │
               │ Artifacts, Threads, Runs, Streaming    │
               │                                        │
               │ ┌────────────────────────────────────┐ │
               │ │ Lead Agent                         │ │
               │ │ Middleware Chain, Tools, Subagents │ │
               │ └────────────────────────────────────┘ │
               └────────────────────────────────────────┘
```

**Request Routing** (via Nginx):
- `/api/langgraph/*` → Gateway LangGraph-compatible API - agent interactions, threads, streaming
- `/api/*` (other) → Gateway API - models, MCP, skills, memory, artifacts, uploads, thread-local cleanup
- `/` (non-API) → Frontend - Next.js web interface

---

## Core Components

### Lead Agent

The single LangGraph agent (`lead_agent`) is the runtime entry point, created via `make_lead_agent(config)`. It combines:

- **Dynamic model selection** with thinking and vision support
- **Middleware chain** for cross-cutting concerns (9 middlewares)
- **Tool system** with sandbox, MCP, community, and built-in tools
- **Subagent delegation** for parallel task execution
- **System prompt** with skills injection, memory context, and working directory guidance

For native StackPlanner delegations, Central marks data extraction, filtering,
calculation, and validation with `metadata.coder_task_kind="data_processing"`.
These tasks require observable execution evidence, but do not require repository
source patches or software tests. Software changes retain the existing source
and test acceptance rules; the task kind is preserved during recovery. Data
processing retains its validated execution tools even when no source patch is
required; software inspection stages keep their existing read-only restrictions. Reporter
language checks apply to narrative text, excluding source tables, code, and URLs.
Execution checks distinguish literal `|` characters in quoted arguments and data
script heredocs from shell pipelines. Pipelines without `pipefail` and commands
that mask exit status remain unverified; ambiguous nested shell syntax keeps the
conservative check.

Data-producing delegations that also read or inspect inputs retain Coder;
only read-only local inspection is routed to Perception. Incomplete reports
route explicit source/evidence gaps to Researcher and missing data execution
to Coder, then return to Reporter with the draft and new evidence references.
Existing software recovery retains its software acceptance contract. Recovery
limits apply to the current unresolved delegation chain: completed work by the
same role does not spend a later subtask's retries. Stage changes, intervening
roles, and memory compaction do not reset an unresolved chain. The handler owns
the persisted attempt counter; the overall Central action limit still applies.
If the user explicitly forbids questions, exhausted
report recovery ends with an incomplete draft and unresolved gaps, rather than
requesting human input or marking a partial artifact complete. Interactive
requests retain human escalation. Incomplete outcomes still require a later
successful native FINISH before benchmark scoring.

Subagents record unmet acceptance requirements in `artifact_metadata.evidence_gaps`
and non-blocking caveats in `artifact_metadata.disclosed_limitations`. A complete
result must have no blocking gaps; disclosed limitations remain in the artifact
and observation metadata without forcing another research pass. Source quality
and allowed missing-value markers follow the original task, without adding an
official-source-only requirement. Missing mandatory rows, unverified required
values, and failed execution or software checks still block completion.

The local host-bash path guard recognizes Python division and literal regex
arguments in supported Python `-c`/heredoc commands and `.py` heredoc writes,
HTML tag regex syntax, single `sed -n` print expressions (including ranges
such as `'/ASSERTIONS/,$p'`), and relative `./` paths. Actual file
path literals, traversal, shell substitution and unrecognized syntax retain
the conservative checks. Host bash remains opt-in and is not container isolation.

Research continuations retain every successful pass's full artifact body,
including long tables. Central summaries/previews and continuation prompt context
remain bounded; the prompt budget does not truncate persisted evidence.

Provider length limits, malformed subagent result contracts, and recovered evidence
previews are incomplete work, not accepted final deliverables. SP preserves the
available text and routes it through the existing bounded recovery workflow.
Chinese report checks exclude original citation labels in source sections.
Identifier checks ignore URL paths and distinguish required identifiers from
identifiers authorized by source inputs; a prior report cannot authorize its own
invented IDs. The host-bash guard also recognizes supported awk regex arguments
and HTML tag searches while retaining file operand checks. An explicit user
instruction not to ask questions is enforced at the ASK_HUMAN handler as well as
the recovery policy; missing evidence is not converted into successful completion.

### Middleware Chain

Middlewares execute in strict order, each handling a specific concern:

| # | Middleware | Purpose |
|---|-----------|---------|
| 1 | **ThreadDataMiddleware** | Creates per-thread isolated directories (workspace, uploads, outputs) |
| 2 | **UploadsMiddleware** | Injects newly uploaded files into conversation context |
| 3 | **SandboxMiddleware** | Acquires sandbox environment for code execution |
| 4 | **SummarizationMiddleware** | Reduces context when approaching token limits (optional) |
| 5 | **TodoListMiddleware** | Tracks multi-step tasks in plan mode (optional) |
| 6 | **TitleMiddleware** | Auto-generates conversation titles after first exchange |
| 7 | **MemoryMiddleware** | Queues conversations for async memory extraction |
| 8 | **ViewImageMiddleware** | Injects image data for vision-capable models (conditional) |
| 9 | **ClarificationMiddleware** | Intercepts clarification requests and interrupts execution (must be last) |

### Sandbox System

Per-thread isolated execution with virtual path translation:

- **Abstract interface**: `execute_command`, `read_file`, `write_file`, `list_dir`
- **Providers**: `LocalSandboxProvider` (filesystem) and `AioSandboxProvider` (Docker, in community/). Async runtime paths use async sandbox lifecycle hooks so startup, readiness polling, and release do not block the event loop. `AioSandboxProvider` validates active-cache and warm-pool containers during acquire/reuse, dropping definitively dead entries so a thread can provision a fresh sandbox after an unexpected container exit while keeping `get()` as an in-memory lookup. Backend health-check failures are treated as unknown, not dead, and a container that cannot be verified during discovery is simply not adopted (acquire falls through to create instead of failing).
- **Virtual paths**: `/mnt/user-data/{workspace,uploads,outputs}` → thread-specific physical directories
- **Skills path**: `/mnt/skills` → `deer-flow/skills/` directory
- **Skills loading**: Recursively discovers nested `SKILL.md` files under `skills/{public,custom}` and preserves nested container paths
- **SkillScan**: Native offline deterministic scanning runs before the LLM skill scanner on installs and agent-managed skill writes; `CRITICAL` findings block and warning findings become LLM context
- **File-write safety**: `str_replace` serializes read-modify-write per `(sandbox.id, path)` so isolated sandboxes keep concurrency even when virtual paths match
- **Tools**: `bash`, `ls`, `read_file`, `write_file`, `str_replace` (`write_file` overwrites by default and exposes `append` for end-of-file writes; `bash` is disabled by default when using `LocalSandboxProvider`; use `AioSandboxProvider` for isolated shell access)

### Subagent System

Async task delegation with concurrent execution:

- **Built-in agents**: `general-purpose` (full toolset) and `bash` (command specialist, exposed only when shell access is available)
- **Concurrency**: Max 3 subagents per turn, 15-minute timeout
- **Execution**: Background thread pools with status tracking and SSE events
- **Flow**: Agent calls `task()` tool → executor runs subagent in background → polls for completion → returns result

### Memory System

LLM-powered persistent context retention across conversations:

- **Automatic extraction**: Analyzes conversations for user context, facts, and preferences
- **Structured storage**: User context (work, personal, top-of-mind), history, and confidence-scored facts
- **Debounced updates**: Batches updates to minimize LLM calls (configurable wait time)
- **System prompt injection**: Top facts + context injected into agent prompts
- **Storage**: JSON file with mtime-based cache invalidation

### Tool Ecosystem

| Category | Tools |
|----------|-------|
| **Sandbox** | `bash`, `ls`, `read_file`, `write_file`, `str_replace` |
| **Built-in** | `present_files`, `ask_clarification`, `view_image`, `task` (subagent) |
| **Community** | Tavily (web search), Jina AI (web fetch), Crawl4AI (web fetch), Firecrawl (scraping), fastCRW (scraping), DuckDuckGo (image search) |
| **MCP** | Any Model Context Protocol server (stdio, SSE, HTTP transports) |
| **Skills** | Domain-specific workflows injected via system prompt |

### Gateway API

FastAPI application providing REST endpoints for frontend integration:

| Route | Purpose |
|-------|---------|
| `GET /api/models` | List available LLM models |
| `GET/PUT /api/mcp/config` | Manage MCP server configurations |
| `POST /api/mcp/cache/reset` | Reset cached MCP tools so they reload on next use |
| `GET/PUT /api/skills` | List and manage skills |
| `POST /api/skills/install` | Install skill from `.skill` archive |
| `GET /api/memory` | Retrieve memory data |
| `POST /api/memory/reload` | Force memory reload |
| `GET /api/memory/config` | Memory configuration |
| `GET /api/memory/status` | Combined config + data |
| `POST /api/threads/{id}/uploads` | Upload files (auto-converts PDF/PPT/Excel/Word to Markdown, rejects directory paths, auto-renames duplicate filenames in one request) |
| `GET /api/threads/{id}/uploads/list` | List uploaded files |
| `DELETE /api/threads/{id}` | Delete DeerFlow-managed local thread data after LangGraph thread deletion; unexpected failures are logged server-side and return a generic 500 detail |
| `GET /api/threads/{id}/artifacts/{path}` | Serve generated artifacts |

### IM Channels

The IM bridge supports Feishu, Slack, and Telegram. Slack and Telegram still use the final `runs.wait()` response path, while Feishu now streams through `runs.stream(["messages-tuple", "values"])` and updates a single in-thread card in place.

For Feishu card updates, DeerFlow stores the running card's `message_id` per inbound message and patches that same card until the run finishes, preserving the existing `OK` / `DONE` reaction flow.

---

## Quick Start

### Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) package manager
- API keys for your chosen LLM provider

### Installation

```bash
cd deer-flow

# Copy configuration files
cp config.example.yaml config.yaml

# Install backend dependencies
cd backend
make install
```

### Configuration

Edit `config.yaml` in the project root:

```yaml
models:
  - name: gpt-4o
    display_name: GPT-4o
    use: langchain_openai:ChatOpenAI
    model: gpt-4o
    api_key: $OPENAI_API_KEY
    supports_thinking: false
    supports_vision: true

  - name: gpt-5-responses
    display_name: GPT-5 (Responses API)
    use: langchain_openai:ChatOpenAI
    model: gpt-5
    api_key: $OPENAI_API_KEY
    use_responses_api: true
    output_version: responses/v1
    supports_vision: true
```

Set your API keys:

```bash
export OPENAI_API_KEY="your-api-key-here"
```

### Running

**Full Application** (from project root):

```bash
make dev  # Starts Gateway + Frontend + Nginx
```

Access at: http://localhost:2026

**Backend Only** (from backend directory):

```bash
# Gateway API + embedded agent runtime
make dev
```

Direct access: Gateway at http://localhost:8001

**Terminal Workbench (TUI)** — a terminal-native UI over the embedded harness,
no services required:

```bash
uv pip install 'deerflow-harness[tui]'   # optional 'textual' dependency
deerflow                                 # launch the TUI
deerflow --print "summarize this repo"   # headless one-shot
```

Sessions opened in the TUI appear in the Web UI sidebar (it writes the shared
`threads_meta` store under the local default user). See [docs/TUI.md](docs/TUI.md).

---

## Project Structure

```
backend/
├── packages/harness/           # deerflow-harness package (import: deerflow.*)
│   └── deerflow/
│       ├── agents/             # Agent system
│       │   ├── lead_agent/     # Main agent (factory, prompts)
│       │   ├── middlewares/    # Middleware components
│       │   ├── memory/         # Memory extraction & storage
│       │   └── thread_state.py # ThreadState schema
│       ├── sandbox/            # Sandbox execution
│       │   ├── local/          # Local filesystem provider
│       │   ├── sandbox.py      # Abstract interface
│       │   ├── tools.py        # bash, ls, read/write/str_replace
│       │   └── middleware.py   # Sandbox lifecycle
│       ├── subagents/          # Subagent delegation
│       │   ├── builtins/       # general-purpose, bash agents
│       │   ├── executor.py     # Background execution engine
│       │   └── registry.py     # Agent registry
│       ├── tools/builtins/     # Built-in tools
│       ├── mcp/                # MCP protocol integration
│       ├── models/             # Model factory
│       ├── skills/             # Skill discovery & loading
│       ├── config/             # Configuration system
│       ├── runtime/            # Embedded run execution (RunManager, StreamBridge)
│       ├── persistence/        # Checkpointer/store engines & schema migrations
│       ├── guardrails/         # Pre-tool-call authorization providers
│       ├── tracing/            # Tracer factory & trace metadata
│       ├── uploads/            # Uploads manager
│       ├── tui/                # Terminal UI (`deerflow` console script)
│       ├── community/          # Community tools & providers
│       ├── reflection/         # Dynamic module loading
│       └── utils/              # Utilities
├── app/                        # FastAPI Gateway + IM channels (import: app.*)
│   ├── gateway/                # Gateway API
│   │   ├── app.py              # Application setup
│   │   └── routers/            # Route modules
│   └── channels/               # IM channel integrations
├── docs/                       # Documentation
├── tests/                      # Test suite
├── langgraph.json              # LangGraph graph registry for tooling/Studio compatibility
├── pyproject.toml              # Python dependencies
├── Makefile                    # Development commands
└── Dockerfile                  # Container build
```

`langgraph.json` is not the default service entrypoint.  The scripts and Docker
deployments run the Gateway embedded runtime; the file is kept for LangGraph
tooling, Studio, or direct LangGraph Server compatibility.

---

## Configuration

### Main Configuration (`config.yaml`)

Place in project root. Config values starting with `$` resolve as environment variables.

Key sections:
- `models` - LLM configurations with class paths, API keys, thinking/vision flags
- `tools` - Tool definitions with module paths and groups
- `tool_groups` - Logical tool groupings
- `sandbox` - Execution environment provider
- `skills` - Skills directory paths
- `title` - Auto-title generation settings
- `summarization` - Context summarization settings
- `subagents` - Subagent system (enabled/disabled)
- `memory` - Memory system settings (enabled, storage, debounce, facts limits)

Provider note:
- `models[*].use` references provider classes by module path (for example `langchain_openai:ChatOpenAI`).
- If a provider module is missing, DeerFlow now returns an actionable error with install guidance (for example `uv add langchain-google-genai`).

### Extensions Configuration (`extensions_config.json`)

MCP servers and skill states in a single file:

```json
{
  "mcpServers": {
    "github": {
      "enabled": true,
      "type": "stdio",
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-github"],
      "env": {"GITHUB_TOKEN": "$GITHUB_TOKEN"}
    },
    "secure-http": {
      "enabled": true,
      "type": "http",
      "url": "https://api.example.com/mcp",
      "oauth": {
        "enabled": true,
        "token_url": "https://auth.example.com/oauth/token",
        "grant_type": "client_credentials",
        "client_id": "$MCP_OAUTH_CLIENT_ID",
        "client_secret": "$MCP_OAUTH_CLIENT_SECRET"
      }
    }
  },
  "skills": {
    "pdf-processing": {"enabled": true}
  }
}
```

### Environment Variables

- `DEER_FLOW_CONFIG_PATH` - Override config.yaml location
- `DEER_FLOW_EXTENSIONS_CONFIG_PATH` - Override extensions_config.json location
- Model API keys: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `DEEPSEEK_API_KEY`, etc.
- Tool API keys: `TAVILY_API_KEY`, `GITHUB_TOKEN`, etc.

### LangSmith Tracing

DeerFlow has built-in [LangSmith](https://smith.langchain.com) integration for observability. When enabled, all LLM calls, agent runs, tool executions, and middleware processing are traced and visible in the LangSmith dashboard.

**Setup:**

1. Sign up at [smith.langchain.com](https://smith.langchain.com) and create a project.
2. Add the following to your `.env` file in the project root:

```bash
LANGSMITH_TRACING=true
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_API_KEY=lsv2_pt_xxxxxxxxxxxxxxxx
LANGSMITH_PROJECT=xxx
```

**Legacy variables:** The `LANGCHAIN_TRACING_V2`, `LANGCHAIN_API_KEY`, `LANGCHAIN_PROJECT`, and `LANGCHAIN_ENDPOINT` variables are also supported for backward compatibility. `LANGSMITH_*` variables take precedence when both are set.

### Langfuse Tracing

DeerFlow also supports [Langfuse](https://langfuse.com) observability for LangChain-compatible runs.

Add the following to your `.env` file:

```bash
LANGFUSE_TRACING=true
LANGFUSE_PUBLIC_KEY=pk-lf-xxxxxxxxxxxxxxxx
LANGFUSE_SECRET_KEY=sk-lf-xxxxxxxxxxxxxxxx
LANGFUSE_BASE_URL=https://cloud.langfuse.com
```

If you are using a self-hosted Langfuse deployment, set `LANGFUSE_BASE_URL` to your Langfuse host.

### Dual Provider Behavior

If both LangSmith and Langfuse are enabled, DeerFlow initializes and attaches both callbacks so the same run data is reported to both systems.

If a provider is explicitly enabled but required credentials are missing, or the provider callback cannot be initialized, DeerFlow raises an error when tracing is initialized during model creation instead of silently disabling tracing.

**Docker:** In `docker-compose.yaml`, tracing is disabled by default (`LANGSMITH_TRACING=false`). Set `LANGSMITH_TRACING=true` and/or `LANGFUSE_TRACING=true` in your `.env`, together with the required credentials, to enable tracing in containerized deployments.

---

## Development

### Commands

```bash
make install    # Install dependencies
make dev        # Run Gateway API + embedded agent runtime (port 8001)
make gateway    # Run Gateway API without reload (port 8001)
make lint       # Run linter (ruff)
make format     # Format code (ruff)
make detect-blocking-io  # Inventory blocking IO that may block the backend event loop
make migrate-rev MSG="..."  # Autogenerate a new alembic revision against the live ORM models
```

### Schema Migrations

DeerFlow's application tables (`runs`, `threads_meta`, `feedback`, `users`,
`run_events`, and the `channel_*` tables) are owned by alembic. The Gateway
runs `alembic upgrade head` automatically on startup via
`bootstrap_schema(engine, backend=...)`, so operators do not run `alembic`
manually in production. Bootstrap is concurrency-safe (Postgres advisory lock
across processes; per-engine `asyncio.Lock` inside one SQLite process) and
idempotent against pre-existing schemas (empty / legacy / versioned).

When you add or change an ORM model, ship the change as a new revision under
`packages/harness/deerflow/persistence/migrations/versions/`:

```bash
make migrate-rev MSG="add foo column to runs"
```

The target invokes `scripts/_autogen_revision.py`, which builds a fresh temp
SQLite at `head` and diffs the live models against it — so a clean checkout
does not need a pre-existing `./data/deerflow.db`. Review the generated file
and switch raw `op.add_column` / `op.drop_column` calls to the idempotent
helpers in `migrations/_helpers.py` before committing. There is no
`make migrate` / `make migrate-stamp` target on purpose — Gateway startup is
the only execution path, which keeps operational mistakes off the table. See
`backend/CLAUDE.md` (Schema Migrations) for the full design.

### Code Style

- **Linter/Formatter**: `ruff`
- **Line length**: 240 characters
- **Python**: 3.12+ with type hints
- **Quotes**: Double quotes
- **Indentation**: 4 spaces

### Testing

```bash
uv run pytest
```

`make detect-blocking-io` statically scans backend business code for blocking
IO that may run on the backend event loop and is not test-coverage-bound. It
prints a concise summary for human review and writes complete JSON findings to
`.deer-flow/blocking-io-findings.json` at the repository root (regardless of
whether the target is invoked from the repo root or from `backend/`). JSON
findings include both broad IO category and review-oriented fields such as
`priority`, `location`, `blocking_call`, `event_loop_exposure`, `reason`, and
`code`. `priority` is a deterministic review ordering from the operation type,
not proof of a bug. Bare-name same-file calls are resolved by function name,
so duplicate helper names in one file can conservatively over-report async
reachability.

---

## Technology Stack

- **LangGraph** (1.0.6+) - Agent framework and multi-agent orchestration
- **LangChain** (1.2.3+) - LLM abstractions and tool system
- **FastAPI** (0.115.0+) - Gateway REST API
- **langchain-mcp-adapters** - Model Context Protocol support
- **agent-sandbox** - Sandboxed code execution
- **markitdown** - Multi-format document conversion
- **tavily-python** / **firecrawl-py** - Web search and scraping

---

## Documentation

- [Configuration Guide](docs/CONFIGURATION.md)
- [Architecture Details](docs/ARCHITECTURE.md)
- [API Reference](docs/API.md)
- [File Upload](docs/FILE_UPLOAD.md)
- [Path Examples](docs/PATH_EXAMPLES.md)
- [Context Summarization](docs/summarization.md)
- [Plan Mode](docs/plan_mode_usage.md)
- [Setup Guide](docs/SETUP.md)

---

## License

See the [LICENSE](../LICENSE) file in the project root.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidelines.

The main integration replaces the earlier Researcher 256/40 and other-role 20-call policy: graph steps and tool budgets are independent, with built-in 480 graph steps (subject to explicit overrides), at most 50 tool calls and 8 searches per child, and a shared atomic 200-call default per run. DCC Reporter overrides remain effective. Record this budget change when comparing experiments.

DCC compatibility: `task_kind` is the canonical coder contract; legacy `coder_task_kind` remains accepted. Audit findings such as a violated cap are valid data results when execution succeeds. Runtime errors, masked failures and unmet verification still block completion.

### Opt-in CLAUSE syntax decoding

`SP_CLAUSE_SYNTAX_GRAMMAR=1` permits constrained decoding on existing native
format-repair and raw-final semantic/quotation review turns. It requires a trusted provider capability
`syntax_grammar_backend="sglang"`; ordinary providers and undeclared backends keep
the existing path. Only the exact public CLAUSE Reporter array contract qualifies.
The final request must still contain complete original native source reads,
matched to this executor's captured call arguments and result bytes, with no
pending tools and verified context headroom. Otherwise the ordinary repair runs.

Each qualifying request temporarily has no tools and accepts either the exact public
array or the existing native partial/blocked envelope with concrete gaps. Ordinary
turns and file-delivery reviews keep their tool access. Sampling, call/turn/token
budgets, source/status checks and original response bytes are preserved. Schema
is carried through raw `create` via `extra_body`, preserving ordinary length
handling. An executor-local host nomination binds each actual candidate to its
existing phase/attempt; serialized model/client annotations cannot nominate or
replay a turn. Native format (two), semantic (one) and quotation (two) correction
budgets remain unchanged; no call or review is added. `clause_syntax_grammar`
events contain only status, action scope, phase (`format`, `semantic`, `quote`),
attempt, declared backend and an enumerated skip reason. Legacy records without
phase retain their original shape. An `applied` event proves
the request gate ran; it does not prove service-side grammar compatibility or
answer correctness.

The provider receives a syntax-only copy of the successful array schema. Only
CLAUSE's known `text.pattern = \S` is omitted from that copy: XGrammar 0.1.25
matches it against the entire serialized string, forcing one-character quotations.
Its pattern branch also mishandles escaping; the standard JSON string grammar
preserves valid escaping and allows complete original passages. Every other
schema field is preserved. The original task/host schema is unchanged and still
rejects empty or whitespace-only `text` after JSON decoding. Provider grammar
acceptance is a wider language and never establishes native success. Unknown
patterns are not rewritten. An optional CPU regression uses the deployed
XGrammar and a local Qwen3 tokenizer; set `SP_TEST_CLAUSE_GRAMMAR_TOKENIZER` when
running `tests/test_sp_clause_syntax_grammar.py`.

When complete original evidence has been checked, quotation feedback distinguishes
defects in that document from a missing mandatory source. It asks the model to
preserve source characters, compare decoded `text` against the original native
read, and encode JSON once. It supplies no replacement quotation and retains
partial/blocked delivery for genuinely unresolved mandatory requirements.

The bound CLAUSE Reporter's initial task also defines completion as reading the
required evidence, covering the requested audit and delivering supported findings.
Defects in the supplied document belong in findings; the audit does not require
repairing the document or supplying missing business facts. A completed audit may
return `[]`, while incomplete source access, coverage or required checks retain
the native partial/blocked path. Other roles and public contracts keep their prompts.

Use the explicit synthetic real-service probe before a new protocol run; it does
not touch production artifacts or choose a replacement answer:

```bash
SP_CLAUSE_SYNTAX_GRAMMAR=1 PYTHONPATH=packages/harness:. \
  python scripts/smoke_clause_syntax_grammar.py \
  --base-url http://localhost:30000/v1 --model Qwen3-30B-A3B \
  --tokenizer /path/to/local/tokenizer --syntax-grammar-backend sglang \
  --mode repair --output-dir /path/to/diagnostics/repair
```

Run `--mode partial` separately to exercise the honest failure exit. For
`--mode length --max-tokens 1`, the probe preserves the actual truncated bytes
and requires native `token_capped`; if length is not reached it reports that
fact and makes no retry. The initial malformed candidate is explicitly a public
synthetic fixture; all subsequent model responses come from the specified
service. `final.txt` preserves final UTF-8 bytes. `model-responses.jsonl` flushes
each actual service response's original content, finish reason and grammar
diagnostic immediately, so later review changes or errors cannot hide the
grammar round's raw output. It saves no request body. `report.json` contains only
native status and review diagnostics. CPU MockTransport tests verify plumbing, not the
deployed grammar compiler; actual service compatibility remains a separate check.

Native loop detection preserves exact file-read bounds and grep mode, limits and
pagination arguments, so distinct reads/search pages do not consume repeat-call
allowances. The total-call ceiling and repeated-call guards still apply. Trusted
Python callers may optionally bind a run-local policy for scoped delegation and
additional delivery checks; ordinary runs leave that policy unbound and retain
the existing native routing, recovery and acceptance behavior. Dataset-specific
strategies are maintained separately from these portable native hooks.

The synthetic syntax probe accepts `--enable-thinking` to match a target run
whose chat template enables thinking. Omitting it preserves the existing false
default. The corresponding `run_probe(enable_thinking=...)` setting reaches every
service request and is recorded as `enable_thinking` in `report.json`; compare
that setting with the prepared evaluation before interpreting service probes.

`SP_CLAUSE_CAPPED_REPETITION_FEEDBACK=1` optionally adds a bounded raw-output
repetition observation to an existing CLAUSE Reporter recovery; it is off by
default. Declare this setting for a new run consistently in training/evaluation.
It requires the actual final captured `length`/`max_tokens` response to match the
unchanged capped text artifact. For outputs of at least 8192 characters, it
inspects at most the first 131072 characters and 128 sampled 256-character
fragments, reporting only a fragment with at least eight non-overlapping repeats.
Whitespace and low-variety fragments are excluded. The next recovery receives
only the fragment length, repeat count and first three raw character offsets,
bound to the actual current artifact. These are not semantic finding counts:
different supported issues may share one quotation and must remain distinct.
The host neither deduplicates nor supplies quotations or replacement answers;
original bytes, partial status, source/schema checks, calls and budgets remain
unchanged. Missing provenance or no strong signal retains the ordinary prompt.

Benchmark hosts may opt into a computational file auditor: an immutable inline
public contract can designate `coder` with `task_kind="data_processing"` for
original local files and no retrieval IDs. Native tools then permit arithmetic
and parsing, and require successful execution evidence alongside full source
reads and the actual final public payload. Conflicting model software flags
cannot change the host's data task. Researcher permissions stay intact. The
default uses the original auditor; RAG and CLAUSE do not support this override.
RL train/eval configuration records `public_file_auditor` and checks original
source bytes at execution boundaries. This option has offline regression
coverage; it has no measured benchmark accuracy gain yet.
The computational auditor is explicitly instructed to run a relevant native
bash calculation, parsing step or verification before its raw final answer.
Source prefetch and grep supply evidence but do not fulfil the existing Coder
execution requirement. An actual successful tool result is still required;
unsupported execution stays incomplete within the native recovery budgets.
Its execution guidance recommends short direct commands and quoted heredocs for
multiline Python, with real line breaks in the decoded tool argument. Shell
pipelines, status-masking suffixes and nested substitutions can obscure failures
or break quoting; they do not justify bypassing native execution verification.
It also recommends Python's standard library because optional analysis packages
may be unavailable in the command interpreter's environment.

Local bash accepts relative XML descendant selectors such as
`.//link:definitionArc` without mistaking their second slash for an absolute
file path. Leading absolute paths, including `//etc/passwd`, retain the
ordinary path checks. This only corrects command validation; XML parsing,
source coverage, execution results and answer correctness still need checking.

### Memory isolation on checkpoint resume

Training and independent evaluation disable both persistent-memory switches.
Dedicated hidden memory from older checkpoints is filtered at each model call,
including direct model-node resume. Native history repair and terminal provider
fallback preserve that cleanup without changing user messages or task memory.
Interrupted or failed runs can retain their old checkpoint until they resume;
a new isolated run does not cancel another run's queued memory updates.


### Explicit local prompt counters

Summarization uses its existing estimate unless the main model explicitly sets
`local_prompt_token_counting: true` and provides a callable
`local_prompt_token_counter()`. The middleware reuses that counter for trigger and
retention decisions. Missing declared capability fails configuration.

The DCC training proxy exposes this capability only for explicitly declared frozen
Qwen3 roles. Its final request check also includes current tool schemas, reply
reserve, safety margin and the provider's bounded repair prompt. Only supported
text chat-completions with a matching local default template are covered;
reasoning content, multimodal inputs and custom templates are rejected before
transport. The caller owns service/template identity. A failed local budget does
not authorize truncation, answer-budget reduction or tool replay. See the parent
training README for the private application declaration.

The async proxy offloads only its final optional local check to the existing
executor and checks abort again before creating a request. Cancellation does not
force-stop a running counter thread. History trigger/retention counting and
synchronous calls retain their current execution behavior.
