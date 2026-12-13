"""Host prefetch exposes actual public source tools within an exact token cap."""

import json
import os

import pytest
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool

from deerflow.sp.source_access import collect_source_access, merge_source_access, source_access_gaps
from deerflow.sp.source_prefetch import SourcePrefetchSettings, mark_prefetch_model_visibility, prefetch_public_sources


def _counter(messages, tools):
    # Deliberately conservative fake tokenizer for deterministic budget tests.
    return sum(len(str(message.content)) + len(str(getattr(message, "tool_calls", []))) + 20 for message in messages) + len(str(tools))


def _settings(context=12000):
    return SourcePrefetchSettings(tokenizer="PRIVATE_TOKENIZER_PATH", context_tokens=context, response_tokens=1024)


def test_prefetch_is_opt_in_and_requires_explicit_private_budget_configuration():
    assert SourcePrefetchSettings.from_config({}) is None
    assert SourcePrefetchSettings.from_config({"sp_source_prefetch_enabled": "false"}) is None
    with pytest.raises(ValueError):
        SourcePrefetchSettings.from_config({"sp_source_prefetch_enabled": True})
    settings = SourcePrefetchSettings.from_config({"sp_source_prefetch_enabled": True, "sp_source_prefetch_tokenizer": "private", "sp_source_prefetch_context_tokens": 73728, "sp_source_prefetch_response_tokens": 16384})
    assert settings.context_tokens == 73728


def test_token_counter_includes_real_chat_template_tools_and_generation_prefix(monkeypatch):
    from deerflow.sp import source_prefetch

    captured = {}

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            captured.update(messages=messages, **kwargs)
            return [1, 2, 3]

    @tool("read_file")
    def read_file(path: str) -> str:
        """Read the actual public source."""
        return "source"

    monkeypatch.setattr(source_prefetch, "_cached_tokenizer", lambda _: Tokenizer())
    assert source_prefetch.count_source_prompt_tokens([HumanMessage(content="Audit")], [read_file], _settings(), False) == 3
    assert captured["tools"][0]["function"]["name"] == "read_file"
    assert captured["add_generation_prompt"] is True
    assert captured["enable_thinking"] is False


@pytest.mark.parametrize("shape", ["list", "batched_list", "encoding", "batched_encoding", "multiple_sequences"])
def test_token_counter_counts_one_input_sequence_instead_of_encoding_fields(monkeypatch, shape):
    from transformers import BatchEncoding

    from deerflow.sp import source_prefetch

    ids = list(range(17))
    result = ids
    if shape == "batched_list":
        result = [ids]
    elif shape == "encoding":
        result = BatchEncoding({"input_ids": ids, "attention_mask": [1] * len(ids)})
    elif shape == "batched_encoding":
        result = BatchEncoding({"input_ids": [ids], "attention_mask": [[1] * len(ids)]})
    elif shape == "multiple_sequences":
        result = BatchEncoding({"input_ids": [ids, ids], "attention_mask": [[1] * len(ids)] * 2})

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return result

    monkeypatch.setattr(source_prefetch, "_cached_tokenizer", lambda _: Tokenizer())
    if shape == "multiple_sequences":
        with pytest.raises(ValueError, match="one.*sequence"):
            source_prefetch.count_source_prompt_tokens([HumanMessage(content="Audit original public evidence")], [], _settings(), False)
    else:
        assert source_prefetch.count_source_prompt_tokens([HumanMessage(content="Audit original public evidence")], [], _settings(), False) == len(ids)


@pytest.mark.skipif(not os.environ.get("SP_TEST_QWEN_TOKENIZER"), reason="Set SP_TEST_QWEN_TOKENIZER to an existing local Qwen tokenizer")
def test_token_counter_matches_actual_local_qwen_input_ids_with_multiple_tools():
    from langchain_core.messages import convert_to_openai_messages
    from langchain_core.utils.function_calling import convert_to_openai_tool
    from transformers import AutoTokenizer

    from deerflow.sp.source_prefetch import count_source_prompt_tokens

    @tool("read_file")
    def read_file(path: str, start_line: int, end_line: int) -> str:
        """Read the specified original public file lines."""
        return ""

    @tool("grep")
    def grep(path: str, pattern: str) -> str:
        """Search the specified original public file."""
        return ""

    path = os.environ["SP_TEST_QWEN_TOKENIZER"]
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    messages = [HumanMessage(content="Read the complete original evidence, then perform the requested audit.")]
    tools = [read_file, grep]
    ids = tokenizer.apply_chat_template(convert_to_openai_messages(messages), tools=[convert_to_openai_tool(tool) for tool in tools], tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False)
    assert len(ids) > 2
    settings = SourcePrefetchSettings(tokenizer=path, context_tokens=32768, response_tokens=2048)
    assert count_source_prompt_tokens(messages, tools, settings, False) == len(ids)
    assert count_source_prompt_tokens(messages, [read_file], settings, False) < len(ids)


@pytest.mark.asyncio
async def test_real_native_tool_results_establish_only_public_required_source_reads():
    calls = []

    @tool("read_file")
    def read_file(path: str, description: str, start_line: int, end_line: int) -> str:
        """Read exact native source lines."""
        calls.append((path, start_line, end_line))
        return "first original line\nsecond original line"

    @tool("ragflow_retrieve")
    def retrieve(question: str, document_id: str, page: int, page_size: int) -> str:
        """Read original scoped document chunks."""
        calls.append((document_id, page, page_size))
        return json.dumps(
            {
                "chunks": [{"content": "original indexed evidence"}],
                "source_coverage": {"mode": "document", "document_id": document_id, "page": page, "page_size": page_size, "total": 1, "returned": 1, "chunk_ids": ["original-chunk"], "document_bytes": 25},
            }
        )

    required = {"files": [{"path": "/mnt/user-data/uploads/rules.txt", "total_lines": 2}], "document_ids": ["scoped-document"]}
    state = {"messages": [HumanMessage(content="Audit original sources.")]}
    captured = []
    await prefetch_public_sources(
        state=state, tools=[read_file, retrieve], middlewares=[], config={}, context={}, settings=_settings(), contract={"source_requirements": required}, capture=lambda pair: captured.extend(pair), token_counter=_counter
    )
    recorded = [message.model_dump() for message in captured]
    assert source_access_gaps({"sp_task_contract": {"source_requirements": required}, "sp_source_access": collect_source_access(recorded)})
    mark_prefetch_model_visibility(state["messages"], recorded)
    access = collect_source_access(recorded)
    assert source_access_gaps({"sp_task_contract": {"source_requirements": required}, "sp_source_access": access}) == []
    assert calls == [("/mnt/user-data/uploads/rules.txt", 1, 2), ("scoped-document", 1, 100)]
    assert len(captured) == 4
    assert all(message.additional_kwargs.get("sp_host_source_prefetch") for message in captured)
    assert "PRIVATE_TOKENIZER_PATH" not in str(state)


def test_summarized_or_clipped_prefetch_is_not_proof_of_model_visible_original():
    from langchain_core.messages import AIMessage, ToolMessage

    call = AIMessage(content="Host source read", tool_calls=[{"name": "read_file", "args": {"path": "/mnt/user-data/uploads/rules.txt"}, "id": "call"}])
    result = ToolMessage(content="first\nsecond", name="read_file", tool_call_id="call", additional_kwargs={"sp_host_source_prefetch": True})
    saved = [call.model_dump(), result.model_dump()]
    mark_prefetch_model_visibility([HumanMessage(content="Summary of the source")], saved)
    assert collect_source_access(saved)["reads"] == {}
    mark_prefetch_model_visibility([call, result.model_copy(update={"content": "short preview"})], saved)
    assert collect_source_access(saved)["reads"] == {}
    mark_prefetch_model_visibility([call, result], saved)
    assert collect_source_access(saved)["reads"] == {"/mnt/user-data/uploads/rules.txt": [[1, 2]]}


@pytest.mark.asyncio
async def test_missing_allowed_tools_and_nonpublic_paths_are_never_broadened():
    state = {"messages": [HumanMessage(content="Audit sources.")]}
    required = {"files": [{"path": "/private/labels.json", "total_lines": 2}], "document_ids": ["doc"]}
    await prefetch_public_sources(state=state, tools=[], middlewares=[], config={}, context={}, settings=_settings(), contract={"source_requirements": required}, token_counter=_counter)
    assert len(state["messages"]) == 1
    assert collect_source_access([m.model_dump() for m in state["messages"]]) == {"reads": {}, "pages": []}


@pytest.mark.asyncio
async def test_oversized_and_truncated_reads_keep_context_bounded_without_full_proof(tmp_path):
    @tool("read_file")
    def read_file(path: str, description: str, start_line: int, end_line: int) -> str:
        """Read a large single source line."""
        return "SOURCE" * 4000

    required = {"files": [{"path": "/mnt/user-data/uploads/document.txt", "total_lines": 1}], "document_ids": []}
    state = {"messages": [HumanMessage(content="Audit the full source.")], "thread_data": {"outputs_path": str(tmp_path)}}
    await prefetch_public_sources(state=state, tools=[read_file], middlewares=[], config={}, context={}, settings=_settings(6500), contract={"source_requirements": required}, token_counter=_counter)
    assert _counter(state["messages"], [read_file]) + 1024 + 2048 <= 6500
    access = collect_source_access([message.model_dump() for message in state["messages"]])
    assert source_access_gaps({"sp_task_contract": {"source_requirements": required}, "sp_source_access": access})
    assert any(path.is_file() for path in tmp_path.rglob("*"))


@pytest.mark.asyncio
@pytest.mark.parametrize("planned", [True, False])
async def test_ranged_prefetch_keeps_each_visible_original_once(planned):
    from langchain_core.messages import ToolMessage

    calls, captured = [], []
    lines = ["first", "second", "third", "fourth"]

    @tool("read_file")
    def read_file(path: str, description: str, start_line: int, end_line: int) -> str:
        """Read the requested public lines."""
        calls.append((start_line, end_line))
        # Tool execution must be bracketed by request and result events even
        # for truncated parents that never become model-visible evidence.
        assert len(captured) == 2 * len(calls) - 1
        assert captured[-1].tool_calls[0]["args"]["start_line"] == start_line
        if end_line - start_line >= 2:
            return "first\n... [truncated: incomplete range]"
        return "\n".join(lines[start_line - 1 : end_line])

    path = "/mnt/user-data/uploads/document.txt"
    contract = {"source_requirements": {"files": [{"path": path, "total_lines": 4}]}}
    state = {"messages": [HumanMessage(content="Audit the complete original.")]}
    settings = SourcePrefetchSettings.from_config({
        "sp_source_prefetch_enabled": True,
        "sp_source_prefetch_tokenizer": "fixture",
        "sp_source_prefetch_context_tokens": 12000,
        "sp_source_prefetch_response_tokens": 1024,
        "sp_source_prefetch_page_ends": {"document.txt": [2]} if planned else {},
    })

    def count(messages, tools):
        assert not any("incomplete range" in m.content for m in messages)
        return _counter(messages, tools)

    await prefetch_public_sources(
        state=state, tools=[read_file], middlewares=[], config={}, context={}, settings=settings,
        contract=contract, capture=captured.extend, token_counter=count,
    )
    assert calls == ([(1, 2), (3, 4)] if planned else [(1, 4), (1, 2), (3, 4)])
    assert [m.content for m in state["messages"] if isinstance(m, ToolMessage)] == ["first\nsecond", "third\nfourth"]
    assert len(captured) == 2 * len(calls)
    recorded = [m.model_dump() for m in captured]
    assert collect_source_access(recorded)["reads"] == {}
    mark_prefetch_model_visibility(state["messages"], recorded)
    assert collect_source_access(recorded)["reads"] == {path: [[1, 2], [3, 4]]}


@pytest.mark.asyncio
async def test_native_tool_interceptor_is_used_and_can_refuse_prefetch():
    from langchain.agents.middleware import AgentMiddleware
    from langchain_core.messages import ToolMessage

    calls = []

    class Refuse(AgentMiddleware):
        async def awrap_tool_call(self, request, handler):
            calls.append(request.tool_call["name"])
            return ToolMessage(content="Error: denied by native policy", status="error", name=request.tool_call["name"], tool_call_id=request.tool_call["id"])

    @tool("read_file")
    def read_file(path: str, description: str, start_line: int, end_line: int) -> str:
        """Read a source file."""
        raise AssertionError("Native refusal must prevent execution")

    required = {"files": [{"path": "/mnt/user-data/uploads/rules.txt", "total_lines": 2}], "document_ids": []}
    state = {"messages": [HumanMessage(content="Audit.")]}
    await prefetch_public_sources(state=state, tools=[read_file], middlewares=[Refuse()], config={}, context={}, settings=_settings(), contract={"source_requirements": required}, token_counter=_counter)
    assert calls == ["read_file"]
    assert source_access_gaps({"sp_task_contract": {"source_requirements": required}, "sp_source_access": collect_source_access([m.model_dump() for m in state["messages"]])})


@pytest.mark.asyncio
async def test_real_native_lazy_sandbox_command_preserves_result_and_state():
    from langgraph.prebuilt.tool_node import ToolRuntime

    from deerflow.sandbox.middleware import SandboxMiddleware

    @tool("read_file")
    def read_file(runtime: ToolRuntime, path: str, description: str, start_line: int, end_line: int) -> str:
        """Native read with lazy sandbox acquisition."""
        runtime.state["sandbox"] = {"sandbox_id": "newly-acquired-native-sandbox"}
        return "first original line\nsecond original line"

    required = {"files": [{"path": "/mnt/user-data/uploads/rules.txt", "total_lines": 2}], "document_ids": []}
    state = {"messages": [HumanMessage(content="Audit source.")]}
    await prefetch_public_sources(state=state, tools=[read_file], middlewares=[SandboxMiddleware(lazy_init=True)], config={}, context={}, settings=_settings(), contract={"source_requirements": required}, token_counter=_counter)
    assert state["sandbox"] == {"sandbox_id": "newly-acquired-native-sandbox"}
    recorded = [message.model_dump() for message in state["messages"]]
    mark_prefetch_model_visibility(state["messages"], recorded)
    assert collect_source_access(recorded)["reads"] == {"/mnt/user-data/uploads/rules.txt": [[1, 2]]}


@pytest.mark.asyncio
@pytest.mark.parametrize("complete", [True, False])
async def test_file_only_reaudit_reexposes_completed_sources_to_the_current_model(complete):
    calls = []
    path = "/mnt/user-data/uploads/document.txt"

    @tool("read_file")
    def read_file(path: str, description: str, start_line: int, end_line: int) -> str:
        """Read exact original public file content for this auditor."""
        calls.append((path, start_line, end_line))
        return "\n".join(["first original source line", "second original source line"][start_line - 1 : end_line])

    required = {"files": [{"path": path, "total_lines": 2}], "document_ids": []}
    parent = {"run_id": "run", "reads": {path: [[1, 2 if complete else 1]]}, "pages": []}
    state = {"messages": [HumanMessage(content="A previous audit is partial; complete the original audit, not a file-metadata summary.")]}
    await prefetch_public_sources(state=state, tools=[read_file], middlewares=[], config={}, context={"run_id": "run"}, settings=_settings(), contract={"source_requirements": required}, observed_source_access=parent, token_counter=_counter)
    assert calls == [(path, 1 if complete else 2, 2)]
    recorded = [message.model_dump() for message in state["messages"]]
    assert collect_source_access(recorded)["reads"] == {}
    mark_prefetch_model_visibility(state["messages"], recorded)
    current_access = collect_source_access(recorded)
    assert current_access["reads"] == {path: [[1 if complete else 2, 2]]}
    if complete:
        assert "first original source line" in str(state["messages"])
        assert source_access_gaps({"sp_task_contract": {"source_requirements": required}, "sp_source_access": current_access}) == []


@pytest.mark.asyncio
async def test_prefetch_resumes_real_parent_read_ranges_and_externalized_pages():
    calls = []
    artifact = "/mnt/user-data/outputs/.tool-results/old-real-page.json"

    @tool("read_file")
    def read_file(path: str, description: str, start_line: int, end_line: int) -> str:
        """Resume the remaining original source line."""
        calls.append((path, start_line, end_line))
        return "remaining original source line"

    @tool("ragflow_retrieve")
    def retrieve(question: str, document_id: str, page: int, page_size: int) -> str:
        """Fetch only pages that are not already genuinely saved."""
        raise AssertionError("Existing real externalized page must be resumed, not re-fetched")

    required = {"files": [{"path": "/mnt/user-data/uploads/complete.txt", "total_lines": 2}, {"path": "/mnt/user-data/uploads/partial.txt", "total_lines": 2}], "document_ids": ["doc"]}
    parent = {
        "run_id": "run",
        "reads": {"/mnt/user-data/uploads/complete.txt": [[1, 2]], "/mnt/user-data/uploads/partial.txt": [[1, 1]], artifact: [[3, 3]]},
        "pages": [{"mode": "document", "document_id": "doc", "page": 1, "page_size": 100, "total": 2, "returned": 2, "chunk_ids": ["a", "b"], "inline_complete": False, "externalized_path": artifact, "content_lines": [3, 5]}],
    }
    # A later duplicate RAG response must not erase the old page's progress.
    parent["pages"].append({**parent["pages"][0], "externalized_path": "/mnt/user-data/outputs/.tool-results/new-unused-copy.json"})
    state = {"messages": [HumanMessage(content="Continue the audit.")]}
    await prefetch_public_sources(
        state=state, tools=[read_file, retrieve], middlewares=[], config={}, context={"run_id": "run"}, settings=_settings(), contract={"source_requirements": required}, observed_source_access=parent, token_counter=_counter
    )
    assert calls == [("/mnt/user-data/uploads/partial.txt", 2, 2), (artifact, 5, 5)]
    recorded = [message.model_dump() for message in state["messages"]]
    mark_prefetch_model_visibility(state["messages"], recorded)
    access = merge_source_access(parent, collect_source_access(recorded))
    assert source_access_gaps({"sp_loop_run_id": "run", "sp_task_contract": {"source_requirements": required}, "sp_source_access": access}) == []


@pytest.mark.asyncio
async def test_prefetch_does_not_skip_sources_from_a_different_run():
    calls = []

    @tool("read_file")
    def read_file(path: str, description: str, start_line: int, end_line: int) -> str:
        """Read the source for this actual run."""
        calls.append((start_line, end_line))
        return "first\nsecond"

    path = "/mnt/user-data/uploads/rules.txt"
    parent = {"run_id": "old", "reads": {path: [[1, 2]]}, "pages": []}
    state = {"messages": [HumanMessage(content="Audit source in the new run.")]}
    await prefetch_public_sources(
        state=state,
        tools=[read_file],
        middlewares=[],
        config={},
        context={"run_id": "new"},
        settings=_settings(),
        contract={"source_requirements": {"files": [{"path": path, "total_lines": 2}]}},
        observed_source_access=parent,
        token_counter=_counter,
    )
    assert calls == [(1, 2)]


@pytest.mark.asyncio
@pytest.mark.parametrize("hint_fits", [True, False])
async def test_partial_prefetch_reports_only_the_actual_next_page_within_budget(hint_fits):
    from langchain.agents.middleware import AgentMiddleware

    class Summary(AgentMiddleware):
        def _messages_for_trigger_count(self, messages, summary):
            return messages

        def token_counter(self, messages):
            return 10 if len(messages) < 5 else 5000

        def _should_summarize(self, messages, tokens):
            return tokens >= 5000

    calls = []

    @tool("read_file")
    def read_file(path: str, description: str, start_line: int, end_line: int) -> str:
        """Read one real public page."""
        calls.append((start_line, end_line))
        return "first\nsecond"

    def count(messages, tools):
        assert len(messages) < 5, "A page rejected by summary triggers must not be tokenized"
        if not hint_fits and "stopped before" in messages[0].content:
            return 99999
        return 100

    path = "/mnt/user-data/uploads/document.txt"
    settings = SourcePrefetchSettings("fixture", 12000, 1024, {"document.txt": [2]})
    state = {"messages": [HumanMessage(content="Audit the original.")]}
    contract = {"source_requirements": {"files": [{"path": path, "total_lines": 4}]}}
    await prefetch_public_sources(
        state=state, tools=[read_file], middlewares=[Summary()], config={}, context={},
        settings=settings, contract=contract, token_counter=count,
    )
    assert calls == [(1, 2)]
    assert len(state["messages"]) == 3
    assert ('"start_line": 3, "end_line": 4' in state["messages"][0].content) is hint_fits
    records = [message.model_dump() for message in state["messages"]]
    mark_prefetch_model_visibility(state["messages"], records)
    assert collect_source_access(records)["reads"] == {path: [[1, 2]]}
    assert source_access_gaps({"sp_task_contract": contract, "sp_source_access": collect_source_access(records)})
