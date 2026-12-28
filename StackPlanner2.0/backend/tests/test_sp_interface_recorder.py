"""Unit tests for universal black-box LLM interface recording on main."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool

from deerflow.config.app_config import AppConfig
from deerflow.config.model_config import ModelConfig
from deerflow.config.sandbox_config import SandboxConfig
from deerflow.models import create_chat_model, sp_record_rollout
from deerflow.models.interface_recorder import record_subagent_completion_async
from deerflow.models.vllm_provider import VllmChatModel


@tool
def sp_delegate(target_agent: str, task: str) -> str:
    """Delegate work to a specialist subagent."""
    return f"{target_agent}:{task}"


@tool
def read_file(path: str) -> str:
    """Read a sandbox file."""
    return path


def _test_app_config() -> AppConfig:
    return AppConfig(
        sandbox=SandboxConfig(use="deerflow.sandbox.local:LocalSandboxProvider"),
        models=[
            ModelConfig(
                name="test-vllm",
                use="deerflow.models.vllm_provider:VllmChatModel",
                model="Qwen3.5-4B",
                api_key="EMPTY",
                base_url="http://fixture.invalid/v1",
                max_retries=0,
            )
        ],
    )


def test_disabled_by_default_returns_unwrapped_class(monkeypatch):
    monkeypatch.delenv("SP_RECORD_INTERFACE_CALLS", raising=False)
    monkeypatch.delenv("CLASP_RECORD_INTERFACE_CALLS", raising=False)
    model = create_chat_model(name="test-vllm", app_config=_test_app_config(), attach_tracing=False)
    assert type(model) is VllmChatModel


def test_sync_and_async_wire_recording_attributes_central_subagent_and_helper(monkeypatch, tmp_path):
    monkeypatch.setenv("SP_RECORD_INTERFACE_CALLS", "1")
    monkeypatch.setenv("SP_INTERFACE_CALLS_DIR", str(tmp_path / "calls"))

    def responder(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        tools = body.get("tools") or []
        tool_names = [t.get("function", {}).get("name") for t in tools]
        if "sp_delegate" in tool_names:
            msg = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_del_1",
                        "type": "function",
                        "function": {
                            "name": "sp_delegate",
                            "arguments": json.dumps({"target_agent": "researcher", "task": "Read rules"}),
                        },
                    }
                ],
            }
            fin = "tool_calls"
        else:
            msg = {"role": "assistant", "content": "Completed step."}
            fin = "stop"
        return httpx.Response(
            200,
            json={
                "id": "cmpl-test",
                "object": "chat.completion",
                "created": 0,
                "model": "Qwen3.5-4B",
                "choices": [{"index": 0, "message": msg, "finish_reason": fin}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
            },
        )

    transport = httpx.MockTransport(responder)
    app = _test_app_config()

    with httpx.Client(transport=transport) as sync_client:
        central_model = create_chat_model(
            name="test-vllm",
            app_config=app,
            attach_tracing=False,
            http_client=sync_client,
        )
        assert isinstance(central_model, VllmChatModel)
        with sp_record_rollout(task_id="task-alpha", benchmark="swe_bench", thread_id="th-1", run_id="run-1"):
            central_model.bind_tools([sp_delegate]).invoke(
                [
                    SystemMessage(content="You are the StackPlanner 2.0 CentralAgent."),
                    HumanMessage(content="Solve task alpha."),
                ]
            )
            central_model.invoke(
                [
                    SystemMessage(content="Summarize the conversation concisely."),
                    HumanMessage(content="Long history..."),
                ]
            )

    async def _run_async_subagents():
        async with httpx.AsyncClient(transport=transport) as async_client:
            sub_a = create_chat_model(name="test-vllm", app_config=app, attach_tracing=False, http_async_client=async_client)
            sub_b = create_chat_model(name="test-vllm", app_config=app, attach_tracing=False, http_async_client=async_client)
            object.__setattr__(
                sub_a,
                "_sp_session_meta",
                {"session_id": "run-1::sub::tr1", "role": "sp-researcher", "trace_id": "tr1", "thread_id": "th-1", "run_id": "run-1"},
            )
            object.__setattr__(
                sub_b,
                "_sp_session_meta",
                {"session_id": "run-2::sub::tr2", "role": "sp-coder", "trace_id": "tr2", "thread_id": "th-2", "run_id": "run-2"},
            )

            async def call_task_alpha():
                with sp_record_rollout(task_id="task-alpha", benchmark="swe_bench", thread_id="th-1", run_id="run-1"):
                    prompt = '<sp-subagent-task>\n{"action_id": "act-101", "subagent_type": "researcher"}\n</sp-subagent-task>'
                    await sub_a.bind_tools([read_file]).ainvoke([HumanMessage(content=prompt)])

            async def call_task_beta():
                with sp_record_rollout(task_id="task-beta", benchmark="appworld", thread_id="th-2", run_id="run-2"):
                    prompt = '<sp-subagent-task>\n{"action_id": "act-202", "subagent_type": "coder"}\n</sp-subagent-task>'
                    await sub_b.bind_tools([read_file]).ainvoke([HumanMessage(content=prompt)])

            await asyncio.gather(call_task_alpha(), call_task_beta())

    asyncio.run(_run_async_subagents())

    alpha_path = tmp_path / "calls" / "task-alpha" / "interface_calls.jsonl"
    beta_path = tmp_path / "calls" / "task-beta" / "interface_calls.jsonl"
    assert alpha_path.exists() and beta_path.exists()

    alpha_rows = [json.loads(line) for line in alpha_path.read_text(encoding="utf-8").splitlines()]
    beta_rows = [json.loads(line) for line in beta_path.read_text(encoding="utf-8").splitlines()]

    assert len(alpha_rows) == 3
    assert [r["role"] for r in alpha_rows] == ["central", "helper_summarizer", "sp-researcher"]
    assert alpha_rows[0]["session_id"] == "run-1::central"
    assert alpha_rows[0]["response"]["tool_calls"][0]["function"]["name"] == "sp_delegate"
    assert alpha_rows[2]["action_id"] == "act-101"
    assert alpha_rows[2]["session_id"] == "run-1::sub::act-101"
    assert [r["call_index"] for r in alpha_rows] == [0, 1, 2]

    assert len(beta_rows) == 1
    assert beta_rows[0]["task_id"] == "task-beta"
    assert beta_rows[0]["benchmark"] == "appworld"
    assert beta_rows[0]["role"] == "sp-coder"
    assert beta_rows[0]["action_id"] == "act-202"
    assert beta_rows[0]["call_index"] == 0


def test_subagent_outcome_and_role_trace_recording(monkeypatch, tmp_path):
    monkeypatch.setenv("DEER_FLOW_HOME", str(tmp_path / "df_home"))
    monkeypatch.setenv("SP_RECORD_INTERFACE_CALLS", "1")
    monkeypatch.setenv("SP_RECORD_ROLE_TRACES", "1")
    monkeypatch.setenv("SP_INTERFACE_CALLS_DIR", str(tmp_path / "calls"))

    fake_executor = SimpleNamespace(
        thread_id="th-cap",
        run_id="run-cap",
        trace_id="tr-cap",
        config=SimpleNamespace(name="sp-researcher"),
    )
    fake_result = SimpleNamespace(status=SimpleNamespace(value="completed"), stop_reason="token_capped", result="partial text")
    task_prompt = '<sp-subagent-task>\n{"action_id": "act-cap-1", "subagent_type": "researcher"}\n</sp-subagent-task>'

    async def _record():
        with sp_record_rollout(task_id="task-cap", thread_id="th-cap", run_id="run-cap"):
            await record_subagent_completion_async(
                executor=fake_executor,
                task_prompt=task_prompt,
                final_state={"messages": [HumanMessage(content=task_prompt)]},
                final_tools=[read_file],
                result=fake_result,
            )

    asyncio.run(_record())

    outcome_file = tmp_path / "calls" / "task-cap" / "subagent_outcomes.jsonl"
    assert outcome_file.exists()
    outcome = json.loads(outcome_file.read_text(encoding="utf-8").strip())
    assert outcome["action_id"] == "act-cap-1"
    assert outcome["role"] == "sp-researcher"
    assert outcome["stop_reason"] == "token_capped"

    role_trace_file = Path(tmp_path / "df_home" / "role_traces" / "th-cap.jsonl")
    assert role_trace_file.exists()
    rtrace = json.loads(role_trace_file.read_text(encoding="utf-8").strip())
    assert rtrace["role"] == "sp-researcher"
    assert rtrace["stop_reason"] == "token_capped"
    assert rtrace["tools"][0]["function"]["name"] == "read_file"
