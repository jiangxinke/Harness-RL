"""Offline cross-check. Run in separate processes with each native harness on PYTHONPATH."""

import argparse
import asyncio
import hashlib
import json
import os
import runpy
import tempfile
from unittest.mock import patch


def replay(mode):
    from langchain_core.language_models.fake_chat_models import (
        FakeMessagesListChatModel,
    )
    from langchain_core.messages import AIMessage, HumanMessage
    from deerflow.config.app_config import AppConfig, set_app_config
    from deerflow.sp.agent_tools import build_sp_control_tools
    from deerflow.sp.runtime import make_sp_agent

    bindings = []

    class Model(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):
            bindings.append(sorted(t.name for t in tools))
            return self

    model = Model(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    dict(
                        name="sp_think",
                        id="c1",
                        args=dict(task="check sum", stage="planning"),
                        type="tool_call",
                    )
                ],
            ),
            AIMessage(content="4"),
        ]
    )
    app = AppConfig.model_validate(
        dict(
            sandbox={"use": "deerflow.sandbox.local:LocalSandboxProvider"},
            models=[
                dict(
                    name="mock",
                    use="langchain_openai:ChatOpenAI",
                    model="mock",
                    supports_thinking=False,
                )
            ],
            memory={"enabled": False, "injection_enabled": False},
            summarization={"enabled": False},
        )
    )
    set_app_config(app)
    ctx = dict(thread_id="tito-check", run_id="replay", non_interactive=True)
    cfg = dict(
        **ctx,
        model_name="mock",
        sp_max_actions=4,
        max_concurrent_subagents=1,
        sp_skip_empty_memory_preflight=True,
        sp_dedup_duplicate_query=True,
        thinking_enabled=False,
    )
    if mode == "rl":
        cfg.update(
            sp_training_model_factory=lambda **kwargs: model, sp_max_loop_iterations=4
        )
    else:
        cfg.update(sp_enable_post_read_verification=True)
    with patch(
        "deerflow.agents.lead_agent.agent.create_chat_model", return_value=model
    ):
        graph = make_sp_agent({"configurable": cfg, "context": ctx}, app_config=app)
        state = asyncio.run(
            graph.ainvoke(
                {"messages": [HumanMessage(content="What is 2+2?")]},
                config={
                    "recursion_limit": 512,
                    "configurable": {"thread_id": ctx["thread_id"]},
                },
                context=ctx,
            )
        )
    schemas = {
        t.name: t.tool_call_schema.model_json_schema() for t in build_sp_control_tools()
    }
    assert (
        len(bindings) == 2
        and "sp_think" in bindings[0]
        and "sp_think" not in bindings[1]
    )
    assert not {"sp_recall_memory", "sp_ask_human"} & (
        set(bindings[0]) | set(bindings[1])
    )
    assert state["messages"][-1].content == "4" and state["sp_loop_iteration"] == 1
    print(
        json.dumps(
            dict(
                schema=hashlib.sha256(
                    json.dumps(schemas, sort_keys=True).encode()
                ).hexdigest(),
                bindings=bindings,
                path=[(m.type, m.name) for m in state["messages"]],
                answer=state["messages"][-1].content,
            ),
            sort_keys=True,
        )
    )


def compare_tokenizer(builder, name):
    from transformers import AutoTokenizer
    from slime.agent.adapters.openai import OpenAIAdapter
    from slime.agent.sp_tito import build_session_prefix_tree_samples

    sft = runpy.run_path(builder)
    assert sft["build_session_prefix_tree_samples"] is build_session_prefix_tree_samples
    tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
    actor = OpenAIAdapter(
        tokenizer=tok, sglang_url="http://localhost", stackplanner_tito=True
    )
    messages = [
        dict(role="system", content="a"),
        dict(role="user", content="hello"),
        dict(role="system", content="b"),
    ]
    tool = dict(
        type="function",
        function=dict(name="read", parameters={"type": "object", "properties": {}}),
    )
    history = [
        dict(
            role="assistant",
            tool_calls=[
                dict(
                    id="a", type="function", function=dict(name="read", arguments="{}")
                )
            ],
        ),
        dict(role="tool", tool_call_id="a", name="read", content="foo"),
    ]
    for m, tools in [
        (messages, None),
        (messages, [tool]),
        (messages + history, [tool]),
    ]:
        req = dict(messages=m, tools=tools)
        rendered = sft["render_call_tito"](
            tok, req, dict(role="assistant", content="OK"), 8192
        )
        assert (
            rendered is not None
            and actor._prompt_ids(req, *actor._translate(req)) == rendered[0]
        )
        print("exact input tokens:", len(rendered[0]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("rl", "dcc", "sft"))
    parser.add_argument("--sft-builder")
    parser.add_argument("--tokenizer", action="append", default=[])
    args = parser.parse_args()
    if args.tokenizer and not args.sft_builder:
        parser.error("--tokenizer requires --sft-builder")
    with tempfile.TemporaryDirectory() as home:
        os.environ["DEER_FLOW_HOME"] = home
        replay(args.mode)
        for tokenizer in args.tokenizer:
            compare_tokenizer(args.sft_builder, tokenizer)
