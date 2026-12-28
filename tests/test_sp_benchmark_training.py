"""Native DCCv2 provider contracts (no GPU or model endpoint required)."""

import asyncio
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

if os.environ.get("SP_NATIVE_TEST_CHILD") != "1":

    def test_native_benchmark_contracts_in_isolated_process():
        root = Path(__file__).resolve().parents[1]
        environment = dict(os.environ, SP_NATIVE_TEST_CHILD="1", PYTHONUTF8="1")
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "--noconftest",
                str(Path(__file__).resolve()),
                "-q",
            ],
            cwd=root,
            env=environment,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=180,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "slime"))
    NATIVE = Path(__file__).resolve().parents[1] / "StackPlanner2-DCCv2"
    sys.path.insert(0, str(NATIVE))
    sys.path.insert(0, str(NATIVE / "backend/packages/harness"))

    pytest_plugins = ("test_sp_benchmark_data",)

    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage, HumanMessage
    from langchain_core.outputs import ChatGeneration, ChatResult
    from slime_plugins.stackplanner import benchmark_training as training
    from slime_plugins.stackplanner.config import TrainingConfig, TrainingMode
    from slime_plugins.stackplanner.model_factory import EpisodeModelFactory

    def test_native_budgets_share_prefetch_limits_without_disabled_paths():
        config = TrainingConfig(max_iterations=40, tokenizer="private-tokenizer",
                                max_context_tokens=73728, max_response_tokens=16384)
        disabled = training.native_execution_budgets(config)
        assert disabled["sp_max_actions"] == 40
        assert disabled["sp_skip_empty_memory_preflight"] and disabled["sp_dedup_duplicate_query"]
        assert disabled["sp_enable_post_read_verification"] and disabled["sp_monotonic_post_read_fallback"]
        assert disabled["sp_max_post_read_verifications"] == 2
        assert disabled["sp_source_prefetch_enabled"] is False
        assert "sp_source_prefetch_tokenizer" not in disabled
        config.prefetch_public_sources = True
        enabled = training.native_execution_budgets(config)
        assert enabled["sp_source_prefetch_tokenizer"] == "private-tokenizer"
        assert enabled["sp_source_prefetch_context_tokens"] == 73728
        assert enabled["sp_source_prefetch_response_tokens"] == 16384

    @pytest.mark.parametrize("invalid", [True, 0, 2048, 8192.5])
    def test_rejects_frozen_window_without_response_headroom(invalid):
        from slime_plugins.stackplanner.config import Experiment
        with pytest.raises(ValueError, match="frozen_max_context_tokens"):
            TrainingConfig(experiment=Experiment.BENCHMARK, max_response_tokens=2048,
                           frozen_max_context_tokens=invalid).validate()

    def test_prefetch_plans_public_line_boundaries_without_copying_source():
        config = TrainingConfig(prefetch_public_sources=True)
        public = SimpleNamespace(name="document.txt", text="abc\r\n\r\nde\nfg\nhi\n")
        budgets = training.native_execution_budgets(config, public_files=[public], max_read_chars=5)
        assert budgets["sp_source_prefetch_page_ends"] == {"document.txt": [2, 4]}
        assert "abc" not in str(budgets)
        assert training.native_execution_budgets(config, public_files=[public])["sp_source_prefetch_page_ends"] == {}

    def test_public_prefetch_rejects_missing_tokenizer():
        with pytest.raises(ValueError, match="actual model tokenizer"):
            TrainingConfig.from_mapping({"run_id": "probe", "prefetch_public_sources": True})

    class Model(BaseChatModel):
        @property
        def _llm_type(self):
            return "scripted"

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content="ok"))]
            )

        def bind_tools(self, tools, **kwargs):
            return self

    class Adapter:
        def __init__(self):
            self.opened = {}
            self.dropped = []

        def open_session(self, sid, **kwargs):
            self.opened[sid] = kwargs

        async def drop_session(self, sid, **kwargs):
            self.dropped.append(sid)

    @pytest.mark.parametrize("mode", list(TrainingMode))
    @pytest.mark.parametrize("frozen,cap", [(None, None), (18000, 16000), (6000, None)])
    def test_native_alias_factory_routing_and_cleanup(mode, frozen, cap):
        from deerflow.config.app_config import AppConfig
        from deerflow.models.factory import create_chat_model

        adapter, calls = Adapter(), []

        def builder(backend):
            def build(**kwargs):
                calls.append((backend, kwargs))
                return Model()

            return build

        config = TrainingConfig(mode=mode, frozen_max_context_tokens=frozen, prefetch_public_sources=True)
        factory = EpisodeModelFactory(
            config=config,
            episode_id="episode",
            policy_roles={"coder"},
            adapter=adapter,
            actor_model_builder=builder("actor"),
            frozen_model_builder=builder("frozen"),
            model_version="v1",
        )
        app = AppConfig.model_validate(
            {
                "sandbox": {"use": "deerflow.sandbox.local:LocalSandboxProvider"},
                "models": [
                    {
                        "name": "base",
                        "context_window": cap,
                        "model": "qwen",
                        "use": "langchain_openai:ChatOpenAI",
                    }
                ],
            }
        )
        with training.model_aliases(
            app, factory, {"coder": "sp-coder"}, thread_id="thread", run_id="run"
        ) as routed:
            assert app.memory.enabled
            assert not routed.memory.enabled and not routed.memory.injection_enabled
            specialist = min(frozen or 8192, cap or 8192) if cap else frozen or 8192
            coder_window = 8192 if mode is TrainingMode.SHARED_ALL_AGENTS else specialist
            assert [m.context_window for m in routed.models] == [8192, coder_window, specialist]
            budgets = training.native_execution_budgets(config, app=routed)
            assert budgets["sp_source_prefetch_context_tokens"] == coder_window
            assert routed.summarization.model_name != routed.models[0].name
            assert routed.subagents.max_turns == config.subagent_max_turns
            assert routed.subagents.timeout_seconds == config.subagent_timeout_seconds
            central = create_chat_model(
                routed.models[0].name, app_config=routed, attach_tracing=False
            )
            coder = create_chat_model(
                routed.subagents.agents["sp-coder"].model,
                app_config=routed,
                attach_tracing=False,
            )
            helper = create_chat_model(
                routed.summarization.model_name, app_config=routed, attach_tracing=False
            )

            async def run():
                await central.bind_tools([]).ainvoke([HumanMessage(content="central")])
                # Native children run on other event loops/threads.
                await asyncio.to_thread(
                    lambda: asyncio.run(coder.ainvoke([HumanMessage(content="child")]))
                )
                await helper.ainvoke([HumanMessage(content="summarize")])

            asyncio.run(run())
            assert [call[0] for call in calls] == [
                "actor",
                "actor" if mode is TrainingMode.SHARED_ALL_AGENTS else "frozen",
                "frozen",
            ]
            assert [call[1]["role"] for call in calls] == [
                "central",
                "coder",
                "summarizer",
            ]
            assert calls[0][1]["thread_id"] == "thread"
            assert all(call[1]["run_id"] == "run" for call in calls)
        assert not training._PROVIDERS
        with pytest.raises(RuntimeError, match="expired"):
            create_chat_model(
                routed.models[0].name, app_config=routed, attach_tracing=False
            )
        asyncio.run(factory.abort())
        assert len(adapter.dropped) == len(adapter.opened)

    def test_episode_memory_never_schedules_background_provider_work():
        from deerflow.agents.middlewares.memory_middleware import MemoryMiddleware
        from deerflow.config.app_config import AppConfig

        app = AppConfig.model_validate({"sandbox": {"use": "deerflow.sandbox.local:LocalSandboxProvider"}})
        isolated = training._episode_app(app)
        middleware = MemoryMiddleware(memory_config=isolated.memory)
        # A disabled middleware must return before using the runtime or queue.
        assert middleware.after_agent({"messages": [HumanMessage(content="one task")]}, None) is None
        assert app.memory.enabled and app.memory is not isolated.memory

    def test_worker_gate_serializes_and_cancellation_releases():
        async def run():
            seen = []

            async def episode(i):
                async with training.worker_gate():
                    seen.append(i)
                    await asyncio.sleep(0.02)
                    seen.append(i)

            await asyncio.gather(episode(1), episode(2))
            assert seen in ([1, 1, 2, 2], [2, 2, 1, 1])
            async with training.worker_gate():
                waiter = asyncio.create_task(episode(3))
                await asyncio.sleep(0.01)
                waiter.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await waiter
            await asyncio.wait_for(episode(4), 1)

        asyncio.run(run())

    def test_isolated_episode_requires_dynamic_adapter_port():
        from slime_plugins.stackplanner.config import Experiment

        with pytest.raises(ValueError, match="ephemeral"):
            TrainingConfig(run_id="fixture", experiment=Experiment.BENCHMARK, isolate_benchmark_episodes=True, adapter_port=1).validate()

    @pytest.mark.parametrize("cancel", [False, True])
    def test_isolation_forwards_only_runtime_inputs_and_owns_live_call(monkeypatch, cancel):
        from concurrent.futures import Future

        submitted = []
        future = Future()
        sample = SimpleNamespace(index=3)
        args = SimpleNamespace(
            hf_checkpoint="actor", sglang_router_ip="router", unrelated=object(),
            use_rollout_routing_replay=True, num_layers=3, moe_router_topk=2, partial_rollout=True,
        )
        assert training.generate.abort_mode == "drain"

        def submit(worker_args, received, evaluation):
            assert received is sample and evaluation
            assert worker_args.hf_checkpoint == "actor" and worker_args.sglang_router_ip == "router"
            assert not hasattr(worker_args, "unrelated")
            assert worker_args.use_rollout_routing_replay and worker_args.partial_rollout
            assert (worker_args.num_layers, worker_args.moe_router_topk) == (3, 2)
            submitted.append(received.index)
            return SimpleNamespace(future=lambda: future)

        monkeypatch.setattr(training, "_isolated_worker", lambda: SimpleNamespace(remote=submit))
        monkeypatch.setattr(training, "_load_training_config", lambda: TrainingConfig(isolate_benchmark_episodes=True))

        async def run():
            request = asyncio.create_task(training.generate(args, sample, {}, evaluation=True))
            await asyncio.sleep(0)
            if cancel:
                for _ in range(2):
                    request.cancel()
                    await asyncio.sleep(0)
                    assert not request.done() and not future.cancelled()
                future.set_exception(RuntimeError("worker stopped"))
                with pytest.raises(asyncio.CancelledError):
                    await request
            else:
                future.set_result([sample])
                assert await request == [sample]
            assert submitted == [3]

        asyncio.run(run())

    def test_failure_diagnostics_preserve_origin_without_private_content(tmp_path):
        try:
            try:
                raise ValueError("private request or credential")
            except ValueError as cause:
                raise RuntimeError("private provider response") from cause
        except RuntimeError as exc:
            diagnostics = training._failure_diagnostics(exc, {
                "messages": [AIMessage(content="private tool output", additional_kwargs={"error_type": "SPCentralEmptyResponse"})],
            })
        assert [item["kind"] for item in diagnostics["exceptions"]] == ["RuntimeError", "ValueError"]
        assert diagnostics["model_error_types"] == ["SPCentralEmptyResponse"]
        assert all(item["frames"] for item in diagnostics["exceptions"])
        training._persist_failure(tmp_path, "infrastructure_error", "RuntimeError", diagnostics=diagnostics)
        text = (tmp_path / "failure.json").read_text()
        assert "private request" not in text
        assert "private provider" not in text
        assert "private tool" not in text
        assert str(tmp_path) not in text
        assert json.loads(text)["diagnostics"] == diagnostics

    def test_cancel_waits_for_graph_thread_before_releasing_scope():
        async def run():
            abort = __import__("threading").Event()
            finished = __import__("threading").Event()
            entered = asyncio.Event()

            async def graph():
                entered.set()

                def child():
                    abort.wait()
                    __import__("time").sleep(0.03)
                    finished.set()

                await asyncio.to_thread(child)

            task = asyncio.create_task(
                training.run_graph_safely(
                    graph(), timeout=5, abort=abort, run_id="test-drain"
                )
            )
            await entered.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert finished.is_set()

        asyncio.run(run())

    def test_episode_deadline_drains_children_and_differs_from_provider_timeout(monkeypatch):
        import threading

        async def run():
            abort = threading.Event()
            finished = threading.Event()
            drained = []

            async def drain(run_id):
                drained.append(run_id)

            monkeypatch.setattr(training, "_drain_native_children", drain)

            async def graph():
                await asyncio.to_thread(abort.wait)
                finished.set()

            with pytest.raises(training.EpisodeDeadlineExceeded):
                await training.run_graph_safely(graph(), timeout=.02, abort=abort, run_id="budget")
            assert abort.is_set() and finished.is_set()
            assert drained == ["budget"]

            async def broken_provider():
                raise TimeoutError("provider RPC")

            with pytest.raises(TimeoutError) as error:
                await training.run_graph_safely(broken_provider(), timeout=1, abort=threading.Event(), run_id="rpc")
            assert type(error.value) is TimeoutError
            assert training._exception_policy_termination(error.value) is None
            assert drained == ["budget", "rpc"]

        asyncio.run(run())

    @pytest.mark.parametrize(
        "ending",
        [
            "completed",
            "native_text",
            "unfinished",
            "infra",
            "cancel",
            "policy_exception",
            "policy_cancel",
            "deadline",
            "provider_timeout",
        ],
    )
    @pytest.mark.parametrize(
        "dataset", ["clause", "rulearena_nba", "finauditing_finre"]
    )
    def test_native_episode_delivery_and_cleanup(
        tmp_path, monkeypatch, ending, dataset, dcc_bundle
    ):
        from dataclasses import asdict

        from dcc_harness.clause_metrics import protocol
        from dcc_harness.data import InputFile, Task
        from dcc_harness.datasets.clause import prompt_text
        from deerflow.config import app_config as configs
        from deerflow.config import paths
        from deerflow.config.paths import Paths
        from deerflow.runtime.user_context import get_effective_user_id
        from deerflow.sandbox import sandbox_provider as sandboxes
        from deerflow.sp import runtime
        from slime.utils.types import Sample
        from slime_plugins.stackplanner.benchmark_data import prepare_training_rows
        from slime_plugins.stackplanner.rewards import RewardResult

        text = "Payment today.\nDelivery tomorrow."
        task = Task(
            id="PRIVATE-ID",
            benchmark="clause",
            split="train",
            prompt=prompt_text("l1"),
            files=(InputFile("document.txt", text),),
            gold=[{"secret": "PRIVATE-GOLD"}],
            group_id="PRIVATE-GROUP",
            public_metadata={"prompt_variant": "l1"},
            metadata={
                "protocol": protocol()["protocol"],
                "source": "CUAD",
                "category": "ambiguity",
                "perturbations": 2,
                "input_sha256": hashlib.sha256(text.encode()).hexdigest(),
            },
        )
        # Native plugin validates labels; use its expected CLAUSE label shape.
        task = Task.from_dict(
            asdict(task)
            | {
                "gold": [
                    {
                        "perturbation": [
                            {
                                "changed_text": "Payment today.",
                                "contradicted_text": None,
                                "contradiction_exists": "YES",
                                "explanation": "PRIVATE-GOLD",
                            },
                            {
                                "changed_text": "Delivery tomorrow.",
                                "contradicted_text": None,
                                "contradiction_exists": "YES",
                                "explanation": "PRIVATE-GOLD",
                            },
                        ]
                    }
                ]
            }
        )
        reward_config = {}
        if dataset == "clause":
            row = prepare_training_rows([task])[0]
        else:
            bundle, tasks, _held = dcc_bundle(dataset)
            task = tasks[0]
            row = prepare_training_rows([task], bundle=bundle)[0]
            reward_config = {"bundle": str(bundle)}
        monkeypatch.setenv("DCC_BUNDLE", "previous-bundle")
        monkeypatch.setenv("SP_TRAINING_TOOL_OBSERVATION_DIR", str(tmp_path / "tool-observations"))
        sample = Sample(
            index=1, prompt=row["prompt"], label=row["label"], metadata=row["metadata"]
        )
        config_path = tmp_path / "native.json"
        config_path.write_text(
            json.dumps(
                {
                    "sandbox": {"use": "deerflow.sandbox.local:LocalSandboxProvider"},
                    "models": [
                        {
                            "name": "base",
                            "model": "qwen",
                            "use": "langchain_openai:ChatOpenAI",
                        }
                    ],
                }
            )
        )
        config = TrainingConfig(
            experiment="BENCHMARK",
            stackplanner_path=str(NATIVE),
            deer_flow_config_path=str(config_path),
            run_id="test",
            output_root=str(tmp_path),
            frozen_base_url="http://frozen/v1",
            frozen_syntax_grammar_backend="sglang" if dataset == "clause" else None,
            reward_config=reward_config,
        )
        monkeypatch.setattr(training, "_load_training_config", lambda: config)
        monkeypatch.setattr(
            paths, "get_paths", lambda: Paths(str(tmp_path / "sandbox"))
        )

        class RecordingAdapter(Adapter):
            async def finish_session(self, sid, **kwargs):
                return [
                    Sample(
                        tokens=[1, 2],
                        response_length=1,
                        loss_mask=[1],
                        rollout_log_probs=[-0.1],
                    )
                ]

        adapter = RecordingAdapter()
        monkeypatch.setattr(
            training,
            "_adapter_service",
            lambda *args: SimpleNamespace(
                adapter=adapter, app_handle=SimpleNamespace(port=1)
            ),
        )
        builder_options = []

        def model_builder(**kwargs):
            builder_options.append(kwargs)
            return lambda **kw: Model()

        monkeypatch.setattr(training, "make_openai_model_builder", model_builder)
        captured = {}

        def reward(outcome, config):
            captured["outcome"] = outcome
            return RewardResult(0.75, {"test": 0.75})

        monkeypatch.setattr(training, "_load_function", lambda path: reward)
        if ending == "policy_cancel":

            async def cancelled_finish(*args, **kwargs):
                raise asyncio.CancelledError()

            monkeypatch.setattr(training, "_finish_policy_failure", cancelled_finish)

        def graph(runtime_config, *, app_config):
            captured["context"] = runtime_config["context"]

            class Graph:
                async def astream(self, inputs, **kwargs):
                    from deerflow.models.factory import create_chat_model

                    assert "PRIVATE-GOLD" not in str(inputs)
                    assert "PRIVATE-ID" not in str(inputs)
                    yield "custom", {
                        "type": "task_running", "task_id": "task", "occurred_at": "2025-01-01T00:00:00Z",
                        "message": {"type": "ai", "tool_calls": [{"name": "read_file", "id": "call"}]},
                    }
                    yield "custom", {
                        "type": "task_running", "task_id": "task", "occurred_at": "2025-01-01T00:00:02Z",
                        "message": {"type": "tool", "name": "read_file", "tool_call_id": "call"},
                    }
                    assert inputs["uploaded_files"]
                    if dataset != "clause":
                        assert os.environ["DCC_BUNDLE"] == str(bundle.resolve())
                        assert (
                            "ragflow_retrieve"
                            in {tool.name for tool in app_config.tools}
                        ) == (dataset == "finauditing_finre")
                    model = create_chat_model(
                        app_config.models[0].name,
                        app_config=app_config,
                        attach_tracing=False,
                    )
                    await model.ainvoke([HumanMessage(content="go")])
                    if ending.startswith("policy_"):
                        from langgraph.errors import GraphRecursionError

                        raise GraphRecursionError("policy cap")
                    if ending == "infra":
                        raise ConnectionError("private service error")
                    if ending == "deadline":
                        raise training.EpisodeDeadlineExceeded("budget")
                    if ending == "provider_timeout":
                        raise TimeoutError("private endpoint timeout")
                    if ending == "cancel":
                        raise asyncio.CancelledError()
                    if ending == "native_text":
                        ctx = runtime_config["context"]
                        yield (
                            "values",
                            {
                                "messages": [
                                    AIMessage(
                                        content="VALID-NATIVE-ANSWER", id="answer"
                                    )
                                ],
                                "sp_loop_run_id": ctx["run_id"],
                                "sp_loop_iteration": 1,
                                "sp_max_loop_iterations": 20,
                                "sp_last_handler_result": {
                                    "next_step": "continue",
                                    "action_type": "THINK",
                                    "action_id": "answer",
                                },
                            },
                        )
                        return
                    output = tmp_path / "artifacts"
                    output.mkdir()
                    (output / "answer.json").write_text("FULL-ACCEPTED-ARTIFACT" * 1000)
                    ctx = runtime_config["context"]
                    yield (
                        "values",
                        {
                            "sp_current_stage": "finished"
                            if ending == "completed"
                            else "running",
                            "sp_last_handler_result": {"next_step": "finish"},
                            "sp_last_run_summary": "SHORT-SUMMARY",
                            "sp_last_final_artifact_ref": "answer",
                            "sp_current_artifact_refs": {
                                "x": {
                                    "artifact_id": "answer",
                                    "virtual_path": "/mnt/user-data/outputs/answer.json",
                                    "content_hash": hashlib.sha256(
                                        ("FULL-ACCEPTED-ARTIFACT" * 1000).encode()
                                    ).hexdigest(),
                                    "thread_id": ctx["thread_id"],
                                    "run_id": ctx["run_id"],
                                }
                            },
                            "thread_data": {"outputs_path": str(output)},
                        },
                    )

            return Graph()

        monkeypatch.setattr(runtime, "make_sp_agent", graph)
        before_app = configs._app_config
        before_user = get_effective_user_id()
        before_sandbox = sandboxes._default_sandbox_provider
        args = SimpleNamespace(hf_checkpoint="actor")
        if dataset == "clause":
            args.stackplanner_frozen_base_url = "http://replica.invalid:2345/v1"
        if ending in ("cancel", "policy_cancel"):
            with pytest.raises(asyncio.CancelledError):
                asyncio.run(
                    training.generate(
                        args, sample, {}
                    )
                )
        else:
            samples = asyncio.run(
                training.generate(args, sample, {})
            )
            observation, = (tmp_path / "tool-observations").glob("*.json")
            assert json.loads(observation.read_text())["observed_tool_seconds"] == 2
            assert samples[0].reward == (
                0.75 if ending in {"completed", "native_text"} else 0
            )
            infrastructure = ending in {"infra", "provider_timeout"}
            assert bool(samples[0].remove_sample) == infrastructure
            assert samples[0].loss_mask == ([0] if infrastructure else [1])
            if ending == "deadline":
                assert samples[0].metadata["termination"] == "episode_deadline_exhausted"
        actor_options, frozen_options = builder_options
        assert actor_options["base_url"] == "http://127.0.0.1:1/v1"
        assert "syntax_grammar_backend" not in actor_options
        assert frozen_options["base_url"] == (
            "http://replica.invalid:2345/v1" if dataset == "clause" else "http://frozen/v1")
        assert frozen_options["syntax_grammar_backend"] == config.frozen_syntax_grammar_backend
        assert "lora_path" not in frozen_options.get("model_kwargs", {}).get("extra_body", {})
        assert config.frozen_base_url == "http://frozen/v1"
        assert not training._PROVIDERS
        assert configs._app_config is before_app
        assert get_effective_user_id() == before_user
        assert sandboxes._default_sandbox_provider is before_sandbox
        assert os.environ["DCC_BUNDLE"] == "previous-bundle"
        assert captured["context"]["__run_abort_event"].is_set()
        if ending == "native_text":
            assert captured["outcome"].final_answer == "VALID-NATIVE-ANSWER"
        if ending == "completed":
            assert captured["outcome"].final_answer == "FULL-ACCEPTED-ARTIFACT" * 1000
            assert captured["outcome"].verifier["benchmark_task"] == task
        if ending in ("infra", "provider_timeout", "cancel", "policy_cancel"):
            assert len(adapter.dropped) == 1
            failures = list((tmp_path / "test").rglob("failure.json"))
            assert len(failures) == 1
            assert "private service error" not in failures[0].read_text()
        for trace in (tmp_path / "test").rglob("trace.jsonl"):
            assert "PRIVATE-GOLD" not in trace.read_text()

    def test_real_native_graph_resolves_external_provider(tmp_path, monkeypatch):
        from deerflow.config.app_config import AppConfig
        from deerflow.sp.runtime import SP_SUBAGENT_REGISTRY_NAMES, make_sp_agent
        from langchain_core.language_models.fake_chat_models import (
            FakeMessagesListChatModel,
        )

        monkeypatch.setenv("DEER_FLOW_HOME", str(tmp_path))

        class FinishModel(FakeMessagesListChatModel):
            def bind_tools(self, tools, **kwargs):
                return self

        adapter = Adapter()
        model = FinishModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "sp_finish",
                            "id": "finish",
                            "args": {
                                "summary": "native provider reached",
                                "allow_without_artifact": True,
                            },
                        }
                    ],
                )
            ]
        )
        factory = EpisodeModelFactory(
            config=TrainingConfig(),
            episode_id="real-graph",
            policy_roles=set(SP_SUBAGENT_REGISTRY_NAMES),
            adapter=adapter,
            actor_model_builder=lambda **kwargs: model,
            frozen_model_builder=lambda **kwargs: Model(),
            model_version="fixture",
        )
        app = AppConfig.model_validate(
            {
                "sandbox": {"use": "deerflow.sandbox.local:LocalSandboxProvider"},
                "models": [
                    {
                        "name": "base",
                        "model": "qwen",
                        "use": "langchain_openai:ChatOpenAI",
                    }
                ],
            }
        )
        context = {
            "thread_id": "real-thread",
            "run_id": "real-run",
            "user_id": "real-user",
        }

        async def run():
            with (
                training.model_aliases(
                    app,
                    factory,
                    SP_SUBAGENT_REGISTRY_NAMES,
                    thread_id="real-thread",
                    run_id="real-run",
                ) as routed,
                training.native_scope(routed, "real-user"),
            ):
                graph = make_sp_agent(
                    {
                        "configurable": {
                            **context,
                            "model_name": routed.models[0].name,
                            "sp_max_actions": 2,
                        },
                        "context": context,
                    },
                    app_config=routed,
                )
                result = await graph.ainvoke(
                    {"messages": [HumanMessage(content="Say done.")]},
                    config={
                        "configurable": {"thread_id": "real-thread"},
                        "recursion_limit": 64,
                    },
                    context=context,
                )
                assert result["sp_last_handler_result"]["next_step"] == "finish"
            await factory.abort()

        asyncio.run(run())
        assert adapter.opened
        assert not training._PROVIDERS

    def test_import_guard_rejects_other_checkout():
        with pytest.raises(RuntimeError, match="import path mismatch"):
            training._check_native_imports(
                TrainingConfig(stackplanner_path="StackPlanner2.0")
            )

    def test_provider_abort_cancels_active_call_and_blocks_new_calls():
        import threading

        abort = threading.Event()
        entered, closed = threading.Event(), threading.Event()

        class BlockingModel(Model):
            async def _agenerate(self, messages, **kwargs):
                entered.set()
                try:
                    await asyncio.Future()
                finally:
                    closed.set()

        calls = []

        def factory(**kwargs):
            calls.append(kwargs)
            return BlockingModel()

        factory.episode_id = "abort"
        key = "abort-provider"
        training._PROVIDERS[key] = (factory, "central", "thread", "run", "model", abort)

        async def run():
            provider = training.BenchmarkTrainingModel(provider_key=key)
            task = asyncio.create_task(provider.ainvoke([HumanMessage(content="go")]))
            while not entered.is_set():
                if task.done():
                    await task
                await asyncio.sleep(0.001)
            abort.set()
            with pytest.raises(training.EpisodeStopped):
                await asyncio.wait_for(task, 1)
            with pytest.raises(training.EpisodeStopped):
                await provider.ainvoke([HumanMessage(content="again")])

        try:
            asyncio.run(run())
            assert closed.is_set()
            assert len(calls) == 1
        finally:
            training._PROVIDERS.pop(key, None)

    @pytest.mark.parametrize("asynchronous", [False, True])
    def test_provider_stop_passes_through_native_error_middleware(asynchronous):
        import threading

        from deerflow.agents.middlewares.llm_error_handling_middleware import (
            LLMErrorHandlingMiddleware,
        )
        from deerflow.config.app_config import AppConfig
        from deerflow.config.sandbox_config import SandboxConfig

        abort = threading.Event()
        abort.set()
        key = "stopped-native-middleware-provider"
        training._PROVIDERS[key] = (None, "central", "thread", "run", "model", abort)
        provider = training.BenchmarkTrainingModel(provider_key=key)
        middleware = LLMErrorHandlingMiddleware(
            app_config=AppConfig(sandbox=SandboxConfig(use="test"))
        )
        middleware.min_request_interval_seconds = 0

        async def run():
            async def handler(_request):
                return await provider.ainvoke([HumanMessage(content="stopped")])

            with pytest.raises(training.EpisodeStopped):
                await middleware.awrap_model_call(SimpleNamespace(), handler)

        try:
            if asynchronous:
                asyncio.run(run())
            else:
                with pytest.raises(training.EpisodeStopped):
                    middleware.wrap_model_call(
                        SimpleNamespace(),
                        lambda request: provider.invoke(
                            [HumanMessage(content="stopped")]
                        ),
                    )
        finally:
            training._PROVIDERS.pop(key, None)

    def test_deadline_unwinds_native_model_call_without_error_recovery():
        import threading

        from deerflow.agents.middlewares.llm_error_handling_middleware import (
            LLMErrorHandlingMiddleware,
        )
        from deerflow.config.app_config import AppConfig
        from deerflow.config.sandbox_config import SandboxConfig

        abort, entered, closed = (threading.Event() for _ in range(3))
        calls, fallbacks = [], []

        class BlockingModel(Model):
            async def _agenerate(self, messages, **kwargs):
                entered.set()
                try:
                    await asyncio.Future()
                finally:
                    closed.set()

        def factory(**kwargs):
            calls.append(kwargs)
            return BlockingModel()

        factory.episode_id = "deadline-middleware"
        key = "deadline-native-middleware-provider"
        training._PROVIDERS[key] = (factory, "central", "thread", "run", "model", abort)
        provider = training.BenchmarkTrainingModel(provider_key=key)
        middleware = LLMErrorHandlingMiddleware(
            app_config=AppConfig(sandbox=SandboxConfig(use="test"))
        )
        middleware.min_request_interval_seconds = 0

        async def run():
            async def handler(_request):
                return await provider.ainvoke([HumanMessage(content="wait")])

            async def graph():
                for _ in range(3):
                    fallbacks.append(
                        await middleware.awrap_model_call(SimpleNamespace(), handler)
                    )

            with pytest.raises(training.EpisodeDeadlineExceeded):
                await training.run_graph_safely(
                    graph(),
                    timeout=0.1,
                    abort=abort,
                    run_id="deadline-native-middleware",
                )

        try:
            asyncio.run(run())
            assert entered.is_set() and closed.is_set()
            assert len(calls) == 1
            assert fallbacks == []
        finally:
            training._PROVIDERS.pop(key, None)

    def test_native_isolated_drain_waits_actual_task_after_future_cancel():
        import threading

        from deerflow.subagents import executor

        loop = executor._get_isolated_subagent_loop()
        owner = object.__new__(executor.SubagentExecutor)
        owner.run_id = "drain-owned-run"
        started, finished = threading.Event(), threading.Event()

        async def child(self):
            started.set()
            try:
                await asyncio.Future()
            finally:
                await asyncio.sleep(0.04)
                finished.set()

        future = asyncio.run_coroutine_threadsafe(child(owner), loop)

        async def run():
            while not started.is_set():
                await asyncio.sleep(0.001)
            future.cancel()
            assert future.done()
            await training._drain_native_children(owner.run_id)
            assert finished.is_set()

        asyncio.run(run())

    @pytest.mark.parametrize("asynchronous", [False, True])
    def test_syntax_capability_and_raw_create_kwargs_cross_lazy_provider(asynchronous):
        import threading

        import httpx
        from deerflow.models.vllm_provider import VllmChatModel

        payloads = []
        raw = '  [{"text":"unfinished'
        marker = {
            "schema": {"type": "array"},
            "scope": "audit",
            "attempt": 1,
            "backend": "sglang",
        }

        def endpoint(request):
            payloads.append(json.loads(request.content))
            return httpx.Response(
                200,
                json={
                    "id": "syntax-proxy",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "fixture",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": raw},
                            "finish_reason": "length",
                        }
                    ],
                },
            )

        async def run_async():
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(endpoint)
            ) as client:
                return await call_provider(http_async_client=client)

        async def call_provider(**clients):
            built = []

            def factory(**kwargs):
                built.append(kwargs)
                return VllmChatModel(
                    model="fixture",
                    base_url="http://fixture.invalid/v1",
                    api_key="fixture",
                    syntax_grammar_backend="sglang",
                    max_retries=0,
                    **clients,
                )

            factory.episode_id = "episode"
            key = "syntax-proxy-provider"
            training._PROVIDERS[key] = (
                factory,
                "reporter",
                "thread",
                "run",
                "fixture",
                threading.Event(),
            )
            try:
                proxy = training.BenchmarkTrainingModel(provider_key=key)
                assert proxy.public_syntax_grammar_capability() == "sglang"
                bound = proxy.bind_tools(
                    [], _sp_clause_syntax_grammar=marker, stream=False
                )
                value = (
                    await bound.ainvoke(
                        [HumanMessage(content="source remains visible")]
                    )
                    if asynchronous
                    else bound.invoke([HumanMessage(content="source remains visible")])
                )
                assert (
                    value.content == raw
                    and value.response_metadata["finish_reason"] == "length"
                )
                assert len(built) == 1
                return value
            finally:
                training._PROVIDERS.pop(key, None)

        if asynchronous:
            asyncio.run(run_async())
        else:
            with httpx.Client(transport=httpx.MockTransport(endpoint)) as client:
                asyncio.run(call_provider(http_client=client))
        assert len(payloads) == 1
        assert (
            payloads[0]["response_format"]["json_schema"]["schema"] == marker["schema"]
        )
        assert "_sp_clause_syntax_grammar" not in payloads[0]
