"""Exercise train/eval boundaries with real staging, contracts and final extraction."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

if os.environ.get("SP_NATIVE_TEST_CHILD") != "1":

    def test_computational_audit_runtime_in_isolated_process():
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "--noconftest", str(Path(__file__).resolve()), "-q"],
            cwd=root,
            env={**os.environ, "SP_NATIVE_TEST_CHILD": "1"},
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr

else:
    import asyncio
    import contextlib
    import importlib.util
    import json
    from types import SimpleNamespace

    ROOT = Path(__file__).resolve().parents[1]
    for path in (ROOT / "slime", ROOT / "StackPlanner2-DCCv2", ROOT / "StackPlanner2-DCCv2/backend/packages/harness"):
        sys.path.insert(0, str(path))

    @pytest.mark.parametrize("runner", ["train", "eval"])
    @pytest.mark.parametrize("auditor,tamper", [(None, False), ("coder", False), ("coder", True), ("coder", "then_error")])
    def test_auditor_propagates_and_changed_sources_are_unscored(tmp_path, monkeypatch, runner, auditor, tamper):
        from dcc_harness.data import InputFile, Task
        from dcc_harness.datasets.benchmark_plugins import BenchmarkPlugin, stage_files
        from slime.utils.types import Sample
        from slime_plugins.stackplanner import benchmark_data, benchmark_training, generate, model_factory
        from slime_plugins.stackplanner.config import TrainingConfig
        from slime_plugins.stackplanner.rewards import RewardResult

        from deerflow.config.paths import get_paths
        from deerflow.runtime.user_context import get_effective_user_id
        from deerflow.sp import runtime
        from deerflow.sp.memory import TaskMemoryStack

        monkeypatch.setenv("DEER_FLOW_HOME", str(tmp_path / "native"))
        monkeypatch.setenv("SP_TRAINING_LOCAL_ROOT", str(tmp_path / "runtime"))
        task = Task(
            id="synthetic",
            benchmark="dcc_files",
            split="train",
            prompt="Audit these original public figures.",
            files=(
                InputFile("facts.txt", "Original public figures: 2 + 2 = 4.\n"),
                InputFile("rules.txt", (ROOT / "StackPlanner2-DCCv2/configs/dcc/prompts/finauditing/finre.md").read_text()),
                InputFile("dcc-context.json", '{"retrieval":{"document_ids":[]}}'),
            ),
            gold="PRIVATE-UNUSED",
        )
        plugin = BenchmarkPlugin(name="dcc_files", prepare_task=lambda public: public.prompt, prepare_inputs=stage_files, skills_path=tmp_path)
        native_config = tmp_path / "native.json"
        native_config.write_text(json.dumps({"sandbox": {"use": "deerflow.sandbox.local:LocalSandboxProvider"}, "models": [{"name": "base", "model": "qwen", "use": "langchain_openai:ChatOpenAI"}]}))
        cfg = TrainingConfig.from_mapping(
            {
                "run_id": "runtime",
                "experiment": "BENCHMARK",
                "custom_generate_function": "slime_plugins.stackplanner.benchmark_training.generate",
                "stackplanner_path": str(ROOT / "StackPlanner2-DCCv2"),
                "deer_flow_config_path": str(native_config),
                "output_root": str(tmp_path / "results"),
                "public_file_auditor": auditor,
            }
        )
        captured = {}

        class Factory:
            def __init__(self, *, config, **kwargs):
                self.config = config
                self.router = SimpleNamespace(route=lambda role: SimpleNamespace(backend=SimpleNamespace(value="frozen")))

            def provider_calls(self, *, seal=False):
                # This graph never invoked a provider, even on a source edit.
                return ()

            async def finish(self, *, reward, **kwargs):
                captured["finish"] = {"reward": reward, **kwargs}
                return [Sample(tokens=[1, 2], response_length=1, loss_mask=[1], rollout_log_probs=[-0.1], reward=reward)]

            async def abort(self, **kwargs):
                pass

        service = SimpleNamespace(adapter=SimpleNamespace(debug_callback=None), app_handle=SimpleNamespace(port=1))
        for module in (benchmark_training, generate):
            monkeypatch.setattr(module, "_load_training_config", lambda: cfg)
            monkeypatch.setattr(module, "_adapter_service", lambda *args: service)
        for module in (benchmark_training, model_factory):
            monkeypatch.setattr(module, "EpisodeModelFactory", Factory)
            monkeypatch.setattr(module, "make_openai_model_builder", lambda **kwargs: None)
        monkeypatch.setattr(benchmark_data, "task_from_sample", lambda sample: task)
        monkeypatch.setattr(benchmark_data, "training_plugin", lambda task: plugin)
        monkeypatch.setattr(benchmark_data, "training_bundle_scope", lambda *args: contextlib.nullcontext())

        def score(outcome, config):
            captured["scored"] = outcome.final_answer
            return RewardResult(1.0, {"success": 1.0})

        monkeypatch.setattr(benchmark_training, "_load_function", lambda path: score)

        def graph(options, *, app_config):
            context = options["context"]

            class Graph:
                async def astream(self, inputs, **kwargs):
                    contract = inputs["sp_task_contract"]
                    expected = auditor or "researcher"
                    assert contract["source_requirements"]["audit_agent"] == expected
                    assert "PRIVATE-UNUSED" not in str(inputs)
                    captured["contract"] = contract
                    if tamper:
                        path = get_paths().sandbox_uploads_dir(context["thread_id"], user_id=get_effective_user_id()) / "facts.txt"
                        path.write_text("Changed source.\n")
                    stack = TaskMemoryStack()
                    stack.append_delegate("Audit", run_id=context["run_id"], metadata={"target_agent": expected})
                    stack.append_observe("Reversal", actor=expected, run_id=context["run_id"], metadata={"completion_status": "complete", "evidence_gaps": []})
                    yield (
                        "values",
                        {
                            "sp_task_contract": contract,
                            "sp_loop_run_id": context["run_id"],
                            "sp_task_memory": stack.to_dict(),
                            "sp_source_access": {"run_id": context["run_id"], "reads": {item["path"]: [[1, item["total_lines"]]] for item in contract["source_requirements"]["files"]}},
                            "sp_current_stage": "finished",
                            "sp_last_handler_result": {"next_step": "finish"},
                            "sp_last_run_summary": "Reversal",
                        },
                    )
                    if tamper == "then_error":
                        raise ConnectionError("Synthetic graph failure after source edit")

            return Graph()

        monkeypatch.setattr(runtime, "make_sp_agent", graph)
        if runner == "train":
            sample = Sample(index=1, prompt="Public synthetic prompt", metadata={})
            [trained] = asyncio.run(benchmark_training.generate(SimpleNamespace(hf_checkpoint="base"), sample, {}))
            assert captured["finish"]["base_sample"] is sample
            assert not trained.remove_sample and trained.loss_mask == [1]
            assert trained.reward == (0.0 if tamper else 1.0)
            if tamper:
                assert captured["finish"]["termination"] == "source_integrity_error"
                assert captured["finish"]["reward_components"]["policy_completed"] == 0.0
                assert "scored" not in captured
            else:
                assert captured["scored"] == "Reversal"
        else:
            monkeypatch.syspath_prepend(str(ROOT / "experiments/dcc_20261104"))
            spec = importlib.util.spec_from_file_location("computational_audit_eval", ROOT / "experiments/dcc_20261104/evaluate.py")
            evaluation = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(evaluation)
            result = asyncio.run(evaluation.infer_task({"task": task.to_dict(), "server": "fake.invalid:1", "adapter": None, "output": str(tmp_path / "eval")}))
            assert result["status"] == ("source_integrity_error" if tamper else "completed")
            assert not evaluation.needs_infrastructure_retry(result, 2)
            assert result.get("delivery", "") == ("" if tamper else "Reversal")
        assert captured["contract"]["source_requirements"]["audit_agent"] == (auditor or "researcher")
