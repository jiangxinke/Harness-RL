"""Evaluation retries preserve policy failures and the original question set."""

import importlib.util
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent))
SPEC = importlib.util.spec_from_file_location("dcc_evaluation", Path(__file__).with_name("evaluate.py"))
evaluation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluation)


def test_policy_errors_are_never_resampled():
    for kind in ("SPCentralEmptyResponse", "SPCentralInvalidToolCall", "GraphRecursionError", "EpisodeDeadlineExceeded"):
        row = {"status": "runtime_error", "detail": kind}
        assert not evaluation.needs_infrastructure_retry(row, 2)
    assert evaluation.needs_infrastructure_retry({"status": "runtime_error", "detail": "ConnectionError"}, 2)
    assert evaluation.needs_infrastructure_retry({"status": "runtime_error", "detail": "TimeoutError"}, 2)
    assert not evaluation.needs_infrastructure_retry({"status": "infrastructure_error", "inference_attempt": 3}, 2)


def test_retry_collection_is_bounded_and_keeps_all_questions():
    counts = Counter()

    def worker(job):
        key = job["task"]["id"]
        counts[key] += 1
        if key == "transient" and counts[key] == 1:
            raise ConnectionError("temporary transport failure")
        status = {"transient": "completed", "policy": "protocol_error", "broken": "infrastructure_error"}[key]
        return {"task_id": key, "status": status}

    results, attempts = [], []
    with ThreadPoolExecutor(3) as pool:
        evaluation.collect_predictions(pool, [{"task": {"id": key}} for key in ("transient", "policy", "broken")],
                                       attempts.append, results.append, worker=worker)
    assert counts == {"transient": 2, "policy": 1, "broken": 3}
    assert len(attempts) == 6
    assert {row["task_id"] for row in results} == {"transient", "policy", "broken"}
    assert len(results) == 3
    assert next(row for row in results if row["task_id"] == "broken")["inference_attempt"] == 3


def test_resume_cannot_relabel_predictions_with_a_changed_protocol(tmp_path):
    manifest = {"central_adapter": None, "temperature": .6, "task_inputs": ["fixed"],
                "episode_deadline_policy": "keep-zero-without-resampling-v1"}
    original = json.dumps(manifest)
    (tmp_path / "manifest.json").write_text(original)
    (tmp_path / "predictions.jsonl").write_text('"original prediction"\n')
    evaluation.verify_resume_manifest(tmp_path, {**manifest, "diagnose_delivery": True, "diagnose_http": True})
    for key, value in [("central_adapter", "other"), ("temperature", 0),
                       ("task_inputs", ["different"]), ("episode_deadline_policy", None)]:
        with pytest.raises(ValueError, match=key):
            evaluation.verify_resume_manifest(tmp_path, {**manifest, key: value})
        assert (tmp_path / "manifest.json").read_text() == original
        assert (tmp_path / "predictions.jsonl").read_text() == '"original prediction"\n'
    (tmp_path / "manifest.json").unlink()
    with pytest.raises(ValueError, match="original inference manifest"):
        evaluation.verify_resume_manifest(tmp_path, manifest)


def test_resume_uses_the_persisted_attempt_budget():
    attempts, results = [], []
    with ThreadPoolExecutor(1) as pool:
        evaluation.collect_predictions(pool, [{"task": {"id": "broken"}, "inference_attempt": 3}],
                                       attempts.append, results.append,
                                       worker=lambda _: {"task_id": "broken", "status": "infrastructure_error"})
    assert len(attempts) == len(results) == 1
    assert results[0]["inference_attempt"] == 3


def test_exhausted_worker_exception_retains_native_task_identity():
    identity = {"benchmark": "nba", "split": "test", "protocol": "native", "input_sha256": "public-input"}

    def broken(_):
        raise ConnectionError("unreachable")

    results = []
    with ThreadPoolExecutor(1) as pool:
        evaluation.collect_predictions(pool, [{"task": {"id": "question"}, "identity": identity}],
                                       lambda _: None, results.append, max_retries=0, worker=broken)
    assert results == [{**identity, "task_id": "question", "status": "infrastructure_error",
                        "detail": "ConnectionError", "inference_attempt": 1}]


def test_control_traces_exclude_message_contents_and_delegated_task():
    import json

    state = {"sp_current_stage": "research", "sp_loop_iteration": 3,
             "sp_last_handler_result": {"next_step": "continue", "summary": "private evidence"},
             "messages": [{"type": "ai", "content": "private response", "tool_calls": [{"name": "sp_delegate"}]}]}
    assert evaluation.control_summary(state)["last_tool_names"] == ["sp_delegate"]
    tools = [{"function": {"name": "sp_delegate", "description": "private description"}}]
    message = {"content": "private response", "tool_calls": [{"function": {
        "name": "sp_delegate", "arguments": {"target_agent": "reporter", "stage": "reporting", "task": "private request",
                                                "metadata": {"tool_names": ["read_file"], "skill_names": ["clause"]}},
    }}]}
    turn = SimpleNamespace(prompt_ids=[1, 2], output_ids=[3], finish_reason="stop", ill_formed=False)
    summary = evaluation.turn_summary(tools, message, turn)
    assert summary["available_tools"] == ["sp_delegate"]
    assert summary["calls"][0]["tool_names"] == ["read_file"]
    assert summary["calls"][0]["task_characters"] == len("private request")
    assert "private" not in json.dumps([evaluation.control_summary(state), summary])


def test_control_traces_preserve_partial_delegate_and_verification_status():
    state = {"sp_task_memory": {"entries": [
        {"action": "think", "content": "private reasoning"},
        {"actor": "coder", "action": "observe", "stage": "implementation", "content": "private evidence",
         "metadata": {"completion_status": "partial", "stop_reason": "tool_budget", "recovery_attempt": 3,
                      "task_kind": "data_audit", "execution_verification": {"passed": False, "detail": "private error"}}},
    ]}}
    summary = evaluation.control_summary(state)
    assert summary["observations"] == [{"actor": "coder", "action": "observe", "stage": "implementation",
                                         "completion_status": "partial", "stop_reason": "tool_budget", "recovery_attempt": 3,
                                         "task_kind": "data_audit", "execution_verification_passed": False}]
    assert "private" not in str(summary)


def test_full_test_selection_requires_all_and_only_test_ids(tmp_path, monkeypatch):
    import types

    import pytest

    tasks = [SimpleNamespace(id="a", split="test"), SimpleNamespace(id="b", split="test"),
             SimpleNamespace(id="train", split="train")]
    module = types.ModuleType("dcc_harness.data")
    module.load_tasks = lambda _: tasks
    monkeypatch.setitem(sys.modules, "dcc_harness.data", module)
    selection = tmp_path / "selection.json"

    def write(ids, mode="full-test"):
        selection.write_text(json.dumps({"source": "public", "ids": ids,
                                         "selection_mode": mode, "training_use": False}))

    write(["b", "a"])
    assert [task.id for task in evaluation.select_tasks(selection)] == ["b", "a"]
    for ids in (["a"], ["a", "b", "train"], ["a", "a"]):
        write(ids)
        with pytest.raises(ValueError):
            evaluation.select_tasks(selection)
    write(["a", "b"], mode="fixed-21")
    with pytest.raises(ValueError):
        evaluation.select_tasks(selection)


def test_inference_manifest_records_the_actual_eval_sampling(tmp_path, monkeypatch):
    import contextlib
    import types

    import pytest
    from slime_plugins.stackplanner.config import TrainingConfig

    config = TrainingConfig(run_id="manifest", eval_temperature=0.6, eval_top_p=0.95,
                            eval_top_k=20, eval_min_p=0.0, seed=17)
    config_path, selection, output = tmp_path / "config.json", tmp_path / "selection.json", tmp_path / "out"
    config_path.write_text(json.dumps(config.as_dict()))
    selection.write_text("{}")
    monkeypatch.setenv("SP_TRAINING_RESOLVED_CONFIG", str(config_path))
    monkeypatch.setattr(evaluation, "init_worker", lambda _: None)
    monkeypatch.setattr(evaluation, "select_tasks", lambda _: [SimpleNamespace(id="public-task", benchmark="nba", to_dict=lambda: {"id": "public-task"})])
    monkeypatch.setitem(sys.modules, "dcc_harness.evaluation.benchmarks", types.SimpleNamespace(PROTOCOL="public", DELIVERY_CONTRACT="native"))
    monkeypatch.setitem(sys.modules, "dcc_harness.evaluation.offline", types.SimpleNamespace(task_identity=lambda task: {"task_id": task.id, "input_sha256": "public"}))
    monkeypatch.setattr(evaluation.concurrent.futures, "ProcessPoolExecutor", lambda **_: contextlib.nullcontext(object()))

    class StopAfterManifest(Exception):
        pass

    def stop(_pool, jobs, *_, **__):
        assert jobs[0]["diagnose_delivery"] is True
        assert jobs[0]["diagnose_http"] is True
        raise StopAfterManifest

    monkeypatch.setattr(evaluation, "collect_predictions", stop)
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--config", str(config_path), "--selection", str(selection),
                                       "--output", str(output), "--server", "sampler.invalid:1", "--diagnose-delivery", "--diagnose-http"])
    with pytest.raises(StopAfterManifest):
        evaluation.main()
    manifest = json.loads((output / "inference/manifest.json").read_text())
    assert manifest["diagnose_delivery"] is True
    assert manifest["diagnose_http"] is True
    assert manifest["episode_deadline_policy"] == "keep-zero-without-resampling-v1"
    assert manifest["episode_timeout_seconds"] == config.episode_timeout_seconds
    assert manifest["infrastructure_retries"] == 2
    assert {key: manifest[key] for key in ("temperature", "top_p", "top_k", "min_p", "seed")} == {
        "temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "seed": 17}


def test_missing_full_clause_resources_fail_before_inference_or_private_scoring(tmp_path, monkeypatch):
    from slime_plugins.stackplanner.config import TrainingConfig

    config = TrainingConfig(run_id="resource-preflight", reward_config={"resource_root": str(tmp_path / "lexical-only")})
    config_path, output = tmp_path / "config.json", tmp_path / "out"
    config_path.write_text(json.dumps(config.as_dict()))
    monkeypatch.setenv("SP_TRAINING_RESOLVED_CONFIG", str(config_path))
    monkeypatch.setattr(evaluation, "init_worker", lambda _: None)
    monkeypatch.setattr(evaluation, "select_tasks", lambda _: [SimpleNamespace(benchmark="clause")])
    monkeypatch.setattr(evaluation, "bind_scoring_tasks", lambda *_: pytest.fail("private scoring was reached"))
    monkeypatch.setattr(evaluation.concurrent.futures, "ProcessPoolExecutor", lambda **_: pytest.fail("inference was started"))
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--config", str(config_path), "--selection", str(tmp_path / "selection.json"),
                                      "--output", str(output), "--server", "unused.invalid:1"])
    with pytest.raises(FileNotFoundError, match="complete CLAUSE scoring resources"):
        evaluation.main()
    assert not output.exists()


def test_scoring_preflight_only_checks_presence_leaving_pinned_validation_to_native_scorer(tmp_path):
    for relative in evaluation.CLAUSE_SCORING_FILES:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture, not validated weights")
    evaluation.verify_clause_scoring_resources({"reward_config": {"resource_root": str(tmp_path)}})


def test_clause_private_labels_bind_only_to_scoring_tasks(tmp_path, monkeypatch):
    import types

    public = SimpleNamespace(id='q', benchmark='clause', split='test', gold=None,
                             input_sha256=lambda: 'same-public-input')
    private = SimpleNamespace(id='q', benchmark='clause', split='test', gold=['private annotation'],
                              input_sha256=lambda: 'same-public-input')
    module = types.ModuleType('dcc_harness.data')
    module.load_tasks = lambda _: [private]
    monkeypatch.setitem(sys.modules, 'dcc_harness.data', module)
    selection = tmp_path / 'selection.json'
    selection.write_text(json.dumps({'scoring_source': 'private.jsonl'}))
    generation_tasks = [public]
    scoring_tasks = evaluation.bind_scoring_tasks(generation_tasks, selection)
    assert scoring_tasks == [private]
    assert generation_tasks == [public] and generation_tasks[0].gold is None


def test_clause_scoring_rejects_missing_or_mismatched_labels(tmp_path, monkeypatch):
    import types

    import pytest

    public = SimpleNamespace(id='q', benchmark='clause', split='test', gold=None,
                             input_sha256=lambda: 'public')
    selection = tmp_path / 'selection.json'
    selection.write_text('{}')
    with pytest.raises(ValueError, match='requires private annotations'):
        evaluation.bind_scoring_tasks([public], selection)
    selection.write_text(json.dumps({'scoring_source': 'private.jsonl'}))
    module = types.ModuleType('dcc_harness.data')
    monkeypatch.setitem(sys.modules, 'dcc_harness.data', module)
    for identity, split, fingerprint in [('other', 'test', 'public'), ('q', 'train', 'public'),
                                         ('q', 'test', 'different')]:
        private = SimpleNamespace(id=identity, benchmark='clause', split=split, gold=['annotation'],
                                  input_sha256=lambda fingerprint=fingerprint: fingerprint)
        module.load_tasks = lambda _, private=private: [private]
        with pytest.raises(ValueError, match='differs from the public task'):
            evaluation.bind_scoring_tasks([public], selection)
    private = SimpleNamespace(id='q', benchmark='clause', split='test', gold=['annotation'],
                              input_sha256=lambda: 'public')
    module.load_tasks = lambda _: [private, private]
    with pytest.raises(ValueError, match='duplicate task ID'):
        evaluation.bind_scoring_tasks([public], selection)


def test_bundle_scoring_keeps_native_label_binding(tmp_path):
    public = SimpleNamespace(benchmark='nba', gold=None)
    tasks = [public]
    assert evaluation.bind_scoring_tasks(tasks, tmp_path / 'unused.json') is tasks


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("wire", [False, True])
@pytest.mark.parametrize("fails", [False, True])
def test_optional_delivery_observer_preserves_the_actual_inference(monkeypatch, tmp_path, enabled, wire, fails):
    import contextlib

    events = []
    expected = {"status": "completed", "delivery": "Original public output"}
    job = {"task": {"id": "public-test", "split": "test"}, "output": str(tmp_path), "diagnose_delivery": enabled, "diagnose_http": wire, "inference_attempt": 1}
    original = json.loads(json.dumps(job))

    @contextlib.contextmanager
    def observe(output):
        events.append("enter")
        assert Path(output).is_relative_to(tmp_path)
        try:
            yield
        finally:
            events.append("exit")

    async def infer(actual):
        assert actual is job
        if fails:
            raise RuntimeError("actual inference failure")
        return expected

    monkeypatch.setitem(sys.modules, "delivery_audit", SimpleNamespace(observe_delivery=observe))
    monkeypatch.setitem(sys.modules, "experiments.dcc_clause_repair_20261119.http_audit", SimpleNamespace(observe_http=observe))
    monkeypatch.setattr(evaluation, "infer_task", infer)
    if fails:
        with pytest.raises(RuntimeError, match="actual inference failure"):
            evaluation.infer(job)
    else:
        assert evaluation.infer(job) is expected
    assert job == original
    assert events == ["enter"] * (int(enabled) + int(wire)) + ["exit"] * (int(enabled) + int(wire))


@pytest.mark.parametrize("flag", ["clause_syntax_grammar", "clause_capped_repetition_feedback", "clause_source_ready_no_reread", "clause_compact_reporter"])
def test_model_input_intervention_is_a_protocol_change_not_a_passive_observer(tmp_path, flag):
    previous = {"task_inputs": ["fixed"]}
    original = json.dumps(previous)
    (tmp_path / "manifest.json").write_text(original)
    (tmp_path / "predictions.jsonl").write_text('"unchanged"\n')
    # The previously absent flag meant disabled. Never reinterpret it as enabled.
    evaluation.verify_resume_manifest(tmp_path, {**previous, flag: False})
    with pytest.raises(ValueError, match=flag):
        evaluation.verify_resume_manifest(tmp_path, {**previous, flag: True})
    assert (tmp_path / "manifest.json").read_text() == original
    assert (tmp_path / "predictions.jsonl").read_text() == '"unchanged"\n'
