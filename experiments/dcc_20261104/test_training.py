import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "dcc_lora_training", Path(__file__).with_name("train_lora.py")
)
training = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(training)


def test_group_advantages_keep_questions_independent():
    result = training.group_advantages([0.0] * 8 + [0.0, 1.0] * 4 + [100.0] * 48)
    assert result[:8] == [0.0] * 8
    assert result[8] == pytest.approx(-1.0, abs=1e-5)
    assert result[9] == pytest.approx(1.0, abs=1e-5)
    assert result[16:] == [0.0] * 48
    assert sum(result) == pytest.approx(0.0)


def test_incomplete_round_is_rejected():
    with pytest.raises(ValueError):
        training.group_advantages([0.0] * 63)


def test_fleet_episode_binds_frozen_base_to_assigned_replica(monkeypatch):
    import importlib
    from types import SimpleNamespace

    from slime.utils.types import Sample

    native = importlib.import_module("slime_plugins.stackplanner.benchmark_training")
    generation = importlib.import_module("slime_plugins.stackplanner.generate")
    adapter = SimpleNamespace(generation_kwargs={})
    monkeypatch.setattr(generation, "_load_training_config", lambda: object())
    monkeypatch.setattr(generation, "_adapter_service", lambda *a: SimpleNamespace(adapter=adapter))
    seen = []

    async def generate(args, base, sampling):
        seen.append(args)
        return [Sample(reward=.5, metadata={"role": "central"}, loss_mask=[1])]

    monkeypatch.setattr(native, "generate", generate)
    row = {"prompt": "Audit the supplied document.", "metadata": {}}
    result = training._episode((row, 0, 0, "replica.invalid:2345", "actor-step2", "base-model"))
    assert result["reward"] == .5
    assert seen[0].stackplanner_frozen_base_url == "http://replica.invalid:2345/v1"
    assert seen[0].generation_kwargs == {"lora_path": "actor-step2"}
    assert adapter.generation_kwargs == seen[0].generation_kwargs


def test_kl_estimator_is_weighted_by_the_rollout_policy():
    import torch

    old = torch.tensor([0.8, 0.2], dtype=torch.float64)
    new = torch.tensor([0.6, 0.4], dtype=torch.float64)
    estimate = (old * training.old_to_new_kl(new.log() - old.log())).sum()
    expected = (old * (old.log() - new.log())).sum()
    assert float(estimate) == pytest.approx(float(expected))
    assert float(training.old_to_new_kl(torch.tensor(-27.0))) == pytest.approx(26.0)


def test_logprob_outliers_map_later_chunks_back_through_the_full_response_mask():
    import json

    sample = {
        "tokens": list(range(607)),
        "response_length": 600,
        "loss_mask": [0, 1] * 300,
        "metadata": {"model_version": "actor-version-16", "gold": "private-gold"},
        "prompt": "private-prompt",
    }
    context = {
        "completed_updates": 17, "batch_step": 17,
        "policy_name": "actor-version-16", "policy_version": 16,
        "rank": 2, "scheduled_segment_index": 14,
        "rank_segment_index": 3, "padding": False,
        "gold": "private-gold",  # Unrelated caller metadata must not leak.
    }
    previous_chunk = training.logprob_outlier_record(
        sample, chunk_offset=0, bad_indices=[255], tokens=[518],
        old=[-0.1], current=[-20.0], context=context,
    )
    later_chunk = training.logprob_outlier_record(
        sample, chunk_offset=256, bad_indices=[0, 43], tokens=[520, 606],
        old=[-0.1, -0.2], current=[-20.0, -30.0], context=context,
    )
    assert previous_chunk["response_positions"] == [511]
    assert later_chunk["trainable_positions"] == [256, 299]
    assert later_chunk["response_positions"] == [513, 599]
    assert later_chunk["sequence_positions"] == [520, 606]
    assert later_chunk["chunk_trainable_offset"] == 256
    assert later_chunk["sample_model_version"] == "actor-version-16"
    for key, value in context.items():
        if key != "gold":
            assert later_chunk[key] == value
    for key in ("sequence_sha256", "response_sha256", "mask_sha256"):
        assert len(later_chunk[key]) == 64
        assert later_chunk[key] == previous_chunk[key]
    assert len({later_chunk[key] for key in ("sequence_sha256", "response_sha256", "mask_sha256")}) == 3
    assert later_chunk["tokens"] == [sample["tokens"][index] for index in later_chunk["sequence_positions"]]
    assert "private" not in json.dumps(later_chunk)
    assert "loss_mask" not in later_chunk and "prompt" not in later_chunk


def test_logprob_outlier_identity_supports_tiny_smoke_and_fingerprints_mask_changes():
    sample = {"tokens": [7] * 64 + [12], "response_length": 1, "loss_mask": [1]}

    def record(value):
        return training.logprob_outlier_record(
            value, chunk_offset=0, bad_indices=[0], tokens=[12], old=[0.0], current=[-10.0],
            context={"rank": 0, "completed_updates": 0},
        )

    original = record(sample)
    assert original["response_positions"] == [0]
    assert original["sequence_positions"] == [64]
    assert original["policy_name"] is None and original["policy_version"] is None
    assert original["batch_step"] is None and original["scheduled_segment_index"] is None
    assert original["sample_model_version"] is None
    changed = record({**sample, "tokens": [8] * 64 + [12]})
    assert changed["sequence_sha256"] != original["sequence_sha256"]
    assert changed["response_sha256"] == original["response_sha256"]
    assert changed["mask_sha256"] == original["mask_sha256"]
    changed = record({"tokens": [7] * 63 + [8, 12], "response_length": 2, "loss_mask": [0, 1]})
    assert changed["mask_sha256"] != original["mask_sha256"]
    assert changed["response_sha256"] != original["response_sha256"]
    assert changed["response_positions"] == [1]
    assert changed["sequence_positions"] == [64]


def test_logprob_chunk_offsets_survive_nonreentrant_checkpoint_recomputation():
    import torch
    from torch.utils.checkpoint import checkpoint

    sample = {"tokens": [7] + [12] * 600, "response_length": 600, "loss_mask": [0, 1] * 300}
    values = torch.ones(300, requires_grad=True)
    records = []

    def chunk_loss(chunk, chunk_offset):
        records.append(training.logprob_outlier_record(
            sample, chunk_offset=chunk_offset, bad_indices=[0],
            tokens=[12], old=[0.0], current=[-10.0],
        ))
        return chunk.square().sum()

    losses = [checkpoint(chunk_loss, values[offset:offset + 256], offset, use_reentrant=False)
              for offset in range(0, len(values), 256)]
    sum(losses).backward()
    assert values.grad.tolist() == [2.0] * 300
    assert len(records) > 2, "checkpoint did not exercise backward recomputation"
    assert {record["chunk_trainable_offset"] for record in records} == {0, 256}
    for record in records:
        expected = 1 if record["chunk_trainable_offset"] == 0 else 513
        assert record["response_positions"] == [expected]


def test_rng_recovery_preserves_resampling_progress():
    import json
    import random

    rng = random.Random(42)
    for _ in range(7):
        rng.sample(range(900), 8)
    state = json.loads(json.dumps(rng.getstate()))
    restored = random.Random()
    restored.setstate(training.restore_rng_state(state))
    assert restored.sample(range(900), 8) == rng.sample(range(900), 8)


def test_retry_does_not_block_completed_episode_collection():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    completed_other = Event()
    first = True

    def worker(index):
        nonlocal first
        if index == 0:
            if first:
                first = False
                raise RuntimeError("transient")
            assert completed_other.wait(2), "result processing blocked on retry"
        return index

    results, errors = [], []

    def record(value):
        results.append(value)
        if value == 1:
            completed_other.set()

    with ThreadPoolExecutor(2) as pool:
        training.collect_episode_jobs(pool, [0, 1], record,
                                      lambda *args: errors.append(args), worker=worker)
    assert sorted(results) == [0, 1]
    assert len(errors) == 1


def test_adapter_save_does_not_read_frozen_model_state(tmp_path):
    import torch

    class Model:
        def save_pretrained(self, path, **kwargs):
            state = kwargs["state_dict"]
            assert list(state) == ["base_model.model.layer.lora_A.default.weight"]
            assert state[next(iter(state))].device.type == "cpu"
            assert kwargs["save_embedding_layers"] is False

    training.save_adapter(
        Model(),
        tmp_path,
        [("base_model.model.layer.lora_A.default.weight", torch.ones(2, 3))],
    )


def test_missing_retrieval_config_fails_before_model_loading(tmp_path, monkeypatch):
    import json

    rows = tmp_path / "tasks.jsonl"
    rows.write_text(
        json.dumps({"metadata": {"benchmark_task": {"benchmark": "dcc"}}}) + "\n"
    )
    monkeypatch.delenv("DCC_CONFIG", raising=False)
    with pytest.raises(ValueError, match="DCC_CONFIG before loading"):
        training.validate_rollout_environment({"data_path": str(rows)})


def test_reclamation_leaves_other_adapter_namespaces_loaded(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import requests

    own_root = tmp_path / "own-run"
    inventory = {"data": [
        {"id": "own-run-step001-previous", "root": str(own_root / "old")},
        {"id": "own-run-step002-other-root", "root": str(tmp_path / "other" / "new")},
        {"id": "other-run-step001", "root": str(own_root / "other")},
        {"id": "base", "root": None},
    ]}
    monkeypatch.setattr(requests, "get", lambda *a, **k: SimpleNamespace(
        raise_for_status=lambda: None, json=lambda: inventory))
    calls = []
    monkeypatch.setattr(training, "post_json", lambda *a: calls.append(a))
    assert training.reclaim_run_adapters("engine", "own-run", own_root) == ["own-run-step001-previous"]
    assert calls == [("engine", "unload_lora_adapter", {"lora_name": "own-run-step001-previous"})]


def test_publication_replaces_an_adapter_at_engine_capacity(tmp_path, monkeypatch):
    class Model:
        def save_pretrained(self, path, **kwargs):
            (path / "adapter_config.json").write_text("{}")

    active = {"old"}
    persistent = tmp_path / "persistent" / "new"

    def engine(server, endpoint, payload):
        assert (persistent / "adapter_config.json").is_file()
        if endpoint == "unload_lora_adapter":
            active.remove(payload["lora_name"])
        else:
            assert not active, "engine has no free adapter slot"
            active.add(payload["lora_name"])
        return {"success": True}

    monkeypatch.setattr(training, "post_json", engine)
    training.publish_adapter(
        Model(), tmp_path / "local" / "new", persistent, "engine", "new", "old", None, []
    )
    assert active == {"new"}
