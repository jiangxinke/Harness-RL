import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from serving import load_endpoints, route_row
from train_lora import publish_adapter_fleet


def test_actor_and_frozen_routing_preserve_task_and_reward_scope(tmp_path):
    source = tmp_path / "finre.json"
    source.write_text(json.dumps({"reward_config": {"bundle": "trusted/train"}, "training_prompt_prefix": "original"}))
    row = {"prompt": "public only", "metadata": {"public": 1}, "_training_config": str(source)}
    routed = route_row(row, "worker:1234", tmp_path / "local")
    cfg = json.loads(Path(routed["_training_config"]).read_text())
    assert cfg["actor_base_url"] == cfg["frozen_base_url"] == "http://worker:1234/v1"
    assert cfg["reward_config"] == {"bundle": "trusted/train"}
    assert routed["prompt"] == row["prompt"] and routed["metadata"] is row["metadata"]
    assert json.loads(source.read_text()).get("actor_base_url") is None


def test_duplicate_engine_is_rejected(tmp_path):
    manifest = tmp_path / "engines.json"
    manifest.write_text(json.dumps([{"server": "engine:1234"}] * 2))
    with pytest.raises(ValueError, match="duplicate"):
        load_endpoints(manifest, "ignored:1234")


def test_routed_configs_do_not_alias_same_basename_or_changed_contents(tmp_path):
    def route(source, objective):
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text(json.dumps({"reward_function": objective}))
        row = route_row({"_training_config": str(source)}, "worker:1234", tmp_path / "local")
        path = Path(row["_training_config"])
        assert json.loads(path.read_text())["reward_function"] == objective
        return path

    first = route(tmp_path / "a/train.json", "native")
    second = route(tmp_path / "b/train.json", "shaped")
    changed = route(tmp_path / "a/train.json", "shaped")
    assert len({first, second, changed}) == 3
    assert json.loads(first.read_text())["reward_function"] == "native"


def test_one_policy_persisted_before_all_replicas_load(tmp_path, monkeypatch):
    import train_lora

    saves, calls = [], []
    class Model:
        def save_pretrained(self, path, **kwargs):
            saves.append(path)
            (path / "adapter_config.json").write_text("{}")

    persistent = tmp_path / "persistent/new"
    def post(server, operation, body):
        assert (persistent / "adapter_config.json").exists()
        calls.append((server, operation, body["lora_name"]))
    monkeypatch.setattr(train_lora, "post_json", post)
    publish_adapter_fleet(Model(), tmp_path / "local/new", persistent,
                          [{"server": f"engine:{p}"} for p in (1234, 1235)], "new", "old", [])
    assert len(saves) == 1
    for port in (1234, 1235):
        assert [c[1:] for c in calls if c[0] == f"engine:{port}"] == [
            ("unload_lora_adapter", "old"), ("load_lora_adapter", "new")]
