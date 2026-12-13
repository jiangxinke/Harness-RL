from __future__ import annotations

import importlib
from types import SimpleNamespace

import pytest
import ray

from slime_plugins.stackplanner import cli
from test_multinode_training import config, node


def overlap_config(**changes):
    settings = {
        "num_nodes": 2,
        "gpus_per_node": 2,
        "tensor_parallel_size": 2,
        "data_parallel_size": 2,
        "rollout_num_nodes": 2,
        "rollout_gpus_per_node": 2,
        "rollout_tensor_parallel_size": 2,
        "colocate": False,
        "fully_async": False,
        "actor_node_ips": ["192.0.2.2", "192.0.2.1"],
        "rollout_node_ips": ["192.0.2.2", "192.0.2.1"],
        "adapter_host": "192.0.2.2",
        "sglang_router_host": "auto",
        "frozen_base_url": "http://192.0.2.2:18002/v1",
    }
    return config(**(settings | changes))


def test_explicit_overlap_accepts_combined_capacity_and_keeps_role_order():
    cfg = overlap_config()
    nodes = [node(0, gpus=4), node(1, gpus=4)]
    for selected in nodes:
        selected["Resources"]["CPU"] = 6
    layout = cli._select_cluster_nodes(cfg, nodes)
    expected = [node(1)["NodeID"], node(0)["NodeID"]]
    assert [r["NodeID"] for r in layout["actor"]] == expected
    assert [r["NodeID"] for r in layout["rollout"]] == expected


@pytest.mark.parametrize("gpus,cpus", [(3, 32), (4, 5)])
def test_explicit_overlap_rejects_insufficient_combined_capacity(gpus, cpus):
    limited = node(0, gpus=gpus)
    limited["Resources"]["CPU"] = cpus
    with pytest.raises(cli.PreflightError, match="combined actor/rollout"):
        cli._select_cluster_nodes(overlap_config(), [limited, node(1, gpus=4)])


def test_explicit_partial_overlap_counts_only_roles_present_on_each_host():
    cfg = overlap_config(rollout_node_ips=["192.0.2.1", "192.0.2.3"])
    nodes = [node(0, gpus=4), node(1, gpus=2), node(2, gpus=2)]
    for selected, cpus in zip(nodes, [6, 3, 3], strict=True):
        selected["Resources"]["CPU"] = cpus
    layout = cli._select_cluster_nodes(cfg, nodes)
    assert [r["NodeID"] for r in layout["actor"]] == [node(1)["NodeID"], node(0)["NodeID"]]
    assert [r["NodeID"] for r in layout["rollout"]] == [node(0)["NodeID"], node(2)["NodeID"]]


@pytest.mark.parametrize("explicit", ["neither", "actor", "rollout"])
def test_automatic_role_selection_remains_disjoint(explicit):
    cfg = overlap_config(
        num_nodes=1,
        data_parallel_size=1,
        rollout_num_nodes=1,
        actor_node_ips=["192.0.2.1"] if explicit == "actor" else [],
        rollout_node_ips=["192.0.2.1"] if explicit == "rollout" else [],
    )
    layout = cli._select_cluster_nodes(cfg, [node(0, gpus=4), node(1, gpus=4)])
    assert layout["actor"][0]["NodeID"] != layout["rollout"][0]["NodeID"]
    with pytest.raises(cli.PreflightError):
        cli._select_cluster_nodes(cfg, [node(0, gpus=4)])


def test_explicit_single_host_overlap_opts_into_checked_launcher():
    cfg = overlap_config(
        num_nodes=1,
        data_parallel_size=1,
        rollout_num_nodes=1,
        actor_node_ips=["192.0.2.1"],
        rollout_node_ips=["192.0.2.1"],
    )
    layout = cli._select_cluster_nodes(cfg, [node(0, gpus=4)])
    assert layout["actor"][0]["NodeID"] == layout["rollout"][0]["NodeID"]
    assert cli._requires_cluster_launcher(cfg)
    assert not cli._requires_cluster_launcher(config())
    assert cli._requires_cluster_launcher(config(colocate=False))


def test_explicit_overlap_native_role_offsets_use_distinct_gpu_bundles(monkeypatch):
    from slime.ray import placement_group as native

    cfg = overlap_config()
    layout = cli._select_cluster_nodes(cfg, [node(0, gpus=4), node(1, gpus=4)])
    captured = []
    pg = SimpleNamespace(ready=lambda: "ready")
    module = importlib.import_module("ray.util.placement_group")
    monkeypatch.setattr(module, "placement_group", lambda bundles, **_: captured.extend(bundles) or pg)
    monkeypatch.setattr(ray, "get", lambda refs, **_: refs)
    monkeypatch.setattr(ray, "kill", lambda _: None)
    locations = [("192.0.2.2", 1), ("192.0.2.2", 0), ("192.0.2.1", 1), ("192.0.2.1", 0),
                 ("192.0.2.2", 3), ("192.0.2.2", 2), ("192.0.2.1", 3), ("192.0.2.1", 2)]

    class Info:
        @staticmethod
        def options(**kwargs):
            index = kwargs["scheduling_strategy"].placement_group_bundle_index
            actor = SimpleNamespace(get_ip_and_gpu_id=SimpleNamespace(remote=lambda: locations[index]))
            return SimpleNamespace(remote=lambda: actor)

    monkeypatch.setattr(native, "InfoActor", Info)
    monkeypatch.setattr(native, "_create_placement_group", native._create_placement_group)
    monkeypatch.setattr(native, "create_rollout_manager", native.create_rollout_manager)
    cli._install_cluster_placement(cfg, layout)
    args = SimpleNamespace(actor_num_nodes=2, actor_num_gpus_per_node=2, rollout_num_gpus=4,
                           debug_train_only=False, debug_rollout_only=False, rollout_external=False,
                           colocate=False, use_critic=False)
    result = native.create_placement_groups(args)
    actor_indices = result["actor"][1][:4]
    rollout_indices = result["rollout"][1]
    assert actor_indices == [1, 0, 3, 2]
    assert rollout_indices == [5, 4, 7, 6]
    actor_devices = {locations[i] for i in actor_indices}
    rollout_devices = {locations[i] for i in rollout_indices}
    assert len(actor_devices) == len(rollout_devices) == 4
    assert actor_devices.isdisjoint(rollout_devices)
    assert len(captured) == 8
    assert all(b["GPU"] == b["CPU"] == 1 for b in captured)
    assert sum("node:192.0.2.1" in b for b in captured) == 4
    assert sum("node:192.0.2.2" in b for b in captured) == 4


@pytest.mark.parametrize("mode", ["separate", "colocate", "train_only", "rollout_only"])
def test_preflight_passes_total_gpu_requirement_without_double_counting(monkeypatch, tmp_path, mode):
    changes = {mode: True} if mode != "separate" else {}
    if mode == "train_only":
        changes["replay_path"] = "replay/{rollout_id}.pt"
    cfg = overlap_config(output_root=str(tmp_path), **changes)
    per_node = 4 if mode == "separate" else 2
    nodes = [node(0, gpus=per_node), node(1, gpus=per_node)]
    for selected in nodes:
        selected["Resources"]["CPU"] = 6 if mode == "separate" else 3
    requests = []
    monkeypatch.setattr(ray, "is_initialized", lambda: True)
    monkeypatch.setattr(ray, "nodes", lambda: nodes)
    monkeypatch.setattr(ray, "available_resources", lambda: {"GPU": 2 * per_node})
    monkeypatch.setattr(ray, "get", lambda refs, **_: refs)
    monkeypatch.setattr(cli, "_visibility_spec", lambda _: {})
    monkeypatch.setattr(cli, "_search_r1_identity", lambda _: {"endpoint": "http://192.0.2.3:8000"})

    class Probe:
        def options(self, **kwargs):
            assert kwargs["num_gpus"] == 0
            return self

        def remote(self, command, **kwargs):
            import json

            spec = json.loads(kwargs["input"])
            assert spec["required_gpus"] == per_node
            assert spec["multiple_hosts"]
            requests.append(spec)
            return '{"errors": []}'

    monkeypatch.setattr(ray, "remote", lambda _: Probe())
    layout = cli._cluster_preflight(cfg, {})
    assert len(layout["actor"]) == (0 if mode == "rollout_only" else 2)
    assert len(layout["rollout"]) == len(requests) == 2
    assert not list(tmp_path.iterdir())


def test_disjoint_explicit_roles_keep_one_headroom_cpu_each():
    cfg = overlap_config(rollout_node_ips=["192.0.2.3", "192.0.2.4"])
    nodes = [node(index, gpus=2) for index in range(4)]
    for selected in nodes:
        selected["Resources"]["CPU"] = 3
    layout = cli._select_cluster_nodes(cfg, nodes)
    assert {selected["NodeID"] for selected in layout["actor"]}.isdisjoint(
        selected["NodeID"] for selected in layout["rollout"]
    )
    nodes[0]["Resources"]["CPU"] = 2
    with pytest.raises(cli.PreflightError):
        cli._select_cluster_nodes(cfg, nodes)
