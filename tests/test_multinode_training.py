from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import ray

from slime_plugins.stackplanner import cli
from slime_plugins.stackplanner.config import TrainingConfig

ROOT = Path(__file__).resolve().parents[1]
DCC_LEGACY = "rollout_num_gpus" in {field.name for field in dataclasses.fields(TrainingConfig)}


def config(**changes):
    return TrainingConfig.from_mapping({"run_id": "multinode-test", "colocate": True, "fully_async": False, **changes})


def node(index, *, gpus=8, alive=True):
    address = f"192.0.2.{index + 1}"
    return {
        "NodeID": f"{index:056x}",
        "NodeManagerAddress": address,
        "Alive": alive,
        "Resources": {"GPU": gpus, "CPU": 32, f"node:{address}": 1},
    }


@pytest.mark.parametrize(
    "tp,pp,cp,dp,ok", [(2, 2, 1, 4, True), (2, 2, 2, 2, True), (3, 1, 1, 5, False), (2, 2, 1, 8, False)]
)
def test_actor_topology_and_independent_rollout_tp(tp, pp, cp, dp, ok):
    cfg = config(
        num_nodes=2,
        tensor_parallel_size=tp,
        pipeline_parallel_size=pp,
        context_parallel_size=cp,
        data_parallel_size=dp,
        colocate=False,
        rollout_gpus_per_node=8,
        rollout_tensor_parallel_size=1,
    )
    assert cli._topology_check(cfg).ok is ok


@pytest.mark.parametrize(
    "changes",
    [
        {"tensor_parallel_size": 0},
        {"context_parallel_size": True},
        {"ray_address": "local"},
        {"ray_address": ""},
        {"fully_async": True},
        {"rollout_gpus_per_node": 4},
        {"actor_node_ips": ["192.0.2.1", "192.0.2.1"]},
        {"extra_slime_args": ["--rollout-num-gpus=100"]},
        {"extra_slime_args": ["--tensor_model_parallel_size", "8"]},
    ],
)
def test_invalid_or_overridden_topology_rejected(changes):
    with pytest.raises(ValueError):
        config(**changes)


def test_batch_and_expert_divisibility():
    assert not cli._topology_check(config(data_parallel_size=8, samples_per_prompt=3, rollout_batch_size=1)).ok
    assert not cli._topology_check(config(expert_parallel_size=3)).ok


def test_command_passes_rollout_capacity_router_and_tokenizer():
    cfg = config(
        num_nodes=2,
        tensor_parallel_size=2,
        pipeline_parallel_size=2,
        data_parallel_size=4,
        colocate=False,
        rollout_num_nodes=1,
        rollout_gpus_per_node=4,
        rollout_tensor_parallel_size=1,
        sglang_router_host="192.0.2.4",
        sglang_router_port=31000,
        tokenizer="models/tokenizer",
    )
    command = cli.build_slime_command(cfg)
    for flag, value in {
        "--actor-num-nodes": "2",
        "--actor-num-gpus-per-node": "8",
        "--rollout-num-gpus": "4",
        "--num-gpus-per-node": "4",
        "--rollout-num-gpus-per-engine": "1",
        "--sglang-router-ip": "192.0.2.4",
        "--sglang-router-port": "31000",
        "--tokenizer-model": str(ROOT / "models/tokenizer"),
    }.items():
        assert command[command.index(flag) + 1] == value
    assert command[1:4] == ("-m", "slime_plugins.stackplanner.cli", "--run-trainer")
    assert "--sglang-router-ip" not in cli.build_slime_command(config())
    assert "--sglang-router-ip" not in cli.build_slime_command(config(sglang_router_host="auto"))


def test_default_single_node_uses_native_trainer_without_live_checks(monkeypatch):
    def unexpected_preflight(*_args, **_kwargs):
        pytest.fail("default single-node planning must not run cluster preflight")

    monkeypatch.setattr(cli, "_cluster_preflight", unexpected_preflight)
    cfg = config()
    command = cli.build_slime_command(cfg)
    assert command[:2] == (sys.executable, str(ROOT / "slime/train.py"))
    assert "--run-trainer" not in command
    plan = cli.build_plan(cfg)
    visibility = next(check for check in plan.checks if check.name == "Ray cluster visibility")
    assert visibility.ok and "not requested" in visibility.detail


@pytest.mark.parametrize(
    "changes", [{"cluster_preflight": True}, {"num_nodes": 2}, {"actor_node_ips": ["192.0.2.1"]}]
)
def test_cluster_or_explicitly_checked_launch_retains_wrapper(changes):
    command = cli.build_slime_command(config(**changes))
    assert command[1:4] == ("-m", "slime_plugins.stackplanner.cli", "--run-trainer")


@pytest.mark.skipif(not DCC_LEGACY, reason="DCC native separate-GPU launch policy")
def test_single_host_separate_gpus_keeps_native_launch_and_loopback():
    cfg = config(colocate=False, fully_async=True, gpus_per_node=2, data_parallel_size=2)
    command = cli.build_slime_command(cfg)
    assert command[:2] == (sys.executable, str(ROOT / "slime/train_async.py"))
    assert command.count("--rollout-num-gpus") == 1
    assert command[command.index("--rollout-num-gpus") + 1] == "2"
    assert cli._endpoint_check(cfg).ok
    assert not cli._requires_cluster_launcher(cfg)


@pytest.mark.skipif(not DCC_LEGACY, reason="DCC legacy rollout GPU allocation")
@pytest.mark.parametrize("count", [2, 8, 10, 24])
def test_dcc_legacy_rollout_count_is_exact_and_uses_native_path(count):
    cfg = config(colocate=False, fully_async=True, rollout_num_gpus=count)
    command = cli.build_slime_command(cfg)
    assert command[:2] == (sys.executable, str(ROOT / "slime/train_async.py"))
    assert command.count("--rollout-num-gpus") == 1
    assert command[command.index("--rollout-num-gpus") + 1] == str(count)
    assert command[command.index("--num-gpus-per-node") + 1] == "8"
    assert cfg.effective_rollout_num_gpus == count
    assert cli._endpoint_check(cfg).ok
    assert TrainingConfig.from_mapping(cfg.as_dict()).effective_rollout_num_gpus == count


@pytest.mark.skipif(not DCC_LEGACY, reason="DCC legacy rollout GPU allocation")
def test_dcc_rollout_total_and_dimensions_must_agree():
    cfg = config(colocate=False, rollout_num_gpus=12, rollout_num_nodes=2, rollout_gpus_per_node=6)
    assert cfg.effective_rollout_num_gpus == 12
    assert cfg.effective_rollout_nodes == 2 and cfg.effective_rollout_gpus_per_node == 6
    assert cli._requires_cluster_launcher(cfg)
    for dimensions in (
        {"rollout_num_nodes": 2, "rollout_gpus_per_node": 4},
        {"rollout_num_nodes": 5},
        {"rollout_gpus_per_node": 8},
    ):
        with pytest.raises(ValueError, match="rollout_num_gpus.*conflicts"):
            config(colocate=False, rollout_num_gpus=12, **dimensions)
    cfg = config(colocate=False, rollout_num_gpus=12, rollout_num_nodes=2)
    assert cfg.effective_rollout_gpus_per_node == 6
    cfg = config(colocate=False, rollout_num_gpus=12, rollout_gpus_per_node=6)
    assert cfg.effective_rollout_nodes == 2
    cfg = config(colocate=False, tensor_parallel_size=4, rollout_tensor_parallel_size=2, rollout_num_gpus=6)
    assert cfg.effective_rollout_num_gpus == 6
    with pytest.raises(ValueError, match="rollout_num_gpus.*divisible"):
        config(colocate=False, rollout_tensor_parallel_size=4, rollout_num_gpus=6)


@pytest.mark.skipif(not DCC_LEGACY, reason="DCC legacy rollout GPU allocation")
def test_dcc_legacy_cli_allocation_is_not_duplicated_or_rounded():
    cfg, forwarded, _ = cli.resolve_config(
        [
            "--run-id",
            "legacy-cli",
            "--gpus-per-node",
            "4",
            "--data-parallel-size",
            "4",
            "--rollout-num-gpus",
            "2",
        ]
    )
    assert forwarded == []
    assert cfg.fully_async is True and cfg.colocate is False
    command = cli.build_slime_command(cfg)
    assert command[:2] == (sys.executable, str(ROOT / "slime/train_async.py"))
    assert command.count("--rollout-num-gpus") == 1
    assert command[command.index("--rollout-num-gpus") + 1] == "2"
    assert cli._topology_check(cfg).ok
    with pytest.raises(cli.PreflightError, match="equal per-node"):
        cli._select_cluster_nodes(cfg, [node(0), node(1)])
    cfg = config(colocate=False, rollout_num_gpus=2, rollout_num_nodes=1)
    assert cfg.effective_rollout_gpus_per_node == 2
    layout = cli._select_cluster_nodes(cfg, [node(0), node(1)])
    assert layout["actor"][0]["NodeID"] != layout["rollout"][0]["NodeID"]


@pytest.mark.skipif(not DCC_LEGACY, reason="DCC train-only compatibility with async defaults")
@pytest.mark.parametrize("colocate", [True, False])
def test_dcc_async_defaults_do_not_change_train_only_replay(colocate):
    cfg = TrainingConfig.from_mapping(
        {"run_id": "replay", "train_only": True, "replay_path": "replay/{rollout_id}.pt", "colocate": colocate}
    )
    assert cfg.fully_async
    command = cli.build_slime_command(cfg)
    assert command[:2] == (sys.executable, str(ROOT / "slime/train.py"))
    assert "--debug-train-only" in command
    assert cli._endpoint_check(cfg).ok


@pytest.mark.skipif(not DCC_LEGACY, reason="DCC benchmark uses file tools without Search-R1")
def test_dcc_multinode_benchmark_keeps_file_retrieval(monkeypatch):
    def unexpected_search(*_args, **_kwargs):
        pytest.fail("native file benchmark must not require Search-R1")

    monkeypatch.setattr(cli, "_search_r1_identity", unexpected_search)
    cfg = config(
        experiment="BENCHMARK",
        num_nodes=2,
        data_parallel_size=16,
        adapter_host="192.0.2.3",
        sglang_router_host="auto",
        frozen_base_url="http://192.0.2.4:18002/v1",
        deer_flow_config_path="StackPlanner2-DCCv2/configs/stackplanner_benchmarks.yaml",
        custom_generate_function="slime_plugins.stackplanner.benchmark_training:generate",
    )
    assert cli._endpoint_check(cfg).ok


def test_ray_address_environment_and_cli_precedence(monkeypatch):
    monkeypatch.setenv("RAY_ADDRESS", "192.0.2.1:6379")
    resolved, _, _ = cli.resolve_config(["--run-id", "reuse"])
    assert resolved.ray_address == "192.0.2.1:6379"
    resolved, _, _ = cli.resolve_config(["--run-id", "reuse", "--ray-address", "192.0.2.2:6379"])
    assert resolved.ray_address == "192.0.2.2:6379"


def test_distinct_nodes_required_and_requested_order_preserved():
    cfg = config(
        num_nodes=2,
        data_parallel_size=16,
        colocate=False,
        rollout_num_nodes=1,
        actor_node_ips=["192.0.2.2", "192.0.2.1"],
        rollout_node_ips=["192.0.2.3"],
    )
    layout = cli._select_cluster_nodes(cfg, [node(0), node(1), node(2), node(3)])
    assert [item["NodeID"] for item in layout["actor"]] == [node(1)["NodeID"], node(0)["NodeID"]]
    assert [item["NodeID"] for item in layout["rollout"]] == [node(2)["NodeID"]]
    with pytest.raises(cli.PreflightError):
        cli._select_cluster_nodes(cfg, [node(0), node(1), node(2, alive=False)])
    with pytest.raises(cli.PreflightError):
        cli._select_cluster_nodes(cfg, [node(0), node(1, gpus=4), node(2)])


def test_auto_selection_respects_reserved_rollout_node():
    layout = cli._select_cluster_nodes(config(colocate=False, rollout_node_ips=["192.0.2.1"]), [node(0), node(1)])
    assert layout["actor"][0]["NodeID"] == node(1)["NodeID"]
    assert layout["rollout"][0]["NodeID"] == node(0)["NodeID"]


def test_remote_adapter_and_service_loopback_fail_closed(monkeypatch):
    monkeypatch.setattr(cli, "_search_r1_identity", lambda _: {"endpoint": "http://192.0.2.4:8000"})
    cfg = config(
        num_nodes=2, data_parallel_size=16, sglang_router_host="auto", frozen_base_url="http://192.0.2.4:18002/v1"
    )
    assert not cli._endpoint_check(cfg).ok
    cfg.adapter_host = "192.0.2.3"
    assert cli._endpoint_check(cfg).ok
    cfg.frozen_base_url = "http://127.0.0.1:18002/v1"
    assert not cli._endpoint_check(cfg).ok
    assert not cli._endpoint_check(config(adapter_host="0.0.0.0")).ok


def test_visibility_detects_different_code_and_nonshared_output(tmp_path):
    code = tmp_path / "repo"
    code.mkdir()
    source = code / "trainer.py"
    source.write_text("x = 1\n")
    marker = tmp_path / ".output-marker"
    marker.write_text("token")
    spec = {
        "python": sys.version_info[:2],
        "executable": sys.executable,
        "versions": {},
        "paths": {str(code): {"code": True, "files": cli._file_manifest(code, code=True)}},
        "output_marker": str(marker),
        "output_token": "token",
    }
    assert cli._node_visibility(spec)["errors"] == []
    source.write_text("x = 2\n")
    marker.unlink()
    errors = cli._node_visibility(spec)["errors"]
    assert any("staged contents differ" in error for error in errors)
    assert any("not shared" in error for error in errors)


def test_visibility_rejects_missing_peer_checkout_and_environment(tmp_path):
    marker = tmp_path / "marker"
    marker.write_text("token")
    spec = {
        "python": [0, 0],
        "executable": "/missing/python",
        "versions": {"missing-sp-package": "1"},
        "paths": {str(tmp_path / "missing-repo"): {"code": True, "files": {}}},
        "output_marker": str(marker),
        "output_token": "token",
    }
    errors = cli._node_visibility(spec)["errors"]
    assert any("Python" in error for error in errors)
    assert any("package missing" in error for error in errors)
    assert any("not staged" in error for error in errors)


def test_gpu_inventory_reports_capacity_without_memory_threshold(monkeypatch, tmp_path):
    marker = tmp_path / "marker"
    marker.write_text("token")
    spec = {
        "python": sys.version_info[:2],
        "executable": sys.executable,
        "versions": {},
        "paths": {},
        "output_marker": str(marker),
        "output_token": "token",
        "required_gpus": 2,
    }
    monkeypatch.delenv("NCCL_SOCKET_IFNAME", raising=False)
    monkeypatch.delenv("GLOO_SOCKET_IFNAME", raising=False)
    monkeypatch.setattr(cli.subprocess, "check_output", lambda *_args, **_kwargs: "12288\n24576\n")
    report = cli._node_visibility(spec)
    assert report["errors"] == []
    assert report["gpu_memory_mib"] == [12288, 24576]
    spec["required_gpus"] = 3
    assert any("visible=2, required=3" in error for error in cli._node_visibility(spec)["errors"])


def test_ray_worker_interpreter_must_match_driver():
    result = cli._run_node_probe(["/missing/python", "-c", "raise AssertionError()"], expected_python=(0, 0))
    assert "Ray worker Python differs" in json.loads(result)["errors"][0]


def test_network_interface_preflight(monkeypatch, tmp_path):
    marker = tmp_path / "marker"
    marker.write_text("token")
    spec = {
        "python": sys.version_info[:2],
        "executable": sys.executable,
        "versions": {},
        "paths": {},
        "output_marker": str(marker),
        "output_token": "token",
        "multiple_hosts": True,
    }
    monkeypatch.setattr(cli.socket, "if_nameindex", lambda: [(1, "lo"), (2, "eth0")])
    monkeypatch.setenv("NCCL_SOCKET_IFNAME", "=missing")
    assert any("NCCL_SOCKET_IFNAME" in error for error in cli._node_visibility(spec)["errors"])
    monkeypatch.setenv("NCCL_SOCKET_IFNAME", "=eth0")
    monkeypatch.delenv("GLOO_SOCKET_IFNAME", raising=False)
    assert cli._node_visibility(spec)["errors"] == []


def test_cluster_preflight_attaches_only_and_uses_cpu_probes(monkeypatch, tmp_path):
    cfg = config(
        gpus_per_node=1, data_parallel_size=1, output_root=str(tmp_path), frozen_base_url="http://127.0.0.1:18002/v1"
    )
    calls = []
    requests = []
    monkeypatch.setattr(ray, "is_initialized", lambda: False)
    monkeypatch.setattr(ray, "init", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(ray, "nodes", lambda: [node(0)])
    monkeypatch.setattr(ray, "available_resources", lambda: {"GPU": 8})
    monkeypatch.setattr(cli, "_visibility_spec", lambda _: {})
    monkeypatch.setattr(cli, "_search_r1_identity", lambda _: {"endpoint": "http://127.0.0.1:8000"})

    class Probe:
        def options(self, **kwargs):
            assert kwargs["num_gpus"] == 0
            assert kwargs["scheduling_strategy"].soft is False
            return self

        def remote(self, command, **kwargs):
            requests.append((command, kwargs))
            spec = json.loads(kwargs["input"])
            assert Path(spec["output_marker"]).read_text() == spec["output_token"]
            assert "UNRELATED_SECRET" not in kwargs["env"]
            return '{"errors": []}'

    monkeypatch.setenv("UNRELATED_SECRET", "private")
    monkeypatch.setattr(ray, "remote", lambda _: Probe())
    monkeypatch.setattr(ray, "get", lambda refs, **_: refs)
    assert cli._cluster_preflight(cfg, {"PYTHONPATH": str(ROOT / "slime")})["actor"][0]["NodeID"] == node(0)["NodeID"]
    assert calls[0]["address"] == "auto"
    assert requests[0][0][:2] == [sys.executable, "-c"]
    assert not list(tmp_path.iterdir())


def test_rollout_manager_is_pinned_before_native_creation(monkeypatch):
    from slime import ray as ray_package
    from slime.ray import placement_group as native

    options = []
    manager = SimpleNamespace(options=lambda **kwargs: options.append(kwargs) or "native-manager")
    rollout = SimpleNamespace(RolloutManager=manager)
    monkeypatch.setitem(sys.modules, "slime.ray.rollout", rollout)
    monkeypatch.setattr(ray_package, "rollout", rollout, raising=False)
    monkeypatch.setattr(native, "_create_placement_group", native._create_placement_group)
    monkeypatch.setattr(native, "create_rollout_manager", lambda *_: rollout.RolloutManager.options(num_cpus=1))
    cli._install_cluster_placement(config(colocate=False), {"actor": [node(0)], "rollout": [node(2)]})
    assert native.create_rollout_manager(None, None) == "native-manager"
    assert options[0]["scheduling_strategy"].node_id == node(2)["NodeID"]
    assert options[0]["scheduling_strategy"].soft is False
    assert rollout.RolloutManager is manager


def test_native_placement_is_constrained_by_role_and_node(monkeypatch):
    from slime.ray import placement_group as native
    import importlib

    pg_module = importlib.import_module("ray.util.placement_group")
    cfg = config(num_nodes=2, data_parallel_size=16, colocate=False, rollout_num_nodes=1)
    layout = {"actor": [node(1), node(0)], "rollout": [node(2)]}
    captured = []
    pg = SimpleNamespace(ready=lambda: "ready")
    monkeypatch.setattr(pg_module, "placement_group", lambda bundles, **_: captured.extend(bundles) or pg)
    monkeypatch.setattr(ray, "get", lambda refs, **_: refs)
    monkeypatch.setattr(ray, "kill", lambda _: None)
    locations = (
        [("192.0.2.2", 7 - i) for i in range(8)]
        + [("192.0.2.1", i) for i in range(8)]
        + [("192.0.2.3", i) for i in range(8)]
    )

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
    result, indices, gpu_ids = native._create_placement_group(24)
    assert result is pg
    assert indices[:8] == list(reversed(range(8)))
    assert gpu_ids[:8] == list(range(8))
    assert all("node:192.0.2.2" in bundle for bundle in captured[:8])
    assert all("node:192.0.2.1" in bundle for bundle in captured[8:16])
    assert all("node:192.0.2.3" in bundle for bundle in captured[16:])


def trainer_args(cfg):
    return SimpleNamespace(
        tensor_model_parallel_size=cfg.tensor_parallel_size,
        pipeline_model_parallel_size=cfg.pipeline_parallel_size,
        context_parallel_size=cfg.context_parallel_size,
        expert_model_parallel_size=cfg.expert_parallel_size,
        rollout_num_gpus=cfg.effective_rollout_nodes * cfg.effective_rollout_gpus_per_node,
        rollout_num_gpus_per_engine=cfg.effective_rollout_tp,
        num_gpus_per_node=cfg.effective_rollout_gpus_per_node,
        global_batch_size=cfg.rollout_batch_size * cfg.samples_per_prompt,
        actor_num_nodes=cfg.num_nodes,
        actor_num_gpus_per_node=cfg.gpus_per_node,
        data_parallel_size=cfg.data_parallel_size,
        colocate=cfg.colocate,
        micro_batch_size=1,
    )


def test_effective_megatron_args_cannot_escape_preflight():
    cfg = config()
    args = trainer_args(cfg)
    cli._validate_trainer_args(cfg, args)
    args.actor_num_nodes = 4
    with pytest.raises(cli.PreflightError, match="effective trainer actor_num_nodes"):
        cli._validate_trainer_args(cfg, args)
    args = trainer_args(cfg)
    args.micro_batch_size = 3
    with pytest.raises(cli.PreflightError, match="micro_batch_size"):
        cli._validate_trainer_args(cfg, args)


def test_launcher_runs_preflight_and_native_parser_before_training(monkeypatch, tmp_path):
    cfg = config(cluster_preflight=True)
    path = tmp_path / "resolved.json"
    path.write_text(json.dumps(cfg.as_dict()))
    monkeypatch.setenv("SP_TRAINING_RESOLVED_CONFIG", str(path))
    events = []
    monkeypatch.setattr(cli, "_cluster_preflight", lambda *_: events.append("preflight") or {})
    monkeypatch.setattr(cli, "_install_cluster_placement", lambda *_: events.append("placement"))
    parser_module = SimpleNamespace(parse_args=lambda: trainer_args(cfg))
    monkeypatch.setitem(sys.modules, "slime.utils.arguments", parser_module)
    monkeypatch.setattr(sys, "argv", sys.argv[:])

    def run_path(entry, **kwargs):
        assert kwargs["run_name"] == "__main__"
        assert parser_module.parse_args().actor_num_nodes == 1
        events.append("trainer")

    monkeypatch.setattr(cli.runpy, "run_path", run_path)
    assert cli._run_trainer(str(ROOT / "slime/train.py"), []) == 0
    assert events == ["preflight", "placement", "trainer"]


@pytest.mark.parametrize(
    "mode,address,status,expected",
    [
        ("reuse", "192.0.2.1:6379", 0, 0),
        ("auto", "192.0.2.1:6379", 1, 1),
        ("reuse", "", 1, 2),
        ("worker", "192.0.2.1:6379", 0, 0),
    ],
)
def test_ray_script_reuses_address_without_starting_head(tmp_path, mode, address, status, expected):
    prefix = tmp_path / "env"
    binary = prefix / "bin"
    binary.mkdir(parents=True)
    (binary / "python").symlink_to(sys.executable)
    fake = binary / "ray"
    fake.write_text(
        '#!/usr/bin/env bash\nprintf "%s\\n" "$*" >> "$FAKE_RAY_LOG"\nif [[ $1 == status ]]; then exit "$FAKE_RAY_STATUS"; fi\n'
    )
    fake.chmod(0o755)
    log = tmp_path / "calls"
    env = os.environ | {
        "SP_ENV_PREFIX": str(prefix),
        "SP_RAY_MODE": mode,
        "SP_RAY_ADDRESS": address,
        "RAY_ADDRESS": "",
        "SP_RAY_NODE_IP": "192.0.2.2",
        "SP_RAY_NUM_GPUS": "8",
        "SP_RAY_STATE_ROOT": str(tmp_path / "state"),
        "FAKE_RAY_LOG": str(log),
        "FAKE_RAY_STATUS": str(status),
    }
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/start_local_training_ray.sh")], env=env, capture_output=True, text=True
    )
    assert result.returncode == expected, result.stderr
    calls = log.read_text()
    assert "--head" not in calls
    assert "stop" not in calls
    if mode == "worker":
        assert "start --node-ip-address 192.0.2.2" in calls
        assert "--address 192.0.2.1:6379" in calls
    else:
        assert "start" not in calls


def test_shipped_single_and_multinode_configs():
    single, _, _ = cli.resolve_config(
        [
            "--config",
            str(ROOT / "configs/multinode_single.yaml"),
            "--colocate",
            "--no-fully-async",
        ]
    )
    multi = TrainingConfig.load(ROOT / "configs/multinode_actor2_rollout1.yaml")
    assert single.num_nodes == 1 and single.colocate
    assert multi.num_nodes == 2 and not multi.colocate
    assert multi.effective_rollout_nodes == 1
    assert cli._topology_check(single).ok and cli._topology_check(multi).ok
    assert dataclasses.asdict(multi)["rollout_node_ips"] == ["ROLLOUT_NODE"]
    assert cli._search_r1_identity(multi)["endpoint"] == "http://RETRIEVER_HOST:8000"
