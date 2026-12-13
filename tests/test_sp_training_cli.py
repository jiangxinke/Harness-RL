from __future__ import annotations

import json
from pathlib import Path

import pytest

from slime.ray.utils import add_default_ray_env_vars
from slime_plugins.stackplanner.cli import (
    _checkpoint_next_rollout_id,
    _discover_policy_roles,
    _harness_environment,
    _port_check,
    _read_mapping,
    _redacted_command,
    _search_r1_identity,
    _worker_environment,
    build_parser,
    build_plan,
    execute,
    resolve_config,
)
from slime_plugins.stackplanner.config import TrainingConfig, TrainingMode

ROOT = Path(__file__).resolve().parent.parent


def test_clauses_default_to_weights_only_and_allow_explicit_full_mode():
    for name in ("clause_central.yaml", "clause_joint.yaml"):
        config, _, _ = resolve_config(["--config", str(ROOT / "configs" / name)])
        assert config.checkpoint_save_mode == "weights_only"
    config, _, _ = resolve_config(["--config", str(ROOT / "configs/clause_central.yaml"), "--checkpoint-save-mode", "full"])
    assert config.checkpoint_save_mode == "full"


def test_benchmark_hooks_load_with_real_slime_loader():
    from slime.utils.misc import load_function
    from slime_plugins.stackplanner.cli import build_slime_command
    from slime_plugins.stackplanner.config import TrainingConfig

    config = TrainingConfig.from_mapping({"experiment": "BENCHMARK", "run_id": "hook-import", "custom_generate_function": "slime_plugins.stackplanner.benchmark_training:generate", "reward_post_process_function": "slime_plugins.stackplanner.rewards:normalize_by_episode"})
    command = build_slime_command(config)
    for option in ("--custom-generate-function-path", "--custom-reward-post-process-path"):
        assert callable(load_function(command[command.index(option) + 1]))


def test_benchmark_retrieval_identity_is_file_based_and_does_not_probe_search_r1(tmp_path, monkeypatch):
    from slime_plugins.stackplanner import cli
    from slime_plugins.stackplanner.config import TrainingConfig

    runtime = tmp_path / "native.yaml"
    runtime.write_text("tools:\n  - name: read_file\n    use: deerflow.sandbox.tools:read_file_tool\n", encoding="utf-8")
    config = TrainingConfig(run_id="files", deer_flow_config_path=str(runtime))
    config.experiment = "BENCHMARK"
    monkeypatch.setattr(cli, "_search_r1_service_identity", lambda _: pytest.fail("CLAUSE must not probe Search-R1"))
    identity = cli._retrieval_identity(config, live=True)
    assert identity["provider"] == "native-benchmark-files"
    assert identity["config_sha256"]


def test_benchmark_profile_rejects_legacy_search_only_config():
    from slime_plugins.stackplanner import cli
    from slime_plugins.stackplanner.config import TrainingConfig

    config = TrainingConfig(run_id="invalid", deer_flow_config_path=str(ROOT / "configs/deerflow_search_r1_only.yaml"))
    config.experiment = "BENCHMARK"
    with pytest.raises(ValueError, match="file"):
        cli._retrieval_identity(config)


def test_actor_request_cap_is_independent_of_rollout_admission():
    config, forwarded, _ = resolve_config(
        ["--run-id", "test", "--actor-request-concurrency", "2", "--sglang-server-concurrency", "8"]
    )
    assert config.as_dict()["actor_request_concurrency"] == 2
    assert forwarded == ["--sglang-server-concurrency", "8"]
    assert TrainingConfig().actor_request_concurrency == 0
    for value in (-1, True, 2.5):
        with pytest.raises(ValueError, match="actor_request_concurrency"):
            TrainingConfig.from_mapping({"run_id": "test", "actor_request_concurrency": value})


def test_ephemeral_adapter_port_is_valid_for_parallel_workers() -> None:
    check = _port_check("adapter port", "127.0.0.1", 0)
    assert check.ok
    assert "ephemeral" in check.detail


def test_help_covers_required_parameter_categories(
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = build_parser()
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["--help"])
    assert exc_info.value.code == 0
    output = capsys.readouterr().out
    for option in (
        "--mode",
        "--stackplanner-path",
        "--megatron-path",
        "--hf-checkpoint",
        "--data-path",
        "--train-steps",
        "--samples-per-prompt",
        "--max-parallel-delegates",
        "--adapter-port",
        "--sglang-engine-port-base",
        "--gpus-per-node",
        "--reward-function",
        "--rollout-only",
        "--train-only",
    ):
        assert option in output


def test_json_subset_yaml_needs_no_pyyaml() -> None:
    config = _read_mapping(ROOT / "configs/experiment_a_central.yaml")
    assert config["mode"] == "central-only"
    assert config["train_steps"] == 100


def test_training_search_config_accepts_a_portable_search_r1_endpoint():
    raw = _read_mapping(ROOT / "configs/experiment_c_capability_decoupled.yaml")
    config, _, _ = resolve_config(
        ["--config", str(ROOT / "configs/experiment_a_central.yaml")]
    )
    identity = _search_r1_identity(config)
    assert raw["deer_flow_config_path"] == "configs/deerflow_search_r1_only.yaml"
    assert identity["provider"] == (
        "dcc_harness.search_r1:web_search_tool"
    )
    assert identity["endpoint"] == "http://127.0.0.1:8000"
    assert identity["index_sha256"] is None
    assert identity["corpus_sha256"] is None


def test_cli_wins_over_config_and_unknown_args_forward() -> None:
    config, forwarded, _ = resolve_config(
        [
            "--config",
            str(ROOT / "configs/experiment_b_all_agents.yaml"),
            "--experiment",
            "A",
            "--mode",
            "central-only",
            "--no-capability-decoupling",
            "--decoupling-scope",
            "none",
            "--train-steps",
            "3",
            "--sglang-mem-fraction-static",
            "0.65",
        ]
    )
    assert config.mode is TrainingMode.CENTRAL_ONLY
    assert config.train_steps == 3
    assert forwarded == ["--sglang-mem-fraction-static", "0.65"]
    assert config.extra_slime_args[-2:] == forwarded


def test_data_window_uses_slime_generalized_path_slice() -> None:
    config, _, _ = resolve_config(
        [
            "--config",
            str(ROOT / "configs/experiment_a_central.yaml"),
            "--data-path",
            str(ROOT / "fixtures/smoke_tasks.jsonl"),
            "--data-start",
            "1",
            "--data-limit",
            "2",
        ]
    )
    command = list(build_plan(config).command)
    prompt_data = command[command.index("--prompt-data") + 1]
    assert prompt_data == f"{ROOT / 'fixtures/smoke_tasks.jsonl'}@[1:3]"


def test_open_ended_data_window_is_supported() -> None:
    config, _, _ = resolve_config(
        [
            "--config",
            str(ROOT / "configs/experiment_a_central.yaml"),
            "--data-path",
            str(ROOT / "fixtures/smoke_tasks.jsonl"),
            "--data-start",
            "2",
        ]
    )
    command = list(build_plan(config).command)
    prompt_data = command[command.index("--prompt-data") + 1]
    assert prompt_data == f"{ROOT / 'fixtures/smoke_tasks.jsonl'}@[2:]"


def test_policy_roles_are_discovered_from_runtime_registry() -> None:
    roles = _discover_policy_roles(ROOT / "StackPlanner2-DCCv2")
    assert {
        "researcher",
        "coder",
        "reporter",
        "outline",
        "perception",
        "memory_recaller",
    } == set(roles)


def test_redaction_hides_credentials_but_not_schema_or_token_limit_options() -> None:
    command = _redacted_command(
        [
            "train.py",
            "--input-key",
            "prompt",
            "--max-tokens-per-gpu",
            "8192",
            "--api-key",
            "sensitive-value",
        ]
    )
    assert "--input-key prompt" in command
    assert "--max-tokens-per-gpu 8192" in command
    assert "sensitive-value" not in command


def test_preflight_does_not_create_run_directory(tmp_path: Path) -> None:
    raw = json.loads((ROOT / "configs/experiment_a_central.yaml").read_text())
    raw.update(
        {
            "run_id": "no-side-effects",
            "output_root": str(tmp_path),
            "data_path": str(ROOT / "fixtures/smoke_tasks.jsonl"),
        }
    )
    config_file = tmp_path / "config.json"
    config_file.write_text(json.dumps(raw), encoding="utf-8")
    config, _, _ = resolve_config(["--config", str(config_file)])
    plan = build_plan(config)
    assert not config.run_dir.exists()
    assert any(
        not check.ok for check in plan.checks
    )  # placeholder model paths fail closed


def test_formal_presets_share_base_checkpoint_and_data() -> None:
    central = _read_mapping(ROOT / "configs/experiment_a_central.yaml")
    shared = _read_mapping(ROOT / "configs/experiment_b_all_agents.yaml")
    assert central["hf_checkpoint"] == shared["hf_checkpoint"]
    assert central["reference_checkpoint"] == shared["reference_checkpoint"]
    assert central["data_path"] == shared["data_path"]
    assert central["train_steps"] == shared["train_steps"] == 100
    assert central["eval_interval"] == shared["eval_interval"] == 0
    assert central["reward_config"] == shared["reward_config"] == {"metric": "token_f1"}
    assert central["run_id"] != shared["run_id"]


def test_invalid_parallel_topology_fails_preflight(tmp_path: Path) -> None:
    raw = _read_mapping(ROOT / "configs/experiment_a_central.yaml")
    raw.update(
        {
            "run_id": "bad-topology",
            "output_root": str(tmp_path),
            "tensor_parallel_size": 3,
            "data_parallel_size": 8,
        }
    )
    config_file = tmp_path / "bad-topology.json"
    config_file.write_text(json.dumps(raw), encoding="utf-8")
    config, _, _ = resolve_config(["--config", str(config_file)])
    plan = build_plan(config)
    topology = next(check for check in plan.checks if check.name == "parallel topology")
    assert not topology.ok


def test_missing_production_custom_generate_hook_fails_closed(tmp_path: Path) -> None:
    raw = _read_mapping(ROOT / "configs/experiment_a_central.yaml")
    raw.update(
        {
            "run_id": "bad-rollout",
            "output_root": str(tmp_path),
            "custom_generate_function": "missing_package.missing_generate",
        }
    )
    config_file = tmp_path / "bad-rollout.json"
    config_file.write_text(json.dumps(raw), encoding="utf-8")
    config, _, _ = resolve_config(["--config", str(config_file)])
    plan = build_plan(config)
    generate = next(
        check
        for check in plan.checks
        if check.name == "StackPlanner custom-generate hook"
    )
    assert not generate.ok
    assert "--custom-generate-function-path" in plan.command
    assert "--rollout-function-path" not in plan.command


def test_launcher_uses_slime_native_stackplanner_hooks() -> None:
    config, _, _ = resolve_config(
        ["--config", str(ROOT / "configs/experiment_a_central.yaml")]
    )
    plan = build_plan(config)
    command = list(plan.command)
    assert command[command.index("--custom-generate-function-path") + 1] == (
        "slime_plugins.stackplanner.generate.generate"
    )
    assert command[command.index("--custom-reward-post-process-path") + 1] == (
        "slime_plugins.stackplanner.rewards.normalize_by_episode"
    )
    assert command[command.index("--global-batch-size") + 1] == str(
        config.rollout_batch_size * config.samples_per_prompt
    )
    assert command[command.index("--load") + 1] == str(
        Path(config.reference_checkpoint).resolve()
    )
    assert command[command.index("--start-rollout-id") + 1] == "0"
    assert "--use-tensorboard" in command
    assert command[command.index("--sglang-engine-port-base") + 1] == str(
        config.sglang_engine_port_base
    )
    assert plan.environment["SP_METRICS_JSONL"] == str(
        config.run_dir / "metrics/metrics.jsonl"
    )
    assert plan.environment["SLIME_METRICS_JSONL"] == plan.environment["SP_METRICS_JSONL"]
    assert plan.environment["SLIME_RUN_ID"] == plan.environment["SP_TRAINING_RUN_ID"] == config.run_id
    assert plan.environment["TENSORBOARD_DIR"] == str(
        config.run_dir / "metrics/tensorboard"
    )
    assert "targets/x86_64-linux/lib" in plan.environment["LIBRARY_PATH"]
    python_paths = plan.environment["PYTHONPATH"].split(":")
    assert python_paths[0] == str((ROOT / "third_party/Megatron-LM").resolve())


def test_router_cannot_overlap_reserved_sglang_engine_port_block(
    tmp_path: Path,
) -> None:
    raw = _read_mapping(ROOT / "configs/experiment_a_central.yaml")
    raw.update(
        {
            "run_id": "overlapping-engine-router-ports",
            "output_root": str(tmp_path),
            "sglang_engine_port_base": 30000,
            "sglang_router_port": 30001,
        }
    )
    config_file = tmp_path / "overlapping-ports.json"
    config_file.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(ValueError, match="must not overlap"):
        resolve_config(["--config", str(config_file)])


def test_missing_megatron_checkout_fails_preflight(tmp_path: Path) -> None:
    raw = _read_mapping(ROOT / "configs/experiment_a_central.yaml")
    raw.update(
        {
            "run_id": "missing-megatron",
            "output_root": str(tmp_path),
            "megatron_path": str(tmp_path / "missing"),
        }
    )
    config_file = tmp_path / "missing-megatron.json"
    config_file.write_text(json.dumps(raw), encoding="utf-8")
    config, _, _ = resolve_config(["--config", str(config_file)])
    plan = build_plan(config)
    checkout = next(
        check for check in plan.checks if check.name == "Megatron repository"
    )
    assert not checkout.ok


def test_central_only_preflight_requires_independent_frozen_endpoint(
    tmp_path: Path,
) -> None:
    raw = _read_mapping(ROOT / "configs/experiment_a_central.yaml")
    raw.update(
        {
            "run_id": "missing-frozen-endpoint",
            "output_root": str(tmp_path),
            "frozen_base_url": "",
        }
    )
    config_file = tmp_path / "missing-frozen.json"
    config_file.write_text(json.dumps(raw), encoding="utf-8")
    config, _, _ = resolve_config(["--config", str(config_file)])

    isolation = next(
        check
        for check in build_plan(config).checks
        if check.name == "Central-only subagent isolation"
    )

    assert not isolation.ok
    assert "frozen backend configured=False" in isolation.detail


def test_ray_actor_runtime_env_inherits_training_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.setenv("PYTHONPATH", "/opt/Megatron-LM:/workspace/slime")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/cuda/lib")
    monkeypatch.setenv("LIBRARY_PATH", "/opt/cuda/lib:/opt/cuda/lib/stubs")
    monkeypatch.setenv("SLIME_RAY_INHERITED_ENV_VARS", "EXTRA_HOOK_SETTING")
    monkeypatch.setenv("EXTRA_HOOK_SETTING", "my-hook")
    monkeypatch.setenv("SP_PRIVATE_TOKEN", "driver-only")
    monkeypatch.setenv("UNRELATED_SECRET", "must-not-propagate")
    config = TrainingConfig.from_mapping({"run_id": "run-1", "output_root": str(tmp_path)})
    launched = _harness_environment(config)
    preflight = _worker_environment(launched)
    for name, value in launched.items():
        monkeypatch.setenv(name, value)
    actor = add_default_ray_env_vars({"PYTHONPATH": "explicit"})
    assert actor["PYTHONPATH"] == "explicit"
    for inherited in (preflight, _worker_environment({}), actor):
        assert inherited["LD_LIBRARY_PATH"] == "/opt/cuda/lib"
        assert inherited["LIBRARY_PATH"] == "/opt/cuda/lib:/opt/cuda/lib/stubs"
        assert inherited["DEER_FLOW_CONFIG_PATH"] == launched["DEER_FLOW_CONFIG_PATH"]
        assert inherited["SP_TRAINING_RUN_ID"] == "run-1"
        assert inherited["SP_TRAINING_RESOLVED_CONFIG"] == launched["SP_TRAINING_RESOLVED_CONFIG"]
        assert inherited["EXTRA_HOOK_SETTING"] == "my-hook"
        assert "SP_PRIVATE_TOKEN" not in inherited
        assert "UNRELATED_SECRET" not in inherited

    # A nested worker has the same run identity without importing this plugin.
    from slime.utils.local_metrics import append_local_metrics

    monkeypatch.setattr("os.environ", actor)
    assert add_default_ray_env_vars() == actor
    append_local_metrics({"train/loss": 0.5}, "train/step")
    record = json.loads(Path(launched["SP_METRICS_JSONL"]).read_text())
    assert record["run_id"] == config.run_id


def test_resume_checkpoint_replaces_base_actor_load(tmp_path: Path) -> None:
    raw = _read_mapping(ROOT / "configs/experiment_a_central.yaml")
    resume = tmp_path / "resumed-torch-dist"
    resume.mkdir()
    (resume / "latest_checkpointed_iteration.txt").write_text("19\n")
    source_state = resume / "rollout/global_dataset_state_dict_19.pt"
    source_state.parent.mkdir()
    source_state.touch()
    raw.update(
        {
            "run_id": "resume-command",
            "output_root": str(tmp_path),
            "resume_from": str(resume),
        }
    )
    config_file = tmp_path / "resume.json"
    config_file.write_text(json.dumps(raw), encoding="utf-8")
    config, _, _ = resolve_config(["--config", str(config_file)])
    command = list(build_plan(config).command)
    assert command.count("--load") == 1
    assert command[command.index("--load") + 1] == str(resume)
    assert command[command.index("--start-rollout-id") + 1] == "20"
    assert command[command.index("--num-rollout") + 1] == "120"
    assert command.count("--use-checkpoint-opt-param-scheduler") == 1


def test_resume_tracker_rejects_release_and_invalid_values(tmp_path: Path) -> None:
    tracker = tmp_path / "latest_checkpointed_iteration.txt"
    tracker.write_text("release\n")
    with pytest.raises(ValueError, match="release checkpoint"):
        _checkpoint_next_rollout_id(tmp_path)
    tracker.write_text("not-an-iteration\n")
    with pytest.raises(ValueError, match="invalid resume"):
        _checkpoint_next_rollout_id(tmp_path)


def test_base_checkpoint_digest_is_exported_for_layer_map_identity(
    tmp_path: Path,
) -> None:
    raw = _read_mapping(ROOT / "configs/experiment_a_central.yaml")
    raw["base_checkpoint_sha256"] = "a" * 64
    config_file = tmp_path / "config.json"
    config_file.write_text(json.dumps(raw), encoding="utf-8")
    config, _, _ = resolve_config(["--config", str(config_file)])
    plan = build_plan(config)
    assert len(config.base_checkpoint_sha256) == 64
    assert plan.environment["SP_BASE_CHECKPOINT_SHA256"] == (
        config.base_checkpoint_sha256
    )


def test_successful_process_without_update_evidence_is_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    raw = _read_mapping(ROOT / "configs/experiment_a_central.yaml")
    raw.update(
        {
            "run_id": "audit-missing",
            "output_root": str(tmp_path),
            "data_path": str(ROOT / "fixtures/smoke_tasks.jsonl"),
            "dry_run": False,
        }
    )
    config_file = tmp_path / "audit.json"
    config_file.write_text(json.dumps(raw), encoding="utf-8")
    config, _, _ = resolve_config(["--config", str(config_file)])
    plan = build_plan(config)
    plan = type(plan)(
        plan.config,
        plan.policy_roles,
        plan.route_table,
        ("true",),
        plan.environment,
        (),
    )
    monkeypatch.setattr(
        "slime_plugins.stackplanner.cli._gpu_monitor",
        lambda _path, _stop: None,
    )
    monkeypatch.setattr(
        "slime_plugins.stackplanner.cli._search_r1_service_identity",
        lambda _config: {
            "endpoint": "http://search.test",
            "verified_at": "test",
        },
    )
    assert execute(plan) == 3
    summary = json.loads(
        (config.run_dir / "metrics/summary.json").read_text(encoding="utf-8")
    )
    assert summary["completion_verified"] is False
    assert "completion_audit_error" in summary


@pytest.mark.parametrize("arguments,expected", [
    ([], False), (["--frozen-use-eval-sampling"], True),
    (["--no-frozen-use-eval-sampling"], False),
])
def test_frozen_specialist_sampling_cli_is_independent_of_actor(arguments, expected):
    config, _, _ = resolve_config([
        "--config", str(ROOT / "configs/clause_central.yaml"),
        "--temperature", "0.7", *arguments,
    ])
    assert config.frozen_use_eval_sampling is expected
    assert config.temperature == 0.7
    assert config.eval_temperature == 0.0
