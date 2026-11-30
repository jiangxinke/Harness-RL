from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
CONFIG_NAMES = (
    "experiment_a_central.yaml",
    "experiment_b_all_agents.yaml",
    "experiment_c_capability_decoupled.yaml",
)


def _load(name: str) -> dict:
    return json.loads((ROOT / "configs" / name).read_text(encoding="utf-8"))


def test_public_training_configs_cover_supported_modes() -> None:
    configs = [_load(name) for name in CONFIG_NAMES]

    assert [config["experiment"] for config in configs] == ["A", "B", "C"]
    assert [config["mode"] for config in configs] == [
        "central-only",
        "shared-all-agents",
        "central-only",
    ]
    assert [config["capability_decoupling"] for config in configs] == [
        False,
        True,
        True,
    ]


def test_public_training_configs_use_portable_paths() -> None:
    path_keys = (
        "stackplanner_path",
        "slime_path",
        "megatron_path",
        "deer_flow_config_path",
        "data_path",
        "output_root",
        "hf_checkpoint",
        "reference_checkpoint",
        "tokenizer",
    )

    for name in CONFIG_NAMES:
        config = _load(name)
        assert config["dry_run"] is True
        for key in path_keys:
            assert not Path(config[key]).is_absolute(), (name, key, config[key])


def test_all_presets_reference_the_single_nested_native_runtime():
    for name in (*CONFIG_NAMES, "clause_central.yaml", "clause_joint.yaml"):
        assert _load(name)["stackplanner_path"] == "StackPlanner2-DCCv2", name


def test_search_configuration_uses_a_portable_loopback_default() -> None:
    import yaml

    config = yaml.safe_load(
        (ROOT / "configs/deerflow_search_r1_only.yaml").read_text(encoding="utf-8")
    )
    assert [tool["name"] for tool in config["tools"]] == ["web_search"]
    assert config["tools"][0]["base_url"] == "http://127.0.0.1:8000"
    assert config["sandbox"]["allow_host_bash"] is False


def test_clause_resources_and_runtime_config_follow_the_nested_checkout():
    for name in ("clause_central.yaml", "clause_joint.yaml"):
        config = _load(name)
        assert config["deer_flow_config_path"] == "StackPlanner2-DCCv2/configs/stackplanner_benchmarks.yaml"
        assert config["reward_config"]["resource_root"] == "StackPlanner2-DCCv2/.benchmark-data/clause/resources"


def test_parent_git_keeps_the_native_source_without_a_gitlink():
    import subprocess

    result = subprocess.run(
        ["git", "ls-files", "--stage", "StackPlanner2-DCCv2"],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0
    assert result.stdout
    assert all(not line.startswith("160000 ") for line in result.stdout.splitlines())
    assert (ROOT / "StackPlanner2-DCCv2/dcc_harness/__init__.py").is_file()
