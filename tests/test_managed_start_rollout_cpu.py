"""Managed explicit starts retain the requested number of rollout updates."""

import argparse
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from slime_plugins.stackplanner import cli

ROOT = Path(__file__).resolve().parents[1]


def load_helper(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    return helper


def make_config(tmp_path, extra, *, resume=False):
    raw = cli._read_mapping(ROOT / "configs/experiment_a_central.yaml")
    data = tmp_path / "prompts.jsonl"
    data.write_text('{"input": "synthetic prompt", "label": "synthetic answer"}\n')
    raw.update(run_id="explicit-start", output_root=str(tmp_path), data_path=str(data),
               train_steps=2, rollout_batch_size=1, samples_per_prompt=2,
               extra_slime_args=extra)
    if resume:
        checkpoint = tmp_path / "checkpoint"
        checkpoint.mkdir()
        (checkpoint / "latest_checkpointed_iteration.txt").write_text("2\n")
        source = checkpoint / "rollout/global_dataset_state_dict_2.pt"
        source.parent.mkdir()
        source.touch()
        raw["resume_from"] = str(checkpoint)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw))
    return cli.resolve_config(["--config", str(path)])[0]


def parse_native_slime(command, monkeypatch):
    helper = load_helper("managed_start_argument_helper", ROOT / "slime/tests/test_megatron_argument_validation.py")
    arguments = helper.load_slime_arguments_module(monkeypatch)
    parser = arguments.get_slime_extra_args_provider()(argparse.ArgumentParser())
    return parser.parse_known_args(command)[0]


@pytest.mark.parametrize(
    "extra,start",
    [
        ([], 0),
        (["--ckpt-step", "1"], 0),
        (["--start-weight-decay", "0.01"], 0),
        (["--start-rollout-id", "0"], 0),
        (["--start-rollout-id", "4"], 4),
        (["--start-rollout-id=4"], 4),
        (["--start-rollout-i", "4"], 4),
        (["--start-rollout-i=4"], 4),
        (["--start-rollout-id=1", "--start-rollout-id", "4"], 4),
        (["--start-rollout-id", "1", "--start-rollout-i=4"], 4),
        (["--start-rollout-id=-1", "--start-rollout-id=4"], 4),
        (["--ckpt-step", "1", "--finetune", "--start-rollout-id=4"], 4),
    ],
)
def test_managed_horizon_and_recorded_start_match_effective_native_parser(tmp_path, monkeypatch, extra, start):
    config = make_config(tmp_path, extra)
    command = cli.build_slime_command(config)
    parsed = parse_native_slime(command, monkeypatch)

    assert parsed.start_rollout_id == start
    assert command[command.index("--start-rollout-id") + 1] == str(start)
    assert parsed.num_rollout == start + config.train_steps
    if extra:
        assert list(command[-len(extra):]) == extra

    monkeypatch.setattr(cli, "_search_r1_service_identity", lambda config: None)
    monkeypatch.setattr(cli, "_environment_record", lambda *args: {})
    cli._prepare_run(SimpleNamespace(config=config, command=command))
    source = json.loads((config.run_dir / "checkpoints/start/source.json").read_text())
    assert source["start_rollout_id"] == parsed.start_rollout_id


@pytest.mark.parametrize(
    "extra",
    [
        ["--start-rollout-id"],
        ["--start-rollout-id="],
        ["--start-rollout-id", "bad"],
        ["--start-rollout-id=1.5"],
        ["--start-rollout-i=-1"],
        ["--start-rollout-id", "--finetune"],
    ],
)
def test_managed_explicit_start_requires_a_nonnegative_integer(tmp_path, extra):
    with pytest.raises(ValueError, match="start-rollout-id.*nonnegative integer"):
        cli.build_slime_command(make_config(tmp_path, extra))


@pytest.mark.parametrize("extra", [["--start-rollout-id", "4"], ["--start-rollout-i=4"]])
def test_managed_resume_keeps_existing_selector_guard(tmp_path, extra):
    with pytest.raises(ValueError, match="resume_from.*selection"):
        cli.build_slime_command(make_config(tmp_path, extra, resume=True))


@pytest.mark.parametrize("entry", ["train.py", "train_async.py"])
@pytest.mark.parametrize("extra", [["--start-rollout-id=4"], ["--start-rollout-id=1", "--start-rollout-i", "4"]])
def test_same_managed_config_runs_two_real_driver_updates_and_records_effective_start(tmp_path, monkeypatch, entry, extra):
    config = make_config(tmp_path, extra)
    command = cli.build_slime_command(config)
    parsed = parse_native_slime(command, monkeypatch)
    monkeypatch.setattr(cli, "_search_r1_service_identity", lambda config: None)
    monkeypatch.setattr(cli, "_environment_record", lambda *args: {})
    cli._prepare_run(SimpleNamespace(config=config, command=command))

    # Reuse the production-driver CPU fixture and actual source serialization.
    helper = load_helper("managed_start_driver_helper", ROOT / "tests/test_async_checkpoint_cpu.py")
    driver, source = helper.modules.__wrapped__(monkeypatch)
    if entry == "train.py":
        driver = helper.load_module("managed_start_sync_driver", ROOT / "slime" / entry)
    runtime = helper.Runtime(
        (driver, source), tmp_path / "driver", start_rollout_id=parsed.start_rollout_id,
        num_rollout=parsed.num_rollout, offload_rollout=False, offload_train=False,
        skip_eval_before_train=True,
    )
    runtime.actor.clear_memory = lambda: None
    runtime.run(monkeypatch)

    assert [rollout for rollout, _ in runtime.actor.trained] == [4, 5]
    assert len(runtime.actor.trained) == config.train_steps
    assert helper.trained_indices(runtime) == [0, 1, 2, 3]
    source = json.loads((config.run_dir / "checkpoints/start/source.json").read_text())
    assert source["start_rollout_id"] == parsed.start_rollout_id == 4
