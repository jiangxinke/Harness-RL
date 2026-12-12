"""The generic launcher keeps native dispatch independent of SP and training dependencies."""

import importlib.util
import json
import os
import shlex
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
ENTRY = ROOT / "train_harness.py"


@pytest.fixture
def launcher():
    spec = importlib.util.spec_from_file_location("generic_training_entry", ENTRY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("trainer,filename", [("sync", "train.py"), ("async", "train_async.py")])
def test_preview_omits_environment_and_arbitrary_hook_values(launcher, monkeypatch, capsys, trainer, filename):
    monkeypatch.setenv("PYTHONPATH", "/existing path:/another")
    native = [
        "--rollout-batch-size",
        "2",
        "--custom-generate-function-path",
        "my_agent.generate",
        "--custom-rm-path",
        "my_reward.score",
        "--rollout-function-path",
        "my_scheduler.rollout",
        "--rollout-sample-hook-path",
        "my_hooks.sample",
        "--prompt-data",
        "/data/prompt with space.jsonl",
        "--apply-chat-template-kwargs",
        '{"value":"$HOME; `touch never`; $(false)"}',
        "--unknown-native-option",
        "kept",
        "--unknown-native-option",
        "again",
    ]

    assert launcher.main(["--harness-trainer", trainer, "--harness-print-command", "--", *native]) == 0

    preview = shlex.split(capsys.readouterr().out)
    assert preview[:2] == ["python", f"slime/{filename}"]
    assert preview[2:] == [item if item.startswith("--") else "<redacted>" for item in native]


def test_preview_redacts_inline_options_and_preserves_dispatch(launcher, monkeypatch, capsys):
    native = ["--plugin-key=private", "--config", '{"secret":"private"}', "--actor-num-nodes", "123"]
    calls = []
    monkeypatch.setattr(launcher.os, "execve", lambda *args: calls.append(args))
    launcher.main(["--harness-print-command", "--", *native])
    assert shlex.split(capsys.readouterr().out)[2:] == [
        "--plugin-key=<redacted>", "--config", "<redacted>", "--actor-num-nodes", "<redacted>"
    ]
    assert not calls
    launcher.main(["--", *native])
    assert calls[0][1][2:] == native


def test_dispatch_executes_only_existing_entry_and_preserves_environment(launcher, monkeypatch):
    calls = []
    monkeypatch.setenv("RAY_ADDRESS", "192.0.2.1:6379")
    monkeypatch.setenv("CUSTOM_HOOK_OPTION", "unchanged")
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.setattr(launcher.os, "execve", lambda *args: calls.append(args))
    native = ["--help", "--actor-num-nodes", "2", "--sglang-server-concurrency", "8"]

    assert launcher.main(native) == 0

    executable, command, environment = calls[0]
    assert executable == sys.executable
    assert command == [sys.executable, str(ROOT / "slime/train.py"), *native]
    assert environment["PYTHONPATH"] == str(ROOT / "slime")
    assert environment["RAY_ADDRESS"] == "192.0.2.1:6379"
    assert environment["CUSTOM_HOOK_OPTION"] == "unchanged"
    assert "PYTHONPATH" not in os.environ


def test_separator_protects_hook_arguments_from_wrapper_parsing(launcher, monkeypatch):
    calls = []
    monkeypatch.setattr(launcher.os, "execve", lambda *args: calls.append(args))
    native = ["--harness-trainer", "a-hook-value", "--harness-preflight"]

    launcher.main(["--", *native])

    assert calls[0][1][2:] == native


def test_wrapper_does_not_abbreviate_native_options(launcher, monkeypatch):
    calls = []
    monkeypatch.setattr(launcher.os, "execve", lambda *args: calls.append(args))

    launcher.main(["--harness-print", "--rollout-batch-size", "4"])

    assert calls[0][1][2:] == ["--harness-print", "--rollout-batch-size", "4"]


@pytest.mark.parametrize("error", [None, ImportError("native import failed"), ValueError("bad native spec")])
def test_preflight_reports_missing_native_dependency_without_dispatch(launcher, monkeypatch, capsys, error):
    def find_spec(name):
        assert not name.startswith(("deerflow", "slime_plugins"))
        if name == "megatron.core":
            if error is not None:
                raise error
            return None
        return SimpleNamespace(name=name)

    monkeypatch.setattr(launcher.importlib.util, "find_spec", find_spec)
    monkeypatch.setattr(launcher.os, "execve", lambda *args: pytest.fail("preflight dispatched training"))

    assert launcher.main(["--harness-preflight"]) == 1

    output = capsys.readouterr().out
    assert "MISSING megatron.core" in output
    assert "FOUND ray" in output
    assert "Discovery only" in output
    if error is not None:
        assert str(error) in output


def test_preflight_success_is_module_discovery_only(launcher, monkeypatch, capsys):
    monkeypatch.setattr(launcher.importlib.util, "find_spec", lambda name: SimpleNamespace(name=name))
    monkeypatch.setattr(launcher.os, "execve", lambda *args: pytest.fail("preflight dispatched training"))

    assert launcher.main(["--harness-preflight", "--harness-print-command"]) == 0

    output = capsys.readouterr().out
    assert "python slime/train.py" in output
    assert "GPU/ABI compatibility, hooks, files, and Ray connectivity are unchecked" in output


@pytest.mark.parametrize("trainer", ["sync", "async"])
def test_missing_native_entry_fails_without_fallback(launcher, monkeypatch, tmp_path, capsys, trainer):
    monkeypatch.setattr(launcher, "SLIME_ROOT", tmp_path)

    with pytest.raises(SystemExit) as caught:
        launcher.main(["--harness-trainer", trainer, "--harness-print-command"])

    assert caught.value.code == 2
    assert "Native trainer does not exist" in capsys.readouterr().err


@pytest.mark.parametrize("mode", ["--harness-help", "--harness-print-command", "--harness-preflight"])
def test_management_modes_work_with_standard_library_only(mode):
    result = subprocess.run(
        [sys.executable, "-I", "-S", str(ENTRY), mode], cwd="/", capture_output=True, text=True, timeout=15
    )

    assert result.returncode == (1 if mode == "--harness-preflight" else 0), result.stderr
    assert "Traceback" not in result.stderr
    if mode == "--harness-preflight":
        assert "MISSING ray" in result.stdout
        assert "MISSING megatron.core" in result.stdout


def test_import_does_not_load_sp_or_training_runtime():
    program = textwrap.dedent("""
        import importlib.util
        import json
        import sys

        spec = importlib.util.spec_from_file_location('generic_entry', sys.argv[1])
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        forbidden = ('deerflow', 'slime_plugins', 'torch', 'ray', 'sglang', 'megatron')
        assert not [name for name in sys.modules if name.split('.')[0] in forbidden]
        print(json.dumps(sorted(module.TRAINERS)))
    """)
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-c", program, str(ENTRY)],
        cwd="/",
        capture_output=True,
        text=True,
        timeout=15,
    )

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == ["async", "sync"]


@pytest.mark.parametrize("trainer,filename", [("sync", "train.py"), ("async", "train_async.py")])
def test_real_exec_dispatch_runs_native_main_with_cpu_dependency_doubles(tmp_path, trainer, filename):
    bootstrap = textwrap.dedent("""
        import importlib.abc
        import json
        import sys
        import types

        class NoSP(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in {'deerflow', 'slime_plugins'}:
                    raise AssertionError('Generic entry imported SP: ' + fullname)

        sys.meta_path.insert(0, NoSP())
        events = []
        def install(name, **values):
            module = types.ModuleType(name)
            vars(module).update(values)
            sys.modules[name] = module

        def endpoint(callback):
            return types.SimpleNamespace(remote=callback)

        def generate(rollout_id):
            events.append(['generate', rollout_id])
            return {'batch': rollout_id}

        def train(rollout_id, batch):
            assert batch == {'batch': rollout_id}
            events.append(['train', rollout_id])
            return []

        actor = types.SimpleNamespace(
            update_weights=lambda: events.append(['weights']), async_train=train
        )
        manager = types.SimpleNamespace(
            generate=endpoint(generate), dispose=endpoint(lambda: events.append(['dispose']))
        )
        args = types.SimpleNamespace(
            colocate=False, release_train=False, start_rollout_id=0, num_rollout=1,
            offload_rollout=False, offload_train=True, check_weight_update_equal=False,
            use_critic=False, num_critic_only_steps=0, save_interval=None,
            eval_interval=None, rollout_global_dataset=True, update_weights_interval=2
        )
        install('ray', get=lambda value: value)
        install('slime.ray.placement_group',
            create_placement_groups=lambda args: {'rollout': None},
            create_rollout_manager=lambda args, pg: (manager, None),
            create_training_models=lambda args, pgs, manager: (actor, None))
        install('slime.utils.arguments', parse_args=lambda: args)
        install('slime.utils.misc', should_run_periodic_action=lambda *args: False)
        install('slime.utils.logging_utils',
            configure_logger=lambda: None, init_tracking=lambda args: None,
            finish_tracking=lambda args: print(json.dumps({'argv': sys.argv, 'events': events})))
    """)
    (tmp_path / "sitecustomize.py").write_text(bootstrap)
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(tmp_path)
    environment.pop("SP_TRAINING_RESOLVED_CONFIG", None)
    native = ["--custom-generate-function-path", "my_agent.generate", "--custom-rm-path", "my_rewards.score"]
    result = subprocess.run(
        [sys.executable, str(ENTRY), "--harness-trainer", trainer, "--", *native],
        env=environment,
        cwd="/",
        capture_output=True,
        text=True,
        timeout=15,
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["argv"] == [str(ROOT / "slime" / filename), *native]
    assert payload["events"] == [
        ["weights"],
        ["generate", 0],
        ["train", 0],
        *([["weights"]] if trainer == "sync" else []),
        ["dispose"],
    ]
