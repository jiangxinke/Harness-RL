"""Reusable built-in sampling checks preserve the original generation guard."""

import asyncio
import importlib
import subprocess
import sys
import textwrap
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import pytest

from slime_plugins.stackplanner.sampling import validate_builtin_sampling

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("args_top_p,sample_top_p", [(0.9, 1.0), (1.0, 0.9), (0.95, 0.999), (0.999, 0.999)])
def test_training_checks_native_converter_and_per_call_top_p(args_top_p, sample_top_p):
    args = SimpleNamespace(rollout_top_p=args_top_p)
    sampling = {"top_p": sample_top_p}

    with pytest.raises(ValueError, match="built-in StackPlanner rollout currently requires top_p=1.0"):
        validate_builtin_sampling(args, sampling)

    assert args.rollout_top_p == args_top_p
    assert sampling == {"top_p": sample_top_p}


@pytest.mark.parametrize(
    "args,sampling",
    [
        (SimpleNamespace(), {}),
        (SimpleNamespace(rollout_top_p=1.0), {}),
        (SimpleNamespace(), {"top_p": 1.0}),
        (SimpleNamespace(rollout_top_p=1), {"top_p": 1}),
    ],
)
def test_defaults_and_unit_top_p_retain_existing_behavior(args, sampling):
    assert validate_builtin_sampling(args, sampling) is None


@pytest.mark.parametrize("args_top_p,sample_top_p", [(0.9, 0.8), (1.0, 0.8), (0.8, 1.0)])
def test_evaluation_does_not_apply_training_only_restriction(args_top_p, sample_top_p):
    assert (
        validate_builtin_sampling(SimpleNamespace(rollout_top_p=args_top_p), {"top_p": sample_top_p}, evaluation=True)
        is None
    )


def test_helper_only_checks_top_p_and_never_rewrites_sampling():
    args = SimpleNamespace(rollout_top_p=1.0, rollout_temperature=0.8, rollout_top_k=12)
    values = {
        "top_p": 1.0,
        "temperature": 0.5,
        "top_k": 7,
        "max_new_tokens": 9,
        "sampling_seed": 42,
        "stop": ["STOP"],
        "custom": {"nested": "kept"},
    }
    sampling = MappingProxyType(values)
    original_args = vars(args).copy()
    original_sampling = dict(sampling)

    assert validate_builtin_sampling(args, sampling) is None

    assert vars(args) == original_args
    assert dict(sampling) == original_sampling
    assert sampling["stop"] is values["stop"]


@pytest.mark.parametrize("evaluation", [False, True])
def test_main_generate_calls_shared_helper_before_config_or_adapter(monkeypatch, evaluation):
    generator = importlib.import_module("slime_plugins.stackplanner.generate")
    args = SimpleNamespace()
    sampling = {"top_p": 1.0}
    calls = []

    class ConfigReached(Exception):
        pass

    def validate(actual_args, actual_sampling, *, evaluation=False):
        assert actual_args is args
        assert actual_sampling is sampling
        calls.append(evaluation)

    def config():
        assert calls == [evaluation]
        raise ConfigReached

    monkeypatch.setattr(generator, "validate_builtin_sampling", validate)
    monkeypatch.setattr(generator, "_load_training_config", config)

    with pytest.raises(ConfigReached):
        asyncio.run(generator.generate(args, SimpleNamespace(), sampling, evaluation=evaluation))

    assert calls == [evaluation]


@pytest.mark.parametrize("args_top_p,sample_top_p", [(0.9, 1.0), (1.0, 0.9)])
def test_main_generate_rejects_before_any_configuration(monkeypatch, args_top_p, sample_top_p):
    generator = importlib.import_module("slime_plugins.stackplanner.generate")
    monkeypatch.setattr(generator, "_load_training_config", lambda: pytest.fail("reached configuration"))

    with pytest.raises(ValueError, match="top_p=1.0"):
        asyncio.run(
            generator.generate(SimpleNamespace(rollout_top_p=args_top_p), SimpleNamespace(), {"top_p": sample_top_p})
        )


def test_helper_import_and_checks_need_no_deerflow_or_third_party_runtime():
    program = textwrap.dedent("""
        import importlib.abc
        import sys
        from types import SimpleNamespace

        class NoRuntime(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in {'deerflow', 'torch', 'ray', 'sglang', 'langchain', 'langchain_core'}:
                    raise AssertionError('Runtime import attempted: ' + fullname)

        sys.meta_path.insert(0, NoRuntime())
        sys.path.insert(0, sys.argv[1])
        from slime_plugins.stackplanner.sampling import validate_builtin_sampling
        validate_builtin_sampling(SimpleNamespace(), {})
        validate_builtin_sampling(SimpleNamespace(rollout_top_p=.8), {'top_p': .9}, evaluation=True)
        try:
            validate_builtin_sampling(SimpleNamespace(), {'top_p': .9})
        except ValueError as error:
            assert 'top_p=1.0' in str(error)
        else:
            raise AssertionError('Unsupported training sampling was accepted')
        assert 'slime_plugins.stackplanner.generate' not in sys.modules
        print('stdlib-only helper passed')
    """)
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-c", program, str(ROOT / "slime")],
        cwd="/",
        capture_output=True,
        text=True,
        timeout=15,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "stdlib-only helper passed"
