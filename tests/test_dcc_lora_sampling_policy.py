"""CPU behavior checks for LoRA sampling budgets; no native inference is faked as an integration result."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "experiments/dcc_20261104"
SPEC = importlib.util.spec_from_file_location("dcc_lora_sampling_policy", EXPERIMENT / "train_lora.py")
training = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(training)


def arguments(*extra):
    return training.parse_arguments(["--config", "config.json", "--server", "cpu.invalid:1234", *extra])


def test_default_and_explicit_legacy_arguments():
    default = arguments()
    assert training.zero_variance_sampling_policy(default.resample_zero_variance, default.max_rollout_attempts) == {
        "resample_zero_variance": False,
        "max_rollout_attempts": 1,
    }
    legacy = arguments("--resample-zero-variance", "--max-rollout-attempts", "8")
    assert training.zero_variance_sampling_policy(legacy.resample_zero_variance, legacy.max_rollout_attempts) == {
        "resample_zero_variance": True,
        "max_rollout_attempts": 8,
    }


@pytest.mark.parametrize("value", ["0", "-1", "1.5", "bad"])
@pytest.mark.parametrize("flag", ["--max-rollout-attempts", "--steps"])
def test_nonpositive_or_noninteger_budgets_are_rejected(flag, value):
    with pytest.raises(SystemExit) as error:
        arguments(flag, value)
    assert error.value.code == 2


@pytest.mark.parametrize("limit", [True, 0, -1, 1.5])
def test_policy_requires_a_positive_integer_even_without_opt_in(limit):
    with pytest.raises(ValueError, match="positive integer"):
        training.zero_variance_sampling_policy(False, limit)


def collector(rewards_by_attempt):
    rng = random.Random(42)
    questions = []

    def collect(attempt):
        questions.append(rng.sample(range(900), 8))
        rewards = rewards_by_attempt[attempt]
        return {
            "episodes": [{"reward": reward} for reward in rewards],
            "advantages": training.group_advantages(rewards),
            "sampler_state": rng.getstate(),
        }

    return collect, questions


def test_default_consumes_one_round_and_keeps_zero_variance_without_searching_for_a_better_batch():
    # Different questions may have different means while every question's eight
    # trajectories still have exactly zero GRPO advantage.
    collect, questions = collector([[question / 8 for question in range(8) for _ in range(8)]])
    seen = []
    result = training.collect_with_sampling_policy(
        collect, training.zero_variance_sampling_policy(False, 100), lambda batch, retry: seen.append(retry)
    )
    expected = random.Random(42)
    assert questions == [expected.sample(range(900), 8)]
    assert result["sampler_state"] == expected.getstate()
    assert result["zero_variance"] and result["skipped_update"]
    assert result["rollout_attempts"] == 1 and result["sampled_episodes"] == 64
    assert seen == [False]


def test_explicit_resampling_stops_at_first_trainable_round_and_counts_all_samples():
    collect, questions = collector([[0] * 64, [0, 1] * 32])
    seen = []
    result = training.collect_with_sampling_policy(
        collect, training.zero_variance_sampling_policy(True, 8), lambda batch, retry: seen.append(retry)
    )
    expected = random.Random(42)
    assert questions == [expected.sample(range(900), 8) for _ in range(2)]
    assert result["sampler_state"] == expected.getstate()
    assert not result["zero_variance"] and not result["skipped_update"]
    assert result["rollout_attempts"] == 2 and result["sampled_episodes"] == 128
    assert seen == [True]


@pytest.mark.parametrize("limit", [1, 3, 8])
def test_explicit_resampling_exhaustion_is_bounded_and_still_refuses_an_update(limit):
    collect, questions = collector([[0] * 64] * limit)
    seen = []
    with pytest.raises(training.ZeroVarianceExhausted, match=f"{limit} rounds.*no update counted"):
        training.collect_with_sampling_policy(
            collect,
            training.zero_variance_sampling_policy(True, limit),
            lambda batch, retry: seen.append((batch["sampled_episodes"], batch["skipped_update"], retry)),
        )
    assert len(questions) == limit
    assert seen == [(64 * (index + 1), True, index + 1 < limit) for index in range(limit)]


def test_resume_pins_policy_and_requires_explicit_opt_in_for_historical_checkpoints():
    default = training.zero_variance_sampling_policy()
    legacy = training.zero_variance_sampling_policy(True, 8)
    training.validate_resume_sampling_policy(legacy, {})
    training.validate_resume_sampling_policy(default, {"zero_variance_sampling": default})
    training.validate_resume_sampling_policy(legacy, {"zero_variance_sampling": legacy})
    for wanted, recovery in [
        (default, {}),
        (legacy, {"zero_variance_sampling": default}),
        (training.zero_variance_sampling_policy(True, 3), {"zero_variance_sampling": legacy}),
    ]:
        with pytest.raises(ValueError, match="different zero-variance sampling policy"):
            training.validate_resume_sampling_policy(wanted, recovery)


def test_actor_guard_uses_training_top_p_and_preserves_frozen_evaluation_settings():
    cfg = {"top_p": 1.0, "eval_top_p": 0.9, "frozen_use_eval_sampling": True}
    training.validate_actor_sampling(cfg)
    assert cfg == {"top_p": 1.0, "eval_top_p": 0.9, "frozen_use_eval_sampling": True}
    with pytest.raises(ValueError, match="top_p=1.0"):
        training.validate_actor_sampling(SimpleNamespace(top_p=0.9))


def test_row_specific_actor_sampling_is_checked_before_model_loading(tmp_path):
    row_cfg = tmp_path / "dataset.json"
    row_cfg.write_text(json.dumps({"top_p": 0.9}))
    data = tmp_path / "rows.jsonl"
    data.write_text(json.dumps({"_training_config": str(row_cfg), "metadata": {}}) + "\n")
    with pytest.raises(ValueError, match="top_p=1.0"):
        training.validate_rollout_environment({"data_path": str(data), "top_p": 1.0})


def test_worker_rechecks_actor_sampling_before_adapter_setup(monkeypatch):
    from slime_plugins.stackplanner import generate

    monkeypatch.setattr(generate, "_load_training_config", lambda: SimpleNamespace(top_p=0.9))
    monkeypatch.setattr(generate, "_adapter_service", lambda *args: pytest.fail("adapter reached before guard"))
    with pytest.raises(ValueError, match="top_p=1.0"):
        training._episode(({}, 0, 0, "cpu.invalid:1234", "adapter", "model"))


def test_main_rejects_actor_top_p_before_importing_ml_or_agent_runtime(tmp_path):
    cfg = tmp_path / "unsupported.json"
    cfg.write_text(json.dumps({"top_p": 0.9}))
    program = """
import importlib.abc, importlib.util, sys
class NoRuntime(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'peft', 'transformers', 'safetensors', 'ray', 'deerflow', 'langchain'}:
            raise AssertionError('runtime imported before guard: ' + fullname)
sys.meta_path.insert(0, NoRuntime())
sys.path[:0] = sys.argv[1:3]
spec = importlib.util.spec_from_file_location('lora_preflight', sys.argv[3])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
try:
    module.main(['--config', sys.argv[4], '--server', 'cpu.invalid:1234'])
except ValueError as error:
    assert 'top_p=1.0' in str(error)
else:
    raise AssertionError('unsupported training top_p was accepted')
assert 'slime_plugins.stackplanner.generate' not in sys.modules
print('LoRA actor guard passed without ML runtime')
"""
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-c",
            program,
            str(ROOT / "slime"),
            str(EXPERIMENT),
            str(EXPERIMENT / "train_lora.py"),
            str(cfg),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "LoRA actor guard passed without ML runtime"


@pytest.fixture
def cpu_loop(tmp_path, monkeypatch):
    """Run the real main loop with CPU tensors and explicit fake model/RPC boundaries.

    These are synthetic optimizer/sampler tests, not Harness, PEFT, serving, or
    distributed integration. No inference or external score is reported.
    """
    import torch
    import torch.distributed as dist
    import torch.distributed.fsdp as fsdp
    import requests
    from slime_plugins.stackplanner.config import TrainingConfig

    monkeypatch.syspath_prepend(str(EXPERIMENT))
    monkeypatch.setattr(TrainingConfig, "from_mapping", lambda config: None)
    model = torch.nn.Module()
    model.register_parameter("lora_weight", torch.nn.Parameter(torch.tensor([0.25])))
    model.config = SimpleNamespace(max_position_embeddings=32, use_cache=False)
    model.gradient_checkpointing_enable = lambda **kwargs: None
    model.enable_input_require_grads = lambda: None

    def save(path, **kwargs):
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "cpu-fixture.json").write_text(json.dumps({"weight": float(model.lora_weight.detach()[0])}))

    def forward(input_ids, logits_to_keep, **kwargs):
        logits = torch.stack((torch.zeros_like(model.lora_weight), model.lora_weight), dim=-1)
        return SimpleNamespace(logits=logits[None].expand(1, len(logits_to_keep), 2))

    model.save_pretrained = save
    model.forward = forward

    def fake_module(name, **attributes):
        module = ModuleType(name)
        module.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
        vars(module).update(attributes)
        monkeypatch.setitem(sys.modules, name, module)

    fake_module(
        "peft",
        LoraConfig=lambda **kwargs: None,
        get_peft_model=lambda policy, config: policy,
        set_peft_model_state_dict=lambda *args: None,
    )
    fake_module("safetensors.torch", load_file=lambda path: {})
    fake_module("transformers", AutoModelForCausalLM=SimpleNamespace(from_pretrained=lambda *args, **kwargs: model))
    fake_module("transformers.models.qwen3_moe.modeling_qwen3_moe", Qwen3MoeDecoderLayer=type("CpuLayer", (), {}))
    fake_module("optimized_moe", install=lambda *args, **kwargs: None)
    monkeypatch.setattr(fsdp, "FullyShardedDataParallel", lambda policy, **kwargs: policy)
    for name in ["init_process_group", "broadcast_object_list", "all_reduce", "barrier", "destroy_process_group"]:
        monkeypatch.setattr(dist, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(dist, "new_group", lambda **kwargs: object())
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    for name in ["tensor", "zeros", "arange"]:
        original = getattr(torch, name)

        def cpu_tensor(*args, _original=original, **kwargs):
            if isinstance(kwargs.get("device"), int):
                kwargs["device"] = "cpu"
            return _original(*args, **kwargs)

        monkeypatch.setattr(torch, name, cpu_tensor)
    original_to = torch.Tensor.to

    def cpu_to(tensor, *args, **kwargs):
        if isinstance(kwargs.get("device"), int):
            kwargs["device"] = "cpu"
        return original_to(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", cpu_to)
    original_load = torch.load
    monkeypatch.setattr(
        torch, "load", lambda *args, **kwargs: original_load(*args, **{**kwargs, "map_location": "cpu"})
    )
    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: SimpleNamespace(raise_for_status=lambda: None))
    monkeypatch.setattr(training, "reclaim_run_adapters", lambda *args: [])
    monkeypatch.setattr(training, "publish_adapter_fleet", lambda *args: None)
    monkeypatch.setattr(
        training.concurrent.futures,
        "ProcessPoolExecutor",
        lambda max_workers, **kwargs: ThreadPoolExecutor(max_workers),
    )
    for name, value in [("RANK", "0"), ("WORLD_SIZE", "1"), ("LOCAL_RANK", "0")]:
        monkeypatch.setenv(name, value)
    data = tmp_path / "rows.jsonl"
    data.write_text(
        "".join(json.dumps({"prompt": f"Synthetic CPU question {index}", "metadata": {}}) + "\n" for index in range(24))
    )
    cfg = {
        "top_p": 1.0,
        "samples_per_prompt": 8,
        "rollout_batch_size": 8,
        "seed": 42,
        "learning_rate": 0.05,
        "hf_checkpoint": "cpu-fixture",
        "temperature": 1.0,
        "episode_timeout_seconds": 1,
        "reward_function": "synthetic-test-only",
        "data_path": str(data),
        "run_id": "cpu-loop",
        "output_root": str(tmp_path / "runs"),
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    calls = []
    optimizer_steps = []
    original_step = torch.optim.AdamW.step

    def optimizer_step(optimizer, *args, **kwargs):
        optimizer_steps.append(True)
        return original_step(optimizer, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", optimizer_step)

    def run(*extra, trainable_steps=(), trainable_attempts=()):
        def episode(job):
            row, index, step, server, name, base_model = job
            calls.append((step, index))
            label = index % 2
            reward = label if step in trainable_steps or (len(calls) - 1) // 64 in trainable_attempts else 0
            old = float(torch.tensor([0.0, float(model.lora_weight.detach()[0])]).log_softmax(-1)[label])
            return {
                "index": index,
                "reward": reward,
                "dataset": "single",
                "server": server,
                "samples": [
                    {
                        "tokens": [0, label],
                        "loss_mask": [1],
                        "response_length": 1,
                        "rollout_log_probs": [old],
                        "metadata": {"termination": "completed"},
                    }
                ],
            }

        monkeypatch.setattr(training, "episode", episode)
        training.main(
            [
                "--config",
                str(path),
                "--server",
                "cpu.invalid:1234",
                "--local-root",
                str(tmp_path / "local"),
                "--workers",
                "2",
                *extra,
            ]
        )

    return SimpleNamespace(
        run=run, root=tmp_path / "runs/cpu-loop", model=model, calls=calls, optimizer_steps=optimizer_steps, torch=torch
    )


@pytest.mark.parametrize("mode", ["--fully-async", "--no-fully-async"])
def test_real_loop_bounds_zero_variance_sampling_and_recovers_consumed_rounds(cpu_loop, mode):
    loop = cpu_loop
    before = loop.model.lora_weight.detach().clone()
    loop.run(mode, "--steps", "2")
    assert len(loop.calls) == 128 and not loop.optimizer_steps
    assert loop.torch.equal(before, loop.model.lora_weight)
    metrics = [json.loads(line) for line in (loop.root / "metrics.jsonl").read_text().splitlines()]
    assert [row["completed_rounds"] for row in metrics] == [1, 2]
    assert [row["sampled_episodes_total"] for row in metrics] == [64, 128]
    for row in metrics:
        assert row["zero_variance"] and row["skipped_update"]
        assert row["completed_updates"] == 0 and row["rollout_attempts"] == 1
        assert row["grad_norm"] == row["adapter_delta_l2"] == 0
        assert row["kl"] is None and row["logprob_difference"] is None
    recovery = loop.root / "recovery/step002"
    saved = json.loads((recovery / "recovery.json").read_text())
    expected = random.Random(42)
    for _ in range(2):
        expected.sample(range(24), 8)
    assert training.restore_rng_state(saved["rng_state"]) == expected.getstate()
    assert saved["step"] == 2 and saved["completed_updates"] == 0 and saved["sampled_episodes"] == 128
    assert loop.torch.load(recovery / "optimizer.pt", weights_only=False)["state"] == {}
    loop.run(mode, "--steps", "3", "--resume", str(recovery))
    assert len(loop.calls) == 192 and not loop.optimizer_steps
    status = json.loads((loop.root / "status.json").read_text())
    assert status["phase"] == "sample_budget_exhausted"
    assert status["completed_rounds"] == 3 and status["completed_updates"] == 0 and status["skipped_update"]
    assert (loop.root / "TRAINING_COMPLETE").read_text() == "0\n"


@pytest.mark.parametrize("trainable_step", [0, 1])
def test_real_loop_counts_only_nonempty_optimizer_updates(cpu_loop, trainable_step):
    loop = cpu_loop
    loop.run("--no-fully-async", "--steps", "2", trainable_steps=(trainable_step,))
    metrics = [json.loads(line) for line in (loop.root / "metrics.jsonl").read_text().splitlines()]
    assert [row["completed_updates"] for row in metrics] == ([1, 1] if trainable_step == 0 else [0, 1])
    assert [row["skipped_update"] for row in metrics] == ([False, True] if trainable_step == 0 else [True, False])
    assert metrics[trainable_step]["grad_norm"] > 0 and metrics[trainable_step]["adapter_delta_l2"] > 0
    assert metrics[1 - trainable_step]["grad_norm"] == metrics[1 - trainable_step]["adapter_delta_l2"] == 0
    assert len(loop.optimizer_steps) == 1
    assert (loop.root / "TRAINING_COMPLETE").read_text() == "1\n"
    if trainable_step == 0:
        states = [
            loop.torch.load(loop.root / f"recovery/step00{step}/optimizer.pt", weights_only=False)["state"][0]
            for step in (1, 2)
        ]
        assert all(loop.torch.equal(states[0][key], states[1][key]) for key in states[0])


def test_real_loop_opt_in_retries_a_zero_round_then_updates(cpu_loop):
    loop = cpu_loop
    loop.run(
        "--no-fully-async",
        "--steps",
        "1",
        "--resample-zero-variance",
        "--max-rollout-attempts",
        "8",
        trainable_attempts=(1,),
    )
    metrics = json.loads((loop.root / "metrics.jsonl").read_text())
    assert metrics["rollout_attempts"] == 2 and metrics["sampled_episodes_total"] == 128
    assert metrics["completed_rounds"] == metrics["completed_updates"] == 1
    assert not metrics["skipped_update"] and len(loop.optimizer_steps) == 1
    raw = [loop.torch.load(path, weights_only=False) for path in sorted(loop.root.glob("rollout-*.pt"))]
    assert [row["skipped_update"] for row in raw] == [True, False]


def test_real_loop_opt_in_exhaustion_preserves_all_rounds_and_refuses_an_update(cpu_loop):
    loop = cpu_loop
    with pytest.raises(RuntimeError, match="rollout collection failed: ZeroVarianceExhausted"):
        loop.run("--no-fully-async", "--steps", "1", "--resample-zero-variance", "--max-rollout-attempts", "3")
    assert len(loop.calls) == 192 and not loop.optimizer_steps
    assert len(list(loop.root.glob("rollout-*.pt"))) == 3
    assert not (loop.root / "TRAINING_COMPLETE").exists()
    status = json.loads((loop.root / "status.json").read_text())
    assert status["phase"] == "needs_diagnosis" and status["zero_variance"] and status["skipped_update"]
    assert status["completed_updates"] == 0 and status["sampled_episodes"] == 192


@pytest.mark.parametrize("override", [
    {"mode": "shared-all-agents"},
    {"role_overrides": {"specialist": {"trainable": True}}},
    {"advantage_protocol": "classification-components-v2"},
])
def test_standalone_trainer_rejects_incompatible_protocols_before_model_load(override):
    with pytest.raises(ValueError, match="StackPlanner"):
        training.validate_rollout_environment(override)
