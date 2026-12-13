"""CPU checks for the Bridge integration boundary; no CUDA or Ray required."""

import json
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file
from torch import nn

from slime_plugins.peft import checkpoint, sync
from slime_plugins.peft.config import validate_actor
from slime_plugins.peft.provider import base_weights_only
from slime_plugins.peft.weights import export_adapter, merged_weight
from slime_plugins.stackplanner.cli import build_slime_command, resolve_config


def options(tmp_path, **override):
    args = dict(
        actor_lora_type="canonical",
        actor_lora_targets=None,
        actor_lora_alpha=2,
        actor_lora_rank=1,
        actor_lora_dropout=0,
        actor_lora_sync="merged",
        num_layers=1,
        num_query_groups=2,
        num_attention_heads=4,
        hf_checkpoint="base",
        ref_load="base",
        save=str(tmp_path),
        load=str(tmp_path),
        finetune=False,
    )
    return SimpleNamespace(**(args | override))


PREFIX = "module.module.decoder.layers.0."


def weights(kind):
    tensors = {}

    def pair(name, values):
        tensors[PREFIX + name + ".linear_in.weight"] = torch.tensor([[1.0, 2.0]])
        tensors[PREFIX + name + ".linear_out.weight"] = torch.tensor(values).float().view(-1, 1)

    qkv = "self_attention.linear_qkv.adapter"
    if kind == "canonical":
        pair(qkv + ".adapter_q", [1, 2, 3, 4])
        pair(qkv + ".adapter_k", [5, 6])
        pair(qkv + ".adapter_v", [7, 8])
        pair("mlp.linear_fc1.adapter.adapter_gate", [9, 10])
        pair("mlp.linear_fc1.adapter.adapter_up", [11, 12])
    else:
        pair(qkv, [1, 2, 5, 7, 3, 4, 6, 8])
        pair("mlp.linear_fc1.adapter", [9, 10, 11, 12])
    pair("self_attention.linear_proj.adapter", [13, 14])
    pair("mlp.linear_fc2.adapter", [15, 16])
    return tensors


@pytest.mark.parametrize("kind", ["canonical", "fused", "legacy"])
def test_template_switches_without_replacing_trainer(kind):
    cfg, _, _ = resolve_config(["--config", "configs/qwen3_8b_joint_lora.yaml", "--lora-type", kind])
    cmd = build_slime_command(cfg)
    assert any(word.endswith("train.py") for word in cmd)
    assert ("linear_q" in cmd) == (kind == "canonical")
    assert ("linear_qkv" in cmd) == (kind != "canonical")
    assert ("--save-hf" in cmd) == (kind == "legacy")
    cfg.lora_export_hf = True
    assert "--save-hf" in build_slime_command(cfg)


@pytest.mark.parametrize("kind", ["canonical", "fused"])
def test_merge_and_peft_agree_on_gqa_and_swiglu(tmp_path, kind):
    targets = (
        ["linear_q", "linear_k", "linear_v", "linear_fc1_gate", "linear_fc1_up"]
        if kind == "canonical"
        else ["linear_qkv", "linear_fc1"]
    )
    args = options(tmp_path, actor_lora_type=kind, actor_lora_targets=targets + ["linear_proj", "linear_fc2"])
    snapshot = weights(kind)
    export_adapter(args, snapshot, tmp_path / "adapter")
    tensors = load_file(tmp_path / "adapter/adapter_model.safetensors")
    config = json.loads((tmp_path / "adapter/adapter_config.json").read_text())
    assert len(config["target_modules"]) == 7 and len(tensors) == 14

    def hf_delta(name):
        p = "base_model.model.model.layers.0." + name
        return (tensors[p + ".lora_B.weight"] @ tensors[p + ".lora_A.weight"]) * config["lora_alpha"] / config["r"]

    q, k, v = [hf_delta("self_attn." + c + "_proj") for c in "qkv"]
    packed = torch.cat([q[:2], k[:1], v[:1], q[2:], k[1:], v[1:]])
    assert packed[:, 0].tolist() == [2, 4, 10, 14, 6, 8, 12, 16]
    for name, expected in [
        ("self_attention.linear_qkv", packed),
        ("self_attention.linear_proj", hf_delta("self_attn.o_proj")),
        ("mlp.linear_fc1", torch.cat([hf_delta("mlp.gate_proj"), hf_delta("mlp.up_proj")])),
        ("mlp.linear_fc2", hf_delta("mlp.down_proj")),
    ]:
        base = torch.ones_like(expected)
        merged = merged_weight(args, snapshot, PREFIX + name + ".weight", base)
        torch.testing.assert_close(merged, expected + 1)
        assert torch.all(base == 1)


@pytest.mark.parametrize(
    "bad",
    [
        dict(actor_lora_targets=["linear_q"]),
        dict(actor_lora_dropout=1.0),
        dict(async_save=True),
        dict(actor_lora_type="fused", actor_lora_sync="adapter"),
        dict(ref_load=None),
        dict(actor_lora_targets=["linear_fc2"], num_experts=4),
        dict(tensor_model_parallel_size=2),
    ],
)
def test_reject_incompatible_runs_before_training(tmp_path, bad):
    with pytest.raises(ValueError):
        validate_actor(options(tmp_path, **bad))


def test_reference_is_clean_and_only_adapter_state_is_restored(tmp_path):
    model = nn.Module()
    wrapper = model.proj = nn.Module()
    wrapper.to_wrap = nn.Linear(2, 2, bias=False)
    wrapper.adapter = nn.Module()
    wrapper.adapter.linear_out = nn.Linear(1, 2, bias=False)
    model.sharded_state_dict = model.state_dict
    model._slime_peft = SimpleNamespace(adapter_key_filter=lambda k: ".adapter." in k)
    view = checkpoint.AdapterView(model)
    snapshot = {k: v.clone() for k, v in view.sharded_state_dict().items()}
    assert list(snapshot) == ["proj.adapter.linear_out.weight"]
    with base_weights_only([model], options(tmp_path)):
        assert model.proj is wrapper.to_wrap
        model.load_state_dict({"proj.weight": torch.eye(2)})
    assert model.proj.adapter.linear_out.weight.count_nonzero() == 0
    view.load_state_dict(snapshot)
    assert model.proj.adapter.linear_out.weight.count_nonzero()
    torch.testing.assert_close(model.proj.to_wrap.weight, torch.eye(2))
    with pytest.raises(RuntimeError):
        view.load_state_dict({}, strict=False)


def test_mismatch_is_rejected_before_loading_base(tmp_path):
    args = options(tmp_path)
    for change in [
        dict(ref_load="other"),
        dict(actor_lora_rank=8),
        dict(actor_lora_type="fused"),
        dict(actor_lora_targets=["linear_proj"]),
        dict(actor_lora_dropout=0.2),
    ]:
        with pytest.raises(ValueError):
            checkpoint.load_models(args, [], options(tmp_path, **change), lambda _: pytest.fail("read base"))


def test_checkpoint_rotation_waits_for_success_and_keeps_unowned_data(tmp_path, monkeypatch):
    args = options(tmp_path)
    monkeypatch.setitem(
        sys.modules,
        "slime.backends.megatron_utils.update_weight.common",
        SimpleNamespace(named_params_and_buffers=lambda *_: weights("canonical").items()),
    )
    monkeypatch.setattr(checkpoint, "views", lambda _: ["adapter"])
    tracker = tmp_path / "latest_checkpointed_iteration.txt"
    tracker.write_text("1")
    unrelated = tmp_path / "iter_0000001"
    unrelated.mkdir()

    def save(step, models, optimizer):
        assert models == ["adapter"] and optimizer == "opt"
        path = tmp_path / f"iter_{step:07d}"
        path.mkdir()
        (path / "common.pt").touch()
        tracker.write_text(str(step))

    checkpoint.save_compact(save, args, 2, [], "opt")
    assert unrelated.exists()
    with pytest.raises(OSError):
        checkpoint.save_compact(exec_failure, args, 3, [], "opt")
    assert (tmp_path / "iter_0000002/common.pt").exists()
    assert not (tmp_path / "adapter_step_3").exists()
    checkpoint.save_compact(save, args, 3, [], "opt")
    assert not (tmp_path / "iter_0000002").exists()
    assert (tmp_path / "iter_0000003/common.pt").exists()
    for step in (2, 3):
        assert (tmp_path / f"adapter_step_{step}/adapter_model.safetensors").exists()
    cfg, _, _ = resolve_config(["--run-id", "wrong-method", "--resume-from", str(tmp_path)])
    with pytest.raises(ValueError, match="compact Bridge"):
        build_slime_command(cfg)


def exec_failure(*_):
    raise OSError("storage or publication error")


def test_incomplete_publication_blocks_new_rollouts(tmp_path, monkeypatch):
    args = options(tmp_path)
    updater = sync.AdapterUpdater(
        args, None, lambda: weights("canonical"), model_name="Qwen3", quantization_config=None
    )
    updater.connect_rollout_engines(["engine"], None)
    monkeypatch.setattr(updater, "_send", lambda *_: None)
    updater.update_weights()
    assert sync.active_adapter(args)["version"] == 1
    monkeypatch.setattr(updater, "_send", exec_failure)
    with pytest.raises(OSError):
        updater.update_weights()
    with pytest.raises(FileNotFoundError):
        sync.active_adapter(args)
