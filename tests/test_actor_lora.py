from types import SimpleNamespace

import pytest
import torch
from torch import nn

from slime_plugins.peft.legacy import base_weights_only, install_lora, is_adapter, merged_weight
from slime_plugins.stackplanner.cli import build_slime_command, resolve_config


@pytest.mark.parametrize("joint", [False, True])
@pytest.mark.parametrize("method", ["full", "lora"])
def test_native_entry(method, joint, tmp_path):
    argv = ["--no-fully-async", "--run-id", "test", "--finetune-method", method, "--lora-rank", "4", "--lora-alpha", "8"]
    if joint:
        argv.extend(["--experiment", "D", "--mode", "shared-all-agents"])
    cfg, forwarded, _ = resolve_config(argv)
    assert not forwarded
    command = build_slime_command(cfg)
    assert any(path.endswith("train.py") for path in command)
    assert ("--actor-lora-rank" in command) == (method == "lora")
    assert ("--finetune" in command) == (method == "lora")
    if method == "lora":
        assert command[command.index("--actor-lora-type") + 1] == "canonical"
        assert "linear_q" in command and "--save-hf" not in command
        assert command[command.index("--actor-lora-rank") + 1] == "4"
        assert float(command[command.index("--actor-lora-alpha") + 1]) == 8
        (tmp_path / "latest_checkpointed_iteration.txt").write_text("3")
        (tmp_path / "rollout").mkdir()
        (tmp_path / "rollout/global_dataset_state_dict_3.pt").touch()
        cfg.resume_from = str(tmp_path)
        resumed = build_slime_command(cfg)
        assert "--finetune" not in resumed and "--use-checkpoint-opt-param-scheduler" in resumed


@pytest.mark.parametrize("option", [
    ["--lora-rank", "0"], ["--lora-alpha", "nan"], ["--tensor-parallel-size", "2"],
    ["--actor-lora-rank", "0"], ["--algorithm", "ppo"],
])
def test_invalid_or_conflicting_options(option):
    with pytest.raises(ValueError):
        resolve_config(["--run-id", "test", "--finetune-method", "lora", *option])


class Projection(nn.Linear):
    def forward(self, x):
        return super().forward(x), None


class FusedProjection(Projection):
    return_layernorm_output = False

    def __init__(self):
        super().__init__(8, 8)
        self.layer_norm_weight = nn.Parameter(torch.randn(8))

    def forward(self, x):
        norm = nn.functional.layer_norm(x, (8,), self.layer_norm_weight)
        y, _ = super().forward(norm)
        return ((y, norm) if self.return_layernorm_output else y), None


def test_legacy_update_export_and_reference_switch():
    args = SimpleNamespace(actor_lora_rank=2, actor_lora_alpha=4)
    model = nn.Module()
    layer = nn.Module()
    model.decoder = nn.Module()
    model.decoder.layers = nn.ModuleList([layer])
    attn = layer.self_attention = nn.Module()
    attn.linear_qkv = FusedProjection()
    attn.linear_proj = Projection(8, 8)
    x = torch.randn(4, 8)

    def run():
        return attn.linear_proj(attn.linear_qkv(x)[0])[0]

    base = {k: v.clone() for k, v in model.state_dict().items()}
    original = run().detach()
    install_lora(model, args)
    torch.testing.assert_close(run(), original)
    assert all(p.requires_grad == is_adapter(k) for k, p in model.named_parameters())
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.01)
    for _ in range(2):
        optimizer.zero_grad()
        run().square().sum().backward()
        optimizer.step()
    trained = run().detach()
    assert not torch.equal(trained, original)
    snapshot = {k: v.clone() for k, v in model.state_dict().items()}
    assert all(torch.equal(v, snapshot[k]) for k, v in base.items())
    with base_weights_only([model]):
        model.load_state_dict(base, strict=True)
    torch.testing.assert_close(run(), original)
    with base_weights_only([model]):
        model.load_state_dict({k: merged_weight(args, snapshot, k, snapshot[k]) for k in base}, strict=True)
    torch.testing.assert_close(run(), trained)
    model.load_state_dict(snapshot)
    torch.testing.assert_close(run(), trained)
