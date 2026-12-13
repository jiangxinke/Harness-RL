"""Convert Bridge adapter tensors without ever mutating the actor or its reference."""

import json
from pathlib import Path

import torch

from .config import FC1, HF_NAMES, QKV, actor_targets, is_bridge


def is_adapter(name):
    return ".adapter." in name or ".self_attention.slime_lora_" in name


def _pair(weights, path):
    return weights[path + ".linear_in.weight"], weights[path + ".linear_out.weight"]


def projection_pairs(args, weights, prefix):
    """Yield independent HF projections in canonical order, including GQA."""
    for name in actor_targets(args):
        family = "mlp" if name.startswith("linear_fc") else "self_attention"
        root = f"{prefix}.{family}."
        if name in QKV:
            path = root + "linear_qkv.adapter.adapter_" + name[-1]
        elif name in FC1:
            path = root + "linear_fc1.adapter.adapter_" + name.split("_")[-1]
        else:
            path = root + name + ".adapter"
        a, b = _pair(weights, path)
        if a.shape[0] != args.actor_lora_rank or b.shape[1] != args.actor_lora_rank:
            raise ValueError(f"Wrong adapter rank for {path}")
        if name == "linear_qkv":
            for part, block in zip(QKV, _split_qkv(args, b), strict=True):
                yield part, a, block
        elif name == "linear_fc1":
            for part, block in zip(FC1, b.chunk(2, dim=0), strict=True):
                yield part, a, block
        else:
            yield name, a, b


def _split_qkv(args, b):
    groups = args.num_query_groups
    per_group = args.num_attention_heads // groups
    packed = b.reshape(groups, per_group + 2, -1, b.shape[-1])
    return [p.reshape(-1, b.shape[-1]) for p in packed.split([per_group, 1, 1], dim=1)]


@torch.no_grad()
def merged_weight(args, weights, name, weight):
    if not is_bridge(args):
        from .legacy import merged_weight as legacy_merge

        return legacy_merge(args, weights, name, weight)
    if not name.endswith(".weight") or ".decoder.layers." not in "." + name:
        return weight
    projection = name.split(".")[-2]
    names = actor_targets(args)
    key = name.removesuffix(".weight") + ".adapter"
    scale = args.actor_lora_alpha / args.actor_lora_rank

    def delta(path):
        a, b = _pair(weights, path)
        return b.to(device=weight.device, dtype=torch.float32) @ a.to(device=weight.device, dtype=torch.float32)

    if projection in names:
        update = delta(key)
    elif projection == "linear_qkv" and "linear_q" in names:
        groups = args.num_query_groups
        blocks = [delta(f"{key}.adapter_{p}").reshape(groups, -1, weight.shape[1]) for p in "qkv"]
        update = torch.cat(blocks, dim=1).reshape_as(weight)
    elif projection == "linear_fc1" and "linear_fc1_gate" in names:
        update = torch.cat([delta(key + ".adapter_gate"), delta(key + ".adapter_up")])
    else:
        return weight
    if update.shape != weight.shape:
        raise ValueError(f"LoRA shape mismatch for {name}: {update.shape} != {weight.shape}")
    return weight.float().add(update, alpha=scale).to(weight.dtype)


def export_adapter(args, weights, path: Path):
    """Write a standalone HF PEFT adapter, independent of the distributed resume files."""
    from safetensors.torch import save_file

    tensors = {}
    targets = set()
    for layer in range(args.num_layers):
        for name, a, b in projection_pairs(args, weights, f"module.module.decoder.layers.{layer}"):
            family = "mlp" if name.startswith("linear_fc") else "self_attn"
            targets.add(HF_NAMES[name])
            key = f"base_model.model.model.layers.{layer}.{family}.{HF_NAMES[name]}"
            for suffix, tensor in (("A", a), ("B", b)):
                # Fused targets can share the A matrix; safetensors needs separate storage.
                tensors[f"{key}.lora_{suffix}.weight"] = tensor.detach().cpu().contiguous().clone()
    if not tensors:
        raise ValueError("Cannot publish an empty adapter")
    path.mkdir(parents=True, exist_ok=False)
    save_file(tensors, str(path / "adapter_model.safetensors"), metadata={"format": "pt"})
    config = dict(
        base_model_name_or_path=str(args.hf_checkpoint or args.ref_load),
        peft_type="LORA",
        task_type="CAUSAL_LM",
        inference_mode=True,
        bias="none",
        r=args.actor_lora_rank,
        lora_alpha=args.actor_lora_alpha,
        lora_dropout=args.actor_lora_dropout,
        target_modules=sorted(targets),
    )
    (path / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
