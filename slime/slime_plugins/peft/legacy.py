"""Opt-in compatibility for pre-Bridge fused attention checkpoints."""

import logging
import math
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F

logger = logging.getLogger(__name__)
_PROJECTIONS = ("linear_qkv", "linear_proj")


class AttentionLoRA(nn.Module):
    def __init__(self, projection, rank, alpha):
        super().__init__()
        weight = projection.weight
        out_features, in_features = weight.shape
        if rank > min(in_features, out_features):
            raise ValueError(f"LoRA rank {rank} exceeds projection shape {tuple(weight.shape)}")
        self.a = nn.Parameter(weight.new_empty(rank, in_features))
        self.b = nn.Parameter(weight.new_zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.scale = alpha / rank
        self.fused_norm = hasattr(projection, "layer_norm_weight")
        if self.fused_norm:
            # TELayerNormColumnParallelLinear wraps TE's (output, norm_input)
            # as ((output, norm_input), None) when skip_bias_add=False.
            if not hasattr(projection, "return_layernorm_output") or getattr(projection, "te_return_bias", False):
                raise ValueError("Unsupported fused normalization projection for actor LoRA")
            projection.return_layernorm_output = True

    def forward(self, x):
        return F.linear(F.linear(x, self.a), self.b) * self.scale

    def add_to_output(self, module, inputs, output):
        y, bias = output
        if self.fused_norm:
            if not isinstance(y, tuple) or len(y) != 2:
                raise RuntimeError("Expected Transformer Engine to return the normalized projection input")
            y, x = y
        else:
            x = inputs[0]
        return y + self(x), bias


def _require_input_grad(module, inputs, output):
    # Reentrant activation checkpointing requires an input with grad even
    # when the embedding weights themselves are frozen.
    if torch.is_grad_enabled() and not output.requires_grad:
        output.requires_grad_(True)


def install_lora(model, args):
    layers = model.decoder.layers
    if not len(layers):
        raise ValueError("Expected Megatron decoder layers for actor LoRA")
    model.requires_grad_(False)
    for layer in layers:
        attention = layer.self_attention
        for name in _PROJECTIONS:
            projection = getattr(attention, name)
            adapter = AttentionLoRA(projection, args.actor_lora_rank, args.actor_lora_alpha)
            # Register on Megatron's attention module, not inside a TE linear:
            # the latter owns its own sharding rules for weight and bias.
            attention.add_module("slime_lora_" + name, adapter)
            projection.register_forward_hook(adapter.add_to_output)
    if getattr(args, "recompute_granularity", None) == "full":
        model.embedding.register_forward_hook(_require_input_grad)
    logger.info(
        "Actor LoRA: %d trainable / %d parameters (QKV + output projection)",
        sum(p.numel() for p in model.parameters() if p.requires_grad),
        sum(p.numel() for p in model.parameters()),
    )


@contextmanager
def base_weights_only(models):
    """Load a plain base/reference into the same actor without requesting absent adapter keys."""
    hidden = []
    try:
        for model in models:
            for parent in list(model.modules()):
                for name, child in list(parent.named_children()):
                    if isinstance(child, AttentionLoRA):
                        hidden.append((parent, name, child))
                        delattr(parent, name)
                        # Auxiliary checkpoints must never inherit the trained policy's delta.
                        with torch.no_grad():
                            child.b.zero_()
        yield
    finally:
        for parent, name, child in hidden:
            parent.add_module(name, child)


def is_adapter(name):
    return ".self_attention.slime_lora_" in name


@torch.no_grad()
def merged_weight(args, weights, name, weight):
    """Merge one projection from the same snapshot as its base, before HF conversion."""
    if not name.endswith((".self_attention.linear_qkv.weight", ".self_attention.linear_proj.weight")):
        return weight
    prefix, projection, _ = name.rsplit(".", 2)
    key = f"{prefix}.slime_lora_{projection}"
    a, b = weights[key + ".a"], weights[key + ".b"]
    scale = args.actor_lora_alpha / args.actor_lora_rank
    return torch.addmm(weight.float(), b.to(weight.device).float(), a.to(weight.device).float(), alpha=scale).to(
        weight.dtype
    )
