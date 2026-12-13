"""No GPU dependencies: used by both StackPlanner preflight and native SLIME."""

import math
import os
from pathlib import Path

QKV = ("linear_q", "linear_k", "linear_v")
FC1 = ("linear_fc1_gate", "linear_fc1_up")
TYPES = ("canonical", "fused", "legacy")
HF_NAMES = {
    "linear_q": "q_proj",
    "linear_k": "k_proj",
    "linear_v": "v_proj",
    "linear_proj": "o_proj",
    "linear_fc1_gate": "gate_proj",
    "linear_fc1_up": "up_proj",
    "linear_fc2": "down_proj",
}


def targets(kind, modules=None):
    if kind not in TYPES:
        raise ValueError(f"Unknown LoRA type: {kind}")
    default = (*QKV, "linear_proj") if kind == "canonical" else ("linear_qkv", "linear_proj")
    names = default if modules is None else modules
    if not isinstance(names, (list, tuple)) or not names or not all(isinstance(n, str) for n in names):
        raise ValueError("lora_target_modules must be a nonempty list of names")
    allowed = set(HF_NAMES) if kind == "canonical" else {"linear_qkv", "linear_proj", "linear_fc1", "linear_fc2"}
    if len(names) != len(set(names)) or set(names) - allowed:
        raise ValueError(f"Invalid or duplicate {kind} LoRA target: {names}")
    if kind == "legacy" and tuple(names) != default:
        raise ValueError("Legacy LoRA only supports linear_qkv + linear_proj")
    # Bridge's canonical wrappers call all members of either fused layer.
    for group in (QKV, FC1):
        if set(group).intersection(names) and not set(group).issubset(names):
            raise ValueError(f"Configure the complete projection group: {group}")
    return tuple(names)


def validate_options(kind, modules, rank, alpha, dropout, sync):
    targets(kind, modules)
    if type(rank) is not int or rank <= 0:
        raise ValueError("lora_rank must be a positive integer")
    if type(alpha) not in (float, int) or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("lora_alpha must be finite and positive")
    if type(dropout) not in (float, int) or not 0 <= dropout < 1:
        raise ValueError("lora_dropout must be in [0, 1)")
    if kind == "legacy" and dropout:
        raise ValueError("Legacy LoRA does not implement dropout")
    if sync not in ("merged", "adapter") or (sync == "adapter" and kind != "canonical"):
        raise ValueError("Use merged sync, or adapter sync with canonical LoRA")


def is_bridge(args):
    return bool(getattr(args, "actor_lora_rank", 0)) and getattr(args, "actor_lora_type", "legacy") != "legacy"


def actor_targets(args):
    return targets(args.actor_lora_type, getattr(args, "actor_lora_targets", None))


def validate_actor(args):
    validate_options(
        args.actor_lora_type,
        args.actor_lora_targets,
        args.actor_lora_rank,
        args.actor_lora_alpha,
        args.actor_lora_dropout,
        args.actor_lora_sync,
    )
    if any(
        getattr(args, k, 1) != 1
        for k in ("tensor_model_parallel_size", "pipeline_model_parallel_size", "expert_model_parallel_size")
    ):
        raise ValueError("SLIME adapter export requires actor TP=PP=EP=1")
    for flag in (
        "only_train_params_name_list",
        "freeze_params_name_list",
        "use_critic",
        "multi_latent_attention",
        "fp8",
        "fp4",
        "mtp_num_layers",
        "use_megatron_fsdp",
        "use_torch_fsdp2",
        "init_model_with_meta_device",
    ):
        if getattr(args, flag, None):
            raise ValueError(f"Actor LoRA does not support {flag}")
    if getattr(args, "ckpt_format", "torch_dist") != "torch_dist":
        raise ValueError("LoRA requires torch_dist")
    if is_bridge(args):
        if not getattr(args, "ref_load", None):
            raise ValueError("Bridge LoRA requires --ref-load to point to the original base")
        if (
            getattr(args, "finetune", False)
            and getattr(args, "load", None)
            and (Path(args.load).resolve() != Path(args.ref_load).resolve())
        ):
            raise ValueError("Initial Bridge LoRA actor and frozen reference must use the same base")
        args.actor_lora_base_sha256 = os.getenv("SP_BASE_CHECKPOINT_SHA256") or None
        if any(
            getattr(args, k, None) for k in ("async_save", "no_save_optim", "no_save_rng", "non_persistent_ckpt_type")
        ):
            raise ValueError("Compact LoRA resume requires synchronous saves with optimizer state")
        if getattr(args, "save_retain_interval", None) is not None:
            raise ValueError("Bridge LoRA already manages retention of the latest resume checkpoint")
        if not getattr(args, "finetune", False) and (
            getattr(args, "no_load_optim", False) or getattr(args, "no_load_rng", False)
        ):
            raise ValueError("LoRA resume must restore optimizer and RNG state")
        if getattr(args, "num_experts", None) and any(n.startswith("linear_fc") for n in actor_targets(args)):
            raise ValueError("Expert MLP export is not supported; target attention only")
    if args.actor_lora_sync == "adapter":
        if (
            not args.save
            or args.update_weight_mode != "full"
            or args.update_weight_transport != "nccl"
            or getattr(args, "actor_num_nodes", 1) != 1
            or getattr(args, "fully_async", False)
            or getattr(args, "sglang_quantization", None)
            or getattr(args, "debug_rollout_only", False)
            or args.custom_generate_function_path != "slime_plugins.stackplanner.generate.generate"
            or getattr(args, "rollout_num_gpus_per_engine", 1) != 1
            or getattr(args, "sglang_load_format", "auto") == "dummy"
            or getattr(args, "rollout_external", False)
            or getattr(args, "sglang_config", None)
            or Path(args.hf_checkpoint).resolve() != Path(args.ref_load).resolve()
        ):
            raise ValueError(
                "Adapter sync requires native SP, matching HF base/reference, managed TP=1 engines and default transport"
            )
