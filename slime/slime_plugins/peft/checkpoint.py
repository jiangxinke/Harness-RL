"""Keep the native Megatron optimizer/RNG schema; never repeat frozen model tensors."""

import json
from contextlib import ExitStack, nullcontext
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import torch.distributed as dist
from torch import nn

from .config import actor_targets, is_bridge
from .provider import base_weights_only
from .weights import export_adapter


class AdapterView(nn.Module):
    """Narrow just the model portion of Megatron's torch_dist save/load contract."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def sharded_state_dict(self, **kwargs):
        state = self.model.sharded_state_dict(**kwargs)
        keep = self.model._slime_peft.adapter_key_filter
        selected = {key: tensor for key, tensor in state.items() if keep(key)}
        if not selected or any(".adapter." not in key for key in selected):
            raise RuntimeError("Expected an adapter-only Bridge checkpoint")
        return selected

    def load_state_dict(self, state, strict=True):
        # Bridge flattens .to_wrap. on save. Restore just the adapter children
        # and do not let Megatron's strict=False retry hide incomplete state.
        seen = set()
        for name, module in self.model.named_modules():
            if not name.endswith(".adapter"):
                continue
            prefix = name + "."
            sub = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
            module.load_state_dict(sub, strict=True)
            seen.update(prefix + k for k in sub)
        if not seen or seen != set(state):
            raise ValueError("Unexpected or missing Bridge adapter state")


def views(models):
    from megatron.core.utils import unwrap_model

    return [AdapterView(model) for model in unwrap_model(models)]


def contract(args):
    return dict(
        format=1,
        base=str(Path(args.ref_load).resolve()),
        kind=args.actor_lora_type,
        base_step=getattr(args, "ref_ckpt_step", None),
        base_sha256=getattr(args, "actor_lora_base_sha256", None),
        targets=sorted(actor_targets(args)),
        rank=args.actor_lora_rank,
        alpha=args.actor_lora_alpha,
        dropout=args.actor_lora_dropout,
    )


def load_models(args, models, saved, load_base):
    """Context yielding the appropriate model objects to the native loader."""
    rank = getattr(saved, "actor_lora_rank", 0)
    if not rank:
        if not args.finetune:
            raise ValueError("A plain base requires --finetune, not LoRA resume")
        return base_weights_only(models, args)
    if (rank, saved.actor_lora_alpha) != (args.actor_lora_rank, args.actor_lora_alpha):
        raise ValueError("LoRA rank/alpha must match the checkpoint")
    if is_bridge(saved) != is_bridge(args):
        raise ValueError("Cannot mix legacy and Bridge checkpoints; select the original LoRA type")
    if not is_bridge(args):
        return nullcontext(models)
    if not getattr(saved, "ref_load", None):
        raise ValueError("Missing frozen base in Bridge checkpoint")
    if contract(saved) != contract(args):
        raise ValueError("LoRA base, type, targets or dropout differ from the resume checkpoint")
    if Path(args.ref_load).resolve() == Path(args.load).resolve():
        raise ValueError("A compact checkpoint cannot be its own frozen base")
    load_base(args.ref_load)
    return nullcontext(views(models))


def rank_zero(fn):
    """Propagate a failed export/publication to all ranks instead of leaving peers waiting."""
    if not dist.is_initialized():
        return fn()
    from slime.utils.distributed_utils import get_gloo_group

    failure = [None]
    if dist.get_rank() == 0:
        try:
            fn()
        except Exception as exc:
            failure[0] = repr(exc)
    dist.broadcast_object_list(failure, src=0, group=get_gloo_group())
    if failure[0] is not None:
        raise RuntimeError(f"LoRA publication failed: {failure[0]}")


def save_compact(save, args, iteration, models, *rest, **kwargs):
    """Keep per-step PEFT files and only the latest plugin-owned native resume directory."""
    root = Path(args.save)
    tracker = root / "latest_checkpointed_iteration.txt"
    current = root / f"iter_{iteration:07d}"
    marker = "slime_bridge.json"
    previous = None
    destination = root / f"adapter_step_{iteration}"
    staged = None
    identity = contract(args)

    def stage_adapter():
        from slime.backends.megatron_utils.update_weight.common import named_params_and_buffers

        nonlocal previous, staged
        previous = tracker.read_text().strip() if tracker.is_file() else ""
        if destination.exists() or current.exists() or (previous.isdecimal() and int(previous) >= iteration):
            raise FileExistsError(f"Refusing to overwrite an existing checkpoint at step {iteration}")
        root.mkdir(parents=True, exist_ok=True)
        staged = Path(stack.enter_context(TemporaryDirectory(dir=root))) / "adapter"
        export_adapter(args, dict(named_params_and_buffers(args, models)), staged)

    def finalize():
        if tracker.read_text().strip() != str(iteration) or not (current / "common.pt").is_file():
            raise RuntimeError("Megatron has not committed the new resume checkpoint")
        staged.rename(destination)
        (current / marker).write_text(json.dumps(identity), encoding="utf-8")
        if previous.isdecimal() and int(previous) < iteration:
            old = root / f"iter_{int(previous):07d}"
            stamp = old / marker
            if (
                not old.is_symlink()
                and old.resolve().parent == root.resolve()
                and stamp.is_file()
                and not stamp.is_symlink()
                and json.loads(stamp.read_text(encoding="utf-8")) == identity
            ):
                shutil.rmtree(old)

    with ExitStack() as stack:
        rank_zero(stage_adapter)
        save(iteration, views(models), *rest, **kwargs)
        rank_zero(finalize)
