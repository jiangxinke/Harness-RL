"""Apply Bridge before DDP/optimizer construction. Full training imports no Bridge code."""

from contextlib import contextmanager
import logging

import torch

from .config import actor_targets, is_bridge, validate_actor

logger = logging.getLogger(__name__)


def install_lora(model, args):
    validate_actor(args)
    if not is_bridge(args):
        from .legacy import install_lora as install_legacy

        install_legacy(model, args)
        return model
    if args.actor_lora_type == "canonical":
        from megatron.bridge.peft.canonical_lora import CanonicalLoRA as Transform
    else:
        from megatron.bridge.peft.lora import LoRA as Transform

    peft = Transform(
        target_modules=list(actor_targets(args)),
        dim=args.actor_lora_rank,
        alpha=args.actor_lora_alpha,
        dropout=args.actor_lora_dropout,
    )
    model = peft(model, training=True)
    peft.set_params_to_save(model)
    model._slime_peft = peft
    count = 0
    for name, param in model.named_parameters():
        if param.requires_grad:
            if ".adapter." not in name or not peft.adapter_key_filter(name):
                raise RuntimeError(f"Unexpected trainable parameter after Bridge PEFT: {name}")
            count += param.numel()
    if not count:
        raise RuntimeError("Bridge PEFT matched no trainable adapter weights")
    # Fail before the first optimizer step if the selected model has a different layout.
    from .weights import projection_pairs

    weights = dict(model.named_parameters())
    for layer in range(len(model.decoder.layers)):
        for _, a, b in projection_pairs(args, weights, f"decoder.layers.{layer}"):
            if not a.requires_grad or not b.requires_grad:
                raise RuntimeError("Bridge PEFT projection was unexpectedly frozen")
    logger.info("Megatron Bridge %s: %d trainable parameters", args.actor_lora_type, count)
    return model


@contextmanager
def base_weights_only(models, args):
    """Expose the original modules only while native loaders are reading a base model."""
    if not is_bridge(args):
        from .legacy import base_weights_only as legacy_context

        with legacy_context(models):
            yield models
        return
    swapped = []
    try:
        for model in models:
            for parent in list(model.modules()):
                for name, wrapper in list(parent.named_children()):
                    if not hasattr(wrapper, "to_wrap") or not hasattr(wrapper, "adapter"):
                        continue
                    swapped.append((parent, name, wrapper))
                    setattr(parent, name, wrapper.to_wrap)
                    with torch.no_grad():
                        for key, param in wrapper.adapter.named_parameters():
                            if key.endswith("linear_out.weight"):
                                param.zero_()
        if not swapped:
            raise RuntimeError("No Bridge adapter wrappers found while loading the base")
        yield models
    finally:
        for parent, name, wrapper in swapped:
            setattr(parent, name, wrapper)
