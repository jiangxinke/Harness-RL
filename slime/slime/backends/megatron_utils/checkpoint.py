import logging
import os
import re
from pathlib import Path

from megatron.core.dist_checkpointing import load_common_state_dict

# TODO: may need to copy those 2 functions and do refactoring.
from megatron.training.checkpointing import load_checkpoint as _load_checkpoint_megatron
from megatron.training.checkpointing import save_checkpoint as _native_save
from megatron.training.global_vars import get_args

try:
    from megatron.training.checkpointing import get_load_checkpoint_path_by_args
except ImportError:
    get_load_checkpoint_path_by_args = None

try:
    from megatron.training.checkpointing import get_loaded_iteration, set_loaded_iteration
except ImportError:
    get_loaded_iteration = set_loaded_iteration = None

try:
    # Here we patch out the `validate_non_overlapping_shards_metadata` in both functions
    # because it is really slow for large models with many shards.
    # TODO: find a less hacky way to do this.
    import torch.distributed as dist
    import torch.distributed._shard.sharding_spec as shard_spec
    from torch.distributed._shard.sharded_tensor import ShardedTensor
    from torch.distributed._shard.sharded_tensor.metadata import ShardedTensorMetadata
    from torch.distributed._shard.sharded_tensor.shard import Shard
    from torch.distributed._shard.sharded_tensor.utils import _parse_and_validate_remote_device
    from torch.distributed._shard.sharding_spec.api import EnumerableShardingSpec

    def __post_init__(self):
        pass

    EnumerableShardingSpec.__post_init__ = __post_init__

    @classmethod
    def _init_from_local_shards_and_global_metadata(  # type: ignore[override]
        cls,
        local_shards: list[Shard],
        sharded_tensor_metadata: ShardedTensorMetadata,
        process_group=None,
        init_rrefs=False,
        sharding_spec=None,
    ) -> ShardedTensor:
        """
        Initialize a ShardedTensor with local shards and a global
        ShardedTensorMetadata built on each rank.

        Warning: This API is experimental and subject to change. It does
                 not do cross rank validations, and fully rely on the user
                 for the correctness of sharded_tensor_metadata on each rank
        """
        process_group = cls._normalize_pg(process_group)
        current_rank = dist.get_rank()  # intentional to get global rank

        shards_metadata = sharded_tensor_metadata.shards_metadata

        local_shard_metadatas = []

        # collect local shard metadatas from the global sharded_tensor_metadata
        for shard_metadata in shards_metadata:  # type: ignore[attr-defined]
            rank, local_device = _parse_and_validate_remote_device(process_group, shard_metadata.placement)

            if current_rank == rank:
                local_shard_metadatas.append(shard_metadata)

        shards_metadata = sharded_tensor_metadata.shards_metadata
        tensor_properties = sharded_tensor_metadata.tensor_properties

        if sharding_spec is None:
            spec = shard_spec._infer_sharding_spec_from_shards_metadata(shards_metadata)
        else:
            spec = sharding_spec

        sharded_tensor = ShardedTensor.__new__(
            ShardedTensor,
            spec,
            sharded_tensor_metadata.size,
            dtype=tensor_properties.dtype,
            layout=tensor_properties.layout,
            pin_memory=tensor_properties.pin_memory,
            requires_grad=tensor_properties.requires_grad,
        )

        # done validation, add local_shards
        sharded_tensor._local_shards = local_shards
        sharded_tensor._prepare_init(process_group=process_group, init_rrefs=init_rrefs)

        # run post initialization, i.e. map registration, rpc initialization
        sharded_tensor._post_init()
        return sharded_tensor

    ShardedTensor._init_from_local_shards_and_global_metadata = _init_from_local_shards_and_global_metadata

except ImportError:
    pass

logger = logging.getLogger(__name__)

__all__ = ["save_checkpoint"]


def _validate_publication_state(state):
    keys = ("next_publication_version", "last_completed_publication", "saved_model_version")
    if not isinstance(state, dict) or state.get("schema_version") != 1 or any(key not in state for key in keys):
        raise ValueError("Invalid publication state schema")
    for key in keys:
        if state[key] is not None and (type(state[key]) is not int or state[key] < 1):
            raise ValueError(f"Invalid publication state {key}")
    next_version, last, saved = (state[key] for key in keys)
    if next_version is not None and last is not None and next_version <= last:
        raise ValueError("Publication allocator must follow the last completed publication")
    if saved is not None and (last is None or saved > last):
        raise ValueError("Saved model publication must have completed")
    return {"schema_version": 1, **{key: state[key] for key in keys}}


def _read_publication_state(args, iteration, checkpoint=None):
    if (
        get_load_checkpoint_path_by_args is None
        or args.finetune
        or getattr(args, "ckpt_format", None) != "torch_dist"
        or getattr(args, "non_persistent_ckpt_type", None)
    ):
        logger.warning("Publication state is unknown outside persistent torch_dist checkpoint loading")
        return None
    try:
        checkpoint = Path(get_load_checkpoint_path_by_args(args)) if checkpoint is None else Path(checkpoint)
        if checkpoint.name != f"iter_{iteration:07d}":
            raise ValueError("Selected checkpoint path does not match the loaded model iteration")
        common = load_common_state_dict(str(checkpoint))
        if common.get("iteration") != iteration:
            raise ValueError("Publication state does not match the loaded model checkpoint")
        state = getattr(common.get("args"), "publication_state", None)
        if state is None:
            logger.warning("Checkpoint has no publication state; historical version mapping remains unknown")
            return None
        return _validate_publication_state(state)
    except Exception as error:
        logger.warning("Publication state is unknown: %s", error)
        return None


def save_checkpoint(iteration, model, *rest, **kwargs):
    from slime_plugins.peft.config import is_bridge

    args = get_args()
    if is_bridge(args):
        from slime_plugins.peft.checkpoint import save_compact

        return save_compact(_native_save, args, iteration, model, *rest, **kwargs)
    return _native_save(iteration, model, *rest, **kwargs)


def _lora_load_context(args, models, selected=None):
    from slime_plugins.peft.checkpoint import load_models
    from slime_plugins.peft.provider import base_weights_only

    if not _is_megatron_checkpoint(args.load):
        return base_weights_only(models, args)
    if get_load_checkpoint_path_by_args is None:
        raise RuntimeError("This Megatron version cannot resolve LoRA checkpoints")
    if selected is None:
        selected = get_load_checkpoint_path_by_args(args)
    saved = load_common_state_dict(str(selected)).get("args")

    def load_base(path):
        original = args.load, args.finetune, args.ckpt_step
        try:
            args.load, args.finetune, args.ckpt_step = path, True, getattr(args, "ref_ckpt_step", None)
            load_checkpoint(models, None, None, {}, False)
        finally:
            args.load, args.finetune, args.ckpt_step = original

    return load_models(args, models, saved, load_base)


def load_checkpoint(
    ddp_model, optimizer, opt_param_scheduler, checkpointing_context, skip_load_to_model_and_opt, *, expected_iteration=None
):
    from contextlib import nullcontext

    # ref: how megatron `load_checkpoint` gets directory
    args = get_args()
    load_path = args.load

    assert Path(load_path).exists() and _is_dir_nonempty(
        load_path
    ), f"{args.load=} does not exist or is an empty directory. Did you specify the wrong folder?"

    native_checkpoint = _is_megatron_checkpoint(load_path)
    selected_checkpoint = None
    if expected_iteration is not None:
        if not native_checkpoint or args.finetune or skip_load_to_model_and_opt:
            raise ValueError("Managed resume requires native checkpoint loading without finetuning or skipping model state")
        if get_loaded_iteration is None or set_loaded_iteration is None or get_load_checkpoint_path_by_args is None:
            raise ValueError("Managed resume cannot verify the native loaded checkpoint iteration")
        selected_checkpoint = Path(get_load_checkpoint_path_by_args(args))
        if selected_checkpoint.name != f"iter_{expected_iteration:07d}":
            raise ValueError(f"Managed resume expected checkpoint iteration {expected_iteration}, got {selected_checkpoint.name}")

    restore_publication = (
        getattr(ddp_model[0], "role", None) == "actor" and not args.finetune and not skip_load_to_model_and_opt
    )
    if restore_publication:
        args._restored_publication_state = None

    context = (
        _lora_load_context(args, ddp_model, selected_checkpoint)
        if getattr(args, "actor_lora_rank", 0)
        else nullcontext(ddp_model)
    )
    with context as load_models:
        if not native_checkpoint:
            return _load_checkpoint_hf(
                ddp_model=load_models,
                optimizer=optimizer,
                args=args,
                load_path=load_path,
            )
        if expected_iteration is not None:
            # LoRA can load the frozen base first. A missing actor checkpoint
            # must not reuse that iteration marker, even for iteration zero.
            set_loaded_iteration(None)
        result = _load_checkpoint_megatron(
            ddp_model=load_models,
            optimizer=optimizer,
            opt_param_scheduler=opt_param_scheduler,
            checkpointing_context=checkpointing_context,
            skip_load_to_model_and_opt=skip_load_to_model_and_opt,
        )
        if expected_iteration is not None:
            loaded_iteration = get_loaded_iteration()
            if (
                args.finetune
                or loaded_iteration != expected_iteration
                or result[0] != expected_iteration
                or Path(get_load_checkpoint_path_by_args(args)) != selected_checkpoint
            ):
                raise ValueError(
                    f"Managed resume checkpoint identity was not preserved: expected iteration {expected_iteration}, "
                    f"native selected {loaded_iteration} and returned {result[0]}, or load mode/path changed"
                )
        if restore_publication:
            args._restored_publication_state = _read_publication_state(args, result[0], selected_checkpoint)
        return result


def _is_megatron_checkpoint(path: str | Path) -> bool:
    return (Path(path) / "latest_checkpointed_iteration.txt").is_file() or bool(
        re.fullmatch(r"iter_\d{7}", Path(path).name)
    )


def _load_checkpoint_hf(ddp_model, optimizer, args, load_path: str):
    logger.info(f"Load checkpoint from HuggingFace model into Megatron (path={load_path})")
    from slime.backends.megatron_utils.hf_to_megatron import load_hf_weights

    load_hf_weights(args, ddp_model, load_path)

    # Copied from Megatron-core :: load_checkpoint (with simplifications)
    if (args.fp16 or args.bf16) and optimizer is not None:
        assert not args.load_main_params_from_ckpt
        optimizer.reload_model_params()

    # We can see `successfully loaded checkpoint from ... [ t 1/2, p 1/1 ] at iteration 0`
    # when loading Megatron, thus it is 0
    iteration = 0
    num_floating_point_operations_so_far = 0
    return iteration, num_floating_point_operations_so_far


def _is_dir_nonempty(path):
    with os.scandir(path) as it:
        return any(it)
