import hashlib
import json
import logging
import math
import os
import shutil
import struct
from pathlib import Path
from typing import Any

import torch

logger = logging.getLogger(__name__)

_HF_WEIGHT_FILE_NAMES = {
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
    "tf_model.h5",
    "flax_model.msgpack",
}
_HF_WEIGHT_FILE_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".msgpack")


def validate_hf_checkpoint(path: str | Path) -> int:
    """Validate HF assets, shard headers and index without loading model tensors."""
    from safetensors import safe_open

    path = Path(path)
    for name in ("config.json", "model.safetensors.index.json"):
        if (path / name).is_symlink():
            raise ValueError(f"HF checkpoint asset must not be a symlink: {name}")
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("HF checkpoint config must be an object")
    tokenizer_assets = ("tokenizer.json", "tokenizer.model", "spiece.model", "vocab.json")
    if not any((path / name).is_file() and not (path / name).is_symlink() for name in tokenizer_assets):
        raise ValueError("HF checkpoint has no tokenizer assets")
    index = json.loads((path / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map or not all(isinstance(k, str) and k for k in weight_map):
        raise ValueError("HF checkpoint weight_map must be nonempty")
    total = 0
    for name in set(weight_map.values()):
        if not isinstance(name, str) or "/" in name or "\\" in name or not name.endswith(".safetensors"):
            raise ValueError("HF checkpoint shard must be a local safetensors filename")
        shard = path / name
        if shard.is_symlink():
            raise ValueError("HF checkpoint shard must not be a symlink")
        with safe_open(shard, framework="pt", device="cpu") as tensors:
            if set(tensors.keys()) != {key for key, value in weight_map.items() if value == name}:
                raise ValueError("HF checkpoint shard keys do not match index")
        with shard.open("rb") as handle:
            header_length = struct.unpack("<Q", handle.read(8))[0]
            header = json.loads(handle.read(header_length))
        total += sum(value["data_offsets"][1] - value["data_offsets"][0] for key, value in header.items() if key != "__metadata__")
    if total <= 0 or index.get("metadata", {}).get("total_size") != total:
        raise ValueError("HF checkpoint tensor byte count does not match index")
    return total


def read_latest_hf_checkpoint(root: str | Path) -> dict[str, Any]:
    """Read an owned committed version; never follow a supplied deletion path."""
    root = Path(root)
    if root.is_symlink() or (root / "hf_latest.json").is_symlink():
        raise ValueError("HF checkpoint root/manifest must not be a symlink")
    root = root.resolve()
    record = json.loads((root / "hf_latest.json").read_text(encoding="utf-8"))
    step = record.get("iteration")
    if type(step) is not int or step < 0 or record.get("directory") != f"hf_step_{step}":
        raise ValueError("invalid latest HF checkpoint step/directory")
    if record.get("protocol") != "slime-hf-weights-v1" or record.get("save_root") != str(root):
        raise ValueError("latest HF checkpoint is not owned by this run")
    directory = root / record["directory"]
    marker = directory / "checkpoint_manifest.json"
    if directory.is_symlink() or marker.is_symlink() or directory.resolve().parent != root:
        raise ValueError("HF checkpoint version must be a direct, non-symlink child")
    if json.loads(marker.read_text(encoding="utf-8")) != record:
        raise ValueError("HF checkpoint ownership marker does not match latest manifest")
    total = validate_hf_checkpoint(directory)
    index_hash = hashlib.sha256((directory / "model.safetensors.index.json").read_bytes()).hexdigest()
    if record.get("weight_bytes") != total or record.get("index_sha256") != index_hash:
        raise ValueError("HF checkpoint index identity does not match committed manifest")
    return record


def save_latest_hf_model(args, model, *, iteration: int) -> None:
    """Stage and validate a new HF version before replacing the latest pointer.

    Only the previous committed, owned directory may be removed. Failed staging
    directories and unreferenced versions are retained; no wildcard cleanup.
    All model ranks participate in conversion; rank zero publishes and cleans.
    """
    root = Path(args.save)
    final = root / f"hf_step_{iteration}"
    pending = root / f".hf_step_{iteration}.pending"
    previous = None
    error = None
    if _is_global_rank_zero():
        try:
            if type(iteration) is not int or iteration < 0 or root.is_symlink():
                raise ValueError("invalid HF checkpoint step/root")
            root = root.resolve()
            source = Path(args.hf_checkpoint).resolve()
            if root.is_relative_to(source) or source.is_relative_to(root):
                raise ValueError("HF checkpoint save root must not overlap original weights")
            root.mkdir(parents=True, exist_ok=True)
            if (root / "hf_latest.json").exists() or (root / "hf_latest.json").is_symlink():
                previous = read_latest_hf_checkpoint(root)
                if previous["iteration"] >= iteration:
                    raise ValueError("HF checkpoint steps must increase")
            for path in (final, pending, root / "hf_latest.json.tmp"):
                if path.exists() or path.is_symlink():
                    raise ValueError(f"refusing to overwrite existing HF save path: {path}")
            index = source / "model.safetensors.index.json"
            weights = int(json.loads(index.read_text(encoding="utf-8"))["metadata"]["total_size"]) if index.exists() else sum(p.stat().st_size for p in source.glob("*.safetensors"))
            headroom = max(1024 ** 3, weights // 20)
            if weights > 0 and shutil.disk_usage(root).free < weights + headroom:
                raise ValueError("insufficient space for a new HF checkpoint plus headroom; previous version retained")
            pending.mkdir()
        except Exception as exc:
            error = repr(exc)
    _raise_if_rank_zero_failed("prepare latest HF save", error)
    save_hf_model_to_path(args, pending, model)
    error = None
    if _is_global_rank_zero():
        try:
            total = validate_hf_checkpoint(pending)
            index_bytes = (pending / "model.safetensors.index.json").read_bytes()
            source_index = Path(args.hf_checkpoint) / "model.safetensors.index.json"
            if source_index.exists():
                expected = json.loads(source_index.read_text(encoding="utf-8"))["weight_map"]
            else:
                from safetensors import safe_open

                expected = {}
                for shard in Path(args.hf_checkpoint).glob("*.safetensors"):
                    with safe_open(shard, framework="pt", device="cpu") as tensors:
                        expected.update((key, shard.name) for key in tensors.keys())
            if not expected or set(expected) != set(json.loads(index_bytes)["weight_map"]):
                raise ValueError("HF checkpoint tensor inventory does not match source model")
            record = {"protocol": "slime-hf-weights-v1", "save_root": str(root), "iteration": iteration, "directory": final.name, "weight_bytes": total, "index_sha256": hashlib.sha256(index_bytes).hexdigest()}
            body = json.dumps(record, indent=2) + "\n"
            (pending / "checkpoint_manifest.json").write_text(body, encoding="utf-8")
            os.replace(pending, final)
            with (root / "hf_latest.json.tmp").open("x", encoding="utf-8") as handle:
                handle.write(body)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(root / "hf_latest.json.tmp", root / "hf_latest.json")
            if previous is not None:
                old = root / previous["directory"]
                # Recheck ownership and confinement immediately before removal.
                marker = old / "checkpoint_manifest.json"
                if old.is_symlink() or marker.is_symlink() or old.resolve().parent != root or json.loads(marker.read_text(encoding="utf-8")) != previous:
                    raise ValueError("previous HF checkpoint ownership changed; refusing cleanup")
                shutil.rmtree(old)
            logger.info("Published latest HF checkpoint at step %s: %s", iteration, final)
        except Exception as exc:
            error = repr(exc)
    _raise_if_rank_zero_failed("publish latest HF checkpoint", error)


def save_hf_model_to_path(
    args,
    output_dir: str | Path,
    model,
    *,
    model_name: str | None = None,
    quantization_config: dict[str, Any] | None = None,
    progress_desc: str = "Save HF checkpoint",
) -> None:
    """Save a Megatron model as an HF checkpoint at a concrete directory."""
    save_hf_model_direct_to_path(
        args,
        output_dir,
        model,
        model_name=model_name,
        quantization_config=quantization_config,
        progress_desc=progress_desc,
    )


def save_hf_model_direct_to_path(
    args,
    output_dir: str | Path,
    model,
    *,
    model_name: str | None = None,
    quantization_config: dict[str, Any] | None = None,
    progress_desc: str = "Save HF checkpoint",
) -> None:
    """Save a Megatron model as an HF safetensors checkpoint."""
    path = Path(output_dir)
    hf_checkpoint = Path(args.hf_checkpoint).resolve()
    save_path = path.resolve()
    if hf_checkpoint == save_path:
        raise ValueError("HF save output path must not point to the same directory as --hf-checkpoint")
    if not hf_checkpoint.is_dir():
        raise ValueError(
            f"--hf-checkpoint must be a local directory when saving raw HuggingFace weights: {args.hf_checkpoint}"
        )

    import torch.distributed as dist
    from transformers import AutoConfig

    from .update_weight.common import named_params_and_buffers
    from .update_weight.hf_weight_iterator_direct import HfWeightIteratorDirect

    is_save_rank = _is_global_rank_zero()

    setup_error = None
    if is_save_rank:
        try:
            logger.info("Saving model in HuggingFace format to %s", path)
            path.mkdir(parents=True, exist_ok=True)
            _clear_existing_hf_weights(path)
            _copy_hf_assets(args.hf_checkpoint, path)
        except Exception as e:
            setup_error = repr(e)

    _raise_if_rank_zero_failed("prepare raw HuggingFace save directory", setup_error)

    metadata_error = None
    payload: list[Any] = [None]
    if model_name is not None:
        payload = [(model_name, quantization_config)]
    else:
        if is_save_rank:
            try:
                hf_config = AutoConfig.from_pretrained(args.hf_checkpoint, trust_remote_code=True)
                payload = [
                    (
                        type(hf_config).__name__.lower() if args.model_name is None else args.model_name,
                        getattr(hf_config, "quantization_config", None),
                    )
                ]
            except Exception as e:
                metadata_error = repr(e)
        _raise_if_rank_zero_failed("load HuggingFace conversion metadata", metadata_error)

    if dist.is_available() and dist.is_initialized():
        dist.broadcast_object_list(payload, src=0)
    model_name, quantization_config = payload[0]

    hf_weight_iterator = HfWeightIteratorDirect(
        args=args,
        model=model,
        model_name=model_name,
        quantization_config=quantization_config,
    )
    megatron_local_weights = dict(named_params_and_buffers(args, model, convert_to_global_name=True))
    num_save_nodes, save_node_rank, is_writer_rank, writer_ranks = _get_node_save_layout(args)
    if is_save_rank:
        logger.info(
            "Raw HuggingFace save will write shards from %d node writer rank(s): %s",
            num_save_nodes,
            writer_ranks,
        )

    writer = _SafetensorShardWriter(path, enabled=is_writer_rank)
    pending_write = None

    for chunk_idx, hf_named_tensors in enumerate(
        hf_weight_iterator.get_hf_weight_chunks(
            megatron_local_weights,
            progress_desc=progress_desc,
            # Megatron-to-HF conversion is stateful for some parameters.  For
            # example, q_a_proj and kv_a_proj can land in adjacent chunks but
            # must be emitted together for SGLang compatibility.  Every node
            # writer therefore has to observe every chunk so that pairs can
            # cross chunk boundaries.  Writers still only persist their
            # modulo-assigned shards below; non-writer ranks skip conversion.
            should_convert_chunk=lambda _idx: is_writer_rank,
        )
    ):
        if is_writer_rank and chunk_idx % num_save_nodes == save_node_rank:
            pending_write = (chunk_idx, hf_named_tensors)
            hf_named_tensors = None
        else:
            del hf_named_tensors

        if (chunk_idx + 1) % num_save_nodes == 0:
            pending_write = _write_pending_chunk(writer, pending_write)

    pending_write = _write_pending_chunk(writer, pending_write)
    _finalize_distributed_shards(path, writer.state())

    if is_save_rank:
        logger.info("Successfully saved HuggingFace model to %s", path)


class _SafetensorShardWriter:
    def __init__(self, path: Path, *, enabled: bool) -> None:
        self.path = path
        self.enabled = enabled
        self.total_size = 0
        self.weight_map: dict[str, str] = {}
        self.shard_files: list[str] = []

    def write(self, named_tensors, shard_idx: int) -> None:
        if not self.enabled:
            return
        assert shard_idx is not None, "shard_idx must be set when writing HF shards"

        from safetensors.torch import save_file

        state_dict = {}
        total_size = 0
        for name, tensor in named_tensors:
            if name in self.weight_map or name in state_dict:
                raise ValueError(f"Duplicate HF tensor while saving: {name}")
            total_size += tensor.numel() * tensor.element_size()
            state_dict[name] = _tensor_for_safetensors(tensor)

        if not state_dict:
            return

        filename = self._next_filename(shard_idx)
        if (self.path / filename).exists():
            raise ValueError(f"Duplicate HF shard file while saving: {filename}")

        save_file(state_dict, self.path / filename, metadata={"format": "pt"})
        self.shard_files.append(filename)
        self.total_size += total_size
        for name in state_dict:
            self.weight_map[name] = filename

    def state(self) -> dict[str, Any]:
        if not self.enabled:
            return {"total_size": 0, "weight_map": {}, "shard_files": []}
        return {
            "total_size": self.total_size,
            "weight_map": dict(self.weight_map),
            "shard_files": list(self.shard_files),
        }

    def finalize(self) -> None:
        if not self.enabled:
            return
        if not self.shard_files:
            raise ValueError("No HF tensors were produced while saving")

        total_files = len(self.shard_files)
        rename_map = {}
        for idx, old_name in enumerate(self.shard_files, start=1):
            new_name = f"model-{idx:05d}-of-{total_files:05d}.safetensors"
            os.replace(self.path / old_name, self.path / new_name)
            rename_map[old_name] = new_name

        final_weight_map = {name: rename_map[filename] for name, filename in self.weight_map.items()}
        index_data = {"metadata": {"total_size": self.total_size}, "weight_map": final_weight_map}
        with open(self.path / "model.safetensors.index.json", "w", encoding="utf-8") as f:
            json.dump(index_data, f, indent=2)

    def _next_filename(self, shard_idx: int) -> str:
        assert shard_idx is not None, "shard_idx must be set when naming HF shards"
        return f"model-{shard_idx + 1:05d}.safetensors"


def _write_pending_chunk(
    writer: _SafetensorShardWriter, pending_write: tuple[int, Any] | None
) -> tuple[int, Any] | None:
    error = None
    try:
        if pending_write is not None:
            shard_idx, named_tensors = pending_write
            writer.write(named_tensors, shard_idx=shard_idx)
            if torch.cuda.is_available():
                torch.cuda.ipc_collect()
                torch.cuda.empty_cache()
    except Exception as exc:
        error = repr(exc)
    _raise_if_any_rank_failed("write HF shard", error)

    return None


def _finalize_distributed_shards(path: Path, local_state: dict[str, Any]) -> None:
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        states = [None] * dist.get_world_size()
        dist.all_gather_object(states, local_state)
    else:
        states = [local_state]

    error = None
    try:
        _finalize_local_shards(path, local_state, states, write_index=_is_global_rank_zero())
    except Exception as exc:
        error = repr(exc)
    _raise_if_any_rank_failed("finalize HF shards", error)

    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def _finalize_local_shards(
    path: Path,
    local_state: dict[str, Any],
    shard_states: list[dict[str, Any] | None],
    *,
    write_index: bool,
) -> None:
    """Rename this rank's shard files per the global plan; optionally write the index.

    The plan is deterministic from the gathered states, so each rank renames only
    its own files: on a non-POSIX shared filesystem another rank's unpublished
    writes are not visible, let alone renamable.
    """
    rename_map, index_data = _plan_shard_finalization(shard_states)
    for old_name in local_state.get("shard_files", []):
        os.replace(path / old_name, path / rename_map[old_name])
    if write_index:
        with open(path / "model.safetensors.index.json", "w", encoding="utf-8") as f:
            json.dump(index_data, f, indent=2)


def _plan_shard_finalization(
    shard_states: list[dict[str, Any] | None],
) -> tuple[dict[str, str], dict[str, Any]]:
    """Compute the shard rename map and index from every rank's gathered state."""
    shard_files = []
    total_size = 0
    raw_weight_map = {}

    for state in shard_states:
        if not state:
            continue

        total_size += state.get("total_size", 0)
        for filename in state.get("shard_files", []):
            if filename in shard_files:
                raise ValueError(f"Duplicate HF shard file while finalizing: {filename}")
            shard_files.append(filename)

        for name, filename in state.get("weight_map", {}).items():
            if name in raw_weight_map:
                raise ValueError(f"Duplicate HF tensor while finalizing: {name}")
            raw_weight_map[name] = filename

    if not shard_files:
        raise ValueError("No HF tensors were produced while saving")

    shard_files = sorted(shard_files, key=_shard_filename_sort_key)
    total_files = len(shard_files)
    rename_map = {}
    for idx, old_name in enumerate(shard_files, start=1):
        rename_map[old_name] = f"model-{idx:05d}-of-{total_files:05d}.safetensors"

    final_weight_map = {}
    for name, filename in raw_weight_map.items():
        if filename not in rename_map:
            raise ValueError(f"HF tensor {name} points to missing shard file {filename}")
        final_weight_map[name] = rename_map[filename]

    index_data = {"metadata": {"total_size": total_size}, "weight_map": final_weight_map}
    return rename_map, index_data


def _shard_filename_sort_key(filename: str) -> tuple[float, str]:
    prefix = "model-"
    suffix = ".safetensors"
    if filename.startswith(prefix) and filename.endswith(suffix):
        middle = filename[len(prefix) : -len(suffix)]
        if middle.isdigit():
            return int(middle), filename
    return math.inf, filename


def _tensor_for_safetensors(tensor: torch.Tensor) -> torch.Tensor:
    tensor = tensor.detach()
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    if tensor.device.type != "cpu":
        tensor = tensor.cpu()
    return tensor


def _clear_existing_hf_weights(path: Path) -> None:
    for item in path.iterdir():
        if item.is_file() and _is_hf_weight_file(item):
            item.unlink()


def _copy_hf_assets(origin_hf_dir: str, output_dir: Path) -> None:
    origin = Path(origin_hf_dir)
    if not origin.is_dir():
        raise ValueError(f"--hf-checkpoint must be a local directory when using raw --save-hf: {origin_hf_dir}")

    for item in origin.iterdir():
        if item.is_file():
            if _is_hf_weight_file(item):
                continue
            shutil.copy2(item, output_dir / item.name)


def _is_hf_weight_file(path: Path) -> bool:
    name = path.name
    return name in _HF_WEIGHT_FILE_NAMES or name.endswith(_HF_WEIGHT_FILE_SUFFIXES)


def _is_global_rank_zero() -> bool:
    import torch.distributed as dist

    return not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0


def _get_node_save_layout(args) -> tuple[int, int, bool, list[int]]:
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()):
        return 1, 0, True, [0]

    world_size = dist.get_world_size()
    rank = dist.get_rank()
    gpus_per_node = int(getattr(args, "actor_num_gpus_per_node", None) or getattr(args, "num_gpus_per_node", 1) or 1)
    gpus_per_node = max(1, gpus_per_node)
    inferred_nodes = max(1, math.ceil(world_size / gpus_per_node))
    configured_nodes = int(getattr(args, "actor_num_nodes", None) or inferred_nodes)
    num_nodes = max(1, min(configured_nodes, inferred_nodes))
    writer_ranks = [node * gpus_per_node for node in range(num_nodes) if node * gpus_per_node < world_size]
    node_rank = min(rank // gpus_per_node, num_nodes - 1)
    return len(writer_ranks), node_rank, rank in writer_ranks, writer_ranks


def _raise_if_any_rank_failed(context: str, error: str | None) -> None:
    import torch.distributed as dist

    errors = [error]
    if dist.is_available() and dist.is_initialized():
        errors = [None] * dist.get_world_size()
        dist.all_gather_object(errors, error)
    if any(item is not None for item in errors):
        raise RuntimeError(f"Failed to {context}: {errors}")


def _raise_if_rank_zero_failed(context: str, error: str | None) -> None:
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        payload = [error]
        dist.broadcast_object_list(payload, src=0)
        error = payload[0]

    if error is not None:
        raise RuntimeError(f"Failed to {context}: {error}")
