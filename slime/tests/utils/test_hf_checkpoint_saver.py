import json
import multiprocessing
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from slime.backends.megatron_utils.hf_checkpoint_saver import (
    _clear_existing_hf_weights,
    _copy_hf_assets,
    _finalize_local_shards,
    _SafetensorShardWriter,
    _write_pending_chunk,
    save_hf_model_direct_to_path,
)

NUM_GPUS = 0


def test_copy_hf_assets_keeps_quantized_config_and_skips_weights(tmp_path: Path):
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    dst.mkdir()

    config = {"model_type": "tiny", "quantization_config": {"quant_method": "fp8"}}
    (src / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (src / "tokenizer.json").write_text("{}", encoding="utf-8")
    (src / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
    (src / "model-00001-of-00001.safetensors").write_bytes(b"weight")
    (src / "pytorch_model.bin").write_bytes(b"weight")

    _copy_hf_assets(str(src), dst)

    assert json.loads((dst / "config.json").read_text(encoding="utf-8")) == config
    assert (dst / "tokenizer.json").exists()
    assert not (dst / "model.safetensors.index.json").exists()
    assert not (dst / "model-00001-of-00001.safetensors").exists()
    assert not (dst / "pytorch_model.bin").exists()


def test_clear_existing_hf_weights_removes_old_weight_files_only(tmp_path: Path):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model-00001-of-00001.safetensors").write_bytes(b"weight")
    (tmp_path / "pytorch_model.bin").write_bytes(b"weight")

    _clear_existing_hf_weights(tmp_path)

    assert (tmp_path / "config.json").exists()
    assert not (tmp_path / "model.safetensors.index.json").exists()
    assert not (tmp_path / "model-00001-of-00001.safetensors").exists()
    assert not (tmp_path / "pytorch_model.bin").exists()


def test_save_hf_model_direct_to_path_rejects_origin_checkpoint(tmp_path: Path):
    args = SimpleNamespace(hf_checkpoint=str(tmp_path))

    with pytest.raises(ValueError, match="same directory as --hf-checkpoint"):
        save_hf_model_direct_to_path(args, tmp_path, model=None)


def test_safetensor_shard_writer_writes_hf_index(tmp_path: Path):
    writer = _SafetensorShardWriter(tmp_path, enabled=True)
    writer.write([("layers.0.weight", torch.ones(2, 2)), ("layers.0.weight_scale", torch.ones(1))], shard_idx=0)
    writer.write([("layers.1.weight", torch.zeros(2, 2))], shard_idx=1)
    writer.finalize()

    index = json.loads((tmp_path / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert index["metadata"]["total_size"] == 36
    assert index["weight_map"] == {
        "layers.0.weight": "model-00001-of-00002.safetensors",
        "layers.0.weight_scale": "model-00001-of-00002.safetensors",
        "layers.1.weight": "model-00002-of-00002.safetensors",
    }

    shard0 = load_file(tmp_path / "model-00001-of-00002.safetensors")
    shard1 = load_file(tmp_path / "model-00002-of-00002.safetensors")
    assert torch.equal(shard0["layers.0.weight"], torch.ones(2, 2))
    assert torch.equal(shard1["layers.1.weight"], torch.zeros(2, 2))


def test_finalize_shard_files_merges_node_writer_states(tmp_path: Path):
    writer0 = _SafetensorShardWriter(tmp_path, enabled=True)
    writer1 = _SafetensorShardWriter(tmp_path, enabled=True)

    writer0.write([("layers.0.weight", torch.ones(2, 2))], shard_idx=0)
    writer1.write([("layers.1.weight", torch.zeros(2, 2))], shard_idx=1)

    # each rank renames its own files off the shared plan; rank 0 writes the index
    states = [writer0.state(), writer1.state()]
    for rank, state in enumerate(states):
        _finalize_local_shards(tmp_path, state, states, write_index=rank == 0)

    index = json.loads((tmp_path / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert index["metadata"]["total_size"] == 32
    assert index["weight_map"] == {
        "layers.0.weight": "model-00001-of-00002.safetensors",
        "layers.1.weight": "model-00002-of-00002.safetensors",
    }
    assert not (tmp_path / "model-00001.safetensors").exists()
    assert not (tmp_path / "model-00002.safetensors").exists()

    shard0 = load_file(tmp_path / "model-00001-of-00002.safetensors")
    shard1 = load_file(tmp_path / "model-00002-of-00002.safetensors")
    assert torch.equal(shard0["layers.0.weight"], torch.ones(2, 2))
    assert torch.equal(shard1["layers.1.weight"], torch.zeros(2, 2))


def test_pending_chunk_write_flushes_incomplete_node_group(tmp_path: Path):
    num_nodes = 3
    writers = [_SafetensorShardWriter(tmp_path, enabled=True) for _ in range(num_nodes)]
    pending_writes = [None] * num_nodes

    for chunk_idx in range(5):
        node_rank = chunk_idx % num_nodes
        pending_writes[node_rank] = (
            chunk_idx,
            [(f"layers.{chunk_idx}.weight", torch.full((1,), chunk_idx, dtype=torch.float32))],
        )

        if (chunk_idx + 1) % num_nodes == 0:
            for i, writer in enumerate(writers):
                pending_writes[i] = _write_pending_chunk(writer, pending_writes[i])

    for i, writer in enumerate(writers):
        pending_writes[i] = _write_pending_chunk(writer, pending_writes[i])

    states = [writer.state() for writer in writers]
    for rank, state in enumerate(states):
        _finalize_local_shards(tmp_path, state, states, write_index=rank == 0)

    index = json.loads((tmp_path / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert index["weight_map"] == {f"layers.{i}.weight": f"model-{i + 1:05d}-of-00005.safetensors" for i in range(5)}


def _latest_save_setup(tmp_path, monkeypatch):
    from slime.backends.megatron_utils import hf_checkpoint_saver as saver

    origin = tmp_path / "origin"
    origin.mkdir()
    (origin / "config.json").write_text('{"model_type":"tiny"}')
    (origin / "tokenizer.json").write_text('{}')
    writer = _SafetensorShardWriter(origin, enabled=True)
    writer.write([("model.weight", torch.ones(2, 2))], shard_idx=0)
    writer.finalize()
    args = SimpleNamespace(hf_checkpoint=str(origin), save=str(tmp_path / "run/checkpoints"))

    def export(args, path, model):
        path = Path(path)
        _copy_hf_assets(args.hf_checkpoint, path)
        writer = _SafetensorShardWriter(path, enabled=True)
        writer.write([("model.weight", torch.ones(2, 2))], shard_idx=0)
        writer.finalize()

    monkeypatch.setattr(saver, "save_hf_model_to_path", export)
    return saver, args


def test_latest_hf_save_publishes_then_removes_only_previous_version(tmp_path, monkeypatch):
    saver, args = _latest_save_setup(tmp_path, monkeypatch)
    saver.save_latest_hf_model(args, None, iteration=0)
    root = Path(args.save)
    foreign = root / "hf_step_99"
    foreign.mkdir()
    (foreign / "user.txt").write_text("preserve")
    saver.save_latest_hf_model(args, None, iteration=1)
    record = saver.read_latest_hf_checkpoint(root)
    assert record["iteration"] == 1
    assert record["directory"] == "hf_step_1"
    assert not (root / "hf_step_0").exists()
    assert (foreign / "user.txt").read_text() == "preserve"
    assert (root / "hf_step_1/tokenizer.json").exists()
    assert not list(root.glob("iter_*"))
    assert not list(root.glob(".*.pending"))


@pytest.mark.parametrize("failure", ["export", "truncated", "publish"])
def test_latest_hf_failure_preserves_previous_checkpoint(tmp_path, monkeypatch, failure):
    saver, args = _latest_save_setup(tmp_path, monkeypatch)
    saver.save_latest_hf_model(args, None, iteration=0)
    root = Path(args.save)
    previous = (root / "hf_latest.json").read_bytes()
    original = saver.save_hf_model_to_path

    def broken(*a):
        original(*a)
        if failure == "export":
            raise OSError("simulated disk failure")
        shard = next(Path(a[1]).glob("*.safetensors"))
        shard.write_bytes(shard.read_bytes()[:-1])

    if failure == "publish":
        replace = saver.os.replace

        def fail_pointer(src, dst):
            if Path(dst).name == "hf_latest.json":
                raise OSError("simulated pointer failure")
            return replace(src, dst)

        monkeypatch.setattr(saver.os, "replace", fail_pointer)
    else:
        monkeypatch.setattr(saver, "save_hf_model_to_path", broken)
    with pytest.raises((RuntimeError, ValueError, OSError)):
        saver.save_latest_hf_model(args, None, iteration=1)
    assert (root / "hf_latest.json").read_bytes() == previous
    assert saver.read_latest_hf_checkpoint(root)["iteration"] == 0
    assert (root / "hf_step_0").is_dir()


@pytest.mark.parametrize("change", ["escape", "marker", "symlink"])
def test_latest_hf_rejects_unowned_previous_checkpoint(tmp_path, monkeypatch, change):
    saver, args = _latest_save_setup(tmp_path, monkeypatch)
    saver.save_latest_hf_model(args, None, iteration=0)
    root = Path(args.save)
    if change == "escape":
        record = json.loads((root / "hf_latest.json").read_text())
        record["directory"] = "../../origin"
        (root / "hf_latest.json").write_text(json.dumps(record))
    elif change == "marker":
        (root / "hf_step_0/checkpoint_manifest.json").write_text('{}')
    else:
        (root / "hf_step_0").rename(root / "saved-original")
        try:
            (root / "hf_step_0").symlink_to(root / "saved-original", target_is_directory=True)
        except OSError:
            pytest.skip("directory symlinks unavailable")
    with pytest.raises((RuntimeError, ValueError)):
        saver.save_latest_hf_model(args, None, iteration=1)
    assert not (root / "hf_step_1").exists()
    assert (Path(args.hf_checkpoint) / "config.json").exists()


def test_latest_hf_refuses_existing_target_and_nonmonotonic_steps(tmp_path, monkeypatch):
    saver, args = _latest_save_setup(tmp_path, monkeypatch)
    saver.save_latest_hf_model(args, None, iteration=1)
    with pytest.raises((RuntimeError, ValueError)):
        saver.save_latest_hf_model(args, None, iteration=0)
    root = Path(args.save)
    (root / "hf_step_2").mkdir()
    with pytest.raises((RuntimeError, ValueError)):
        saver.save_latest_hf_model(args, None, iteration=2)
    assert saver.read_latest_hf_checkpoint(root)["iteration"] == 1


def test_latest_hf_checks_space_before_writing(tmp_path, monkeypatch):
    saver, args = _latest_save_setup(tmp_path, monkeypatch)
    (Path(args.hf_checkpoint) / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 16}, "weight_map": {"model.weight": "unused"}})
    )
    monkeypatch.setattr(saver.shutil, "disk_usage", lambda _: SimpleNamespace(free=1))
    with pytest.raises((RuntimeError, ValueError), match="space"):
        saver.save_latest_hf_model(args, None, iteration=0)
    assert not (Path(args.save) / "hf_latest.json").exists()


def test_latest_hf_rejects_self_consistent_export_missing_source_tensor(tmp_path, monkeypatch):
    saver, args = _latest_save_setup(tmp_path, monkeypatch)
    saver.save_latest_hf_model(args, None, iteration=0)
    origin = Path(args.hf_checkpoint)
    saver._clear_existing_hf_weights(origin)
    writer = _SafetensorShardWriter(origin, enabled=True)
    writer.write([("model.weight", torch.ones(2, 2)), ("model.extra", torch.ones(1))], shard_idx=0)
    writer.finalize()
    with pytest.raises((RuntimeError, ValueError), match="inventory"):
        saver.save_latest_hf_model(args, None, iteration=1)
    assert saver.read_latest_hf_checkpoint(Path(args.save))["iteration"] == 0


def test_latest_hf_manifest_pins_index_identity(tmp_path, monkeypatch):
    saver, args = _latest_save_setup(tmp_path, monkeypatch)
    saver.save_latest_hf_model(args, None, iteration=0)
    path = Path(args.save) / "hf_step_0/model.safetensors.index.json"
    index = json.loads(path.read_text())
    index["metadata"]["modified"] = True
    path.write_text(json.dumps(index))
    with pytest.raises(ValueError, match="identity"):
        saver.read_latest_hf_checkpoint(Path(args.save))


def _distributed_failed_save_worker(rank, init_method, directory, failure):
    import torch.distributed as dist
    from slime.backends.megatron_utils import hf_checkpoint_saver as saver

    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=2)
    try:
        writer = saver._SafetensorShardWriter(Path(directory), enabled=True)
        if rank == 1 and failure == "write":
            def fail(*args, **kwargs):
                raise OSError("simulated rank1 disk failure")
            writer.write = fail
        if rank == 1 and failure == "finalize":
            def fail(*args, **kwargs):
                raise OSError("simulated rank1 rename failure")
            saver._finalize_local_shards = fail
        try:
            saver._write_pending_chunk(writer, (rank, [(f"layer.{rank}", torch.ones(2))]))
            saver._finalize_distributed_shards(Path(directory), writer.state())
            status = "unexpected-success"
        except RuntimeError:
            status = "error-propagated"
        (Path(directory) / f"rank{rank}.result").write_text(status)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("failure", ["write", "finalize"])
def test_distributed_local_io_error_reaches_both_ranks(tmp_path, failure):
    if not torch.distributed.is_gloo_available():
        pytest.skip("Gloo unavailable")
    directory = tmp_path / "pending"
    directory.mkdir()
    old = tmp_path / "hf_latest.json"
    old.write_text("previous checkpoint")
    ctx = multiprocessing.get_context("spawn")
    processes = [ctx.Process(target=_distributed_failed_save_worker, args=(rank, (tmp_path / "gloo-store").as_uri(), str(directory), failure)) for rank in (0, 1)]
    try:
        for process in processes:
            process.start()
        for process in processes:
            process.join(timeout=45)
        assert not any(process.is_alive() for process in processes), "save rank stuck in collective after local I/O error"
        assert [process.exitcode for process in processes] == [0, 0]
        assert [(directory / f"rank{rank}.result").read_text() for rank in (0, 1)] == ["error-propagated"] * 2
        assert old.read_text() == "previous checkpoint"
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)


@pytest.mark.parametrize("mode", ["full", "weights_only"])
def test_actor_save_dispatch_preserves_full_mode_and_skips_optimizer_for_weights(tmp_path, monkeypatch, mode):
    pytest.importorskip("megatron.training", reason="native actor import requires server training runtime")
    from slime.backends.megatron_utils import actor

    calls = []
    monkeypatch.setattr(actor, "save", lambda *a: calls.append("optimizer"))
    monkeypatch.setattr(actor, "save_hf_model_to_path", lambda *a: calls.append("hf"))
    monkeypatch.setattr(actor, "save_latest_hf_model", lambda *a, **k: calls.append("latest_hf"))
    args = SimpleNamespace(debug_rollout_only=False, offload_train=False, async_save=False, save_hf=str(tmp_path / "hf_{rollout_id}"), checkpoint_save_mode=mode)
    runner = SimpleNamespace(args=args, model=[], optimizer=object(), opt_param_scheduler=object(), role="actor")
    actor.MegatronTrainRayActor.save_model(runner, 2)
    assert calls == (["optimizer", "hf"] if mode == "full" else ["latest_hf"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
