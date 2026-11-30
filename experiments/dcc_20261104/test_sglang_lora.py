"""Exercise upstream LoRA methods and fail-closed installation backports on CPU."""

import ast
import importlib.util
import re
from contextlib import nullcontext
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace

import pytest
import torch

SPEC = importlib.util.spec_from_file_location("lora_patch", Path(__file__).with_name("patch_sglang_lora.py"))
patch = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(patch)

# Original 0.5.5.post3 initializer, kept executable without importing SGLang or
# creating a CUDA context. Installed-source cases below exercise the same method
# from the actual serving environment rather than relying only on this fixture.
GRAPH_SOURCE = dedent('''\
class TritonLoRABackend:
    def init_cuda_graph_batch_info(
        self,
        max_bs_in_cuda_graph: int,
        num_tokens_per_bs: int,
    ):
        with torch.device("cuda"):
            self.cuda_graph_batch_info = LoRABatchInfo(
                bs=max_bs_in_cuda_graph,
                use_cuda_graph=True,
                num_segments=None,
                seg_lens=torch.full(
                    (max_bs_in_cuda_graph,), num_tokens_per_bs, dtype=torch.int32
                ),
                seg_indptr=torch.empty(max_bs_in_cuda_graph + 1, dtype=torch.int32),
                max_len=num_tokens_per_bs,
                weight_indices=torch.zeros(max_bs_in_cuda_graph, dtype=torch.int32),
                lora_ranks=torch.zeros(self.max_loras_per_batch, dtype=torch.int32),
                scalings=torch.zeros(self.max_loras_per_batch, dtype=torch.float),
                permutation=None,
            )

            # Initialize seg_indptr for CUDA graph as they remain constant
            # across batches.
            torch.cumsum(
                self.cuda_graph_batch_info.seg_lens[:max_bs_in_cuda_graph],
                dim=0,
                out=self.cuda_graph_batch_info.seg_indptr[1 : max_bs_in_cuda_graph + 1],
            )
''')


@pytest.fixture
def upstream_sources():
    """Minimal complete methods retaining the real upstream replacement anchors."""
    return {
        "triton_backend.py": GRAPH_SOURCE,
        "mem_pool.py": dedent('''\
from sglang.srt.lora.utils import (
    get_hidden_dim,
)

class LoRAMemoryPool:
    def get_lora_B_shape(
        self, module_name, base_model, max_lora_dim, layer_idx,
    ):
        _, output_dim = get_hidden_dim(
            module_name, self.base_hf_config, base_model, layer_idx
        )
        if self.tp_size > 1 and module_name not in ROW_PARALLELISM_LINEAR_LORA_NAMES:
            output_dim = divide(output_dim, self.tp_size)
        return (self.max_loras_per_batch, output_dim, max_lora_dim)
'''),
        "layers.py": dedent('''\
class QKVParallelLinearWithLoRA:
    def slice_lora_b_weights(self, B, tp_rank):
        base_layer = self.base_layer
        q_proj_shard_size = base_layer.q_proj_shard_size
        kv_proj_shard_size = base_layer.kv_proj_shard_size
        num_kv_head_replicas = base_layer.num_kv_head_replicas
        q_start_idx = q_proj_shard_size * tp_rank
        q_end_idx = q_start_idx + q_proj_shard_size
        kv_shard_id = tp_rank // num_kv_head_replicas
        kv_start_idx = kv_proj_shard_size * kv_shard_id
        kv_end_idx = kv_start_idx + kv_proj_shard_size
        q_size, k_size, _ = base_layer.output_sizes
        B_q_shard = B[q_start_idx:q_end_idx, :]
        B_k_shard = B[q_size + kv_start_idx : q_size + kv_end_idx, :]
        B_v_shard = B[q_size + k_size + kv_start_idx : q_size + k_size + kv_end_idx, :]
        return torch.concat((B_q_shard, B_k_shard, B_v_shard), dim=0)
'''),
    }


def write_installation(tmp_path, sources, versions=("0.5.5.post3",)):
    for i, version in enumerate(versions):
        metadata = tmp_path / f"sglang-{version}-{i}.dist-info/METADATA"
        metadata.parent.mkdir(parents=True)
        metadata.write_text(f"Metadata-Version: 2.1\nName: sglang\nVersion: {version}\n")
    root = tmp_path / "sglang/srt/lora"
    for name, source in sources.items():
        path = root / patch.SOURCE_FILES[name]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
    return root


def snapshot(root):
    return {str(p.relative_to(root)): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in root.rglob("*") if p.is_file()}


def extract_method(source, cls, method, namespace):
    tree = ast.parse(source)
    node = next(n for c in tree.body if isinstance(c, ast.ClassDef) and c.name == cls
                for n in c.body if isinstance(n, ast.FunctionDef) and n.name == method)
    code = ast.Module(body=[node], type_ignores=[])
    exec(compile(code, "installed-sglang-method", "exec"), namespace)  # noqa: S102 -- exercise installed dependency methods without GPU initialization.
    return namespace[method]


@pytest.mark.parametrize("tp", [1, 2, 4, 8, 16])
def test_replicated_kv_matches_every_original_peft_row(tp):
    site = Path(__import__("os").environ.get("SGLANG_SITE_PACKAGES", ""))
    root = site / "sglang/srt/lora"
    if not (root / "layers.py").is_file():
        pytest.skip("set SGLANG_SITE_PACKAGES to the actual serving environment")
    layers = patch.patch_source("layers.py", (root / "layers.py").read_text())
    pool = patch.patch_source("mem_pool.py", (root / "mem_pool.py").read_text())
    namespace = {"torch": torch, "Tuple": tuple,
                 "get_layer_id": lambda name: int(re.search(r"layers\.(\d+)\.", name)[1])}
    shape = extract_method(pool, "LoRAMemoryPool", "get_lora_B_shape", namespace)
    sliced = extract_method(layers, "QKVParallelLinearWithLoRA", "slice_lora_b_weights", namespace)
    q, kv, rank = 4096, 512, 16
    replicas = max(1, tp // 4)
    base = SimpleNamespace(q_proj_shard_size=q // tp, kv_proj_shard_size=max(128, kv // tp),
                           num_kv_head_replicas=replicas,
                           output_sizes=[q, max(128, kv // tp) * tp, max(128, kv // tp) * tp])
    model = SimpleNamespace(named_modules=lambda: [("model.layers.0.self_attn.qkv_proj", SimpleNamespace(base_layer=base))])
    owner = SimpleNamespace(max_loras_per_batch=4)
    weights = torch.arange((q + 2 * kv) * rank).reshape(q + 2 * kv, rank)
    for tp_rank in range(tp):
        actual = sliced(SimpleNamespace(base_layer=base), weights, tp_rank)
        start = (tp_rank // replicas) * base.kv_proj_shard_size
        expected = torch.cat([weights[tp_rank * (q // tp):(tp_rank + 1) * (q // tp)],
                              weights[q + start:q + start + base.kv_proj_shard_size],
                              weights[q + kv + start:q + kv + start + base.kv_proj_shard_size]])
        assert torch.equal(actual, expected)
        assert shape(owner, "qkv_proj", model, rank, 0) == (4, len(expected), rank)
    assert patch.patch_source("layers.py", layers) == layers
    assert patch.patch_source("mem_pool.py", pool) == pool


def test_patch_refuses_an_unknown_dependency_source():
    with pytest.raises(ValueError):
        patch.patch_source("layers.py", "unknown version")


@pytest.mark.parametrize("installed", [False, True], ids=["upstream-fixture", "installed-source"])
@pytest.mark.parametrize("batch_size,tokens_per_request", [(1, 1), (4, 1), (32, 1), (4, 3)])
def test_cuda_graph_initializes_every_segment_pointer(installed, batch_size, tokens_per_request):
    source = GRAPH_SOURCE
    if installed:
        site = Path(__import__("os").environ.get("SGLANG_SITE_PACKAGES", ""))
        path = site / "sglang/srt/lora/backend/triton_backend.py"
        if not path.is_file():
            pytest.skip("set SGLANG_SITE_PACKAGES to the actual serving environment")
        source = path.read_text()
    def poisoned_empty(shape, **kwargs):
        return torch.full((shape,) if isinstance(shape, int) else shape, -1234567, **kwargs)

    cpu_torch = SimpleNamespace(
        device=lambda _: nullcontext(), int32=torch.int32, float=torch.float,
        full=torch.full, zeros=torch.zeros, empty=poisoned_empty, cumsum=torch.cumsum,
    )
    fixed = patch.patch_source("triton_backend.py", source)
    method = extract_method(fixed, "TritonLoRABackend", "init_cuda_graph_batch_info",
                            {"torch": cpu_torch, "LoRABatchInfo": lambda **kw: SimpleNamespace(**kw)})
    owner = SimpleNamespace(max_loras_per_batch=4)
    method(owner, batch_size, tokens_per_request)
    info = owner.cuda_graph_batch_info
    expected = torch.arange(batch_size + 1, dtype=torch.int32) * tokens_per_request
    assert torch.equal(info.seg_indptr, expected)
    assert torch.equal(info.seg_lens, expected[1:] - expected[:-1])
    assert torch.count_nonzero(info.weight_indices) == 0
    assert torch.count_nonzero(info.lora_ranks) == 0
    assert torch.count_nonzero(info.scalings) == 0
    assert patch.patch_source("triton_backend.py", fixed) == fixed
    if not installed:
        original_method = extract_method(source, "TritonLoRABackend", "init_cuda_graph_batch_info",
                                         {"torch": cpu_torch, "LoRABatchInfo": lambda **kw: SimpleNamespace(**kw)})
        original_method(owner, batch_size, tokens_per_request)
        assert owner.cuda_graph_batch_info.seg_indptr[0] == -1234567


def test_installation_preserves_backups_and_removes_nested_bytecode(tmp_path, upstream_sources, capsys):
    root = write_installation(tmp_path, upstream_sources)
    for relative in patch.SOURCE_FILES.values():
        path = root / relative
        cache = path.parent / "__pycache__"
        cache.mkdir(exist_ok=True)
        (cache / f"{path.stem}.cpython-312.pyc").write_bytes(b"stale")
        (cache / "unrelated.cpython-312.pyc").write_bytes(b"keep")
    patch.patch_installation(tmp_path)
    assert capsys.readouterr().out.count("patched ") == 3
    for name, original in upstream_sources.items():
        path = root / patch.SOURCE_FILES[name]
        suffix = ".py.before-dcc-graph-fix" if name == "triton_backend.py" else ".py.before-dcc-kv-fix"
        assert path.with_suffix(suffix).read_text() == original
        assert not list((path.parent / "__pycache__").glob(path.stem + ".*.pyc"))
        assert (path.parent / "__pycache__/unrelated.cpython-312.pyc").read_bytes() == b"keep"
    after_first = snapshot(tmp_path)
    patch.patch_installation(tmp_path)
    assert capsys.readouterr().out == ""
    assert snapshot(tmp_path) == after_first


def test_installation_upgrades_the_existing_kv_backport(tmp_path, upstream_sources, capsys):
    sources = dict(upstream_sources)
    for name in ("mem_pool.py", "layers.py"):
        sources[name] = patch.patch_source(name, sources[name])
    root = write_installation(tmp_path, sources)
    for name in ("mem_pool.py", "layers.py"):
        (root / name).with_suffix(".py.before-dcc-kv-fix").write_text(upstream_sources[name])
    patch.patch_installation(tmp_path)
    assert capsys.readouterr().out == "patched triton_backend.py\n"
    for name in ("mem_pool.py", "layers.py"):
        assert (root / name).read_text() == sources[name]
        assert (root / name).with_suffix(".py.before-dcc-kv-fix").read_text() == upstream_sources[name]


@pytest.mark.parametrize("versions", [(), ("0.5.5",), ("0.5.5.post3", "0.5.5.post3")])
def test_installation_checks_the_target_version_before_writing(tmp_path, upstream_sources, versions, monkeypatch):
    write_installation(tmp_path, upstream_sources, versions)
    before = snapshot(tmp_path)
    monkeypatch.setattr(patch.importlib.metadata, "distribution", lambda _: pytest.fail("must inspect target metadata"))
    with pytest.raises(ValueError, match="requires exactly one SGLang"):
        patch.patch_installation(tmp_path)
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("name", patch.SOURCE_FILES)
def test_installation_validates_every_source_before_writing(tmp_path, upstream_sources, name):
    upstream_sources[name] = "unknown source"
    write_installation(tmp_path, upstream_sources)
    before = snapshot(tmp_path)
    with pytest.raises(ValueError):
        patch.patch_installation(tmp_path)
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("name", patch.SOURCE_FILES)
def test_patch_refuses_incomplete_markers(upstream_sources, name):
    fixed = patch.patch_source(name, upstream_sources[name])
    before, after = {
        "triton_backend.py": ("torch.zeros", "torch.empty"),
        "layers.py": ("base_layer.output_sizes[1]", "base_layer.output_sizes[2]"),
        "mem_pool.py": ("layer.q_proj_shard_size", "layer.wrong_size"),
    }[name]
    broken = fixed.replace(before, after)
    with pytest.raises(ValueError):
        patch.patch_source(name, broken)


@pytest.mark.parametrize("source", [
    GRAPH_SOURCE + GRAPH_SOURCE,
    GRAPH_SOURCE.replace("init_cuda_graph_batch_info", "another_method"),
    GRAPH_SOURCE.replace("seg_indptr[1 :", "seg_indptr[0 :"),
])
def test_graph_patch_refuses_an_unknown_initializer_layout(source):
    with pytest.raises(ValueError):
        patch.patch_source("triton_backend.py", source)
