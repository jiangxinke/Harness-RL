"""Backport replicated-KV and CUDA graph LoRA fixes to SGLang 0.5.5.post3.

TP can exceed the number of KV heads. QKVParallelLinear.output_sizes then
includes replicated KV rows, whereas a PEFT checkpoint contains original rows.
Size LoRA buffers from the live projection and slice V after the original K.

Triton graph capture also leaves seg_indptr[0] uninitialized although its kernels
use it to address the first request. Zero the complete pointer array before the
existing cumsum fills [1:]. This is a source defect; its role in any particular
generation failure must be established separately.

Only the target --site-packages installation's exact 0.5.5.post3 distribution is
supported. All three source files and their patched syntax are checked before
any write. Verified existing patches are unchanged; partial markers or unknown
source layouts fail closed. Backups are retained, replacements are atomic per
file (not across all three files), and bytecode caches are removed beside each
changed file. A retry is idempotent after a partial filesystem failure. This
script never restarts serving processes; apply only to a quiesced experiment
installation and restart its owned services separately to load changed code.
"""

import argparse
import ast
import importlib.metadata
from pathlib import Path

SUPPORTED_VERSION = "0.5.5.post3"
SOURCE_FILES = {
    "mem_pool.py": "mem_pool.py",
    "layers.py": "layers.py",
    "triton_backend.py": "backend/triton_backend.py",
}
MARKER = "# DCC replicated-KV LoRA fix"
SHAPE = '''        # DCC replicated-KV LoRA fix: use the actual local Q/K/V widths.
        if module_name == "qkv_proj":
            for name, module in base_model.named_modules():
                if name.split(".")[-1] != module_name or get_layer_id(name) != layer_idx:
                    continue
                layer = getattr(module, "base_layer", module)
                return (
                    self.max_loras_per_batch,
                    layer.q_proj_shard_size + 2 * layer.kv_proj_shard_size,
                    max_lora_dim,
                )
            raise ValueError(f"missing QKV projection for LoRA layer {layer_idx}")
'''
SLICE = '''        # DCC replicated-KV LoRA fix: PEFT stores unreplicated K/V rows.
        q_size = base_layer.output_sizes[0]
        k_size = base_layer.output_sizes[1] // num_kv_head_replicas'''
GRAPH_MARKER = "# DCC CUDA graph LoRA fix"
GRAPH_ANCHOR = "                seg_indptr=torch.empty(max_bs_in_cuda_graph + 1, dtype=torch.int32),"
GRAPH_FIXED = (
    "                # DCC CUDA graph LoRA fix: the first segment starts at zero.\n"
    + GRAPH_ANCHOR.replace("torch.empty", "torch.zeros")
)


def _patch_graph_source(source):
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise ValueError("unsupported SGLang Triton backend source") from exc
    methods = [
        method
        for cls in tree.body
        if isinstance(cls, ast.ClassDef) and cls.name == "TritonLoRABackend"
        for method in cls.body
        if isinstance(method, ast.FunctionDef)
        and method.name == "init_cuda_graph_batch_info"
    ]
    if len(methods) != 1:
        raise ValueError("unsupported SGLang Triton graph initializer")
    method_source = ast.get_source_segment(source, methods[0])
    cumsum_output = "out=self.cuda_graph_batch_info.seg_indptr[1 : max_bs_in_cuda_graph + 1]"
    if method_source.count(cumsum_output) != 1:
        raise ValueError("unsupported SGLang Triton graph pointer initialization")
    if GRAPH_MARKER in source:
        if source.count(GRAPH_MARKER) != 1 or method_source.count(GRAPH_FIXED) != 1 or GRAPH_ANCHOR in source:
            raise ValueError("incomplete SGLang Triton graph patch")
        return source
    if source.count(GRAPH_ANCHOR) != 1 or method_source.count(GRAPH_ANCHOR) != 1:
        raise ValueError("unsupported SGLang Triton graph allocation")
    return source.replace(GRAPH_ANCHOR, GRAPH_FIXED)


def patch_source(name, source):
    if name == "triton_backend.py":
        return _patch_graph_source(source)
    if name == "mem_pool.py":
        anchor = "        _, output_dim = get_hidden_dim("
        if MARKER in source:
            if source.count(MARKER) != 1 or source.count(SHAPE) != 1 or source.count("    get_layer_id,\n") != 1:
                raise ValueError("incomplete SGLang memory pool patch")
            return source
        if source.count(anchor) != 1 or source.count("    get_hidden_dim,\n") != 1:
            raise ValueError("unsupported SGLang memory pool source")
        source = source.replace("    get_hidden_dim,\n", "    get_hidden_dim,\n    get_layer_id,\n")
        return source.replace(anchor, SHAPE + anchor)
    if name == "layers.py":
        anchor = "        q_size, k_size, _ = base_layer.output_sizes"
        if MARKER in source:
            if source.count(MARKER) != 1 or source.count(SLICE) != 1 or anchor in source:
                raise ValueError("incomplete SGLang QKV slicing patch")
            return source
        if source.count(anchor) != 1:
            raise ValueError("unsupported SGLang QKV slicing source")
        return source.replace(anchor, SLICE)
    raise ValueError(name)


def patch_installation(site_packages):
    site_packages = Path(site_packages)
    versions = [
        dist.version
        for dist in importlib.metadata.distributions(path=[str(site_packages)])
        if dist.metadata.get("Name", "").lower() == "sglang"
    ]
    if versions != [SUPPORTED_VERSION]:
        raise ValueError(
            f"backport requires exactly one SGLang {SUPPORTED_VERSION} installation "
            f"in {site_packages}; found {versions}"
        )
    directory = site_packages / "sglang/srt/lora"
    originals = {name: (directory / relative).read_text() for name, relative in SOURCE_FILES.items()}
    changes = {name: patch_source(name, source) for name, source in originals.items()}
    for name, source in changes.items():
        ast.parse(source, filename=str(directory / SOURCE_FILES[name]))
    for name, original in originals.items():
        if (directory / SOURCE_FILES[name]).read_text() != original:
            raise RuntimeError("SGLang source changed while preparing patches")
    for name, source in changes.items():
        path = directory / SOURCE_FILES[name]
        if originals[name] == source:
            continue
        suffix = ".py.before-dcc-graph-fix" if name == "triton_backend.py" else ".py.before-dcc-kv-fix"
        backup = path.with_suffix(suffix)
        if not backup.exists():
            backup.write_text(originals[name])
        temporary = path.with_suffix(".py.patching")
        temporary.write_text(source)
        temporary.replace(path)
        # A copied environment may carry bytecode with a matching timestamp.
        for cached in (path.parent / "__pycache__").glob(path.stem + ".*.pyc"):
            cached.unlink()
        print("patched", name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site-packages", required=True, type=Path)
    args = parser.parse_args()
    patch_installation(args.site_packages)


if __name__ == "__main__":
    main()
