"""Standalone BF16 Qwen3 MoE operator check; default mode is a CPU-only plan.

Example (does not initialize CUDA or read tensor data):
  python benchmark_optimized_moe.py --checkpoint /local/Qwen3-30B-A3B

Only after selecting an available GPU, add:
  --run --output /local/moe-operator.json

Loads ONE real checkpoint MLP, reuses it for native/group1/group2/group4, and
never creates an optimizer or modifies a training process. All parameters stay
frozen. Router gradients mean d(output)/d(router logits), NOT parameter grads.
Uses random upstream gradients to test a vector-Jacobian product through both
the expert and router paths. Near-repeated input vectors exercise concentrated
routing without replacing the real gate or expert weights.

Default numerical gates are provisional BF16 operator thresholds, recorded in
the report. Neither passing nor a speedup approves full-model/FSDP execution:
attention, all-gathers, decoder-layer checkpoint boundaries, long-context fallback,
real hidden-state distributions, and end-to-end optimization are not tested.
The default replays a nonreentrant checkpoint around this MLP; the training
checkpoint covers an entire decoder layer and still needs separate validation.
Group8 is optional: --groups 1 2 4 8. This does not enable any training dispatch.
No 300-update runtime extrapolation is made. CPU/GPU timings exclude loading,
comparison and CPU result copies. The allocator cap excludes CUDA context and
external library allocations; the memory estimate is not a hard total bound.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path
from types import MethodType

GIB = 2**30
LIMITATIONS = [
    "Single unsharded MLP operator; no full model, FSDP, attention, optimizer, or decoder-layer checkpoint.",
    "Synthetic Gaussian/coherent inputs are not the training hidden-state distribution.",
    "Tests only batch=1 and 2048/8192/16384 tokens; longer-input sequential fallback is not tested.",
    "BF16 thresholds are provisional; router weights remain frozen, router-logit gradients are compared.",
    "PyTorch memory cap excludes CUDA context/external allocations; OOM is a failed operator check.",
    "Operator speedup over group1 cannot be treated as an end-to-end training speedup.",
    "Deployment still requires FSDP with ignored FP32 LoRA and fixed-trajectory full-model logprob validation.",
]


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--tokens", nargs="+", type=int, choices=(2048, 8192, 16384), default=[2048, 8192, 16384])
    parser.add_argument("--groups", nargs="+", type=int, choices=(1, 2, 4, 8), default=[1, 2, 4],
                        help="Sequential group1 is required as the current-training baseline; group8 is opt-in")
    parser.add_argument("--run", action="store_true", help="Explicitly opt in to CUDA; otherwise only write/print the CPU plan")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda:0", help="Respects CUDA_VISIBLE_DEVICES; no other devices are touched")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--checkpoint-replay", action=argparse.BooleanOptionalAction, default=True,
                        help="Default: nonreentrant checkpoint of the standalone MLP; not the complete decoder/FSDP path")
    parser.add_argument("--allocator-limit-gib", type=float, default=7.0)
    parser.add_argument("--output-rel-l2", type=float, default=0.01)
    parser.add_argument("--input-grad-rel-l2", type=float, default=0.01)
    parser.add_argument("--router-grad-rel-l2", type=float, default=0.02)
    args = parser.parse_args(argv)
    if args.layer < 0 or args.warmup < 0 or args.repeats < 1:
        parser.error("layer/warmup must be nonnegative and repeats must be positive")
    if 1 not in args.groups or len(set(args.groups)) != len(args.groups):
        parser.error("groups must include baseline 1 without duplicates")
    if not 0 < args.allocator_limit_gib <= 7.0:
        parser.error("allocator-limit-gib must be in (0, 7] to leave space below the 8 GiB target")
    if any(not math.isfinite(value) or value <= 0 for value in (
        args.output_rel_l2, args.input_grad_rel_l2, args.router_grad_rel_l2,
    )):
        parser.error("relative-L2 thresholds must be finite and positive")
    if args.run and args.output is None:
        parser.error("--run requires --output so an interrupted/OOM check leaves a report")
    return args


def memory_estimate(config, tokens, group):
    """Conservative tensor accounting, not an allocator/driver upper bound.

    With sorted counts <= tokens, padding adds at most (group-1)*tokens
    routes over the top_k*tokens real routes. The scratch allowance assumes
    one full group can route every token. Autograd retains stacked frozen
    weights for input derivatives, so grouped dispatch may hold a second copy.
    """
    width, intermediate, experts, top_k = (config[key] for key in (
        "hidden_size", "moe_intermediate_size", "num_experts", "num_experts_per_tok",
    ))
    size = max(group, 1)
    weights = 2 * (3 * experts * width * intermediate + experts * width)
    stacks = 2 * 3 * experts * width * intermediate if group > 1 else 0
    padded_routes = tokens * (top_k + size - 1)
    saved = 2 * padded_routes * (width + 3 * intermediate)
    scratch = 2 * size * tokens * (2 * width + 3 * intermediate)
    common = 2 * 4 * tokens * width + 4 * 4 * tokens * experts
    native_mask = 8 * tokens * top_k * experts if group == 0 else 0
    return {
        "frozen_weights_gib": weights / GIB,
        "possible_stacked_weights_gib": stacks / GIB,
        "padded_route_bound": padded_routes,
        "tensor_estimate_gib": (weights + stacks + saved + scratch + common + native_mask) / GIB,
        "context_workspace_fragmentation_allowance_gib": 0.75,
    }


def prepare(args):
    checkpoint = args.checkpoint.resolve()
    config_path = checkpoint / "config.json"
    config_bytes = config_path.read_bytes()
    config = json.loads(config_bytes)
    if config.get("model_type") != "qwen3_moe" or args.layer >= config["num_hidden_layers"]:
        raise ValueError("requires an existing Qwen3 MoE layer")
    prefix = f"model.layers.{args.layer}.mlp."
    expected = {"gate.weight"}
    for expert in range(config["num_experts"]):
        expected.update(f"experts.{expert}.{projection}.weight" for projection in ("gate_proj", "up_proj", "down_proj"))
    index_path = checkpoint / "model.safetensors.index.json"
    if index_path.exists():
        index_bytes = index_path.read_bytes()
        mapping = json.loads(index_bytes)["weight_map"]
        selected = {name.removeprefix(prefix): file for name, file in mapping.items() if name.startswith(prefix)}
        if set(selected) != expected:
            raise ValueError("selected layer is missing expected individual-expert tensors")
        index_hash = hashlib.sha256(index_bytes).hexdigest()
    elif (checkpoint / "model.safetensors").is_file():
        selected = {name: "model.safetensors" for name in expected}
        index_hash = None
    else:
        raise ValueError("requires local safetensors checkpoint files")
    for file in set(selected.values()):
        if not (checkpoint / file).is_file():
            raise ValueError("missing selected layer shard: " + file)
    variants = [("native", 0), *((f"group{group}", group) for group in args.groups)]
    report = {
        "status": "cpu_plan", "checkpoint": str(checkpoint), "layer": args.layer,
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(), "index_sha256": index_hash,
        "operator_source_sha256": hashlib.sha256(Path(__file__).with_name("optimized_moe.py").read_bytes()).hexdigest(),
        "config": {key: config[key] for key in (
            "hidden_size", "moe_intermediate_size", "num_experts", "num_experts_per_tok", "norm_topk_prob", "hidden_act",
        )},
        "selected_tensors": len(selected), "selected_shards": sorted(set(selected.values())),
        "tokens": args.tokens, "variants": [name for name, _ in variants],
        "routing_scenarios": ["gaussian", "coherent_skew"], "dtype": "bfloat16", "seed": args.seed,
        "checkpoint_replay": args.checkpoint_replay, "warmup": args.warmup, "repeats": args.repeats,
        "acceptance": {
            "relative_l2": {"output": args.output_rel_l2, "input_grad": args.input_grad_rel_l2, "router_grad": args.router_grad_rel_l2},
            "all_finite": True, "nonzero_reference_output_and_gradients": True, "exact_router_logits": True,
            "elementwise_rtol": 0.03, "elementwise_atol": 0.002, "max_outside_tolerance_fraction": 0.001,
            "skew_top_k_experts_route_fraction_min": 0.90,
            "allocator_limit_gib": args.allocator_limit_gib,
            "speed_screen": "all numerical checks pass; geomean speedup over group1 >=1.10, no case speedup <0.90",
        },
        "memory_estimates": [
            {"tokens": tokens, "variant": name, **memory_estimate(config, tokens, group)}
            for tokens in args.tokens for name, group in variants
        ],
        "limitations": LIMITATIONS, "results": [],
    }
    return config, selected, report


def write_report(report, path):
    value = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if path is None:
        print(value, end="")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".writing")
        temporary.write_text(value)
        temporary.replace(path)


def load_block(args, config, selected, torch, device):
    from safetensors import safe_open
    from transformers import Qwen3MoeConfig
    from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeSparseMoeBlock

    with torch.device("meta"):
        block = Qwen3MoeSparseMoeBlock(Qwen3MoeConfig.from_dict(config))
    expected = block.state_dict()
    by_shard = defaultdict(list)
    for name, file in selected.items():
        by_shard[file].append(name)
    state, weight_digest = {}, hashlib.sha256()
    prefix = f"model.layers.{args.layer}.mlp."
    for file in sorted(by_shard):
        with safe_open(str(args.checkpoint / file), framework="pt", device="cpu") as handle:
            for name in sorted(by_shard[file]):
                value = handle.get_tensor(prefix + name)
                if value.shape != expected[name].shape:
                    raise ValueError("checkpoint tensor has unexpected shape: " + name)
                weight_digest.update(name.encode())
                weight_digest.update(value.contiguous().view(torch.uint8).numpy().tobytes())
                state[name] = value.to(device=device, dtype=torch.bfloat16)
                del value
    block.load_state_dict(state, strict=True, assign=True)
    del state
    block.requires_grad_(False)
    for expert in block.experts:
        for projection in (expert.gate_proj, expert.up_proj, expert.down_proj):
            if type(projection) is not torch.nn.Linear or projection.bias is not None:
                raise ValueError("requires frozen plain bias-free expert projections")
    block.train()
    return block, weight_digest.hexdigest()


def compare(actual, expected, threshold, torch):
    actual, expected = actual.flatten(), expected.flatten()
    squared_error = squared_reference = dot = squared_actual = 0.0
    maximum, outside, finite = 0.0, 0, True
    for offset in range(0, actual.numel(), 2**20):
        left, right = actual[offset:offset + 2**20].double(), expected[offset:offset + 2**20].double()
        finite = finite and bool(torch.isfinite(left).all() and torch.isfinite(right).all())
        if not finite:
            return {"passed": False, "finite": False}
        difference = left - right
        squared_error += float(difference.square().sum())
        squared_reference += float(right.square().sum())
        squared_actual += float(left.square().sum())
        dot += float((left * right).sum())
        maximum = max(maximum, float(difference.abs().max()))
        outside += int((difference.abs() > 0.002 + 0.03 * right.abs()).sum())
    relative = math.sqrt(squared_error / max(squared_reference, 1e-30))
    fraction = outside / actual.numel()
    return {
        "passed": squared_reference > 0 and relative <= threshold and fraction <= 0.001, "finite": finite,
        "relative_l2": relative, "max_abs_error": maximum, "outside_tolerance_fraction": fraction,
        "reference_l2": math.sqrt(squared_reference), "actual_l2": math.sqrt(squared_actual),
        "cosine": dot / math.sqrt(squared_reference * squared_actual) if squared_reference * squared_actual else None,
    }


def operator_forward(block, inputs, checkpoint_replay):
    if checkpoint_replay:
        from torch.utils.checkpoint import checkpoint

        return checkpoint(block, inputs, use_reentrant=False)
    return block(inputs)


def iteration(block, hidden, upstream, torch, device, *, checkpoint_replay, capture=False):
    inputs = hidden.detach().requires_grad_(True)
    start, middle, end = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    begun = time.perf_counter()
    start.record()
    output, router = operator_forward(block, inputs, checkpoint_replay)
    if capture:
        router.retain_grad()
    middle.record()
    output.backward(upstream)
    end.record()
    end.synchronize()
    elapsed = time.perf_counter() - begun
    metrics = {
        "wall_seconds": elapsed, "forward_gpu_ms": start.elapsed_time(middle), "backward_gpu_ms": middle.elapsed_time(end),
        "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / GIB,
        "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / GIB,
    }
    result = None
    if capture:
        if inputs.grad is None or router.grad is None:
            raise RuntimeError("operator omitted the input or router gradient path")
        result = {"output": output.detach().cpu(), "input_grad": inputs.grad.detach().cpu(),
                  "router_grad": router.grad.detach().cpu(), "router_logits": router.detach().cpu()}
    if any(parameter.grad is not None for parameter in block.parameters()):
        raise RuntimeError("frozen operator unexpectedly accumulated parameter gradients")
    return metrics, result


def routing_summary(block, hidden, torch):
    with torch.no_grad():
        logits = block.gate(hidden.reshape(-1, hidden.shape[-1]))
        selected = logits.float().softmax(-1).topk(block.top_k, dim=-1).indices
        counts = torch.bincount(selected.flatten(), minlength=block.num_experts).cpu()
    return {"counts": counts.tolist(), "active_experts": int((counts > 0).sum()),
            "top_k_experts_route_fraction": float(counts.topk(block.top_k).values.sum()) / selected.numel()}


def execute(args, config, selected, report):
    import optimized_moe
    import torch

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("--run requires the explicitly selected CUDA device")
    torch.cuda.set_device(device)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("selected device does not support BF16")
    free, total = torch.cuda.mem_get_info(device)
    cap = args.allocator_limit_gib * GIB
    if free < cap + 512 * 2**20 or total <= cap:
        raise RuntimeError("selected device has insufficient free memory for the cap plus 512 MiB allowance")
    torch.cuda.set_per_process_memory_fraction(cap / total, device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    report.update(status="running", hardware={"device": str(device), "name": torch.cuda.get_device_name(device),
                  "torch": torch.__version__, "cuda": torch.version.cuda, "free_gib_at_start": free / GIB})
    block, tensor_digest = load_block(args, config, selected, torch, device)
    native = block.forward
    report["loaded_tensors_sha256"] = tensor_digest
    thresholds = report["acceptance"]["relative_l2"]
    write_report(report, args.output)
    for tokens in args.tokens:
        for scenario_index, scenario in enumerate(report["routing_scenarios"]):
            generator = torch.Generator(device=device).manual_seed(args.seed + tokens * 2 + scenario_index)
            hidden = torch.randn(1, tokens, config["hidden_size"], generator=generator, device=device, dtype=torch.bfloat16)
            if scenario == "coherent_skew":
                anchor = torch.randn(1, 1, config["hidden_size"], generator=generator, device=device, dtype=torch.float32)
                anchor /= anchor.square().mean().sqrt()
                hidden.mul_(0.01).add_(anchor.to(torch.bfloat16))
                del anchor
            upstream = torch.randn(hidden.shape, generator=generator, device=device, dtype=torch.bfloat16)
            upstream.mul_(1 / math.sqrt(config["hidden_size"]))
            routing = routing_summary(block, hidden, torch)
            routing_ok = scenario != "coherent_skew" or routing["top_k_experts_route_fraction"] >= 0.90
            reference = None
            for name, group in [("native", 0), *((f"group{size}", size) for size in args.groups)]:
                block._dcc_expert_group_size = group or 1
                block._dcc_batched_max_tokens = 16384
                block.forward = native if not group else MethodType(optimized_moe.forward if group == 1 else optimized_moe.batched_forward, block)
                gc.collect()
                torch.cuda.empty_cache()
                for _ in range(args.warmup):
                    iteration(block, hidden, upstream, torch, device, checkpoint_replay=args.checkpoint_replay)
                correctness_metrics, captured = iteration(block, hidden, upstream, torch, device,
                                                          checkpoint_replay=args.checkpoint_replay, capture=True)
                if name == "native":
                    reference = captured
                checks = {key: compare(captured[key], reference[key], limit, torch) for key, limit in thresholds.items()}
                exact_router = torch.equal(captured["router_logits"], reference["router_logits"])
                measurements, repeat_checks = [], []
                for _ in range(args.repeats):
                    measurement, repeated = iteration(block, hidden, upstream, torch, device,
                                                      checkpoint_replay=args.checkpoint_replay, capture=True)
                    checks_again = {key: compare(repeated[key], reference[key], limit, torch) for key, limit in thresholds.items()}
                    exact_again = torch.equal(repeated["router_logits"], reference["router_logits"])
                    repeat_checks.append({"checks": checks_again, "exact_router_logits": exact_again,
                                          "passed": exact_again and all(value["passed"] for value in checks_again.values())})
                    measurements.append(measurement)
                    del repeated
                seconds = statistics.median(row["wall_seconds"] for row in measurements)
                row = {"tokens": tokens, "routing": scenario, "routing_summary": routing, "variant": name,
                       "checks": checks, "exact_router_logits": exact_router, "routing_scenario_passed": routing_ok,
                       "passed": routing_ok and exact_router and all(value["passed"] for value in checks.values())
                                 and all(value["passed"] for value in repeat_checks),
                       "median_wall_seconds": seconds, "tokens_per_second": tokens / seconds,
                       "correctness_memory": correctness_metrics, "measurements": measurements, "repeat_checks": repeat_checks}
                report["results"].append(row)
                write_report(report, args.output)
                print(json.dumps({key: row[key] for key in ("tokens", "routing", "variant", "passed", "median_wall_seconds")}), flush=True)
                del captured
            del hidden, upstream, reference
    speed = {}
    for row in report["results"]:
        same = {r["variant"]: r for r in report["results"] if (r["tokens"], r["routing"]) == (row["tokens"], row["routing"])}
        row["speedup_vs_native"] = same["native"]["median_wall_seconds"] / row["median_wall_seconds"]
        row["speedup_vs_group1"] = same["group1"]["median_wall_seconds"] / row["median_wall_seconds"]
    for name in (f"group{size}" for size in args.groups if size > 1):
        rows = [row for row in report["results"] if row["variant"] == name]
        geomean = math.exp(statistics.mean(math.log(row["speedup_vs_group1"]) for row in rows))
        worst = min(row["speedup_vs_group1"] for row in rows)
        speed[name] = {"geomean_speedup_vs_group1": geomean, "worst_case_speedup_vs_group1": worst,
                       "operator_speed_screen_passed": all(row["passed"] for row in report["results"]) and geomean >= 1.10 and worst >= 0.90}
    report["speed_screen"] = speed
    report["status"] = "operator_checks_passed" if all(row["passed"] for row in report["results"]) else "operator_checks_failed"
    return report["status"] == "operator_checks_passed"


def main(argv=None):
    args = arguments(argv)
    config, selected, report = prepare(args)
    if not args.run:
        write_report(report, args.output)
        return 0
    write_report(report, args.output)
    try:
        passed = execute(args, config, selected, report)
    except Exception as exc:
        report.update(status="operator_check_error", error={"type": type(exc).__name__, "message": str(exc)[:1000]})
        write_report(report, args.output)
        raise
    write_report(report, args.output)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
