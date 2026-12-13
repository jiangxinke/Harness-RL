"""Opt-in single-GPU Megatron integration check; run alone in a fresh pytest process."""

import os
import sys

import pytest
import torch
import torch.distributed as dist


@pytest.mark.skipif(os.getenv("SLIME_TEST_LORA_GPU") != "1", reason="requires Megatron + CUDA")
def test_lora_megatron_update_and_resume(tmp_path, monkeypatch):
    from slime.backends.megatron_utils import model
    from slime.backends.megatron_utils.arguments import megatron_parse_args, validate_args
    from slime.backends.megatron_utils.data import DataIterator
    from slime.backends.megatron_utils.initialize import init
    from slime_plugins.peft.weights import is_adapter, merged_weight
    from slime.backends.megatron_utils.update_weight.common import named_params_and_buffers
    from slime.backends.megatron_utils.update_weight.hf_weight_iterator_direct import HfWeightIteratorDirect
    from slime.backends.megatron_utils.update_weight.update_weight_from_distributed import UpdateWeightFromDistributed
    from slime.utils.arguments import get_slime_extra_args_provider
    from slime.utils.distributed_utils import init_gloo_group

    torch.cuda.set_device(0)
    dist.init_process_group("nccl", init_method=(tmp_path / "init").as_uri(), rank=0, world_size=1)
    init_gloo_group()
    monkeypatch.setattr(sys, "argv", [
        "pytest", "--actor-num-gpus-per-node", "1", "--num-layers", "2", "--hidden-size", "128",
        "--num-attention-heads", "2", "--seq-length", "32", "--micro-batch-size", "1",
        "--global-batch-size", "1", "--vocab-size", "256", "--tokenizer-type", "NullTokenizer",
        "--lr", "0.001", "--num-rollout", "4", "--rollout-batch-size", "1", "--n-samples-per-prompt", "1",
        "--disable-bias-linear", "--normalization", "RMSNorm", "--swiglu", "--use-rotary-position-embeddings",
        "--untie-embeddings-and-output-weights", "--qk-layernorm", "--bf16",
        "--group-query-attention", "--num-query-groups", "1", "--eps-clip-high", "0.2",
        "--data-pad-size-multiplier", "16",
        "--attention-dropout", "0", "--hidden-dropout", "0", "--actor-lora-rank", "4", "--actor-lora-alpha", "8",
        "--actor-lora-type", os.getenv("SLIME_TEST_LORA_TYPE", "canonical"),
        "--ref-load", str(tmp_path / "base"),
        "--load", str(tmp_path / "base"), "--save", str(tmp_path / "base"), "--save-interval", "1",
    ])
    args = megatron_parse_args(get_slime_extra_args_provider(), skip_hf_validate=True)
    validate_args(args)
    init(args)
    args.actor_lora_rank = 0
    base, opt, sched = model.setup_model_and_optimizer(args, "actor")
    model.save(1, base, opt, sched)
    tokens = torch.arange(32, device="cuda").unsqueeze(0)

    def logits(modules):
        return modules[0](tokens, tokens, None).float()

    with torch.no_grad():
        expected = logits(base)
    args.actor_lora_rank, args.finetune = 4, True
    args.save = str(tmp_path / "lora")
    actor, opt, sched, _ = model.initialize_model_and_optimizer(args)
    with torch.no_grad():
        torch.testing.assert_close(logits(actor), expected)
    # One rollout with two packed role segments. Deliberately give only
    # the specialist a nonzero advantage so a Central-only update cannot pass.
    batch = dict(
        tokens=list(tokens[0].chunk(2)), total_lengths=[16, 16], response_lengths=[8, 8],
        loss_masks=[torch.ones(8, device="cuda")] * 2, rollout_mask_sums=torch.tensor([16, 16], device="cuda"),
        advantages=[torch.zeros(8, device="cuda"), torch.ones(8, device="cuda")],
        metadata=[{"role": "central"}, {"role": "researcher"}],
    )
    config = model.get_model_config(actor[0])
    config.finalize_model_grads_func = model.finalize_model_grads
    config.grad_scale_func = opt.scale_loss
    metrics, grad_norm, success = model.train_one_step(
        args, 1, 0, [DataIterator(batch, [[0, 1]])], actor, opt, sched, 1, 1
    )
    assert success and grad_norm > 0 and "pg_loss" in metrics
    print(f"LoRA {args.actor_lora_type}: grad_norm={float(grad_norm):.7g}, pg_loss={float(metrics['pg_loss']):.7g}")
    snapshot = dict(named_params_and_buffers(args, actor))
    frozen = dict(named_params_and_buffers(args, base))
    assert all(torch.equal(snapshot[k], v) for k, v in frozen.items())
    assert any(is_adapter(k) and k.endswith((".b", ".linear_out.weight")) and v.count_nonzero()
               for k, v in snapshot.items())
    with torch.no_grad():
        updated = logits(actor)
        assert not torch.equal(updated, expected)
        for name, p in frozen.items():
            p.copy_(merged_weight(args, snapshot, name, snapshot[name]))
        torch.testing.assert_close(logits(base), updated, atol=0.015, rtol=0.02)
        iterator = HfWeightIteratorDirect(args, actor, model_name="qwen3", quantization_config=None)
        cpu_weights = {k: v.detach().cpu() for k, v in snapshot.items()}
        hf = dict(pair for chunk in iterator.get_hf_weight_chunks(cpu_weights) for pair in chunk)
        assert not any("lora" in name for name in hf)
        assert torch.equal(hf["model.layers.0.self_attn.o_proj.weight"],
                           frozen["module.module.decoder.layers.0.self_attention.linear_proj.weight"])
        updater = UpdateWeightFromDistributed(
            args, actor, lambda: cpu_weights, model_name="qwen3", quantization_config=None
        )
        updater._is_pp_src_rank = True
        separate = dict(pair for chunk in updater._iter_non_expert_chunks() for pair in chunk)
        assert separate.keys() == hf.keys()
        assert all(torch.equal(v, separate[k]) for k, v in hf.items())
    model.save(2, actor, opt, sched)
    if args.actor_lora_type != "legacy":
        assert (tmp_path / "lora/adapter_step_2/adapter_model.safetensors").is_file()
    args.load, args.finetune = args.save, False
    restored, _, restored_sched, step = model.initialize_model_and_optimizer(args)
    assert step == 2 and restored_sched.num_steps == sched.num_steps
    with torch.no_grad():
        torch.testing.assert_close(logits(restored), updated)
    dist.destroy_process_group()
