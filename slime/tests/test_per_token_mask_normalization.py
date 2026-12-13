"""Synthetic CPU regression: masked segments cannot change token weighting."""
from types import SimpleNamespace
import _cp_dist_helpers
import pytest
import torch
from megatron.core import mpu
from slime.backends.megatron_utils import cp_utils as CP
from slime.backends.megatron_utils import loss as LOSS

NUM_GPUS = 0

def options():
    return SimpleNamespace(loss_type='policy_loss',calculate_per_token_loss=True,
        recompute_loss_function=False,rollout_top_p=1.,rollout_temperature=1.,
        log_probs_chunk_size=-1,allgather_cp=False,entropy_coef=0.,use_opsm=False,
        advantage_estimator='ppo',use_rollout_logprobs=False,eps_clip=.2,eps_clip_high=.2,
        get_mismatch_metrics=False,use_tis=False,custom_pg_loss_reducer_function_path=None,
        use_kl_loss=False)

def training_batch(count):
    return dict(total_lengths=[3]*count,response_lengths=[2]*count,
        loss_masks=[torch.tensor([1,1])]+[torch.tensor([0,0])]*(count-1),
        rollout_mask_sums=torch.tensor([2.]+[0.]*(count-1)),
        unconcat_tokens=[torch.tensor([0,1,0])]*count,
        advantages=[torch.ones(2)]*count)

def single_batch(removed):
    batch=training_batch(1)
    if removed:
        batch['loss_masks']=[torch.zeros(2,dtype=torch.int)]
        batch['rollout_mask_sums']=torch.tensor([0.])
    return batch

@pytest.fixture(autouse=True)
def topology(monkeypatch):
    monkeypatch.setattr(mpu,'get_tensor_model_parallel_group',lambda:None,raising=False)
    monkeypatch.setattr(mpu,'get_context_parallel_world_size',lambda:1)
    monkeypatch.setattr(mpu,'get_data_parallel_world_size',lambda **kwargs:1,raising=False)
    monkeypatch.setattr(CP.dist,'all_reduce',lambda *args,**kwargs:None)

@pytest.mark.parametrize('pack_together',[True,False],ids=['same-microbatch','separate-microbatches'])
def test_removed_segment_preserves_effective_token_loss_gradient_and_report(pack_together):
    def run(include_removed):
        theta=torch.tensor(.3,requires_grad=True)
        batches=([training_batch(2)] if pack_together else [single_batch(False),single_batch(True)]) if include_removed else [single_batch(False)]
        losses,counts,logs=[],[],[]
        for batch in batches:
            # Real production PPO logits/log-probs/loss/backward on invented tokens.
            n=sum(batch['total_lengths'])
            logits=torch.stack([theta.expand(n),(-theta).expand(n)],dim=-1).unsqueeze(0)
            loss,count,log=LOSS.loss_function(options(),batch,len(batches),1,logits)
            losses.append(loss); counts.append(count); logs.append(log)
        total=sum(losses)/sum(counts)
        total.backward()
        report=CP.reduce_train_step_metrics(logs,calculate_per_token_loss=True,
            step_global_batch_size=1,cp_size=1,dp_with_cp_group=None)
        return float(total.detach()),float(theta.grad),report,int(sum(counts))
    baseline,added=run(False),run(True)
    assert added[3] == baseline[3] == 2, (baseline,added)
    assert added[0] == pytest.approx(baseline[0])
    assert added[1] == pytest.approx(baseline[1])
    assert added[2] == pytest.approx(baseline[2])

def test_global_zero_actor_tokens_report_finite_zero():
    theta=torch.tensor(.3,requires_grad=True)
    logits=torch.stack([theta.expand(3),(-theta).expand(3)],dim=-1).unsqueeze(0)
    loss,count,log=LOSS.loss_function(options(),single_batch(True),1,1,logits)
    assert int(count)==0
    loss.backward()
    assert float(theta.grad)==0
    report=CP.reduce_train_step_metrics([log],calculate_per_token_loss=True,
        step_global_batch_size=1,cp_size=1,dp_with_cp_group=None)
    assert all(value==0 for value in report.values())

def test_rollout_mean_scaling_is_unchanged_with_removed_segment():
    args=options()
    args.calculate_per_token_loss=False
    theta=torch.tensor(.3,requires_grad=True)
    batch=training_batch(2)
    logits=torch.stack([theta.expand(6),(-theta).expand(6)],dim=-1).unsqueeze(0)
    reducer=CP.get_sum_of_sample_mean(batch['total_lengths'],batch['response_lengths'],
        batch['loss_masks'],batch['rollout_mask_sums'])
    unscaled,_=LOSS.policy_loss_function(args,batch,logits,reducer)
    scaled,count,log=LOSS.loss_function(args,batch,3,2,logits)
    torch.testing.assert_close(scaled,unscaled*3/2)
    assert int(count)==1
    assert float(log['values'][0])==0


@pytest.mark.parametrize("per_token", [False, True])
def test_uneven_dense_dp_matches_unpadded_loss_gradients_and_metrics(monkeypatch, per_token):
    from slime.utils.dp_schedule import build_dp_schedule

    args = options()
    args.calculate_per_token_loss = per_token
    args.use_dynamic_batch_size = args.pad_dp_microbatches = True
    args.max_tokens_per_gpu = 2
    args.balance_data = args.balance_by_flops = False

    def run(dp):
        monkeypatch.setattr(mpu, "get_data_parallel_world_size", lambda **kw: dp)
        parallel = dict(dp_size=dp, cp_size=1, vpp_size=1, microbatch_group_size_per_vp_stage=1)
        parts, batches, counts, sizes = build_dp_schedule(
            args, parallel, [3] * 5, global_batch_size=2, rollout_indices=[0, 0, 0, 1, 1]
        )
        theta = torch.tensor(0.3, requires_grad=True)
        losses, tokens, logs = [], [], []
        for part, rank in zip(parts, batches, strict=True):
            for mb in rank:
                if mb:
                    i = part[mb[0]]
                    batch = training_batch(1)
                    batch["rollout_mask_sums"] = torch.tensor([6.0 if i < 3 else 4.0])
                    batch["advantages"] = [torch.tensor([i + 1.0, -0.5])]
                else:
                    batch = {"dp_padding": True}
                logits = torch.stack([theta.expand(3), (-theta).expand(3)], dim=-1).unsqueeze(0)
                loss, count, log = LOSS.loss_function(args, batch, counts[0], sizes[0], logits)
                if not mb:
                    assert int(count) == int(not per_token) and not log
                    grad, = torch.autograd.grad(loss, logits, retain_graph=True)
                    assert torch.equal(grad, torch.zeros_like(logits))
                losses.append(loss)
                tokens.append(count)
                logs.append(log)

        # Simulate Megatron's per-token divisor or microbatch and DP averaging.
        total = sum(losses) / (sum(tokens) if per_token else counts[0] * dp)
        total.backward()
        report = CP.reduce_train_step_metrics(
            logs, calculate_per_token_loss=per_token, step_global_batch_size=sizes[0],
            cp_size=1, dp_with_cp_group=None,
        )
        return total.detach(), theta.grad, report

    baseline, padded = run(1), run(2)
    assert baseline[1].abs().item() > 0
    torch.testing.assert_close(padded[0], baseline[0])
    torch.testing.assert_close(padded[1], baseline[1])
    assert padded[2] == pytest.approx(baseline[2])
