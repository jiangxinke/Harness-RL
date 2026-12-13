"""CPU regressions ported from THUDM/slime PRs #2591 and #2114."""

import importlib
from argparse import Namespace

import pytest
import torch

NUM_GPUS = 0
BUILTINS = ["vanilla_tis_function", "icepop_function"]
MISMATCH_KEYS = {"tis", "tis_clipfrac", "tis_abs", "ois"}


@pytest.fixture
def loss_module(monkeypatch):
    importlib.import_module("_cp_dist_helpers")
    module = importlib.import_module("slime.backends.megatron_utils.loss")
    monkeypatch.setattr(module.mpu, "get_tensor_model_parallel_group", lambda: None, raising=False)
    monkeypatch.setattr(module.mpu, "get_context_parallel_world_size", lambda: 1)
    monkeypatch.setattr(module.mpu, "get_context_parallel_rank", lambda: 0)
    monkeypatch.setattr(module.mpu, "is_pipeline_last_stage", lambda: True, raising=False)
    return module


def make_args(**overrides):
    values = dict(
        use_tis=False,
        tis_clip_low=0.3,
        tis_clip=1.5,
        custom_tis_function_path=None,
        rollout_temperature=0.8,
        rollout_top_p=1.0,
        allgather_cp=False,
        log_probs_chunk_size=2,
        entropy_coef=0.03,
        use_kl_loss=True,
        kl_loss_coef=0.05,
        kl_loss_type="k3",
        use_rollout_logprobs=False,
        advantage_estimator="grpo",
        use_opsm=False,
        eps_clip=0.2,
        eps_clip_high=0.2,
        get_mismatch_metrics=False,
        custom_pg_loss_reducer_function_path=None,
        calculate_per_token_loss=False,
        use_unbiased_kl=False,
    )
    return Namespace(**(values | overrides))


@pytest.mark.parametrize("joint", [False, True])
def test_team_policy_loss_only_updates_trainable_generated_positions(loss_module, joint):
    from slime.utils.types import Sample
    from slime_plugins.stackplanner.config import TrainingMode
    from slime_plugins.stackplanner.routing import RoleRouter
    from slime_plugins.stackplanner.trajectory import annotate_episode_samples

    mode = TrainingMode.SHARED_ALL_AGENTS if joint else TrainingMode.CENTRAL_ONLY
    router = RoleRouter(mode, ("researcher",))
    samples = []
    for role in ("central", "researcher"):
        sample = Sample(tokens=[1, 2, 3, 4, 5], response_length=3, loss_mask=[1, 0, 1],
                        rollout_log_probs=[-1., 0., -1.])
        samples.extend(annotate_episode_samples(
            [sample], rollout_id=7, group_index=0, episode_id="e", role=role, session_id=role,
            mode=mode.value, model_version=None, trainable=router.route(role).trainable, reward=1.,
        ))
    args = make_args(entropy_coef=0., use_kl_loss=False)
    masks = [torch.tensor(s.loss_mask, dtype=torch.float32) for s in samples]
    batch = dict(total_lengths=[5, 5], response_lengths=[3, 3], loss_masks=masks,
                 rollout_mask_sums=[sum(m.sum() for m in masks)] * 2,
                 unconcat_tokens=[torch.tensor(s.tokens) for s in samples], advantages=[torch.ones(3)] * 2)
    logits = torch.zeros(1, 10, 8, requires_grad=True)
    batch["log_probs"] = [torch.full((3,), -torch.log(torch.tensor(8.)).item())] * 2
    reducer = loss_module.get_sum_of_sample_mean(
        batch["total_lengths"], batch["response_lengths"], masks, batch["rollout_mask_sums"], False
    )
    loss, _ = loss_module.policy_loss_function(args, batch, logits, reducer)
    grad = torch.autograd.grad(loss, logits)[0].abs().sum(-1).reshape(2, 5)
    assert (grad[0] > 0).tolist() == [False, True, False, True, False]
    assert (grad[1] > 0).tolist() == [False, joint, False, joint, False]


@pytest.mark.parametrize("name", BUILTINS)
def test_builtin_weights_only_apply_with_use_tis(loss_module, name):
    callback = getattr(loss_module, name)
    pg_loss = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    ratios = torch.tensor([0.2, 0.6, 2.0])
    masks = [torch.tensor([1.0, 0.0, 1.0])]
    kwargs = dict(
        pg_loss=pg_loss,
        train_log_probs=[ratios.log() - 3.0],
        rollout_log_probs=[torch.full((3,), -3.0)],
        loss_masks=masks,
    )

    metrics_only, original_masks, metrics = callback(args=make_args(), **kwargs)
    weighted, weighted_masks, weighted_metrics = callback(args=make_args(use_tis=True), **kwargs)

    torch.testing.assert_close(metrics_only, pg_loss, rtol=0, atol=0)
    actual_ratios = (kwargs["train_log_probs"][0] - kwargs["rollout_log_probs"][0]).exp()
    expected_weights = actual_ratios.clamp(0.3, 1.5)
    if name == "icepop_function":
        expected_weights = torch.where((actual_ratios >= 0.3) & (actual_ratios <= 1.5), actual_ratios, 0.0)
    torch.testing.assert_close(weighted, pg_loss * expected_weights, rtol=0, atol=0)
    assert original_masks is weighted_masks is masks
    assert metrics.keys() == weighted_metrics.keys() == {"tis", "tis_clipfrac", "tis_abs"}
    for key in metrics:
        torch.testing.assert_close(metrics[key], weighted_metrics[key], rtol=0, atol=0)
        assert not metrics[key].requires_grad
    torch.testing.assert_close(metrics["tis"], actual_ratios, rtol=0, atol=0)
    torch.testing.assert_close(metrics["tis_clipfrac"], (expected_weights != actual_ratios).float(), rtol=0, atol=0)
    torch.testing.assert_close(metrics["tis_abs"], (actual_ratios - 1).abs(), rtol=0, atol=0)
    torch.testing.assert_close(torch.autograd.grad(metrics_only.sum(), pg_loss)[0], torch.ones_like(pg_loss))
    torch.testing.assert_close(torch.autograd.grad(weighted.sum(), pg_loss)[0], expected_weights)


@pytest.mark.parametrize("name", BUILTINS)
@pytest.mark.parametrize("use_rollout_logprobs", [False, True])
@pytest.mark.parametrize("calculate_per_token_loss", [False, True])
def test_metrics_toggle_preserves_real_policy_loss_and_gradient(
    loss_module, name, use_rollout_logprobs, calculate_per_token_loss
):
    generator = torch.Generator().manual_seed(8)
    logits = torch.randn(1, 16, 12, generator=generator)
    args = make_args(
        use_rollout_logprobs=use_rollout_logprobs,
        calculate_per_token_loss=calculate_per_token_loss,
        custom_tis_function_path=f"slime.backends.megatron_utils.loss.{name}",
    )
    batch = dict(
        total_lengths=[8, 8],
        response_lengths=[3, 2],
        unconcat_tokens=[torch.randint(0, 12, (8,), generator=generator) for _ in range(2)],
        loss_masks=[torch.tensor([1.0, 0.0, 1.0]), torch.ones(2)],
        rollout_mask_sums=[torch.tensor(4.0), torch.tensor(4.0)],
        advantages=[torch.tensor([1.0, -3.0, -1.0]), torch.tensor([2.0, -0.5])],
    )
    _, initial = loss_module.get_log_probs_and_entropy(
        logits,
        args=args,
        unconcat_tokens=batch["unconcat_tokens"],
        total_lengths=batch["total_lengths"],
        response_lengths=batch["response_lengths"],
    )
    batch["log_probs"] = [value.detach() for value in initial["log_probs"]]
    ratios = [torch.tensor([2.0, 1.2, 0.6]), torch.tensor([1.3, 0.2])]
    batch["rollout_log_probs"] = [value - ratio.log() for value, ratio in zip(batch["log_probs"], ratios, strict=True)]
    batch["ref_log_probs"] = [value - 0.2 for value in batch["log_probs"]]
    reducer = loss_module.get_sum_of_sample_mean(
        batch["total_lengths"],
        batch["response_lengths"],
        batch["loss_masks"],
        batch["rollout_mask_sums"],
        calculate_per_token_loss,
    )

    def run(**overrides):
        leaf = logits.clone().requires_grad_()
        current_args = Namespace(**(vars(args) | overrides))
        loss, reported = loss_module.policy_loss_function(current_args, batch, leaf, reducer)
        return loss.detach(), torch.autograd.grad(loss, leaf)[0], reported

    base_loss, base_grad, base_reported = run()
    loss, grad, reported = run(get_mismatch_metrics=True)

    torch.testing.assert_close(loss, base_loss, rtol=0, atol=0)
    torch.testing.assert_close(grad, base_grad, rtol=0, atol=0)
    assert torch.count_nonzero(base_grad) > 0
    assert reported.keys() - base_reported.keys() == MISMATCH_KEYS
    assert not MISMATCH_KEYS & base_reported.keys()
    for key in base_reported:
        torch.testing.assert_close(reported[key], base_reported[key], rtol=0, atol=0)
    assert reported["tis_clipfrac"] > 0
    for key in MISMATCH_KEYS:
        assert torch.isfinite(reported[key])
        assert not reported[key].requires_grad

    if not use_rollout_logprobs:
        weighted_loss, weighted_grad, weighted_reported = run(use_tis=True)
        toggled_loss, toggled_grad, toggled_reported = run(use_tis=True, get_mismatch_metrics=True)
        assert not torch.equal(weighted_loss, base_loss)
        assert not torch.equal(weighted_grad, base_grad)
        torch.testing.assert_close(toggled_loss, weighted_loss, rtol=0, atol=0)
        torch.testing.assert_close(toggled_grad, weighted_grad, rtol=0, atol=0)
        for key in weighted_reported:
            torch.testing.assert_close(toggled_reported[key], weighted_reported[key], rtol=0, atol=0)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("use_rollout_logprobs", [False, True])
@pytest.mark.parametrize("kl_coef", [0.0, 0.05])
@pytest.mark.parametrize("kl_loss_type", ["k1", "k3"])
def test_ppo_preserves_raw_kl_and_masked_reward_shaping(loss_module, use_rollout_logprobs, kl_coef, kl_loss_type):
    args = make_args(
        advantage_estimator="ppo",
        use_rollout_logprobs=use_rollout_logprobs,
        kl_coef=kl_coef,
        kl_loss_type=kl_loss_type,
        custom_advantage_function_path=None,
        normalize_advantages=False,
        use_opd=False,
        gamma=0.9,
        lambd=0.8,
    )
    log_probs = [torch.tensor([-0.5, -0.7, -0.9]), torch.tensor([-1.0, -0.3]), torch.empty(0)]
    batch = dict(
        log_probs=log_probs,
        rollout_log_probs=[value - 0.2 for value in log_probs],
        ref_log_probs=[value - 0.3 for value in log_probs],
        values=[torch.tensor([0.2, -0.1, 0.3]), torch.tensor([-0.2, 0.4]), torch.empty(0)],
        rewards=[1.0, -0.25, 9.0],
        response_lengths=[3, 2, 0],
        total_lengths=[5, 4, 2],
        loss_masks=[torch.tensor([1.0, 0.0, 1.0]), torch.zeros(2), torch.empty(0)],
    )
    selected = batch["rollout_log_probs"] if use_rollout_logprobs else batch["log_probs"]
    expected_kl = [
        loss_module.compute_approx_kl(value, reference, kl_loss_type=kl_loss_type).clone()
        if kl_coef
        else torch.zeros_like(value)
        for value, reference in zip(selected, batch["ref_log_probs"], strict=True)
    ]

    loss_module.compute_advantages_and_returns(args, batch)

    for index, raw_kl in enumerate(expected_kl):
        torch.testing.assert_close(batch["kl"][index], raw_kl, rtol=0, atol=0)
        values = batch["values"][index]
        rewards = -kl_coef * raw_kl * batch["loss_masks"][index]
        if rewards.numel():
            rewards[-1] += batch["rewards"][index]
        expected_advantages = torch.zeros_like(values)
        carry = values.new_zeros(())
        next_value = values.new_zeros(())
        for token in reversed(range(values.numel())):
            delta = rewards[token] + args.gamma * next_value - values[token]
            carry = delta + args.gamma * args.lambd * carry
            expected_advantages[token] = carry
            next_value = values[token]
        torch.testing.assert_close(batch["advantages"][index], expected_advantages, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(batch["returns"][index], expected_advantages + values, rtol=1e-5, atol=1e-6)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("calculate_per_token_loss", [False, True])
@pytest.mark.parametrize("custom_reducer", [False, True])
def test_custom_mismatch_observer_keeps_inputs_loss_and_gradient(
    loss_module, monkeypatch, calculate_per_token_loss, custom_reducer
):
    generator = torch.Generator().manual_seed(17)
    logits = torch.randn(1, 8, 6, generator=generator)
    args = make_args(
        custom_tis_function_path="fixture.observer",
        calculate_per_token_loss=calculate_per_token_loss,
        custom_pg_loss_reducer_function_path="fixture.reducer" if custom_reducer else None,
    )
    batch = dict(
        total_lengths=[8], response_lengths=[3],
        unconcat_tokens=[torch.randint(0, 6, (8,), generator=generator)],
        loss_masks=[torch.tensor([1.0, 0.0, 1.0])],
        rollout_mask_sums=[torch.tensor(2.0)],
        advantages=[torch.tensor([1.0, -2.0, -0.5])],
    )
    _, initial = loss_module.get_log_probs_and_entropy(
        logits, args=args, unconcat_tokens=batch["unconcat_tokens"],
        total_lengths=batch["total_lengths"], response_lengths=batch["response_lengths"],
    )
    batch["log_probs"] = [initial["log_probs"][0].detach()]
    batch["rollout_log_probs"] = [batch["log_probs"][0] - torch.tensor([1.0, -1.0, 0.1])]
    batch["ref_log_probs"] = [batch["log_probs"][0] - 0.2]
    originals = {key: [item.clone() for item in batch[key]] for key in (
        "loss_masks", "log_probs", "rollout_log_probs", "advantages", "ref_log_probs"
    )}
    callback_inputs = []
    reducer_masks = []

    def observer(**kwargs):
        current = kwargs["args"]
        pg = kwargs["pg_loss"]
        metrics = {"tis": torch.full_like(pg, 2.0)}
        callback_inputs.append(pg.requires_grad)
        masks = [mask.clone() for mask in kwargs["loss_masks"]]
        masks[0][0] = 0
        if current.use_tis:
            return pg * 2, masks, metrics
        # An observation callback may reuse its scratch inputs in-place.
        pg.mul_(9)
        kwargs["loss_masks"][0].zero_()
        kwargs["train_log_probs"][0].add_(5)
        kwargs["rollout_log_probs"][0].sub_(5)
        return pg, masks, metrics

    def custom_pg_reducer(total, response, masks, per_token):
        reducer_masks.append([mask.clone() for mask in masks])
        return loss_module.get_sum_of_sample_mean(total, response, masks, None, per_token)

    monkeypatch.setattr(loss_module, "load_function", lambda path: {
        "fixture.observer": observer, "fixture.reducer": custom_pg_reducer
    }[path])
    reducer = loss_module.get_sum_of_sample_mean(
        batch["total_lengths"], batch["response_lengths"], batch["loss_masks"],
        batch["rollout_mask_sums"], calculate_per_token_loss,
    )

    def run(**overrides):
        leaf = logits.clone().requires_grad_()
        loss, metrics = loss_module.policy_loss_function(
            Namespace(**(vars(args) | overrides)), batch, leaf, reducer
        )
        return loss.detach(), torch.autograd.grad(loss, leaf)[0], metrics

    base_loss, base_grad, _ = run()
    observed_loss, observed_grad, metrics = run(get_mismatch_metrics=True)
    torch.testing.assert_close(observed_loss, base_loss, rtol=0, atol=0)
    torch.testing.assert_close(observed_grad, base_grad, rtol=0, atol=0)
    assert torch.count_nonzero(base_grad) > 0 and callback_inputs == [False]
    assert "tis" in metrics and not metrics["tis"].requires_grad
    for key, expected in originals.items():
        for actual, reference in zip(batch[key], expected, strict=True):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    if custom_reducer:
        torch.testing.assert_close(reducer_masks[-1][0], originals["loss_masks"][0])

    weighted_loss, weighted_grad, _ = run(use_tis=True)
    assert callback_inputs[-1] is True
    assert not torch.equal(weighted_loss, base_loss)
    assert not torch.equal(weighted_grad, base_grad)
    assert not torch.cuda.is_initialized()
