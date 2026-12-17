"""CPU integration tests for the live SP request barrier and GRPO collection."""

import asyncio
import logging
import threading
from collections import Counter
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from slime.agent.adapters.common import Session, call_sglang_generate
from slime.ray import actor_group
from slime.rollout import fully_async_rollout as continuous
from slime.rollout.bounded import (
    CONTINUOUS_ROLLOUT, SP_GENERATOR, PolicyGate, filter_group, is_sp_partial_rollout, resolve_sp_rollout, wait_episode,
)
from slime.utils.types import Sample
from slime_plugins.stackplanner.cli import PreflightError, _select_cluster_nodes, build_slime_command, resolve_config


def published():
    gate = PolicyGate()
    gate.begin(0)
    gate.commit(1, ["1"])
    return gate


def sample(index, versions):
    return Sample(index=index, group_index=index // 2, rollout_id=index, status=Sample.Status.COMPLETED,
                  reward=float(index % 2), tokens=[10] + [11] * len(versions), response_length=len(versions),
                  loss_mask=[1] * len(versions), train_metadata={"weight_version": versions},
                  rollout_log_probs=[-0.1] * len(versions))


@pytest.mark.parametrize("prefix", [True, False])
def test_http_interrupt_returns_one_turn_after_verified_resume(prefix):
    async def scenario():
        gate = published()
        sent = []
        started, abort = asyncio.Event(), asyncio.Event()

        async def generate(request):
            body = await request.json()
            sent.append(body)
            if len(sent) == 1:
                started.set()
                await abort.wait()
                pairs = [[-0.1, 21]] if prefix else None
                finish = "abort"
            else:
                pairs = [[-0.2, 22]]
                finish = "stop"
            return web.json_response({"meta_info": {"id": body["rid"], "finish_reason": {"type": finish},
                                      "weight_version": str(gate.version), "output_token_logprobs": pairs}})

        app = web.Application()
        app.router.add_post("/generate", generate)
        async with TestServer(app) as server:
            adapter = NS(rollout_args=NS(_policy_gate=gate), sglang_url=str(server.make_url("")),
                         logger=logging.getLogger(), max_token_keys=(), stop_keys=(), log_prefix="sp")
            call = asyncio.create_task(call_sglang_generate(
                [10, 11], Session(sampling_defaults={"max_new_tokens": 4}), {}, adapter=adapter))
            await started.wait()
            assert gate.begin(0) == [sent[0]["rid"]]
            abort.set()
            assert await asyncio.to_thread(gate.remaining, 1) == []
            assert len(sent) == 1 and not call.done()
            gate.commit(2, ["2", 2])
            turn = await call
            assert len(sent) == 2
            assert sent[1]["input_ids"] == ([10, 11, 21] if prefix else [10, 11])
            assert sent[1]["sampling_params"]["max_new_tokens"] == (3 if prefix else 4)
            assert turn.output_ids == ([21, 22] if prefix else [22])
            assert turn.output_log_probs == ([-0.1, -0.2] if prefix else [-0.2])
            assert turn.output_token_metadata["weight_version"] == (["1", "2"] if prefix else ["2"])
            assert turn.finish_reason == "stop"

    asyncio.run(asyncio.wait_for(scenario(), 5))


def test_early_batch_then_same_live_tool_session(monkeypatch):
    gate = published()
    tasks = iter(range(2))
    waiting, release = threading.Event(), threading.Event()
    calls = Counter()
    args = NS(rollout_global_dataset=True, partial_rollout=True, n_samples_per_prompt=2,
              rollout_batch_size=1, num_rollout=2, max_policy_lag=0, custom_generate_function_path=SP_GENERATOR)

    def get_samples(count):
        gid = next(tasks, None)
        return [[Sample(group_index=gid)]] if gid is not None else []

    async def generate(local_args, group, **kwargs):
        gid = group[0].group_index
        calls[gid] += 1
        if gid == 1:
            waiting.set()
            while not release.is_set():
                await asyncio.sleep(0.001)
            version = await local_args._policy_gate.enter("after-tool")
            local_args._policy_gate.leave("after-tool")
            versions = [1, version]
        else:
            versions = [1]
        return [[sample(2 * gid + i, versions)] for i in range(2)]

    monkeypatch.setattr(continuous, "GenerateState", lambda _: NS(sampling_params={}))
    monkeypatch.setattr(continuous, "generate_and_rm_group", generate)
    data = NS(policy_gate=gate, get_samples=get_samples, consumers={})
    worker = continuous.AsyncRolloutWorker(args, data, concurrency=4)
    data.consumers["fully_async"] = worker
    worker.poll_interval = 0.002
    worker.start()

    def collect(i):
        return asyncio.run(asyncio.wait_for(continuous._generate_rollout_async(args, i, data), 3))

    try:
        assert waiting.wait(2)
        assert collect(0).samples[0][0][0].index == 0
        assert not release.is_set()
        worker.pause(drain=False)
        assert gate.begin(0) == []  # the tool is not a model request
        release.set()
        gate.commit(2, [2])
        worker.resume()
        second = collect(1)
        assert second.samples[0][0][0].loss_mask == [0, 1]
        assert second.samples[0][0][0].tokens == [10, 11, 11]
        assert calls[1] == 1
        assert second.metrics["bounded/stale_tokens"] == 2
    finally:
        release.set()
        worker.close()


def test_expired_sibling_discards_group_and_invalid_versions_raise():
    assert not filter_group([[sample(0, [1])], [sample(1, [3])]], 2, 3, 1, Counter())
    for bad in (None, True, "4"):
        with pytest.raises(ValueError):
            filter_group([sample(0, ["2"]), sample(1, [bad])], 2, 3, 1, Counter())


def test_refill_preserves_siblings_and_uses_one_version_old_tokens():
    gate = published()
    for v in (2, 3):
        gate.begin(0)
        gate.commit(v, [v])
    args = NS(rollout_global_dataset=True, n_samples_per_prompt=2, rollout_batch_size=1, num_rollout=3, max_policy_lag=1)
    groups = iter([[sample(0, [1]), sample(1, [3])], [sample(2, [2]), sample(3, [2, 3])]])
    limits = []
    worker = NS(running=True, error=None, queue_size=lambda: 0, get_completed_groups=lambda limit: [(1, next(groups))],
                set_group_limit=limits.append)
    data = NS(policy_gate=gate, consumers={"fully_async": worker})
    batch = asyncio.run(continuous._generate_rollout_async(args, 1, data))
    assert batch.metrics["bounded/dropped_groups"] == 1
    assert limits == [2]
    assert [(s.index, s.loss_mask) for s in batch.samples[0]] == [(2, [1]), (3, [1, 1])]


def test_publication_failure_never_resumes(monkeypatch):
    gate = published()
    remote = lambda f: NS(remote=f)
    group = object.__new__(actor_group.RayTrainGroup)
    group.args = NS(partial_rollout=True, custom_generate_function_path=SP_GENERATOR)
    group._rollout_manager = NS(begin_policy_update=remote(lambda: gate.begin(0)),
                                commit_policy_update=remote(lambda v: gate.commit(v, ["2", "1"])),
                                fail_policy_update=remote(gate.fail))
    group._actor_handlers = [NS(update_weights=remote(lambda: None), get_publication_state=remote(
        lambda: {"last_completed_publication": 2, "next_publication_version": 3}))]
    monkeypatch.setattr(actor_group.ray, "get", lambda x: x)
    with pytest.raises(RuntimeError, match="disagree"):
        group.update_weights()
    with pytest.raises(RuntimeError, match="publication failed"):
        asyncio.run(asyncio.wait_for(gate.enter("never"), 1))


def test_paused_time_excluded_but_real_timeout_still_cancels():
    async def scenario():
        gate = published()
        gate.begin(0)

        async def resume():
            await asyncio.sleep(0.08)
            gate.commit(2, [2])
            return 2

        assert await wait_episode(resume(), timeout=0.04, gate=gate) == 2
        with pytest.raises(asyncio.TimeoutError):
            await wait_episode(asyncio.sleep(2), timeout=0.02, gate=gate)

    asyncio.run(scenario())


@pytest.mark.parametrize("flag", ["--partial-rollout", "--extra-slime-arg=--partial-rollout"])
def test_native_grpo_launch_with_two_separate_gpus_on_one_node(flag):
    path = Path(__file__).resolve().parents[1] / "configs/qwen3_8b_joint_lora.yaml"
    options = ["--config", str(path), flag]
    with pytest.raises(ValueError, match="separate resident"):
        resolve_config(options)
    config, _, _ = resolve_config(options + ["--no-offload", "--no-colocate"])
    command = build_slime_command(config)
    assert any(arg.endswith("train.py") for arg in command)
    assert "--use-rollout-logprobs" in command and "--bounded-partial-rollout" not in command
    assert command.count("--partial-rollout") == 1
    assert command[command.index("--rollout-function-path") + 1] == CONTINUOUS_ROLLOUT
    node = {"Alive": True, "NodeID": "one", "NodeManagerAddress": "127.0.0.1", "Resources": {"GPU": 2, "CPU": 4}}
    assert _select_cluster_nodes(config, [node]) == {"actor": [node], "rollout": [node]}
    node["Resources"]["GPU"] = 1
    with pytest.raises(PreflightError):
        _select_cluster_nodes(config, [node])


def test_direct_native_sp_partial_cannot_fall_back_to_drain():
    args = NS(custom_generate_function_path=SP_GENERATOR, partial_rollout=True,
              rollout_function_path="slime.rollout.sglang_rollout.generate_rollout")
    resolve_sp_rollout(args)
    assert is_sp_partial_rollout(args) and args.use_rollout_logprobs
    assert args.rollout_function_path == CONTINUOUS_ROLLOUT
    args.rollout_function_path = "other.scheduler"
    with pytest.raises(ValueError, match="custom rollout scheduler"):
        resolve_sp_rollout(args)


def test_regular_sp_and_external_partial_stay_independent():
    path = Path(__file__).resolve().parents[1] / "configs/experiment_a_central.yaml"
    opts = ["--config", str(path)]
    sync = build_slime_command(resolve_config(opts)[0])
    assert "--colocate" in sync and "--partial-rollout" not in sync
    external = resolve_config(opts + ["--custom-generate-function", "other.generate", "--partial-rollout"])[0]
    command = build_slime_command(external)
    assert "--partial-rollout" in command and "--bounded-partial-rollout" not in command
    assert "--rollout-function-path" not in command
    assert not is_sp_partial_rollout(NS(partial_rollout=True, custom_generate_function_path="other.generate"))


def test_only_partial_rollout_switch_is_supported(tmp_path):
    path = tmp_path / "config.json"
    path.write_text('{"run_id":"test","partial_rollout":true,"colocate":false,"offload":false}')
    options = ["--config", str(path)]
    config = resolve_config(options)[0]
    assert config.sp_partial_rollout and build_slime_command(config).count("--partial-rollout") == 1
    assert not resolve_config(options + ["--no-partial-rollout"])[0].partial_rollout
    with pytest.raises(ValueError, match="Unknown option"):
        resolve_config(options + ["--bounded-partial-rollout"])
    path.write_text('{"run_id":"test","bounded_partial_rollout":true}')
    with pytest.raises(ValueError, match="Unknown training config"):
        resolve_config(options)
