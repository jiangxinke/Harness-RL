"""CPU coverage of complete-episode weight barriers and the production actor update method.

Manager hook names follow THUDM/slime 8ec3d9e slime/ray/rollout.py, with drain=True
for complete local episodes. AST loading removes imports/decorators, not method bodies.
"""

import ast
import asyncio
import copy
import json
import logging
import threading
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from slime.rollout import fully_async_rollout
from slime.utils.local_metrics import measure_phase
from slime.rollout.bounded import PolicyGate
from slime.utils.types import Sample

NUM_GPUS = 0
ROOT = Path(__file__).resolve().parents[1]


def load_methods(path, class_name, names, namespace):
    tree = ast.parse((ROOT / path).read_text())
    definition = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    methods = [
        copy.deepcopy(node) for node in definition.body if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    for method in methods:
        method.decorator_list = []
    definition.bases = []
    definition.decorator_list = []
    definition.body = methods or [ast.Pass()]
    module = ast.fix_missing_locations(ast.Module(body=[definition], type_ignores=[]))
    exec(compile(module, str(ROOT / path), "exec"), namespace)
    return namespace[class_name]


def remote(callback):
    return SimpleNamespace(remote=callback)


@pytest.mark.parametrize("r3", [False, True])
def test_replay_has_routes_before_training_with_rollout_logprobs(r3):
    stages = []
    env = {}

    def step(*args):
        stages.append(env["ROUTING_REPLAY_STAGE"])
        raise StopIteration

    actor = load_methods(
        "slime/slime/backends/megatron_utils/actor.py", "MegatronTrainRayActor", {"train_actor"},
        dict(RolloutBatch=dict, get_data_iterator=lambda _: [], timer=lambda _: nullcontext(),
             inverse_timer=lambda _: nullcontext(), os=SimpleNamespace(environ=env),
             compute_advantages_and_returns=lambda *_: None, log_rollout_data=lambda *_: None, train=step),
    )()
    actor.args = SimpleNamespace(use_rollout_routing_replay=r3, use_routing_replay=True,
        compute_advantages_and_returns=True, keep_old_actor=False, use_rollout_logprobs=True,
        get_mismatch_metrics=False, use_critic=False, kl_coef=0, loss_type="policy_loss")
    actor.weights_backuper = SimpleNamespace(backup_tags=set())
    actor._active_model_tag = "actor"
    actor._switch_model = lambda _: None
    actor.rollout_data_postprocess = actor.model = actor.optimizer = actor.opt_param_scheduler = None
    actor.fill_routing_replay = lambda *_: stages.append("rollout")
    actor.compute_log_prob = lambda *a, **kw: stages.append(env["ROUTING_REPLAY_STAGE"]) or {}
    with pytest.raises(StopIteration):
        actor.train_actor(0, {"num_microbatches": [1], "global_batch_sizes": [1]})
    assert stages == ["rollout" if r3 else "record", "replay_backward"]


class Worker:
    def __init__(self, events, paused=False, error=None):
        self.events = events
        self.paused = paused
        self.active = 1
        self.error = error
        self.ready = [object()]

    def pause(self, *, drain=False):
        self.events.append(("pause", drain))
        was_paused, self.paused = self.paused, True
        if self.error is not None:
            raise self.error
        if drain:
            self.active = 0
            self.events.append(("drained",))
        return was_paused

    def resume(self):
        self.events.append(("resume",))
        self.paused = False


def make_manager(worker=None, consumers=True):
    manager_type = load_methods(
        "slime/slime/ray/rollout.py",
        "RolloutManager",
        {"pause_rollout_admission", "resume_rollout_admission"},
        {"measure_phase": measure_phase},
    )
    manager = manager_type()
    manager.rollout_id = 7
    manager.data_source = SimpleNamespace()
    if consumers:
        manager.data_source.consumers = {} if worker is None else {"fully_async": worker}
    return manager


def test_bounded_publication_interrupts_only_requests_outliving_grace():
    gate = PolicyGate()
    gate.begin(0)
    gate.commit(1, ["1"])
    worker = Worker([])
    manager = load_methods(
        "slime/slime/ray/rollout.py", "RolloutManager",
        {"begin_policy_update", "commit_policy_update", "resume_rollout_admission"},
        dict(time=time, ray=SimpleNamespace(get=lambda values, timeout: values)),
    )()
    manager.data_source = SimpleNamespace(policy_gate=gate, consumers={"fully_async": worker})
    manager.args = SimpleNamespace(partial_rollout_grace_seconds=0.05)
    aborted = []

    def abort(rids):
        aborted.extend(rids)
        for rid in rids:
            assert gate.leave(rid)

    engine = SimpleNamespace(abort_rollout_requests=remote(abort), get_weight_version=remote(lambda: "2"))
    manager._get_updatable_server = lambda: SimpleNamespace(engines=[engine])
    for rid in ("fast", "slow"):
        assert asyncio.run(gate.enter(rid)) == 1
    timer = threading.Timer(0.005, gate.leave, args=("fast",))
    timer.start()
    manager.begin_policy_update()
    timer.join(1)
    assert aborted == ["slow"] and worker.events == [("pause", False)]
    assert worker.active == 1 and worker.paused
    assert gate.metrics()["grace_seconds"] >= 0.04
    manager.commit_policy_update(2)
    assert not worker.paused and gate.version == 2


def make_actor(
    worker=None,
    *,
    rank=0,
    legacy=False,
    error=None,
    offload=False,
    reconnect=False,
    new_engines=0,
    engines=True,
    debug=False,
    keep_old=False,
    interval=1,
    update=None,
):
    events = [] if worker is None else worker.events
    manager = make_manager(worker)
    handles = SimpleNamespace(
        get_updatable_engines_and_lock=remote(
            lambda: (["engine"] if engines else [], None, new_engines, [1], [0], [{}])
        ),
        clear_updatable_num_new_engines=remote(lambda: events.append(("clear_engines",))),
    )
    if not legacy:
        for name in ("pause_rollout_admission", "resume_rollout_admission"):
            method = getattr(manager, name, None)
            if method is not None:
                setattr(handles, name, remote(method))
    engine_weight = torch.tensor(0.0)

    def publish():
        events.append(("update", rank))
        if worker is not None and rank == 0 and not legacy and update is None:
            assert worker.paused and worker.active == 0
        if update is not None:
            update()
        if error is not None:
            raise error
        engine_weight.fill_(1.0)

    namespace = dict(
        measure_phase=measure_phase,
        ray=SimpleNamespace(get=lambda value: value),
        dist=SimpleNamespace(get_rank=lambda: rank, barrier=lambda **kwargs: events.append(("barrier",))),
        get_gloo_group=lambda: None,
        reload_process_groups=lambda: events.append(("reload_groups",)),
        destroy_process_groups=lambda: events.append(("destroy_groups",)),
        torch_memory_saver=SimpleNamespace(disable=nullcontext),
        nullcontext=nullcontext,
        print_memory=lambda text: None,
        logger=logging.getLogger(__name__),
    )
    actor_type = load_methods(
        "slime/slime/backends/megatron_utils/actor.py", "MegatronTrainRayActor", {"update_weights"}, namespace
    )
    actor = actor_type()
    actor.args = SimpleNamespace(
        debug_train_only=debug,
        debug_rollout_only=False,
        use_fault_tolerance=False,
        offload_train=offload or reconnect,
        use_critic=reconnect,
        colocate=False,
        keep_old_actor=keep_old,
        update_weights_interval=interval,
    )
    actor.rollout_manager = handles
    actor.weight_updater = SimpleNamespace(
        update_weights=publish, connect_rollout_engines=lambda *args, **kwargs: events.append(("connect",))
    )
    actor.wake_up = lambda: events.append(("wake",))
    actor.sleep = lambda: events.append(("sleep",))
    actor.weights_backuper = SimpleNamespace(
        copy=lambda **kwargs: events.append(("copy",)), backup=lambda tag: events.append(("backup", tag))
    )
    return actor, manager, events, engine_weight


@pytest.mark.parametrize("paused", [False, True])
def test_manager_drains_without_consuming_ready_groups_and_restores_prior_state(paused):
    events = []
    worker = Worker(events, paused=paused)
    manager = make_manager(worker)
    ready = worker.ready.copy()

    was_paused = manager.pause_rollout_admission()

    assert was_paused is paused
    assert worker.paused and worker.active == 0
    assert worker.ready == ready
    manager.resume_rollout_admission(was_paused)
    assert worker.paused is paused
    assert events == [("pause", True), ("drained",)] + ([] if paused else [("resume",)])


@pytest.mark.parametrize("consumers", [False, True])
def test_manager_initial_sync_has_no_consumer_side_effect(consumers):
    manager = make_manager(consumers=consumers)

    assert manager.pause_rollout_admission() is True
    manager.resume_rollout_admission(True)
    manager.resume_rollout_admission(False)


def test_manager_nested_pause_keeps_outer_weight_barrier_held():
    worker = Worker([])
    manager = make_manager(worker)

    outer = manager.pause_rollout_admission()
    inner = manager.pause_rollout_admission()
    manager.resume_rollout_admission(inner)

    assert outer is False and inner is True
    assert worker.paused
    manager.resume_rollout_admission(outer)
    assert not worker.paused
    assert worker.events.count(("resume",)) == 1


@pytest.mark.parametrize("paused", [False, True])
def test_manager_pause_failure_restores_prior_admission(paused):
    error = RuntimeError("drain failed")
    worker = Worker([], paused=paused, error=error)
    manager = make_manager(worker)

    with pytest.raises(RuntimeError, match="drain failed") as caught:
        manager.pause_rollout_admission()

    assert caught.value is error
    assert worker.paused is paused
    assert worker.events.count(("resume",)) == int(not paused)


@pytest.mark.parametrize("paused", [False, True])
@pytest.mark.parametrize("fail", [False, True])
def test_actor_drains_before_update_and_restores_on_success_or_failure(paused, fail):
    worker = Worker([], paused=paused)
    error = RuntimeError("updater failed") if fail else None
    actor, _, events, engine_weight = make_actor(worker, error=error)

    if fail:
        with pytest.raises(RuntimeError, match="updater failed") as caught:
            actor.update_weights()
        assert caught.value is error
    else:
        actor.update_weights()

    assert events[:3] == [("pause", True), ("drained",), ("update", 0)]
    assert worker.paused is paused
    assert events.count(("resume",)) == int(not paused)
    assert engine_weight.item() == int(not fail)
    assert ("barrier",) not in events


def test_nonzero_rank_leaves_consumer_coordination_to_rank_zero():
    worker = Worker([])
    actor, _, events, _ = make_actor(worker, rank=1)

    actor.update_weights()

    assert events == [("update", 1)]
    assert not worker.paused


@pytest.mark.parametrize("paused", [False, True])
def test_actor_drain_failure_does_not_enter_updater(paused):
    error = RuntimeError("drain failed")
    worker = Worker([], paused=paused, error=error)
    actor, _, events, engine_weight = make_actor(worker)

    with pytest.raises(RuntimeError, match="drain failed") as caught:
        actor.update_weights()

    assert caught.value is error
    assert worker.paused is paused
    assert not any(event[0] == "update" for event in events)
    assert engine_weight.item() == 0


def test_actor_inner_pause_does_not_release_outer_disk_reload_barrier():
    worker = Worker([])
    actor, manager, events, _ = make_actor(worker)
    outer = manager.pause_rollout_admission()

    actor.update_weights()

    assert worker.paused
    assert ("resume",) not in events
    manager.resume_rollout_admission(outer)
    assert not worker.paused
    assert events.count(("resume",)) == 1


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("offload", [False, True])
def test_old_managers_and_first_sync_remain_compatible(legacy, offload):
    actor, _, events, engine_weight = make_actor(legacy=legacy, offload=offload)

    actor.update_weights()

    assert engine_weight.item() == 1
    assert not any(event[0] in {"pause", "resume"} for event in events)
    if offload:
        assert events == [("reload_groups",), ("update", 0), ("destroy_groups",)]


@pytest.mark.parametrize("options", [dict(debug=True), dict(engines=False)])
def test_skipped_updates_leave_consumer_untouched(options):
    worker = Worker([])
    actor, _, events, _ = make_actor(worker, **options)

    actor.update_weights()

    assert events == []
    assert not worker.paused


@pytest.mark.parametrize("reconnect", [False, True])
@pytest.mark.parametrize("interval", [1, 3])
def test_reconnect_and_old_actor_backup_keep_existing_order(reconnect, interval):
    worker = Worker([])
    actor, _, events, _ = make_actor(worker, reconnect=reconnect, new_engines=1, keep_old=True, interval=interval)

    actor.update_weights()

    assert events.index(("connect",)) < events.index(("update", 0))
    assert events.index(("drained",)) < events.index(("update", 0)) < events.index(("resume",))
    expected_backup = ("backup", "rollout_actor" if interval == 1 else "old_actor")
    assert expected_backup in events
    if reconnect:
        assert events[0] == ("wake",)
        assert events[-1] == ("sleep",)


def test_live_episode_finishes_before_weight_publication_without_tool_replay(monkeypatch):
    monkeypatch.setattr(fully_async_rollout, "GenerateState", lambda args: SimpleNamespace(sampling_params={}))
    entered, finish_episode, published, next_completed = (threading.Event() for _ in range(4))
    engine_weight = torch.tensor(0)
    tool_calls = Counter()
    counter = 0

    def get_samples(count):
        nonlocal counter
        samples = [Sample(index=2 * counter + offset, group_index=counter) for offset in range(2)]
        counter += 1
        return [samples]

    async def generate(args, samples, **kwargs):
        index = samples[0].index
        tool_calls[index] += 1
        first_version = engine_weight.item()
        entered.set()
        while not finish_episode.is_set():
            await asyncio.sleep(0.001)
        for sample in samples:
            sample.weight_versions = [str(first_version), str(engine_weight.item())]
            sample.status = Sample.Status.COMPLETED
            sample.reward = 1.0
        if index:
            next_completed.set()
        return samples

    monkeypatch.setattr(fully_async_rollout, "generate_and_rm_group", generate)
    worker = fully_async_rollout.AsyncRolloutWorker(
        SimpleNamespace(n_samples_per_prompt=1), SimpleNamespace(get_samples=get_samples), concurrency=1
    )
    worker.events = []
    worker.poll_interval = 0.001
    worker.start()
    errors = []

    def publish():
        engine_weight.fill_(1)
        published.set()

    actor, _, _, _ = make_actor(worker, update=publish)

    def update_weights():
        try:
            actor.update_weights()
        except Exception as error:
            errors.append(error)

    updater = threading.Thread(target=update_weights, daemon=True)
    try:
        assert entered.wait(2)
        updater.start()
        assert not published.wait(0.05), "weights changed while an episode still had a live tool turn"
        finish_episode.set()
        updater.join(2)
        assert not updater.is_alive()
        assert not errors
        assert published.is_set()
        completed = worker.get_completed_groups(limit=1)
        assert len(completed) == 1
        assert all(sample.weight_versions == ["0", "0"] for sample in completed[0][1])
        assert next_completed.wait(2)
        worker.pause(drain=True)
        fresh = worker.get_completed_groups(limit=1)
        assert all(sample.weight_versions == ["1", "1"] for sample in fresh[0][1])
        assert tool_calls == {0: 1, 2: 1}
        assert not torch.cuda.is_initialized()
    finally:
        finish_episode.set()
        if updater.ident is not None:
            updater.join(2)
        worker.close()


def test_phase_timing_separates_drain_and_failed_backend_without_changing_admission(tmp_path, monkeypatch):
    path = tmp_path / "metrics.jsonl"
    monkeypatch.setenv("SLIME_METRICS_JSONL", str(path))
    worker = Worker([])
    actor, _, _, _ = make_actor(worker, error=RuntimeError("updater failed"))
    actor.weight_updater.weight_version = 4
    with pytest.raises(RuntimeError, match="updater failed"):
        actor.update_weights()
    assert not worker.paused

    drain, backend = [json.loads(line)["metrics"] for line in path.read_text().splitlines()]
    assert drain["phase/generation_id"] == 7
    assert drain["perf/weight_drain_time"] >= 0
    assert backend["phase/prior_weight_version"] == 4
    assert backend["perf/weight_backend_time"] >= 0
    assert backend["perf/weight_backend_failed"] == 1


def test_phase_log_write_error_preserves_original_weight_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("SLIME_METRICS_JSONL", str(tmp_path))
    error = RuntimeError("updater failed")
    worker = Worker([])
    actor, _, _, _ = make_actor(worker, error=error)
    with pytest.raises(RuntimeError) as caught:
        actor.update_weights()
    assert caught.value is error
    assert not worker.paused
