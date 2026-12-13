"""Exercise the production async driver with CPU tensors and ordered RPC doubles."""

import copy
import importlib.util
import json
import sys
import types
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from slime.utils.types import Sample

NUM_GPUS = 0
ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def modules(monkeypatch):
    imports = {
        "ray": dict(get=lambda value: value),
        "slime.ray.placement_group": dict(
            create_placement_groups=None, create_rollout_manager=None, create_training_models=None
        ),
        "slime.utils.arguments": dict(parse_args=None),
        "slime.utils.logging_utils": dict(
            configure_logger=lambda: None, finish_tracking=lambda args: None, init_tracking=lambda args: None
        ),
        "slime.utils.data": dict(Dataset=None),
        "slime.utils.processing_utils": dict(load_processor=None, load_tokenizer=None),
    }
    for name, attributes in imports.items():
        module = types.ModuleType(name)
        vars(module).update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    driver = load_module("async_checkpoint_driver", ROOT / "slime/train_async.py")
    source = load_module("async_checkpoint_source", ROOT / "slime/slime/rollout/data_source.py")
    return driver, source


class Future:
    def __init__(self, callback, predecessor=None):
        self.callback = callback
        self.predecessor = predecessor
        self.done = False
        self.result = None

    def run(self):
        # Ordered actor calls execute once. An earlier exception belongs to its
        # own ObjectRef, not every later call on that actor (including dispose).
        if not self.done:
            if self.predecessor is not None:
                self.predecessor.run()
            self.error = None
            try:
                self.result = self.callback()
            except Exception as error:
                self.error = error
            self.done = True

    def get(self):
        self.run()
        if self.error is not None:
            raise self.error
        return self.result


def resolve(value):
    if isinstance(value, Future):
        return value.get()
    if isinstance(value, list):
        return [resolve(item) for item in value]
    return value


class StopAfterCheckpoint(Exception):
    pass


class Consumer:
    def __init__(self, runtime):
        self.runtime = runtime
        self.ready = []
        self.paused = False

    def pause(self):
        previous, self.paused = self.paused, True
        return previous

    def resume(self):
        self.paused = False

    def state_dict(self):
        assert self.paused
        return dict(ready=copy.deepcopy(self.ready))

    def load_state_dict(self, state):
        self.ready = copy.deepcopy(state["ready"])

    def close(self):
        self.paused = True

    def take(self):
        while len(self.ready) < self.runtime.depth:
            self.ready.append(self.runtime.fresh_group())
        return self.ready.pop(0)


class Actor:
    def __init__(self, runtime, role, resume):
        self.runtime = runtime
        self.role = role
        self.weight = torch.tensor(0.0)
        self.trained = []
        if resume is not None and (path := self.path(resume)).exists():
            self.weight = torch.load(path, weights_only=True)

    def path(self, rollout_id):
        return self.runtime.directory / f"{self.role}-{rollout_id}.pt"

    def create(self):
        self.runtime.events.append(("create", self.role))

    def async_train(self, rollout_id, batch, external_data=None):
        def train():
            resolve(external_data)
            self.trained.append((rollout_id, [sample.index for sample in batch]))
            self.runtime.events.append(("train", self.role, rollout_id))
            self.weight += 1
            return dict(values=[self.weight.clone()]) if self.role == "critic" else None

        return [Future(train)]

    def save_model(self, rollout_id, force_sync=False):
        self.runtime.events.append(("save_model", self.role, rollout_id, force_sync))
        if self.runtime.fail_save == self.role:
            raise RuntimeError("model save failed")
        torch.save(self.weight, self.path(rollout_id))

    def update_weights(self):
        assert all(future.done for future in self.runtime.generations)
        self.runtime.publications += 1
        self.runtime.engine_weight = self.weight.clone()
        self.runtime.events.append(("publish", self.weight.item(), self.runtime.publications))


class Runtime:
    def __init__(self, modules, directory, *, depth=0, eager=False, resume=None, stop=None, fail_save=None, **options):
        self.driver, source_module = modules
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        self.depth, self.eager, self.stop, self.fail_save = depth, eager, stop, fail_save
        self.events, self.generations, self.generated = [], [], []
        self.publications = 0
        self.engine_weight = torch.tensor(-1.0)
        self.last_rpc = None
        self.consumer = None
        values = dict(
            colocate=False,
            release_train=False,
            start_rollout_id=0 if resume is None else resume + 1,
            num_rollout=6,
            use_critic=False,
            num_critic_only_steps=0,
            save_interval=2,
            update_weights_interval=2,
            rollout_global_dataset=True,
            eval_interval=None,
            skip_eval_before_train=False,
            check_weight_update_equal=False,
            prompt_data=None,
            n_samples_per_prompt=2,
            buffer_filter_path=None,
            save=str(directory),
            load=str(directory) if resume is not None else None,
            rollout_shuffle=False,
        )
        self.args = SimpleNamespace(**(values | options))
        self.source = source_module.RolloutDataSourceWithBuffer(self.args)
        self.source.dataset = Dataset()
        self.actor = Actor(self, "actor", resume)
        self.critic = Actor(self, "critic", resume) if self.args.use_critic else None
        self.manager = SimpleNamespace(
            **{
                name: SimpleNamespace(remote=self.remote(name))
                for name in ("generate", "save", "eval", "dispose", "check_weights")
            }
        )

    def remote(self, name):
        def submit(*args, **kwargs):
            self.events.append(("submit", name, *args))
            future = Future(lambda: getattr(self, name)(*args, **kwargs), self.last_rpc)
            self.last_rpc = future
            if name == "generate":
                self.generations.append(future)
            if self.eager:
                future.get()
            return future

        return submit

    def fresh_group(self):
        group = self.source.get_samples(1)[0]
        for sample in group:
            sample.weight_versions = [f"publication-{self.publications}"]
            sample.metadata = dict(generated_weight=self.engine_weight.item())
        return group

    def generate(self, rollout_id):
        if self.depth:
            if self.consumer is None:
                self.consumer = Consumer(self)
                self.source.register_consumer("async-test", self.consumer)
            group = self.consumer.take()
        else:
            group = self.fresh_group()
        self.generated.append((rollout_id, copy.deepcopy(group)))
        self.events.append(("generate", rollout_id))
        return group

    def save(self, rollout_id):
        self.source.save(rollout_id)
        self.events.append(("save_source", rollout_id))
        if rollout_id == self.stop:
            raise StopAfterCheckpoint

    def eval(self, rollout_id):
        assert self.engine_weight.item() == self.actor.weight.item()
        self.events.append(("eval", rollout_id))

    def check_weights(self, action):
        assert action == "compare"
        torch.testing.assert_close(self.engine_weight, self.actor.weight, rtol=0, atol=0)
        self.events.append(("compare",))

    def dispose(self):
        self.source.close()
        self.events.append(("dispose",))

    def run(self, monkeypatch):
        fetched = set()

        def get(value, *, timeout=None):
            if timeout is not None:
                self.events.append(("bounded_wait", timeout))
            if value in self.generations:
                assert value not in fetched, "the driver fetched the same rollout twice"
                fetched.add(value)
            return resolve(value)

        monkeypatch.setattr(self.driver.ray, "get", get)
        monkeypatch.setattr(self.driver, "create_placement_groups", lambda args: dict(rollout=None))
        monkeypatch.setattr(self.driver, "create_rollout_manager", lambda args, pg: (self.manager, 4))

        def create_models(args, pgs, manager):
            if args.load is not None:
                self.source.load(args.start_rollout_id - 1)
            return self.actor, self.critic

        monkeypatch.setattr(self.driver, "create_training_models", create_models)
        self.driver.train(self.args)


class Dataset:
    def __init__(self):
        self.samples = [Sample(prompt=f"prompt-{index}") for index in range(64)]

    def __len__(self):
        return len(self.samples)


def trained_indices(runtime):
    model = runtime.critic if runtime.critic is not None else runtime.actor
    return [index for _, batch in model.trained for index in batch]


def test_managed_resume_rejects_source_failure_after_async_model_commit(modules, monkeypatch, tmp_path):
    from slime_plugins.stackplanner import cli

    runtime = Runtime(modules, tmp_path / "checkpoint", depth=3)
    save_model = runtime.actor.save_model
    save_tensor = torch.save

    def commit_model(rollout_id, force_sync=False):
        save_model(rollout_id, force_sync=force_sync)
        (runtime.directory / "latest_checkpointed_iteration.txt").write_text(f"{rollout_id}\n")

    def fail_source_save(state, path, *args, **kwargs):
        if "global_dataset_state_dict_" in str(path):
            raise OSError("synthetic datasource save failure")
        return save_tensor(state, path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(runtime.actor, "save_model", commit_model)
        patch.setattr(torch, "save", fail_source_save)
        with pytest.raises(OSError, match="datasource save failure"):
            runtime.run(patch)

    assert trained_indices(runtime) == [0, 1, 2, 3]
    assert torch.load(runtime.actor.path(1), weights_only=True).item() == 2
    assert (runtime.directory / "latest_checkpointed_iteration.txt").read_text() == "1\n"
    assert not (runtime.directory / "rollout/global_dataset_state_dict_1.pt").exists()

    raw = cli._read_mapping(ROOT / "configs/experiment_a_central.yaml")
    raw.update(run_id="incomplete-resume", output_root=str(tmp_path),
               resume_from=str(runtime.directory), extra_slime_args=[])
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(raw))
    config, _, _ = cli.resolve_config(["--config", str(config_path)])
    with pytest.raises(ValueError, match="matching global dataset checkpoint state"):
        cli.build_slime_command(config)


@pytest.mark.parametrize("eager", [False, True])
@pytest.mark.parametrize("depth", [0, 3])
@pytest.mark.parametrize("critic_only", [None, 2])
@pytest.mark.parametrize("interval", [1, 2, 3])
def test_resume_preserves_consumed_and_prefetched_groups(
    modules, monkeypatch, tmp_path, eager, depth, critic_only, interval
):
    options = dict(
        use_critic=critic_only is not None, num_critic_only_steps=critic_only or 0, update_weights_interval=interval
    )
    reference = Runtime(modules, tmp_path / "reference", depth=depth, eager=eager, **options)
    reference.run(monkeypatch)
    interrupted = Runtime(modules, tmp_path / "resumed", depth=depth, eager=eager, stop=1, **options)
    with pytest.raises(StopAfterCheckpoint):
        interrupted.run(monkeypatch)

    state = torch.load(tmp_path / "resumed/rollout/global_dataset_state_dict_1.pt", weights_only=False)
    saved_queue = state["consumers"].get("async-test", {}).get("ready", [])
    assert state["sample_offset"] == 2 + len(saved_queue)
    consumed = trained_indices(interrupted)
    queued = [sample.index for group in saved_queue for sample in group]
    assert not set(consumed) & set(queued)
    assert sorted(consumed + queued) == list(range(state["sample_index"]))

    resumed = Runtime(modules, tmp_path / "resumed", depth=depth, eager=eager, resume=1, **options)
    resumed.run(monkeypatch)

    actual = consumed + trained_indices(resumed)
    assert actual == trained_indices(reference) == list(range(12))
    assert Counter(actual) == Counter(range(12))
    if saved_queue:
        restored_group = resumed.generated[0][1]
        assert [sample.to_dict() for sample in restored_group] == [sample.to_dict() for sample in saved_queue[0]]
    torch.testing.assert_close(resumed.actor.weight, reference.actor.weight, rtol=0, atol=0)
    if resumed.critic is not None:
        torch.testing.assert_close(resumed.critic.weight, reference.critic.weight, rtol=0, atol=0)
    assert not torch.cuda.is_initialized()


def test_dataset_snapshot_follows_synchronous_model_checkpoint(modules, monkeypatch, tmp_path):
    runtime = Runtime(modules, tmp_path)
    runtime.run(monkeypatch)

    for event in runtime.events:
        if event[0] == "save_model":
            assert event[3] is True
            save_index = runtime.events.index(("save_source", event[2]))
            assert runtime.events.index(event) < save_index
            next_submit = ("submit", "generate", event[2] + 1)
            if next_submit in runtime.events:
                assert save_index < runtime.events.index(next_submit)


@pytest.mark.parametrize("interval", [1, 2, 3])
@pytest.mark.parametrize("eager", [False, True])
@pytest.mark.parametrize("eval_interval", [None, 2])
def test_default_prefetch_keeps_real_generation_weights(modules, monkeypatch, tmp_path, interval, eager, eval_interval):
    runtime = Runtime(
        modules,
        tmp_path,
        eager=eager,
        save_interval=None,
        update_weights_interval=interval,
        check_weight_update_equal=True,
        eval_interval=eval_interval,
    )
    runtime.run(monkeypatch)

    for rollout_id, group in runtime.generated:
        # Prefetch starts before the preceding update. Aligned eval and periodic
        # boundaries publish once, and no generation is relabelled or replayed.
        publications = [0] + [
            step for step in range(1, rollout_id) if step % interval == 0 or (eval_interval and step % eval_interval == 0)
        ]
        for sample in group:
            assert sample.metadata["generated_weight"] == publications[-1]
            assert sample.weight_versions == [f"publication-{len(publications)}"]
        if rollout_id:
            assert runtime.events.index(("submit", "generate", rollout_id)) < runtime.events.index(
                ("train", "actor", rollout_id - 1)
            )
    assert trained_indices(runtime) == list(range(12))
    assert runtime.events[-1] == ("dispose",)


@pytest.mark.parametrize("eval_interval,steps", [(2, 2), (8, 4)])
def test_only_last_eval_publishes_latest_actor(modules, monkeypatch, tmp_path, eval_interval, steps):
    runtime = Runtime(
        modules, tmp_path, num_rollout=steps, update_weights_interval=5,
        eval_interval=eval_interval, skip_eval_before_train=True,
    )
    runtime.run(monkeypatch)

    assert [event for event in runtime.events if event[0] == "eval"] == [("eval", steps - 1)]
    assert runtime.publications == 2
    assert runtime.engine_weight.item() == steps


@pytest.mark.parametrize("role", ["actor", "critic"])
def test_model_save_failure_never_advances_dataset_checkpoint(modules, monkeypatch, tmp_path, role):
    runtime = Runtime(modules, tmp_path, fail_save=role, use_critic=role == "critic")

    with pytest.raises(RuntimeError, match="model save failed"):
        runtime.run(monkeypatch)

    assert not list(tmp_path.glob("rollout/*.pt"))


@pytest.mark.parametrize("steps,start,skip,expected", [
    (0, 0, False, [0]), (0, 0, True, [0]), (1, 0, False, [0]), (1, 0, True, []), (2, 1, False, []),
])
def test_async_initial_eval_follows_weight_check_before_first_generation(
    modules, monkeypatch, tmp_path, steps, start, skip, expected
):
    runtime = Runtime(
        modules, tmp_path, num_rollout=steps, start_rollout_id=start, save_interval=None, eval_interval=4,
        skip_eval_before_train=skip, check_weight_update_equal=True,
    )
    runtime.run(monkeypatch)

    assert [event[1] for event in runtime.events if event[0] == "eval"] == expected
    if expected:
        assert runtime.events.index(("compare",)) < runtime.events.index(("eval", 0))
        if steps:
            assert runtime.events.index(("eval", 0)) < runtime.events.index(("submit", "generate", 0))
    assert [rid for rid, _ in runtime.generated] == list(range(start, steps))


def test_empty_training_range_does_not_consume_a_batch(modules, monkeypatch, tmp_path):
    runtime = Runtime(modules, tmp_path, start_rollout_id=6)
    runtime.run(monkeypatch)

    assert runtime.generated == []
    assert not runtime.generations
    assert runtime.source.sample_index == 0


@pytest.mark.parametrize("global_dataset", [False, True])
def test_release_train_preserves_every_batch(modules, monkeypatch, tmp_path, global_dataset):
    runtime = Runtime(modules, tmp_path, release_train=True, rollout_global_dataset=global_dataset)
    runtime.run(monkeypatch)

    assert trained_indices(runtime) == list(range(12))
    assert sum(event == ("create", "actor") for event in runtime.events) == 6
    assert all(event[3] for event in runtime.events if event[0] == "save_model")


@pytest.mark.parametrize("release_train", [False, True])
@pytest.mark.parametrize("use_critic", [False, True])
def test_final_rollout_is_saved_once_and_resume_consumes_nothing(
    modules, monkeypatch, tmp_path, release_train, use_critic
):
    options = dict(
        release_train=release_train, use_critic=use_critic, num_rollout=5, save_interval=8, update_weights_interval=3
    )
    runtime = Runtime(modules, tmp_path, **options)
    runtime.run(monkeypatch)

    assert trained_indices(runtime) == list(range(10))
    for model in (runtime.actor, runtime.critic):
        if model is not None:
            assert [rollout_id for rollout_id, _ in model.trained] == list(range(5))
            assert ("save_model", model.role, 4, True) in runtime.events
            torch.testing.assert_close(torch.load(model.path(4), weights_only=True), model.weight, rtol=0, atol=0)
    assert runtime.events.count(("save_source", 4)) == 1
    state = torch.load(tmp_path / "rollout/global_dataset_state_dict_4.pt", weights_only=False)
    assert state["sample_offset"] == 5
    assert state["sample_index"] == 10
    if not release_train:
        assert [event[1] for event in runtime.events if event[0] == "save_source"] == [3, 4]

    resumed = Runtime(modules, tmp_path, resume=4, **options)
    resumed.run(monkeypatch)

    assert resumed.generated == []
    assert not resumed.generations
    assert trained_indices(resumed) == []
    assert resumed.source.sample_offset == 5
    assert not any(event[0] == "save_model" for event in resumed.events)


def test_model_only_checkpoints_retain_overlap_and_async_save(modules, monkeypatch, tmp_path):
    runtime = Runtime(modules, tmp_path, rollout_global_dataset=False)
    runtime.run(monkeypatch)

    assert ("save_model", "actor", 1, False) in runtime.events
    assert ("save_model", "actor", 5, True) in runtime.events
    assert not any(event[0] == "save_source" for event in runtime.events)
    for rollout_id in range(1, 6):
        assert runtime.events.index(("submit", "generate", rollout_id)) < runtime.events.index(
            ("train", "actor", rollout_id - 1)
        )


def test_failed_prefetch_does_not_publish_new_weights(modules, monkeypatch, tmp_path):
    path = tmp_path / "metrics.jsonl"
    monkeypatch.setenv("SLIME_METRICS_JSONL", str(path))
    runtime = Runtime(modules, tmp_path, num_rollout=3, save_interval=None, update_weights_interval=1)
    generate = runtime.generate
    attempts = []

    def fail(rollout_id):
        attempts.append(rollout_id)
        if rollout_id == 1:
            raise RuntimeError("prefetch failed")
        return generate(rollout_id)

    monkeypatch.setattr(runtime, "generate", fail)
    with pytest.raises(RuntimeError, match="prefetch failed"):
        runtime.run(monkeypatch)
    assert runtime.publications == 1
    assert len(runtime.actor.trained) == 1
    assert attempts == [0, 1]
    assert runtime.events[-1] == ("dispose",)
    assert json.loads(path.read_text().splitlines()[-1])["metrics"]["perf/prefetch_wait_failed"] == 1


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_failed_training_disposes_after_pending_generation_without_masking_error(
    modules, monkeypatch, tmp_path, cleanup_fails
):
    runtime = Runtime(modules, tmp_path, save_interval=None)
    original = RuntimeError("optimizer failed")

    def fail(*args):
        raise original

    def dispose():
        runtime.events.append(("dispose",))
        if cleanup_fails:
            raise TimeoutError("worker drain timed out")

    monkeypatch.setattr(runtime.actor, "async_train", fail)
    monkeypatch.setattr(runtime, "dispose", dispose)
    monkeypatch.setattr(runtime.driver, "finish_tracking", lambda args: runtime.events.append(("finish",)))
    with pytest.raises(RuntimeError) as caught:
        runtime.run(monkeypatch)

    assert caught.value is original
    assert runtime.publications == 1
    assert [rid for rid, _ in runtime.generated] == [0, 1]
    assert runtime.events[-2:] == [("dispose",), ("finish",)]
    assert any(event[0] == "bounded_wait" and 0 < event[1] < 60 for event in runtime.events)


def test_dispose_error_propagates_after_successful_training(modules, monkeypatch, tmp_path):
    runtime = Runtime(modules, tmp_path, num_rollout=1, save_interval=None)

    def fail():
        raise RuntimeError("dispose failed")

    monkeypatch.setattr(runtime, "dispose", fail)
    monkeypatch.setattr(runtime.driver, "finish_tracking", lambda args: runtime.events.append(("finish",)))
    with pytest.raises(RuntimeError, match="dispose failed"):
        runtime.run(monkeypatch)
    assert runtime.events[-1] == ("finish",)


def test_timing_records_cover_last_checkpoint_and_separate_prefetch_wait(modules, monkeypatch, tmp_path):
    path = tmp_path / "metrics.jsonl"
    monkeypatch.setenv("SLIME_METRICS_JSONL", str(path))
    runtime = Runtime(modules, tmp_path, num_rollout=2, save_interval=2, update_weights_interval=1)
    runtime.run(monkeypatch)

    rows = [json.loads(line)["metrics"] for line in path.read_text().splitlines()]
    assert [row["phase/rollout_id"] for row in rows] == [0, 0, 0, 0, 1, 1]
    for row, phase in zip(
        rows,
        ["initial_weight_publish", "rollout_wait", "prefetch_wait", "weight_publish", "checkpoint", "weight_publish"],
        strict=True,
    ):
        assert row[f"perf/{phase}_time"] >= 0
        assert "train/step" not in row and "rollout/step" not in row


@pytest.mark.parametrize("use_critic", [False, True])
def test_sync_driver_global_dataset_forces_nonfinal_model_save(
    modules, monkeypatch, tmp_path, use_critic
):
    _, source_module = modules
    sync_driver = load_module("sync_checkpoint_driver", ROOT / "slime/train.py")
    runtime = Runtime(
        (sync_driver, source_module),
        tmp_path,
        stop=1,
        num_rollout=4,
        save_interval=2,
        use_critic=use_critic,
        offload_train=False,
        offload_rollout=False,
        skip_eval_before_train=True,
    )
    runtime.actor.clear_memory = lambda: None
    with pytest.raises(StopAfterCheckpoint):
        runtime.run(monkeypatch)

    assert ("save_model", "actor", 1, True) in runtime.events
    if use_critic:
        assert ("save_model", "critic", 1, True) in runtime.events
    assert trained_indices(runtime) == [0, 1, 2, 3]
    state = torch.load(
        tmp_path / "rollout/global_dataset_state_dict_1.pt", weights_only=False
    )
    assert state["sample_index"] == 4 and state["sample_offset"] == 2
    for event in runtime.events:
        if event[0] == "save_model":
            assert runtime.events.index(event) < runtime.events.index(
                ("save_source", 1)
            )


@pytest.mark.parametrize("option,expected", [
    (None, True), ("keep_old_actor", True), ("use_rollout_logprobs", False), ("use_tis", False),
])
def test_async_warns_once_about_uncorrected_prefetch(modules, monkeypatch, tmp_path, caplog, option, expected):
    flags = {option: True} if option else {}
    runtime = Runtime(modules, tmp_path, num_rollout=3, save_interval=None, loss_type="policy_loss", **flags)
    runtime.run(monkeypatch)
    assert caplog.text.count("without behavior correction") == int(expected)
    assert trained_indices(runtime) == list(range(6))


def test_async_rejects_adapter_only_publication_before_allocation(modules, monkeypatch, tmp_path):
    runtime = Runtime(modules, tmp_path, actor_lora_sync="adapter")
    with pytest.raises(ValueError, match="merged LoRA"):
        runtime.run(monkeypatch)
    assert not runtime.events
