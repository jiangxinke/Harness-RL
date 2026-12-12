"""Exercise the production async driver with CPU tensors and ordered RPC doubles."""

import copy
import importlib.util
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

    def get(self):
        if not self.done:
            if self.predecessor is not None:
                self.predecessor.get()
            self.result = self.callback()
            self.done = True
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
        self.events.append(("eval", rollout_id))

    def check_weights(self, action):
        assert action == "compare"
        torch.testing.assert_close(self.engine_weight, self.actor.weight, rtol=0, atol=0)
        self.events.append(("compare",))

    def dispose(self):
        self.source.close()
        self.events.append(("dispose",))

    def run(self, monkeypatch):
        monkeypatch.setattr(self.driver.ray, "get", resolve)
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
def test_default_prefetch_keeps_real_generation_weights(modules, monkeypatch, tmp_path, interval, eager):
    runtime = Runtime(
        modules,
        tmp_path,
        eager=eager,
        save_interval=None,
        update_weights_interval=interval,
        check_weight_update_equal=True,
        eval_interval=2,
    )
    runtime.run(monkeypatch)

    for rollout_id, group in runtime.generated:
        updates = max(0, rollout_id - 1) // interval
        for sample in group:
            assert sample.metadata["generated_weight"] == updates * interval
            assert sample.weight_versions == [f"publication-{updates + 1}"]
        if rollout_id:
            assert runtime.events.index(("submit", "generate", rollout_id)) < runtime.events.index(
                ("train", "actor", rollout_id - 1)
            )
    assert trained_indices(runtime) == list(range(12))
    assert runtime.events[-1] == ("dispose",)


@pytest.mark.parametrize("role", ["actor", "critic"])
def test_model_save_failure_never_advances_dataset_checkpoint(modules, monkeypatch, tmp_path, role):
    runtime = Runtime(modules, tmp_path, fail_save=role, use_critic=role == "critic")

    with pytest.raises(RuntimeError, match="model save failed"):
        runtime.run(monkeypatch)

    assert not list(tmp_path.glob("rollout/*.pt"))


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
