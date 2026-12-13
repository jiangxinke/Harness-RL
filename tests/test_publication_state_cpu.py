"""Publication snapshots use production actor/group/checkpoint bodies and CPU RPC doubles."""

import ast
import copy
import logging
import os
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

from slime.ray import actor_group

ROOT = Path(__file__).resolve().parents[1]
ACTOR = ROOT / "slime/slime/backends/megatron_utils/actor.py"
CHECKPOINT = ROOT / "slime/slime/backends/megatron_utils/checkpoint.py"
NUM_GPUS = 0


def state(next_version=8, last=7, saved=None):
    return dict(
        schema_version=1,
        next_publication_version=next_version,
        last_completed_publication=last,
        saved_model_version=saved,
    )


def load_actor(namespace, names, base=None):
    tree = ast.parse(ACTOR.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MegatronTrainRayActor")
    cls.bases = [] if base is None else [ast.Name(id=base, ctx=ast.Load())]
    cls.decorator_list = []
    cls.body = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in names]
    for method in cls.body:
        method.decorator_list = []
        method.returns = None
        for arg in method.args.args + method.args.kwonlyargs:
            arg.annotation = None
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), str(ACTOR), "exec"), namespace)
    return namespace["MegatronTrainRayActor"]


@pytest.fixture
def checkpoint(tmp_path):
    args = NS(load=str(tmp_path), finetune=False, ckpt_format="torch_dist", ckpt_step=None, start_rollout_id=5000)
    directory = tmp_path / "iter_0001212"
    directory.mkdir()
    (tmp_path / "latest_checkpointed_iteration.txt").write_text("1212")
    events = []

    def common(path):
        events.append(path)
        return torch.load(Path(path) / "common.pt", weights_only=False)

    def selected_path(args):
        tracker = (Path(args.load) / "latest_checkpointed_iteration.txt").read_text().strip()
        if tracker == "release":
            return str(Path(args.load) / "release")
        iteration = args.ckpt_step or int(tracker)
        return str(Path(args.load) / f"iter_{iteration:07d}")

    namespace = dict(
        Path=Path,
        os=__import__("os"),
        re=__import__("re"),
        get_args=lambda: args,
        logger=logging.getLogger(__name__),
        load_common_state_dict=common,
        get_load_checkpoint_path_by_args=selected_path,
        _load_checkpoint_megatron=lambda **kwargs: (1212, 0),
        _load_checkpoint_hf=lambda **kwargs: (0, 0),
    )
    tree = ast.parse(CHECKPOINT.read_text())
    nodes = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name
        in {
            "load_checkpoint",
            "_is_megatron_checkpoint",
            "_is_dir_nonempty",
            "_read_publication_state",
            "_validate_publication_state",
        }
    ]
    exec(
        compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(CHECKPOINT), "exec"), namespace
    )
    return args, directory, namespace, events


def test_cold_model_load_restores_same_checkpoint_publication_state_not_step(checkpoint):
    args, directory, namespace, events = checkpoint
    torch.save(dict(iteration=1212, args=NS(publication_state=state())), directory / "common.pt")

    assert namespace["load_checkpoint"]([NS(role="actor")], object(), None, {}, False) == (1212, 0)

    assert args._restored_publication_state == state()
    assert events == [str(directory)]


def test_native_path_resolver_honors_explicit_checkpoint_step_over_latest(checkpoint):
    args, directory, namespace, events = checkpoint
    (Path(args.load) / "latest_checkpointed_iteration.txt").write_text("9000")
    args.ckpt_step = 1212
    torch.save(dict(iteration=1212, args=NS(publication_state=state(3, 2))), directory / "common.pt")

    namespace["load_checkpoint"]([NS(role="actor")], object(), None, {}, False)

    assert args._restored_publication_state == state(3, 2)
    assert events == [str(directory)]


@pytest.mark.parametrize("iteration", [0, 1212])
@pytest.mark.parametrize("metadata", [False, True])
def test_strict_publication_restore_uses_the_verified_model_directory(checkpoint, iteration, metadata):
    args, original_directory, namespace, events = checkpoint
    directory = original_directory.with_name(f"iter_{iteration:07d}")
    if directory != original_directory:
        original_directory.rename(directory)
    tracker = Path(args.load) / "latest_checkpointed_iteration.txt"
    tracker.write_text(str(iteration))
    saved_args = NS(publication_state=state()) if metadata else NS()
    torch.save(dict(iteration=iteration, args=saved_args), directory / "common.pt")
    marker = NS(value=None)
    resolver = namespace["get_load_checkpoint_path_by_args"]
    selections = []

    def select(args):
        path = resolver(args)
        selections.append(path)
        if len(selections) == 2:
            # The strict comparison receives the original path; a later writer
            # advance must not redirect its publication metadata read.
            tracker.write_text(str(iteration + 1))
        return path

    def native(**kwargs):
        marker.value = iteration
        return iteration, 0

    namespace.update(
        get_load_checkpoint_path_by_args=select,
        get_loaded_iteration=lambda: marker.value,
        set_loaded_iteration=lambda value: setattr(marker, "value", value),
        _load_checkpoint_megatron=native,
    )
    assert namespace["load_checkpoint"](
        [NS(role="actor")], object(), None, {}, False, expected_iteration=iteration
    ) == (iteration, 0)
    assert args._restored_publication_state == (state() if metadata else None)
    assert events == [str(directory)]
    assert selections == [str(directory), str(directory)]


@pytest.mark.parametrize("selection", ["other_step", "release_with_step", "iter_leaf", "unavailable_helper"])
def test_path_selection_mismatch_never_reads_another_matching_iteration(checkpoint, selection, caplog):
    args, directory, namespace, events = checkpoint
    torch.save(dict(iteration=1212, args=NS(publication_state=state())), directory / "common.pt")
    if selection == "other_step":
        args.ckpt_step = 999
    elif selection == "release_with_step":
        args.ckpt_step = 1212
        (Path(args.load) / "latest_checkpointed_iteration.txt").write_text("release")
    elif selection == "iter_leaf":
        namespace["get_load_checkpoint_path_by_args"] = lambda args: str(directory / "iter_-000001")
    else:
        namespace["get_load_checkpoint_path_by_args"] = None

    namespace["load_checkpoint"]([NS(role="actor")], None, None, {}, False)

    assert args._restored_publication_state is None
    assert not events
    assert "publication" in caplog.text.lower()


def initialize_actor(restored, *, live=None, finetune=False):
    def noop(*args, **kwargs):
        return None

    class Parent:
        def init(self, args, role, *unused):
            self.args, self.role = args, role

    class Backuper:
        @classmethod
        def create(cls, **kwargs):
            return cls()

        def backup(self, tag):
            pass

    def initialize(args, role):
        args._restored_publication_state = copy.deepcopy(restored)
        return [torch.tensor([1.0])], None, None, 1212

    namespace = dict(
        Parent=Parent,
        os=os,
        timedelta=timedelta,
        Path=Path,
        monkey_patch_torch_dist=noop,
        register_default_process_group=noop,
        init=noop,
        is_megatron_main_rank=lambda: False,
        clear_memory=noop,
        init_tracking=noop,
        TrainProfiler=lambda args: NS(on_init_end=noop),
        dist=NS(get_rank=lambda: 0, barrier=noop),
        get_gloo_group=lambda: None,
        AutoConfig=NS(from_pretrained=lambda *args, **kwargs: NS(vocab_size=16)),
        AutoTokenizer=NS(from_pretrained=lambda *args, **kwargs: NS(vocab_size=16)),
        initialize_model_and_optimizer=initialize,
        TensorBackuper=Backuper,
        UpdateWeightFromDisk=lambda *args, **kwargs: NS(weight_version=0),
        UpdateWeightFromTensor=lambda *args, **kwargs: NS(weight_version=0),
        UpdateWeightFromDistributed=lambda *args, **kwargs: NS(weight_version=0),
        mpu=NS(
            get_virtual_pipeline_model_parallel_world_size=lambda: 1,
            get_data_parallel_world_size=lambda **kwargs: 1,
            get_context_parallel_world_size=lambda: 1,
        ),
        logger=logging.getLogger(__name__),
    )
    actor_type = load_actor(namespace, {"init", "get_publication_state"}, base="Parent")
    actor = actor_type()
    args = NS(
        debug_rollout_only=False,
        distributed_timeout_minutes=1,
        num_gpus_per_node=1,
        hf_checkpoint="fixture-local",
        offload_train=False,
        keep_old_actor=False,
        vocab_size=16,
        update_weights_interval=3,
        update_weight_mode="full",
        update_weight_transport="nccl",
        colocate=False,
        model_name=None,
        finetune=finetune,
        rollout_data_postprocess_path=None,
        _publication_state_override=live,
        start_rollout_id=9000,
        update_weight_start_version=0,
    )
    actor.init(args, "actor")
    return actor


@pytest.mark.parametrize("snapshot", [state(3, 2), state(8, 7)])
def test_real_actor_init_uses_snapshot_next_version_independent_of_rollout_counter(snapshot):
    actor = initialize_actor(snapshot)
    assert actor.get_publication_state() == snapshot
    assert actor.weight_updater.weight_version + 1 == snapshot["next_publication_version"]


def test_real_actor_init_uses_live_group_state_over_older_saved_snapshot():
    actor = initialize_actor(state(3, 2), live=state(5, 4, 4))
    assert actor.get_publication_state() == state(5, 4, 4)
    assert actor.weight_updater.weight_version == 4


@pytest.mark.parametrize("finetune", [False, True])
def test_unknown_or_finetuned_actor_does_not_invent_step_based_history(finetune):
    actor = initialize_actor(
        state(3, 2) if finetune else None, live=state(5, 4) if finetune else None, finetune=finetune
    )
    assert actor.get_publication_state() == state(None, None)
    assert actor.weight_updater.weight_version == 0


@pytest.mark.parametrize("kind", ["legacy", "finetune", "critic", "hf", "unsupported"])
def test_missing_or_inapplicable_state_stays_unknown_without_blocking_old_loads(checkpoint, kind):
    args, directory, namespace, events = checkpoint
    torch.save(dict(iteration=1212, args=NS()), directory / "common.pt")
    role = "actor"
    if kind == "finetune":
        args.finetune = True
        args._restored_publication_state = state(11, 10)
    elif kind == "critic":
        role = "critic"
    elif kind == "hf":
        (Path(args.load) / "latest_checkpointed_iteration.txt").unlink()
    elif kind == "unsupported":
        args.ckpt_format = "torch_dcp"

    namespace["load_checkpoint"]([NS(role=role)], None, None, {}, False)

    if kind == "finetune":
        assert args._restored_publication_state == state(11, 10)
    else:
        assert getattr(args, "_restored_publication_state", None) is None
    if kind in ("finetune", "critic", "hf", "unsupported"):
        assert not events


@pytest.mark.parametrize("bad", [state(7, 7), state(8, 7, 8), {"schema_version": 9}, state(True, 7)])
def test_invalid_publication_snapshot_is_reported_unknown(checkpoint, bad, caplog):
    args, directory, namespace, _ = checkpoint
    torch.save(dict(iteration=1212, args=NS(publication_state=bad)), directory / "common.pt")

    namespace["load_checkpoint"]([NS(role="actor")], None, None, {}, False)

    assert args._restored_publication_state is None
    assert "publication" in caplog.text.lower()


def test_common_state_read_failure_reports_unknown_without_rejecting_loaded_model(checkpoint, caplog):
    args, _, namespace, _ = checkpoint

    def unavailable(path):
        raise RuntimeError("fixture incompatible common-state reader")

    namespace["load_common_state_dict"] = unavailable
    assert namespace["load_checkpoint"]([NS(role="actor")], None, None, {}, False) == (1212, 0)
    assert args._restored_publication_state is None
    assert "publication" in caplog.text.lower()


@pytest.mark.parametrize("kind", ["local", "global", "release", "different_iteration"])
def test_ambiguous_checkpoint_source_never_borrows_a_persistent_snapshot(checkpoint, kind, caplog):
    args, directory, namespace, events = checkpoint
    torch.save(
        dict(iteration=1211 if kind == "different_iteration" else 1212, args=NS(publication_state=state())),
        directory / "common.pt",
    )
    if kind in ("local", "global"):
        args.non_persistent_ckpt_type = kind
    elif kind == "release":
        (Path(args.load) / "latest_checkpointed_iteration.txt").write_text("release")

    assert namespace["load_checkpoint"]([NS(role="actor")], None, None, {}, False) == (1212, 0)
    assert args._restored_publication_state is None
    assert "publication" in caplog.text.lower()
    assert bool(events) == (kind == "different_iteration")


@pytest.fixture
def actor_factory():
    namespace = dict(
        measure_phase=lambda *a, **kw: nullcontext(),
        ray=NS(get=lambda value: value),
        dist=NS(get_rank=lambda: 0, barrier=lambda **kwargs: None),
        get_gloo_group=lambda: None,
        torch_memory_saver=NS(disable=nullcontext),
        nullcontext=nullcontext,
        print_memory=lambda *args: None,
        logger=logging.getLogger(__name__),
        timer=lambda *args: nullcontext(),
        reload_process_groups=lambda: None,
        destroy_process_groups=lambda: None,
    )
    actor_type = load_actor(
        namespace, {"update_weights", "get_publication_state", "confirm_weight_publication", "save_model", "train"}
    )

    def make(transport="nccl", initial=None, engines=True):
        actor = actor_type()
        actor.args = NS(
            debug_train_only=False,
            debug_rollout_only=False,
            use_fault_tolerance=False,
            offload_train=False,
            use_critic=False,
            colocate=transport == "tensor",
            keep_old_actor=False,
            update_weights_interval=3,
            update_weight_mode="full",
            update_weight_transport=transport,
            async_save=False,
            save_hf=None,
        )
        actor.role = "actor"
        actor._publication_state = state() if initial is None else copy.deepcopy(initial)
        actor._exported_publication_version = None
        actor.rollout_manager = NS(
            get_updatable_engines_and_lock=NS(remote=lambda: (["engine"] if engines else [], None, 0, [1], [0], [{}]))
        )
        counter = actor._publication_state["next_publication_version"]
        updater = NS(weight_version=counter - 1 if counter is not None else 0)

        def update():
            updater.weight_version += 1

        updater.update_weights = update
        actor.weight_updater = updater
        actor.model, actor.optimizer, actor.opt_param_scheduler = [object()], None, None
        actor._get_rollout_data = lambda reference: {}
        actor.train_actor = lambda *args, **kwargs: None
        return actor

    return make, namespace


@pytest.mark.parametrize("transport", ["nccl", "tensor"])
def test_success_advances_actual_counter_only_after_updater_returns(actor_factory, transport):
    make, _ = actor_factory
    actor = make(transport)
    update = actor.weight_updater.update_weights

    def publish():
        assert actor.get_publication_state() == state()
        update()

    actor.weight_updater.update_weights = publish
    actor.update_weights()
    assert actor.get_publication_state() == state(9, 8, 8)


@pytest.mark.parametrize("transport", ["nccl", "tensor", "disk"])
def test_failed_attempt_consumes_allocated_number_but_never_marks_it_completed(actor_factory, transport):
    make, _ = actor_factory
    actor = make(transport)

    def fail():
        actor.weight_updater.weight_version += 1
        raise RuntimeError("fixture partial publication")

    actor.weight_updater.update_weights = fail
    with pytest.raises(RuntimeError, match="fixture partial publication"):
        actor.update_weights()
    assert actor.get_publication_state() == state(9, 7)

    def retry():
        actor.weight_updater.weight_version += 1

    actor.weight_updater.update_weights = retry
    actor.update_weights()
    assert actor.get_publication_state() == (state(10, 7) if transport == "disk" else state(10, 9, 9))


def test_no_engine_noop_does_not_consume_or_confirm_version(actor_factory):
    make, _ = actor_factory
    actor = make(engines=False)
    actor.update_weights()
    assert actor.get_publication_state() == state()


def test_training_invalidates_mapping_before_any_possible_optimizer_change(actor_factory):
    make, _ = actor_factory
    actor = make(initial=state(8, 7, 7))

    def train(*args, **kwargs):
        assert actor.get_publication_state() == state(8, 7)
        raise RuntimeError("fixture interrupted optimizer")

    actor.train_actor = train
    with pytest.raises(RuntimeError, match="interrupted optimizer"):
        actor.train(1212, None)
    assert actor.get_publication_state() == state(8, 7)


def test_model_save_freezes_publication_snapshot_without_claiming_model_was_served(actor_factory, tmp_path):
    make, namespace = actor_factory
    actor = make()
    path = tmp_path / "snapshot.pt"
    namespace["save"] = lambda *args: torch.save(NS(publication_state=actor.args.publication_state), path)

    actor.save_model(1212, force_sync=True)
    actor.update_weights()

    saved = torch.load(path, weights_only=False)
    assert saved.publication_state == state()
    assert actor.args.publication_state == state()
    assert actor.get_publication_state() == state(9, 8, 8)


def test_new_checkpoint_round_trip_resumes_actual_next_three_without_step_inference(actor_factory, checkpoint):
    make, actor_namespace = actor_factory
    args, directory, checkpoint_namespace, _ = checkpoint
    actor = make(initial=state(3, 2))
    actor_namespace["save"] = lambda *unused: torch.save(
        dict(iteration=1212, args=NS(publication_state=actor.args.publication_state)), directory / "common.pt"
    )
    actor.save_model(1212, force_sync=True)
    checkpoint_namespace["load_checkpoint"]([NS(role="actor")], object(), None, {}, False)

    resumed = initialize_actor(args._restored_publication_state)
    assert resumed.weight_updater.weight_version == 2
    assert resumed.get_publication_state() == state(3, 2)
    publishing_actor = make(initial=resumed.get_publication_state())
    publishing_actor.update_weights()
    assert publishing_actor.get_publication_state() == state(4, 3, 3)


def test_disk_export_needs_explicit_actual_reload_confirmation(actor_factory):
    make, _ = actor_factory
    actor = make("disk")

    assert actor.update_weights() == 8
    assert actor.get_publication_state() == state(9, 7)
    with pytest.raises(ValueError, match="export"):
        actor.confirm_weight_publication(9)
    actor.confirm_weight_publication(8)
    assert actor.get_publication_state() == state(9, 8, 8)


def test_restored_next_three_is_used_by_actual_update_not_reset_to_one(actor_factory):
    make, _ = actor_factory
    actor = make(initial=state(3, 2))
    actor.update_weights()
    assert actor.get_publication_state() == state(4, 3, 3)


def test_legacy_ready_queue_keeps_historical_labels_without_seeding_or_retroactive_mapping(actor_factory, checkpoint):
    make, _ = actor_factory
    args, directory, namespace, _ = checkpoint
    ready = [NS(group_id=8, weight_versions=["2"]), NS(group_id=9, weight_versions=["999"])]
    source_snapshot = dict(ready=ready)
    original_labels = copy.deepcopy([sample.weight_versions for sample in ready])
    torch.save(dict(iteration=1212, args=NS()), directory / "common.pt")
    namespace["load_checkpoint"]([NS(role="actor")], object(), None, {}, False)

    restored = initialize_actor(args._restored_publication_state)
    assert restored.get_publication_state() == state(None, None)
    assert restored.weight_updater.weight_version == 0
    actor = make(initial=restored.get_publication_state())
    actor.update_weights()

    assert actor.get_publication_state() == state(2, 1, 1)
    assert source_snapshot["ready"] is ready
    assert [sample.weight_versions for sample in ready] == original_labels
    assert [sample.group_id for sample in ready] == [8, 9]
    assert actor.get_publication_state()["last_completed_publication"] < int(ready[-1].weight_versions[0])


def make_group(monkeypatch, actor, tmp_path, *, release=False):
    group = object.__new__(actor_group.RayTrainGroup)
    group.args = NS(
        update_weight_mode="full",
        update_weight_transport="disk",
        release_train=release,
        update_weight_disk_dir=str(tmp_path),
        debug_rollout_only=False,
    )
    group.role = "actor"
    group._publication_state = None
    group._disk_weight_version = 0
    group._rollout_manager = None
    group._actor_handlers = [
        NS(
            **{
                name: NS(remote=getattr(actor, name))
                for name in ("update_weights", "get_publication_state", "confirm_weight_publication")
            }
        )
    ]
    monkeypatch.setattr(actor_group.ray, "get", lambda result: result)
    group.release = lambda: group._actor_handlers.clear()
    return group


@pytest.mark.parametrize("release", [False, True])
@pytest.mark.parametrize("failure", [False, True])
def test_group_uses_backend_export_version_and_confirms_only_after_reload(
    actor_factory, monkeypatch, tmp_path, release, failure
):
    make, _ = actor_factory
    actor = make("disk")
    group = make_group(monkeypatch, actor, tmp_path, release=release)

    def reload(path, version):
        assert path == tmp_path / "weight_v000008"
        assert version == "8"
        assert actor.get_publication_state() == state(9, 7)
        if failure:
            raise RuntimeError("fixture reload failure")
        return True

    group._reload_rollout_weights_from_disk = reload
    if failure:
        with pytest.raises(RuntimeError, match="reload failure"):
            group.update_weights()
    else:
        group.update_weights()

    assert group._publication_state == (state(9, 7) if failure else state(9, 8, 8))
    if not release:
        assert actor.get_publication_state() == group._publication_state


@pytest.mark.parametrize("failure", [False, True])
def test_production_disk_reload_only_confirms_when_every_engine_returns(actor_factory, monkeypatch, tmp_path, failure):
    make, _ = actor_factory
    actor = make("disk")
    group = make_group(monkeypatch, actor, tmp_path)
    group.args.offload_rollout = False
    group.args.update_weight_local_checkpoint_dir = None
    group.args.update_weight_disk_keep_files = True
    group.args.ci_test = False
    events = []

    def engine(index):
        def reload(**kwargs):
            assert kwargs == dict(model_path=str(tmp_path / "weight_v000008"), weight_version="8")
            assert group._publication_state == state(9, 7)
            assert actor.get_publication_state() == state(9, 7)
            events.append((index, "reload"))
            if failure and index == 1:
                raise RuntimeError("fixture last engine failed")

        return NS(
            pause_generation=NS(remote=lambda: events.append((index, "pause"))),
            flush_cache=NS(remote=lambda: events.append((index, "flush"))),
            update_weights_from_disk=NS(remote=reload),
            continue_generation=NS(remote=lambda: events.append((index, "continue"))),
        )

    group._rollout_manager = NS(get_updatable_engines_and_lock=NS(remote=lambda: ([engine(0), engine(1)],)))
    if failure:
        with pytest.raises(RuntimeError, match="last engine failed"):
            group.update_weights()
    else:
        group.update_weights()

    assert group._publication_state == (state(9, 7) if failure else state(9, 8, 8))
    assert actor.get_publication_state() == group._publication_state
    assert events == [(i, op) for op in ("pause", "flush", "reload") for i in range(2)] + (
        [] if failure else [(0, "continue"), (1, "continue")]
    )


def test_cold_group_create_adopts_consistent_restored_actor_counter(monkeypatch, tmp_path):
    group = object.__new__(actor_group.RayTrainGroup)
    group.args = NS()
    group.role = "actor"
    group._publication_state = None
    group._disk_weight_version = 0
    group._actor_handlers = []
    group._pg, group._num_gpus_per_actor = None, 1
    group._with_ref = group._with_opd_teacher = False
    group._rollout_manager = None
    actors = [
        NS(init=NS(remote=lambda *args, **kwargs: 1213), get_publication_state=NS(remote=lambda: state()))
        for _ in range(2)
    ]
    group._allocate_gpus_for_actor = lambda *args: group._actor_handlers.extend(actors)
    monkeypatch.setattr(actor_group.ray, "get", lambda result: result)

    assert group.create() == [1213, 1213]
    assert group._publication_state == state()
    assert group._disk_weight_version == 7


def test_actor_rank_state_disagreement_is_rejected(monkeypatch, tmp_path):
    group = object.__new__(actor_group.RayTrainGroup)
    group._actor_handlers = [
        NS(get_publication_state=NS(remote=lambda: state())),
        NS(get_publication_state=NS(remote=lambda: state(9, 8))),
    ]
    monkeypatch.setattr(actor_group.ray, "get", lambda result: result)

    with pytest.raises(ValueError, match="publication"):
        group._refresh_publication_state()


def test_save_rejects_actor_state_disagreement_before_writing_model(monkeypatch, tmp_path):
    group = object.__new__(actor_group.RayTrainGroup)
    writes = []

    def save(rank):
        writes.append(rank)
        torch.save(dict(rank=rank), tmp_path / f"model_{rank}.pt")

    group.role = "actor"
    group._actor_handlers = [
        NS(
            get_publication_state=NS(remote=lambda: state()),
            save_model=NS(remote=lambda *args, **kwargs: save(0)),
        ),
        NS(
            get_publication_state=NS(remote=lambda: state(9, 8)),
            save_model=NS(remote=lambda *args, **kwargs: save(1)),
        ),
    ]
    monkeypatch.setattr(actor_group.ray, "get", lambda result: result)

    with pytest.raises(ValueError, match="publication"):
        group.save_model(1212, force_sync=True)
    assert not writes
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("kind", ["consistent", "unknown", "legacy"])
@pytest.mark.parametrize("release", [False, True])
def test_group_save_checks_once_before_native_save_and_keeps_compatible_paths(monkeypatch, tmp_path, kind, release):
    group = object.__new__(actor_group.RayTrainGroup)
    group.role = "actor"
    group.args = NS(
        release_train=release,
        load="previous-checkpoint",
        save=str(tmp_path),
        ckpt_step=100,
        finetune=True,
        no_load_optim=False,
        no_save_optim=True,
        no_load_rng=True,
    )
    group._publication_state = None
    snapshot = state() if kind == "consistent" else state(None, None)
    events = []

    def handler(rank):
        def read():
            events.append(("read", rank))
            return snapshot.copy()

        def save(rollout_id, force_sync=False):
            assert rollout_id == 1212 and force_sync
            if kind != "legacy":
                assert events[:2] == [("read", 0), ("read", 1)]
            events.append(("save", rank))
            torch.save(dict(rank=rank, rollout_id=rollout_id), tmp_path / f"model_{rank}.pt")
            return rank

        actor = NS(save_model=NS(remote=save))
        if kind != "legacy":
            actor.get_publication_state = NS(remote=read)
        return actor

    group._actor_handlers = [handler(0), handler(1)]
    monkeypatch.setattr(actor_group.ray, "get", lambda result: result)

    assert group.save_model(1212, force_sync=True) == [0, 1]

    assert events == ([] if kind == "legacy" else [("read", 0), ("read", 1)]) + [("save", 0), ("save", 1)]
    assert group._publication_state == (None if kind == "legacy" else snapshot)
    for rank in range(2):
        assert torch.load(tmp_path / f"model_{rank}.pt", weights_only=True) == dict(rank=rank, rollout_id=1212)
    if release:
        assert group.args.load == str(tmp_path)
        assert group.args.ckpt_step is None
        assert not group.args.finetune
        assert group.args.no_load_optim
        assert not group.args.no_load_rng
    else:
        assert group.args.load == "previous-checkpoint"
        assert group.args.ckpt_step == 100
        assert group.args.finetune
        assert not group.args.no_load_optim
        assert group.args.no_load_rng


def test_release_train_recreation_receives_live_post_reload_state(actor_factory, monkeypatch, tmp_path):
    make, _ = actor_factory
    actor = make("disk")
    group = make_group(monkeypatch, actor, tmp_path, release=True)
    group._reload_rollout_weights_from_disk = lambda *args: True
    group.update_weights()
    received = []

    def init(args, role, **kwargs):
        received.append(copy.deepcopy(args._publication_state_override))
        actor._publication_state = args._publication_state_override.copy()
        actor.weight_updater.weight_version = actor._publication_state["next_publication_version"] - 1
        return 1213

    def allocate(*args):
        group._actor_handlers = [NS(init=NS(remote=init), get_publication_state=NS(remote=actor.get_publication_state))]

    group._allocate_gpus_for_actor = allocate
    group._pg, group._num_gpus_per_actor = None, 1
    group._with_ref = group._with_opd_teacher = False
    group.create()

    assert received == [state(9, 8, 8)]
    assert actor.weight_updater.weight_version == 8
    assert group._publication_state == state(9, 8, 8)


@pytest.mark.parametrize("captured,keep,direct,replay,expected", [
    (False, False, False, False, ["actor"]),
    (True, False, False, False, []),
    (True, True, False, False, ["old_actor", "actor"]),
    (True, True, True, False, []),
    (True, False, True, True, ["actor"]),
])
def test_actor_recomputes_only_when_needed_for_advantages(captured, keep, direct, replay, expected):
    class Prepared(Exception):
        pass

    def check(args, batch):
        assert "log_probs" in batch or "rollout_log_probs" in batch
        raise Prepared

    env = {}
    actor = load_actor(dict(
        os=NS(environ=env), timer=lambda name: nullcontext(), inverse_timer=lambda name: nullcontext(),
        get_data_iterator=lambda batch: None, compute_advantages_and_returns=check,
    ), {"train_actor", "_switch_model"})()
    actor.args = NS(
        compute_advantages_and_returns=True, use_rollout_routing_replay=False, use_routing_replay=replay,
        loss_type="policy_loss", kl_coef=0, use_rollout_logprobs=direct, get_mismatch_metrics=False,
        use_critic=False, keep_old_actor=keep, use_opd=False, advantage_estimator="grpo",
    )
    switches = []
    actor.weights_backuper = NS(backup_tags=["actor", "old_actor"], restore=switches.append)
    actor._active_model_tag = "actor"
    actor.compute_log_prob = lambda *a, **k: {"log_probs": [torch.zeros(2)]}
    data = dict(num_microbatches=[1], global_batch_sizes=[1])
    if captured:
        data["rollout_log_probs"] = [torch.zeros(2)]
    with pytest.raises(Prepared):
        actor.train_actor(0, data)
    assert switches == expected
    if replay:
        assert env["ROUTING_REPLAY_STAGE"] == "record" and "log_probs" in data
