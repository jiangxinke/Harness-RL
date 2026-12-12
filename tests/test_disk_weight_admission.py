from pathlib import Path
from types import SimpleNamespace

import pytest

from slime.ray import actor_group

NUM_GPUS = 0


@pytest.mark.parametrize("release", [False, True])
@pytest.mark.parametrize("failure", [None, "export", "reload"])
def test_disk_publication_keeps_admission_paused_until_engine_reload(monkeypatch, tmp_path, release, failure):
    events = []
    paused = False

    def pause():
        nonlocal paused
        previous, paused = paused, True
        events.append("pause")
        return previous

    def resume(previous):
        nonlocal paused
        assert previous is False and paused
        paused = False
        events.append("resume")

    def export():
        assert paused
        events.append("export")
        if failure == "export":
            raise RuntimeError("export failure")

    def reload(path, version):
        assert paused
        assert path == Path(tmp_path) / "weight_v000004"
        assert version == "4"
        events.append("reload")
        if failure == "reload":
            raise RuntimeError("reload failure")

    group = object.__new__(actor_group.RayTrainGroup)
    group.args = SimpleNamespace(update_weight_disk_dir=str(tmp_path))
    group._disk_weight_version = 3
    group._actor_handlers = [SimpleNamespace(update_weights=SimpleNamespace(remote=export))]
    group._rollout_manager = SimpleNamespace(
        pause_rollout_admission=SimpleNamespace(remote=pause),
        resume_rollout_admission=SimpleNamespace(remote=resume),
    )
    group._full_disk_weight_update_enabled = lambda: True
    group._release_train_enabled = lambda: release
    group.release = lambda: events.append("release")
    group._reload_rollout_weights_from_disk = reload
    monkeypatch.setattr(actor_group.ray, "get", lambda result: result)

    if failure:
        with pytest.raises(RuntimeError, match=failure):
            group.update_weights()
    else:
        group.update_weights()

    expected = ["pause", "export"]
    if failure != "export":
        expected += (["release"] if release else []) + ["reload"]
    assert events == expected + ["resume"]
    assert not paused
    assert group._disk_weight_version == (3 if failure == "export" else 4)


def test_disk_publication_preserves_preexisting_pause(monkeypatch, tmp_path):
    calls = []
    group = object.__new__(actor_group.RayTrainGroup)
    group.args = SimpleNamespace(update_weight_disk_dir=str(tmp_path))
    group._disk_weight_version = 0
    group._actor_handlers = []
    group._rollout_manager = SimpleNamespace(
        pause_rollout_admission=SimpleNamespace(remote=lambda: True),
        resume_rollout_admission=SimpleNamespace(remote=lambda value: calls.append(value)),
    )
    group._full_disk_weight_update_enabled = lambda: True
    group._release_train_enabled = lambda: False
    group._reload_rollout_weights_from_disk = lambda *args: None
    monkeypatch.setattr(actor_group.ray, "get", lambda result: result)

    group.update_weights()

    assert not calls
