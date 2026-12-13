import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from slime.ray import utils
from slime.ray.placement_group import _create_placement_group, _get_placement_group_layout

NUM_GPUS = 0


def _args(**overrides):
    values = {
        "actor_num_nodes": 2,
        "actor_num_gpus_per_node": 8,
        "rollout_num_gpus": 32,
        "debug_train_only": False,
        "debug_rollout_only": False,
        "colocate": False,
        "rollout_external": False,
    }
    values.update(overrides)
    return Namespace(**values)


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        pytest.param({}, (48, 16), id="normal_non_colocate"),
        pytest.param({"debug_train_only": True}, (16, 0), id="debug_train_only"),
        pytest.param({"debug_rollout_only": True}, (32, 0), id="debug_rollout_only"),
        pytest.param({"colocate": True, "rollout_num_gpus": 8}, (16, 0), id="colocate_rollout_less_than_actor"),
        pytest.param({"colocate": True, "rollout_num_gpus": 16}, (16, 0), id="colocate_rollout_equals_actor"),
        pytest.param({"colocate": True, "rollout_num_gpus": 32}, (32, 0), id="colocate_rollout_more_than_actor"),
        pytest.param({"rollout_num_gpus": 0}, (16, 16), id="zero_rollout_gpus"),
        pytest.param({"colocate": True, "rollout_num_gpus": 0}, (16, 0), id="colocate_zero_rollout_gpus"),
        pytest.param({"rollout_external": True}, (16, 16), id="external"),
        pytest.param({"rollout_external": True, "debug_rollout_only": True}, (0, 0), id="external_debug_rollout"),
    ],
)
def test_placement_group_layout(overrides, expected):
    assert _get_placement_group_layout(_args(**overrides)) == expected


def test_create_zero_gpu_placement_group_is_empty():
    assert _create_placement_group(0) == (None, [], [])


@pytest.fixture
def nvml(monkeypatch):
    module = Mock()
    monkeypatch.setitem(sys.modules, "pynvml", module)
    monkeypatch.setattr(utils.torch.version, "hip", None)
    return module


@pytest.mark.parametrize("uuid", ["fixture", "GPU-fixture", "MIG-fixture"])
def test_affinity_follows_cuda_device_after_remapping(monkeypatch, nvml, uuid):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5,3")
    monkeypatch.setenv("RANK", "7")
    monkeypatch.setattr(utils.torch.cuda, "current_device", lambda: 0)
    properties = Mock(return_value=SimpleNamespace(uuid=uuid))
    monkeypatch.setattr(utils.torch.cuda, "get_device_properties", properties)

    utils.set_current_gpu_numa_affinity()

    properties.assert_called_once_with(0)
    expected = b"MIG-fixture" if uuid.startswith("MIG-") else b"GPU-fixture"
    nvml.nvmlDeviceGetHandleByUUID.assert_called_once_with(expected)
    nvml.nvmlDeviceSetCpuAffinity.assert_called_once_with(nvml.nvmlDeviceGetHandleByUUID.return_value)
    nvml.nvmlShutdown.assert_called_once_with()


def test_affinity_failure_releases_nvml_without_guessing_an_index(monkeypatch, nvml):
    monkeypatch.setattr(utils, "get_physical_gpu_id", lambda: "fixture")
    nvml.nvmlDeviceGetHandleByUUID.side_effect = RuntimeError("unsupported device")
    utils.set_current_gpu_numa_affinity()
    nvml.nvmlDeviceGetHandleByIndex.assert_not_called()
    nvml.nvmlDeviceSetCpuAffinity.assert_not_called()
    nvml.nvmlShutdown.assert_called_once_with()


def test_hip_skips_nvml(monkeypatch, nvml):
    monkeypatch.setattr(utils.torch.version, "hip", "fixture")
    utils.set_current_gpu_numa_affinity()
    nvml.nvmlInit.assert_not_called()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
