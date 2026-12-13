# Adapted from https://github.com/OpenRLHF/OpenRLHF/blob/10c733694ed9fbb78a0a2ff6a05efc7401584d46/openrlhf/trainer/ray/utils.py#L1
import logging
import os
import re

import ray
import torch
from slime.ray.ray_actor import RayActor

logger = logging.getLogger(__name__)

# Refer to
# https://github.com/ray-project/ray/blob/161849364a784442cc659fb9780f1a6adee85fce/python/ray/_private/accelerators/nvidia_gpu.py#L95-L96
# https://github.com/ray-project/ray/blob/161849364a784442cc659fb9780f1a6adee85fce/python/ray/_private/accelerators/amd_gpu.py#L102-L103
# https://github.com/ray-project/ray/blob/161849364a784442cc659fb9780f1a6adee85fce/python/ray/_private/accelerators/npu.py#L94-L95
# https://github.com/ray-project/ray/blob/161849364a784442cc659fb9780f1a6adee85fce/python/ray/_private/accelerators/hpu.py#L116-L117
# https://github.com/ray-project/ray/blob/161849364a784442cc659fb9780f1a6adee85fce/python/ray/_private/accelerators/neuron.py#L108-L109
# https://github.com/ray-project/ray/blob/161849364a784442cc659fb9780f1a6adee85fce/python/ray/_private/accelerators/tpu.py#L171-L172
# https://github.com/ray-project/ray/blob/161849364a784442cc659fb9780f1a6adee85fce/python/ray/_private/accelerators/intel_gpu.py#L97-L98
NOSET_VISIBLE_DEVICES_ENV_VARS_LIST = [
    "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES",
    "RAY_EXPERIMENTAL_NOSET_ROCR_VISIBLE_DEVICES",
    "RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES",
    "RAY_EXPERIMENTAL_NOSET_HABANA_VISIBLE_MODULES",
    "RAY_EXPERIMENTAL_NOSET_NEURON_RT_VISIBLE_CORES",
    "RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS",
    "RAY_EXPERIMENTAL_NOSET_ONEAPI_DEVICE_SELECTOR",
]

RAY_DEFAULT_ENV_VARS = {
    # Ray's uvloop integration has caused intermittent async actor issues.
    "RAY_USE_UVLOOP": "0",
}

# A driver can connect to a Ray cluster that was started before the repository
# environment was configured.  In that case Ray workers inherit the daemon's
# stale environment unless each actor runtime_env carries the training paths.
# Keep this list deliberately limited to non-secret runtime wiring.  Callers can
# still pass explicit env_vars, which take precedence below.
RAY_INHERITED_ENV_VARS = (
    "PATH",
    "PYTHONPATH",
    "LD_LIBRARY_PATH",
    "LIBRARY_PATH",
    "CUDA_HOME",
    "CPATH",
    "CPLUS_INCLUDE_PATH",
    "CFLAGS",
    "CXXFLAGS",
    "LDFLAGS",
    "SLIME_METRICS_JSONL",
    "SLIME_RUN_ID",
    "TENSORBOARD_DIR",
)


def add_default_ray_env_vars(env_vars: dict[str, str] | None = None) -> dict[str, str]:
    """Copy runtime paths and names selected by SLIME_RAY_INHERITED_ENV_VARS."""
    inherited = {name: value for name in RAY_INHERITED_ENV_VARS if (value := os.environ.get(name))}
    selector_name = "SLIME_RAY_INHERITED_ENV_VARS"
    selector = (env_vars or {}).get(selector_name, os.environ.get(selector_name, ""))
    if selector:
        names = [name.strip() for name in selector.split(",")]
        if any(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) is None for name in names):
            raise ValueError(f"{selector_name} must contain comma-separated valid shell environment variable names")
        inherited.update((name, value) for name in names if (value := os.environ.get(name)))
        inherited[selector_name] = selector
    return RAY_DEFAULT_ENV_VARS | inherited | (env_vars or {})


def ray_noset_visible_devices(env_vars=os.environ):
    return any(env_vars.get(env_var) for env_var in NOSET_VISIBLE_DEVICES_ENV_VARS_LIST)


def get_physical_gpu_id():
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    return str(props.uuid)


def set_current_gpu_numa_affinity() -> None:
    """Bind to the GPU selected by CUDA, including remapped Ray assignments."""
    if torch.version.hip is not None:
        return

    try:
        import pynvml

        # Rank and rollout capacity cannot identify a physical device. CUDA
        # ordinals can also differ from NVML indices on the same node.
        uuid = get_physical_gpu_id()
        if not uuid.startswith(("GPU-", "MIG-")):
            uuid = f"GPU-{uuid}"
        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByUUID(uuid.encode("ascii"))
            pynvml.nvmlDeviceSetCpuAffinity(handle)
        finally:
            pynvml.nvmlShutdown()
    except ImportError:
        logger.info("Skipping NUMA affinity because pynvml is unavailable")
    except Exception as exc:
        logger.warning("Could not set NUMA affinity for the current GPU (%s)", type(exc).__name__)


@ray.remote
class Lock(RayActor):
    def __init__(self):
        self._locked = False  # False: unlocked, True: locked

    def acquire(self):
        """
        Try to acquire the lock. Returns True if acquired, False otherwise.
        Caller should retry until it returns True.
        """
        if not self._locked:
            self._locked = True
            return True
        return False

    def release(self):
        """Release the lock, allowing others to acquire."""
        assert self._locked, "Lock is not acquired, cannot release."
        self._locked = False
