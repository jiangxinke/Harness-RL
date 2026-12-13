"""Synchronous SP adapter publication, with a commit point shared by all local workers."""

import json
import logging
from pathlib import Path
import shutil
from uuid import uuid4

from .checkpoint import rank_zero
from .weights import export_adapter

logger = logging.getLogger(__name__)


def active_adapter(args):
    pointer = Path(args.save) / "rollout_adapters" / "active.json"
    active = json.loads(pointer.read_text(encoding="utf-8"))
    if not active.get("name") or not active.get("version"):
        raise RuntimeError("No committed LoRA publication; refusing to serve the base policy")
    return active


def engine_update(engine, action, name, path, version):
    """Runs inside the SGLangEngine Ray actor, never on the public router."""
    import requests

    if engine.node_rank != 0:
        raise RuntimeError("Multi-node LoRA engine is unsupported")
    url = f"http://{engine.server_host}:{engine.server_port}"

    def post(endpoint, **body):
        result = requests.post(f"{url}/{endpoint}", json=body, timeout=120)
        result.raise_for_status()
        if result.json().get("success") is not True:
            raise RuntimeError(f"SGLang rejected {endpoint} for {name}")

    if action == "unload":
        post("unload_lora_adapter", lora_name=name)
        return
    if action != "load":
        raise ValueError(action)
    engine.flush_cache()
    post("load_lora_adapter", lora_name=name, lora_path=path)
    post("update_weight_version", new_version=str(version), abort_all_requests=False)
    info = requests.get(f"{url}/model_info", timeout=15)
    info.raise_for_status()
    if str(info.json()["weight_version"]) != str(version):
        raise RuntimeError("SGLang did not acknowledge the adapter version")


class AdapterUpdater:
    """Use the existing actor publication barrier; publish only after every engine acks."""

    def __init__(self, args, model, weights_getter, *, model_name, quantization_config):
        if quantization_config or "qwen" not in model_name.lower():
            raise ValueError("Adapter sync is restricted to non-quantized Qwen models")
        self.args = args
        self.weights_getter = weights_getter
        self.weight_version = 0
        self.engines = []
        self.previous = None

    def connect_rollout_engines(self, rollout_engines, rollout_engine_lock, **kwargs):
        self.engines = list(rollout_engines)

    def pop_metrics(self):
        return {}

    def _send(self, action, name, path, version):
        import ray

        ray.get([engine.update_lora.remote(action, name, str(path), version) for engine in self.engines])

    def _publish(self):
        if not self.engines:
            raise RuntimeError("Cannot publish an adapter without rollout engines")
        root = Path(self.args.save) / "rollout_adapters"
        root.mkdir(parents=True, exist_ok=True)
        name = f"actor-{self.weight_version}-{uuid4().hex}"
        path = root / name
        pointer = root / "active.json"
        # On partial failure block new calls, never silently fall back to the base.
        pointer.unlink(missing_ok=True)
        export_adapter(self.args, self.weights_getter(), path)
        self._send("load", name, path, self.weight_version)
        pending = path / "pending.json"
        pending.write_text(json.dumps(dict(name=name, version=self.weight_version)), encoding="utf-8")
        pending.replace(pointer)
        old, self.previous = self.previous, path
        if old is not None:
            try:
                self._send("unload", old.name, old, self.weight_version)
                shutil.rmtree(old)
            except Exception:
                logger.warning("Retained old adapter after cleanup failure: %s", old, exc_info=True)

    def update_weights(self):
        self.weight_version += 1
        rank_zero(self._publish)
