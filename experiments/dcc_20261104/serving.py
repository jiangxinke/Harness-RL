"""Private endpoint manifests and host-only routing for one replicated policy."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from uuid import uuid4


def load_endpoints(path, server, host=None):
    endpoints = json.loads(Path(path).read_text()) if path else [{"server": server, "host": host}]
    if not isinstance(endpoints, list) or not endpoints:
        raise ValueError("endpoint manifest must contain at least one engine")
    seen = set()
    for endpoint in endpoints:
        address = endpoint["server"]
        hostname, port = address.rsplit(":", 1)
        if not hostname or not 0 < int(port) < 65536 or "/" in address:
            raise ValueError("engine must be host:port")
        if address in seen:
            raise ValueError("duplicate engine in endpoint manifest")
        seen.add(address)
    return endpoints


def route_row(row, server, root, default_config=None):
    """Balance frozen specialists with their Central actor; never alter the prompt."""
    source = Path(row.get("_training_config") or default_config)
    contents = source.read_bytes()
    identity = hashlib.sha256(str(source.resolve()).encode() + b"\0" + contents).hexdigest()
    destination = Path(root) / "endpoint-configs" / server.replace(":", "-") / (identity + ".json")
    if not destination.exists():
        cfg = json.loads(contents)
        cfg.update(actor_base_url=f"http://{server}/v1", frozen_base_url=f"http://{server}/v1")
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix("." + uuid4().hex + ".writing")
        temporary.write_text(json.dumps(cfg, indent=2) + "\n")
        temporary.replace(destination)
    return dict(row, _training_config=str(destination))
