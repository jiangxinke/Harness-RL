#!/usr/bin/env python3
"""Forward native arguments to the existing slime trainer using only the standard library."""

import argparse
import importlib.util
import os
import re
import shlex
import sys
from pathlib import Path

SLIME_ROOT = Path(__file__).resolve().parent / "slime"
TRAINERS = {"sync": "train.py", "async": "train_async.py"}
DEPENDENCIES = (
    "torch",
    "ray",
    "sglang",
    "sglang_router",
    "megatron.core",
    "transformers",
    "torch_memory_saver",
    "yaml",
    "omegaconf",
    "safetensors",
)


def preflight():
    """Check native module discovery without loading a trainer, model, or hook."""
    missing = False
    for name in DEPENDENCIES:
        detail = ""
        try:
            available = importlib.util.find_spec(name) is not None
        except (ImportError, ValueError) as error:
            available, detail = False, f": {error}"
        print(f"{'FOUND' if available else 'MISSING'} {name}{detail}")
        missing |= not available
    print("Discovery only; imports, GPU/ABI compatibility, hooks, files, and Ray connectivity are unchecked.")
    return int(missing)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        add_help=False,
        allow_abbrev=False,
        epilog="Native arguments pass through unchanged. Use -- to separate them; native --help is forwarded.",
    )
    parser.add_argument("--harness-help", action="help", help="Show wrapper options and exit.")
    parser.add_argument("--harness-trainer", choices=TRAINERS, default="sync", help="Existing trainer to execute.")
    parser.add_argument("--harness-print-command", action="store_true", help="Preview option names with values hidden and exit.")
    parser.add_argument("--harness-preflight", action="store_true", help="Check native module discovery and exit.")
    argv = list(sys.argv[1:] if argv is None else argv)
    boundary = argv.index("--") if "--" in argv else len(argv)
    options, native = parser.parse_known_args(argv[:boundary])
    native.extend(argv[boundary + 1 :])
    entry = SLIME_ROOT / TRAINERS[options.harness_trainer]
    if not entry.is_file():
        parser.error(f"Native trainer does not exist: {entry}")
    command = [sys.executable, str(entry), *native]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(SLIME_ROOT) + (
        os.pathsep + environment["PYTHONPATH"] if environment.get("PYTHONPATH") else ""
    )
    if options.harness_print_command:
        # Native plugins accept arbitrary credentials, paths and JSON. Do not
        # rely on a list of known secret flags or print the inherited environment.
        preview = ["python", f"slime/{entry.name}"]
        for arg in native:
            name, separator, _ = arg.partition("=")
            if re.fullmatch(r"--[A-Za-z][A-Za-z0-9_-]*", name):
                preview.append(name + ("=<redacted>" if separator else ""))
            else:
                preview.append("<redacted>")
        print(shlex.join(preview))
    if options.harness_preflight:
        return preflight()
    if options.harness_print_command:
        return 0
    os.execve(sys.executable, command, environment)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
