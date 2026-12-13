"""Batch host lookups authenticate assets once and keep later calls fresh."""

import os
from dataclasses import replace

import pytest
from dcc_harness.data import load_tasks
from dcc_harness.preprocessing import native
from dcc_harness.preprocessing.models import Asset, Sample
from dcc_harness.preprocessing.pipeline import prepare, render


@pytest.fixture(params=["inline", "files"])
def context_bundle(tmp_path, request):
    bundle = tmp_path / "bundle"
    config = {"document_mode": request.param}
    samples = [
        Sample(
            f"private-{index}",
            "demo",
            "train",
            "Read the evidence.",
            (Asset("document", text=f"Evidence {index}."),),
            (Asset("rule", text="Shared rule."),),
            gold="private label",
        )
        for index in range(2)
    ]
    prepare(config, bundle, samples=samples)
    render(bundle, config)
    return bundle, load_tasks(bundle / "public/tasks.jsonl")


def test_batch_checks_whole_inventory_once_and_preserves_order(
    context_bundle, monkeypatch
):
    bundle, tasks = context_bundle
    expected = [native.context_for_task(task, bundle) for task in reversed(tasks)]
    original, calls = native.verified_samples, []

    def counted(path):
        calls.append(path)
        return original(path)

    monkeypatch.setattr(native, "verified_samples", counted)
    assert native.contexts_for_tasks(reversed(tasks), bundle) == expected
    assert calls == [bundle]


def test_next_batch_detects_same_size_edit_with_preserved_mtime(context_bundle):
    bundle, tasks = context_bundle
    native.contexts_for_tasks(tasks, bundle)
    path = next((bundle / "public/documents").iterdir())
    previous = path.stat()
    path.write_bytes(b"X" * previous.st_size)
    os.utime(path, ns=(previous.st_atime_ns, previous.st_mtime_ns))
    with pytest.raises(ValueError, match="asset content changed"):
        native.contexts_for_tasks(tasks, bundle)


def test_batch_still_binds_each_private_task_identity(context_bundle):
    bundle, tasks = context_bundle
    with pytest.raises(ValueError, match="evidence"):
        native.contexts_for_tasks([tasks[0], replace(tasks[1], id="unknown")], bundle)


def test_single_lookup_keeps_fresh_verification(context_bundle, monkeypatch):
    bundle, tasks = context_bundle
    original, calls = native.verified_samples, []

    def counted(path):
        calls.append(path)
        return original(path)

    monkeypatch.setattr(native, "verified_samples", counted)
    for task in tasks:
        native.context_for_task(task, bundle)
    assert calls == [bundle, bundle]
