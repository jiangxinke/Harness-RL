"""Shared assets stay authenticated without duplicate reads within one call."""

import json
import os
from pathlib import Path

import pytest
from dcc_harness.preprocessing.pipeline import digest, verified_samples


@pytest.fixture
def shared_bundle(tmp_path):
    bundle = tmp_path / "bundle"
    asset = bundle / "public/rules/shared.txt"
    asset.parent.mkdir(parents=True)
    asset.write_bytes(b"Shared public rule.\n")
    reference = {
        "path": "public/rules/shared.txt",
        "sha256": digest(asset.read_bytes()),
    }
    samples = [
        {"id": "first", "documents": [], "rules": [dict(reference)]},
        {"id": "second", "documents": [dict(reference)], "rules": [dict(reference)]},
    ]

    def write():
        content = b"".join((json.dumps(item) + "\n").encode() for item in samples)
        (bundle / "public/samples.jsonl").write_bytes(content)
        manifest = {"public_sha256": digest(content)}
        (bundle / "manifest.json").write_text(json.dumps(manifest))
        return manifest

    manifest = write()
    return bundle, asset, samples, manifest, write


def test_shared_asset_is_read_once_per_verification(shared_bundle, monkeypatch):
    bundle, asset, samples, manifest, _ = shared_bundle
    original = Path.read_bytes
    reads = []

    def counted(path):
        if path == asset:
            reads.append(path)
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", counted)
    assert verified_samples(bundle) == (manifest, samples)
    assert len(reads) == 1


def test_conflicting_shared_asset_hash_is_rejected(shared_bundle):
    bundle, _, samples, _, write = shared_bundle
    samples[1]["rules"][0]["sha256"] = "0" * 64
    write()
    with pytest.raises(ValueError, match="asset content changed"):
        verified_samples(bundle)


def test_next_call_rechecks_asset_with_same_size_and_mtime(shared_bundle):
    bundle, asset, _, _, _ = shared_bundle
    verified_samples(bundle)
    version = asset.stat()
    asset.write_bytes(b"Changed public rule\n")
    assert asset.stat().st_size == version.st_size
    os.utime(asset, ns=(version.st_atime_ns, version.st_mtime_ns))
    with pytest.raises(ValueError, match="asset content changed"):
        verified_samples(bundle)


def test_equal_content_does_not_mask_escaping_path(shared_bundle):
    bundle, asset, samples, _, write = shared_bundle
    (bundle.parent / "outside.txt").write_bytes(asset.read_bytes())
    samples[1]["rules"][0]["path"] = "../outside.txt"
    write()
    with pytest.raises(ValueError, match="outside the source/bundle"):
        verified_samples(bundle)
