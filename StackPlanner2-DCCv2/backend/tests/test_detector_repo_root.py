"""Pin fail-loud repo-root resolution and the shared CLI shim for the detector tooling.

The failure mode being guarded: depth-indexed `parents[N]` resolution from a
relocated detector file silently resolves a wrong root, scans nothing, and
reports zero findings. Resolution must instead raise when no repository
marker is found.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from support.detectors import blocking_io_changed, blocking_io_static, thread_boundaries
from support.detectors.repo_root import resolve_repo_root

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_resolve_repo_root_finds_marker_from_detector_location():
    resolved = resolve_repo_root(Path(blocking_io_static.__file__))
    assert resolved == REPO_ROOT
    assert all(path.is_dir() for path in blocking_io_static.DEFAULT_SCAN_PATHS)
    assert all(path.is_dir() for path in thread_boundaries.DEFAULT_SCAN_PATHS)


def test_all_detectors_share_the_resolved_root():
    assert blocking_io_static.REPO_ROOT == REPO_ROOT
    assert blocking_io_changed.REPO_ROOT == REPO_ROOT
    assert thread_boundaries.REPO_ROOT == REPO_ROOT


def test_unmarked_location_raises_instead_of_scanning_nothing(tmp_path: Path):
    start = tmp_path / "moved" / "detectors" / "blocking_io_static.py"
    with pytest.raises(RuntimeError, match=r"\.git"):
        resolve_repo_root(start)


def test_empty_git_placeholder_is_not_a_repository(tmp_path: Path):
    (tmp_path / ".git").mkdir()
    start = tmp_path / "moved" / "detector.py"

    with pytest.raises(RuntimeError, match=r"\.git"):
        resolve_repo_root(start)


def test_cli_shims_delegate_to_their_detectors(capsys: pytest.CaptureFixture[str]):
    # conftest puts scripts/ on sys.path; --help proves the shim resolves and
    # invokes the right detector main without running a scan.
    import detect_blocking_io_static
    import detect_thread_boundaries
    import scan_changed_blocking_io

    for shim, description_fragment in (
        (detect_blocking_io_static, "Statically inventory blocking IO calls"),
        (detect_thread_boundaries, "Detect async/thread boundary points"),
        (scan_changed_blocking_io, "blocking-IO candidates this change introduces"),
    ):
        with pytest.raises(SystemExit) as excinfo:
            shim.main(["--help"])
        assert excinfo.value.code == 0
        assert description_fragment in capsys.readouterr().out


def _project(root: Path) -> Path:
    for relative in ("backend/pyproject.toml", "backend/packages/harness/pyproject.toml"):
        marker = root / relative
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.touch()
    (root / "backend/app").mkdir()
    return root


def test_nested_project_uses_its_backend_instead_of_parent_git_root(tmp_path: Path):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git/HEAD").write_text("ref: refs/heads/synthetic\n")
    project = _project(tmp_path / "nested")
    start = project / "backend/tests/support/detectors/moved.py"
    assert resolve_repo_root(start) == project


def test_layout_markers_support_source_archives(tmp_path: Path):
    project = _project(tmp_path / "archive")
    assert resolve_repo_root(project / "backend/tests/detector.py") == project


def test_git_worktree_file_remains_supported(tmp_path: Path):
    (tmp_path / ".git").write_text("gitdir: synthetic-metadata\n")
    assert resolve_repo_root(tmp_path / "moved/detector.py") == tmp_path


def test_incomplete_backend_layout_does_not_replace_git_root(tmp_path: Path):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git/HEAD").write_text("ref: refs/heads/synthetic\n")
    fragment = tmp_path / "fragment/backend"
    fragment.mkdir(parents=True)
    (fragment / "pyproject.toml").touch()
    assert resolve_repo_root(fragment / "tests/detector.py") == tmp_path
