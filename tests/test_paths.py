"""Tests for repository root discovery and runtime directory management."""

from pathlib import Path

import pytest

from inkvision.exceptions import PathResolutionError
from inkvision.utils.paths import ProjectPaths, ensure_project_directories, get_project_root


def test_get_project_root_from_nested_directory() -> None:
    root = get_project_root()
    nested = root / "src" / "inkvision" / "utils"
    assert (root / "pyproject.toml").is_file()
    assert get_project_root(nested) == root


def test_get_project_root_raises_when_marker_missing(tmp_path: Path) -> None:
    isolated = tmp_path / "empty_subdir"
    isolated.mkdir()
    with pytest.raises(PathResolutionError):
        get_project_root(isolated)


def test_project_paths_layout(tmp_path: Path) -> None:
    paths = ProjectPaths.from_root(tmp_path)
    assert paths.root == tmp_path.resolve()
    assert paths.data_raw == tmp_path.resolve() / "data" / "raw"
    assert paths.data_interim == tmp_path.resolve() / "data" / "interim"
    assert paths.data_processed == tmp_path.resolve() / "data" / "processed"
    assert paths.data_metadata == tmp_path.resolve() / "data" / "metadata"
    assert paths.artifacts == tmp_path.resolve() / "artifacts"
    assert paths.app_components == tmp_path.resolve() / "app" / "components"


def test_ensure_project_directories_creates_managed_dirs(tmp_path: Path) -> None:
    paths = ProjectPaths.from_root(tmp_path)
    ensure_project_directories(paths)
    for directory in paths.managed_directories():
        assert directory.is_dir()


def test_ensure_project_directories_rejects_file_collision(tmp_path: Path) -> None:
    (tmp_path / "artifacts").write_text("not a directory", encoding="utf-8")
    paths = ProjectPaths.from_root(tmp_path)
    with pytest.raises(PathResolutionError):
        ensure_project_directories(paths)
