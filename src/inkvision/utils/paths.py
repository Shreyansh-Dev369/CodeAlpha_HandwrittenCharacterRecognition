"""Repository path discovery and directory management."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from inkvision.exceptions import PathResolutionError

_ROOT_MARKERS: tuple[str, ...] = ("pyproject.toml",)


def get_project_root(start: Path | None = None) -> Path:
    """Locate the InkVision repository root by searching upward for ``pyproject.toml``.

    Args:
        start: Optional file or directory path to begin searching from. Defaults
            to this module's location.

    Returns:
        Resolved absolute path to the repository root directory.

    Raises:
        PathResolutionError: If the root marker cannot be found.
    """
    origin = Path(__file__).resolve() if start is None else Path(start).resolve()
    search_start = origin if origin.is_dir() else origin.parent

    for candidate in (search_start, *search_start.parents):
        if all((candidate / marker).is_file() for marker in _ROOT_MARKERS):
            return candidate

    raise PathResolutionError(
        f"Could not locate project root containing {_ROOT_MARKERS} starting from {search_start}."
    )


@dataclass(frozen=True)
class ProjectPaths:
    """Canonical directory layout anchored to a single repository root."""

    root: Path

    def __post_init__(self) -> None:
        resolved = Path(self.root).expanduser().resolve()
        object.__setattr__(self, "root", resolved)

    @classmethod
    def from_root(cls, root: Path | None = None) -> ProjectPaths:
        """Build ``ProjectPaths`` from an explicit root or the discovered repository root."""
        target = get_project_root() if root is None else Path(root)
        return cls(root=target)

    @property
    def app(self) -> Path:
        return self.root / "app"

    @property
    def app_components(self) -> Path:
        return self.app / "components"

    @property
    def src(self) -> Path:
        return self.root / "src"

    @property
    def configs(self) -> Path:
        return self.root / "configs"

    @property
    def scripts(self) -> Path:
        return self.root / "scripts"

    @property
    def tests(self) -> Path:
        return self.root / "tests"

    @property
    def artifacts(self) -> Path:
        return self.root / "artifacts"

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def data_raw(self) -> Path:
        return self.data / "raw"

    @property
    def data_interim(self) -> Path:
        return self.data / "interim"

    @property
    def data_processed(self) -> Path:
        return self.data / "processed"

    @property
    def data_metadata(self) -> Path:
        return self.data / "metadata"

    @property
    def docs(self) -> Path:
        return self.root / "docs"

    def managed_directories(self) -> tuple[Path, ...]:
        """Return runtime directories that may be created automatically."""
        return (
            self.artifacts,
            self.data_raw,
            self.data_interim,
            self.data_processed,
            self.data_metadata,
        )


def ensure_project_directories(paths: ProjectPaths) -> ProjectPaths:
    """Create InkVision runtime directories if they do not already exist.

    Raises:
        PathResolutionError: If a target path exists as a non-directory file.
    """
    for directory in paths.managed_directories():
        if directory.exists() and not directory.is_dir():
            raise PathResolutionError(
                f"Expected a directory at {directory}, found an existing file."
            )
        directory.mkdir(parents=True, exist_ok=True)
    return paths
