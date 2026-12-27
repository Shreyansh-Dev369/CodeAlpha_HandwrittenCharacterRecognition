"""Tests verifying the foundational repository structure and ignore rules."""

from inkvision.utils.paths import ProjectPaths


def test_expected_directories_exist() -> None:
    paths = ProjectPaths.from_root()
    required_dirs = (
        paths.app,
        paths.app_components,
        paths.src / "inkvision",
        paths.configs,
        paths.scripts,
        paths.tests,
        paths.artifacts,
        paths.data_raw,
        paths.data_interim,
        paths.data_processed,
        paths.data_metadata,
        paths.docs,
        paths.root / ".github" / "workflows",
    )
    for directory in required_dirs:
        assert directory.is_dir(), f"Missing directory: {directory}"


def test_expected_foundation_files_exist() -> None:
    paths = ProjectPaths.from_root()
    required_files = (
        paths.root / ".gitignore",
        paths.root / ".python-version",
        paths.root / "pyproject.toml",
        paths.root / "requirements.txt",
        paths.root / "requirements-dev.txt",
        paths.root / "README.md",
        paths.root / ".github" / "workflows" / "tests.yml",
        paths.docs / "ARCHITECTURE.md",
        paths.docs / "DESIGN_SYSTEM.md",
        paths.docs / "DEVELOPMENT.md",
        paths.docs / "PROJECT_PROGRESS.md",
    )
    for file_path in required_files:
        assert file_path.is_file(), f"Missing file: {file_path}"


def test_gitignore_excludes_datasets_artifacts_and_secrets() -> None:
    paths = ProjectPaths.from_root()
    gitignore = (paths.root / ".gitignore").read_text(encoding="utf-8")
    for expected_pattern in ("data/raw/*", "artifacts/*", ".env", ".venv/", "*.pt", "*.pth"):
        assert expected_pattern in gitignore
