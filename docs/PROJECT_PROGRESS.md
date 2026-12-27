# InkVision Project Progress & Handoff Log

This file is the authoritative phase-by-phase handoff record for **InkVision — Handwritten Character Recognition** (`CodeAlpha_HandwrittenCharacterRecognition`).

---

## Current Status

- **Active Phase:** Phase 1 — Project Foundation, Architecture & Engineering Setup
- **Phase 1 Status:** Implemented locally (see verification and push blockers below)
- **Dataset Downloaded:** No (EMNIST ByClass deferred to Phase 2)
- **Preprocessing Implemented:** No
- **Models Trained:** No (no accuracy or benchmark metrics exist yet)
- **Streamlit App Built:** No

---

## Repository Inspection Findings (Phase 1)

- **Working directory:** `d:\ML-03`
- **Initial contents:** Empty directory (`0` entries); no existing user work, README, or config files to preserve.
- **Initial Git state:** Not a Git repository (no `.git` directory found in `d:\ML-03` or parent directories). Initialized a single Git repository on branch `main` (`git init -b main`).
- **Remote `origin`:** **Missing / not configured.** No remote URL was invented or added; push to `origin main` is blocked until the user attaches the intended `CodeAlpha_HandwrittenCharacterRecognition` GitHub remote.
- **Local Python environment:** Python `3.14.6` (`C:\Python314\python.exe`) with `numpy 2.5.2`, `pandas 3.0.5`, `pillow 12.3.0`, `opencv-python 5.0.0.93`, `scikit-learn 1.9.0`, `torch 2.14.0+cpu`, `torchvision 0.29.0+cpu`, `pytest 9.1.1`, `ruff 0.16.3`. Target project compatibility is Python `3.12` (`.python-version`, `requires-python = ">=3.11,<3.15"`).
- **Environment note:** Host experienced a transient Windows paging-file exhaustion error during the very first shell command (`~1.3 GB` free physical / virtual RAM afterwards). Heavy package installs, dataset downloads, and training were intentionally avoided.

---

## Phase 1 Deliverables Completed

- **Project layout:** `app/` (`components/`), `src/inkvision/` (`data/`, `preprocessing/`, `models/`, `training/`, `evaluation/`, `inference/`, `utils/`), `scripts/`, `configs/`, `tests/`, `artifacts/`, `data/` (`raw/`, `interim/`, `processed/`, `metadata/`), `docs/`, `.github/workflows/`.
- **Core Python package (`src/inkvision/`):**
  - `__init__.py` — metadata and public exports (`__version__ = "0.1.0"`).
  - `exceptions.py` — `InkVisionError`, `ConfigurationError`, `PathResolutionError`, `DatasetNotReadyError`, `ArtifactError`.
  - `config.py` — typed frozen dataclasses (`DatasetConfig`, `TrainingConfig`, `ProjectConfig`), EMNIST ByClass constants (`62` classes = `10` digits + `26` uppercase + `26` lowercase, `28×28×1`), finite-value validation, and explicit non-ASCII warning.
  - `utils/paths.py` — `get_project_root`, `ProjectPaths`, `ensure_project_directories`.
  - `utils/seed.py` — `SeedStatus`, `set_global_seed` (Python stdlib, NumPy when installed, optional PyTorch when installed).
  - `utils/logging.py` — idempotent `configure_logging` and namespaced `get_logger`.
  - Subpackage stubs (`data`, `preprocessing`, `models`, `training`, `evaluation`, `inference`) marked as planned.
- **Configuration & CI:** `.gitignore`, `.python-version` (`3.12`), `pyproject.toml`, `requirements.txt`, `requirements-dev.txt`, `.github/workflows/tests.yml`.
- **Documentation:** `README.md`, `docs/ARCHITECTURE.md`, `docs/DESIGN_SYSTEM.md`, `docs/DEVELOPMENT.md`, `docs/PROJECT_PROGRESS.md`.
- **Tests:** `tests/test_imports.py`, `tests/test_config.py`, `tests/test_paths.py`, `tests/test_seed.py`, `tests/test_logging.py`, `tests/test_structure.py`.

---

## Verification Results

- **Ruff lint (`python -m ruff check .`):** Passed (`All checks passed!`).
- **Ruff format (`python -m ruff format --check .`):** Passed (`24 files already formatted`, after auto-formatting `src/inkvision/config.py`).
- **Pytest (`python -m pytest -v --basetemp <scratch>`):** Passed (`44 passed in 0.17s`).
  - *Environment note:* Default Windows temp path `C:\Users\LENOVO\AppData\Local\Temp\pytest-of-SVKM` raised `PermissionError [WinError 5]`; re-running with `--basetemp` in a writable directory resolved it cleanly.
- **Push to `origin main`:** Blocked — `origin` remote is not configured.

---

## Known Blockers & Actions Needed

1. **Missing Git remote (`origin`):** Add the actual GitHub repository URL before pushing:
   ```bash
   git remote add origin <your-CodeAlpha_HandwrittenCharacterRecognition-url>
   git push -u origin main
   ```
2. **Host virtual memory headroom:** Recommend closing heavy background processes or expanding the Windows pagefile before Phase 2 dataset extraction and later PyTorch training.

---

## Next Phase — Phase 2: Dataset Acquisition & Verification

1. Acquire **EMNIST ByClass** into `data/raw/` (never commit raw files to Git).
2. Preserve official train and test partitions.
3. Verify exact image orientation (transpose/rotation correction) visually and programmatically.
4. Verify exact 62-class label mapping from official EMNIST metadata (do **not** assume ASCII ordering).
5. Save class distribution and split metadata under `data/metadata/`.
6. Add focused unit tests for mapping integrity and partition isolation without downloading data in CI.
