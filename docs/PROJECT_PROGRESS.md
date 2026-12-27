# InkVision Project Progress & Handoff Log

This file is the authoritative phase-by-phase handoff record for **InkVision — Handwritten Character Recognition** (`CodeAlpha_HandwrittenCharacterRecognition`).

---

## Current Status

- **Active Phase:** Phase 2 — EMNIST ByClass Dataset Acquisition & Validation
- **Phase 1 Status:** Complete locally (`789c5fe`, `3329677`)
- **Phase 2 Status:** Complete locally (see verification and push blockers below)
- **Dataset Downloaded & Validated:** Yes — official EMNIST ByClass under git-ignored `data/raw/emnist/` (`697,932` train / `116,323` test / `814,255` total, `integrity_passed=true`)
- **Preprocessing Pipeline Implemented:** No (only orientation transform verified for dataset reading)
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

## Phase 2 Deliverables Completed

- **Acquisition & integrity (`src/inkvision/data/acquisition.py`, `scripts/acquire_emnist.py`):**
  - Resumable HTTP `Range` download from official NIST URL (`https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip`, `561,753,746` bytes, `Last-Modified: Thu, 14 Mar 2024 11:53:53 GMT`).
  - Archive MD5 matched `torchvision.datasets.EMNIST.md5` (`58c8d27c78d21e728a6bc7b3cc06412e`); local SHA-256 `fb9bb67e33772a9cc0b895e4ecf36d2cf35be8b709693c3564cea2a019fcda8e`.
  - Extracted only the 5 `emnist-byclass-*` files (`202,849,524` bytes) into git-ignored `data/raw/emnist/` and removed the temporary `gzip.zip` archive.
- **IDX parser & orientation (`src/inkvision/data/idx.py`, `src/inkvision/data/orientation.py`):**
  - Streaming IDX3/IDX1 parser validating magic numbers, dimensions, exact byte counts, trailing bytes, and official `emnist-byclass-mapping.txt` contiguity and uniqueness.
  - Orientation transform `orient_emnist_image` (`np.swapaxes(image, -2, -1)`) verified visually against raw IDX samples across digits, uppercase, and lowercase.
- **Validation & diagnostics (`src/inkvision/data/validation.py`, `scripts/validate_emnist.py`):**
  - Verified `697,932` train / `116,323` test (`814,255` total), `62` classes, `28×28` `uint8` `[0, 255]`, `0` invalid labels, `0` missing classes, `0` blank/saturated images, `20.20×` max/min imbalance (`1` vs `j`).
  - Documented `9` within-train duplicate image records (`0` within-test) and `5` cross-partition exact image hash matches (`2` same-label, `3` conflicting-label) without altering official partitions.
  - Generated local git-ignored metadata (`data/metadata/emnist_manifest.json`, `class_mapping.json`, `dataset_validation_report.json`) and visual preview grids (`artifacts/diagnostics/emnist_orientation_check.png`, `emnist_class_samples.png`).
- **Exceptions & ignore rules:** Added `DatasetDownloadError` and `DatasetValidationError`; extended `.gitignore` with `*.part`, `*.tmp`, `*.partial`, `*.gz`, `*.zip`.
- **Documentation:** Created `docs/DATASET_CARD.md`; updated `README.md`, `docs/ARCHITECTURE.md`, and `docs/PROJECT_PROGRESS.md`.
- **Tests:** Added `tests/test_emnist_idx.py`, `tests/test_emnist_acquisition.py`, `tests/test_emnist_validation.py` (synthetic fixtures; zero network calls or full dataset loads).

---

## Verification Results

- **Phase 1 baseline:** Ruff check & format passed; Pytest `44 passed`.
- **Phase 2 Ruff lint (`python -m ruff check .`):** Passed (`All checks passed!`).
- **Phase 2 Ruff format (`python -m ruff format --check .`):** Passed (`34 files already formatted`).
- **Phase 2 Pytest (`python -m pytest -v --basetemp <scratch>`):** Passed (`60 passed in 0.40s`).
  - *Environment note:* Same Windows temp ACL quirk (`C:\Users\LENOVO\AppData\Local\Temp\pytest-of-SVKM`); passing `--basetemp` resolved it cleanly.
- **CI update:** Added lightweight `data` extra (`numpy`, `pillow`) in `pyproject.toml` and updated `.github/workflows/tests.yml` to install `.[data,dev]` (still no PyTorch or dataset downloads in CI).
- **Push to `origin main`:** Blocked — `origin` remote is not configured.

---

## Known Blockers & Actions Needed

1. **Missing Git remote (`origin`):** Add the actual GitHub repository URL before pushing:
   ```bash
   git remote add origin <your-CodeAlpha_HandwrittenCharacterRecognition-url>
   git push -u origin main
   ```
2. **Host virtual memory headroom:** RAM remained constrained (`~800–924 MB` free virtual/physical during Phase 2). Keep batch/chunk sizes bounded and consider expanding the Windows pagefile before Phase 4/5 PyTorch CNN training.

---

## Next Phase — Phase 3: Shared Preprocessing Pipeline & Data Loaders

**Prerequisites (all met locally):**
- Verified `data/raw/emnist/` files matching checksums in `docs/DATASET_CARD.md`.
- Official class mapping parsed from `emnist-byclass-mapping.txt` (`data/metadata/class_mapping.json`).
- Confirmed upright orientation transform (`inkvision.data.orientation.orient_emnist_image`).
- Official train/test split preserved (`697,932` / `116,323`); validation split must be carved strictly from official train.

**Phase 3 scope:**
1. Implement canonical shared preprocessing (`src/inkvision/preprocessing/`) supporting both EMNIST arrays and real-world canvas/upload images (grayscale, polarity normalization, bounding-box crop, aspect-preserving resize, center padding to `28×28`, normalization).
2. Implement deterministic train/val split helper isolated from the official test set.
3. Add unit tests verifying train-serve preprocessing parity and shape/dtype invariants.
