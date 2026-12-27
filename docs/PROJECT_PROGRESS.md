# InkVision Project Progress & Handoff Log

This file is the authoritative phase-by-phase handoff record for **InkVision — Handwritten Character Recognition** (`CodeAlpha_HandwrittenCharacterRecognition`).

---

## Current Status

- **Active Phase:** Phase 5 — CNN Architecture, Training & Validation (complete locally; Phase 6 final test eval not started)
- **Phase 1 Status:** Complete locally (`789c5fe`, `3329677`)
- **Phase 2 Status:** Complete locally (`cf6a822`, `349b01e`, `d3ef6f4`)
- **Phase 3 Status:** Complete locally (`670e4aa`, `7281b6f`, `5976664`)
- **Phase 4 Status:** Complete locally (`aea8509`, `7e40144`, `d81415c`)
- **Phase 5 Status:** Complete locally (see validation results, verification, and push blockers below)
- **Dataset Downloaded & Validated:** Yes — official EMNIST ByClass (`697,932` train / `116,323` test / `814,255` total)
- **Preprocessing & DataLoaders Implemented:** Yes (`v1.0.0`, `unit_scale` `[0.0, 1.0]`, oriented `uint8` memmap cache)
- **Models Trained:** Classical ML baselines + 2 `InkVisionCNN` runs (all **validation-only**; `official_test` untouched for Phase 6). Best validation model: `cnn_wce_aug_s150k` (`val_acc = 0.8602`, `macro_f1 = 0.7376`, `weighted_f1 = 0.8485`, `1.03 MB`).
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

## Phase 3 Deliverables Completed

- **Shared preprocessing (`src/inkvision/preprocessing/`):**
  - `config.py` — `PREPROCESSING_VERSION = "1.0.0"`, `NormalizationConfig` (default `unit_scale` `[0, 255] -> [0.0, 1.0]`, optional train-only `standardize`), `AugmentationConfig` (default `enabled=False`, flips disallowed, rotation `<= 15°`), `PreprocessingConfig`.
  - `validation.py` — grayscale/RGBA loader, canonical `28×28` validation, verified Phase 2 orientation reuse, border-median polarity adaptation, aspect-preserving `20×20` crop/center `BICUBIC` resize, float32 normalization.
  - `pipeline.py` — single shared `ImagePreprocessor` returning `(N, 1, 28, 28)` or `(N, 784)` `float32`, `fit_train_normalization_stats`, `to_tensor`, `preprocess_for_inference`.
  - `augmentation.py` — lazy `torchvision` training-only `RandomAffine` + optional noise clamp (returns `None` when disabled).
  - `dataset.py` — oriented `uint8` memmap cache (`data/interim/emnist/`, `639,190,687` bytes), deterministic stratified train/val split strictly inside official train, classical `(B, 784)` batch iterator, PyTorch `Dataset` / `DataLoader` bundle forbidding evaluation transforms and shuffling only train.
  - `exploration.py` + `scripts/explore_emnist.py` — streaming exploration (`24.91s`, `64.92 MB` peak Python heap) + 6 Pillow diagnostic charts under git-ignored `artifacts/diagnostics/exploration/` and `data/metadata/exploration_summary.json`.
- **Key exploration findings:** `66.78%` pure zero background, `32.86%` anti-aliased midtones (`1–254`), `0.37%` saturated `255`; active pixels train mean `260.45 ± 66.97` (`min=52`, `max=516`); tight train/test alignment; real atypical glyphs (`i`/`l` at `52 px`, `8` at `516 px`, cursive `m` at `w/h=6.50`).
- **Documentation:** Created `docs/PREPROCESSING.md` and `docs/DATA_EXPLORATION.md`; updated `README.md`, `docs/ARCHITECTURE.md`, and `docs/PROJECT_PROGRESS.md`.
- **Tests:** Added `tests/test_preprocessing_pipeline.py` and `tests/test_preprocessing_dataset.py` (synthetic fixtures; PyTorch loader test runs locally via `importorskip("torch")`).

---

## Phase 4 Deliverables Completed

- **Modular classical ML package (`src/inkvision/models/classical/`):**
  - `config.py` — `ClassicalExperimentConfig` (enforcing `evaluation_split="val"`), `assert_train_val_isolation`, `hash_indices`, `create_stratified_subset`.
  - `models.py` — scikit-learn `Pipeline` factory (`dummy_majority`, `logreg_sgd`, `linear_svm_sgd`, `logreg_lbfgs`, `linear_svc`, `random_forest`) with train-only scaler support and feature/label validators.
  - `training.py` — memory-safe streaming `partial_fit` (CSR sparse optimization for `unit_scale`, saving ~67% zero ops) + bounded subset fitting + `tracemalloc` heap tracking + global seeding.
  - `prediction.py` — `predict_from_features`, batched `predict_batches`, and `predict_single_image` reusing `ImagePreprocessor` with optional Top-K scores.
  - `evaluation.py` — genuine `sklearn.metrics` overall/per-class/per-group metrics, `classification_report`, `62×62` confusion matrix, error-destination matrix, top confused pairs, and error taxonomy (exact case pairs vs ambiguous digit-letter vs same-group vs other cross-group).
  - `persistence.py` — atomic `joblib` + `metadata.json` save/load with SHA-256 checksum verification, schema/dimension validation, no-overwrite guard, `compression_level` tracking, optional `mmap_mode="r"` zero-copy reload, and round-trip prediction checker.
  - `tracking.py` — software env capture, dataset manifest summary, per-run JSON/CSV/report/confusion-matrix outputs, and `results_summary.csv`.
  - `visualization.py` — 4 darkroom-styled Pillow PNG charts (no `matplotlib` dependency required).
- **CLI runner:** `scripts/train_classical_baselines.py` (never opens or loads the official test partition).
- **Real validation benchmark (`628,142` train / `69,790` val, seed `42`, official test untouched):**
  - **`random_forest_s30k` (selected best):** `val_acc=0.7565`, `macro_f1=0.5442`, `weighted_f1=0.7273` (`digit=0.9170`, `upper=0.6203`, `lower=0.5756`), trained on `30,000` stratified subset in `61.39s`; saved uncompressed (`401.05 MB`, `mmap_mode="r"` reload verified exact match across all `69,790` val samples).
  - `linear_svm_sgd_a1e5`: `val_acc=0.6895`, `macro_f1=0.4883`, `weighted_f1=0.6615` (`1.00 MB`, `166.00s`).
  - `logreg_sgd_a1e4`: `val_acc=0.6905`, `macro_f1=0.4867`, `weighted_f1=0.6595` (`1.07 MB`, `178.41s`).
  - `logreg_sgd_a1e5`: `val_acc=0.6884`, `macro_f1=0.4865`, `weighted_f1=0.6603` (`1.08 MB`, `409.27s`).
  - `linear_svm_sgd_a1e4`: `val_acc=0.6894`, `macro_f1=0.4828`, `weighted_f1=0.6598` (`1.01 MB`, `166.93s`).
  - `logreg_sgd_std_a1e3` (train-only `StandardScaler`): `val_acc=0.6584`, `macro_f1=0.4484`, `weighted_f1=0.6333` (`0.54 MB`, `625.29s`).
  - `dummy_majority`: `val_acc=0.0550`, `macro_f1=0.0017`, `weighted_f1=0.0057` (`0.06s`).
- **Key error-analysis finding:** `83.14%` of `random_forest_s30k` errors (`14,130 / 16,995`) occur on letters; `48.09%` are ambiguous digit-letter (`33.62%`) or exact upper/lower case pairs (`14.47%`). Lowercase `c`, `o`, `q`, `s` scored `0.0000` F1.
- **Documentation & tests:** Created `docs/CLASSICAL_ML_RESULTS.md`; updated `README.md` and `docs/PROJECT_PROGRESS.md`; added `tests/test_classical_config_and_isolation.py` and `tests/test_classical_pipeline.py` (CI-safe via `importorskip("sklearn")` / `importorskip("joblib")`).

---

## Phase 5 Deliverables Completed

- **Modular PyTorch CNN package (`src/inkvision/models/cnn/`):**
  - `config.py` — `CNNArchitectureConfig` (configurable `channels`, `convs_per_stage`, `head_dim`, dropout, BN), `CNNTrainingConfig` (enforcing `evaluation_split="val"`), and `compute_train_class_weights` (strictly train-only).
  - `architecture.py` — `InkVisionCNN` (3-stage `Conv-BN-ReLU-Pool-Dropout` + `AdaptiveAvgPool2d(3×3)` + `Linear-BN-ReLU-Dropout-Linear(62)` logits), `count_parameters`, `validate_cnn_input`.
  - `device.py` — hardware detection (`auto`/`cpu`/`cuda`), AMP gating (CUDA-only), `describe_device`.
  - `checkpoint.py` — atomic `weights_only=True`-safe checkpointing (`safe_globals([TorchVersion])`), SHA-256 checksums, `model_metadata.json`, `load_cnn_for_inference`.
  - `training.py` — `EarlyStopping`, `AdamW`/`Adam`/`SGD`, `CosineAnnealingLR`/`ReduceLROnPlateau`, per-sample vectorized `apply_training_affine_batch` (training only, zero flips), `channels_last` CPU acceleration, per-epoch `last_checkpoint.pt` resume, JSON/CSV training history.
  - `prediction.py` — `predict_cnn_batches`, `predict_cnn_single_image` (reusing `ImagePreprocessor`, returning Top-K probabilities), `benchmark_cnn_latency`.
  - `visualization.py` — darkroom Pillow `render_training_curves_chart` and `render_cnn_vs_classical_chart` (reuses Phase 4 confusion-matrix and error-analysis renderers).
- **CLI runner:** `scripts/train_cnn.py` (never opens or accesses official test partition; supports `--resume`, `--overwrite`, and automatic skip if valid checkpoint exists).
- **Real validation runs (`150,000` stratified train subset / exact Phase 4 `69,790` val split, CPU only, official test untouched):**
  - **`cnn_wce_aug_s150k` (selected best, `artifacts/models/cnn/best/`):** `252,638` params, `1.03 MB`, mild train-only class weighting (`power=0.35`) + safe affine augmentation, 5 epochs (cleanly resumed from Epochs 3 and 4, `96.4–100.9 s/ep` at `threads=4`): `val_loss=0.3804`, `val_acc=0.8602`, `macro_precision=0.7749`, `macro_recall=0.7384`, **`macro_f1=0.7376`**, `weighted_f1=0.8485` (`digit=0.9428`, `upper=0.8345`, `lower=0.7157`), `0.58 ms` single-image / `0.13 ms/sample` batch-64 CPU latency (`channels_last`, `threads=4`).
  - `cnn_base_s150k` (unweighted CE, no augmentation): `val_loss=0.3679`, `val_acc=0.8648`, `macro_precision=0.7948`, `macro_recall=0.7277`, `macro_f1=0.7304`, `weighted_f1=0.8487` (`digit=0.9521`, `upper=0.8463`, `lower=0.7021`), `1.03 MB`.
- **Key error-analysis findings:** `79.94%` of `cnn_wce_aug_s150k` errors (`7,802 / 9,760`) are digit–letter lookalikes (`49.40%`) or exact upper/lower case pairs (`30.54%`); within-group other errors dropped to `594` (`0.85%` of val). Mild weighting lifted lowercase `'c'` F1 `0.0070→0.2176` (`31×`), `'f'` `0.0866→0.2324`, `'u'` `0.1013→0.2275`, `'l'` `0.2589→0.3399` (`'o'` stayed `0.0000`).
- **Comparison vs best classical (`random_forest_s30k`):** **`+0.1933` Macro F1**, **`+0.1037` Accuracy**, **`+0.1212` Weighted F1**, **`389×` smaller artifact** (`1.03 MB` vs `401.05 MB` uncompressed), **`112×` faster single-image CPU inference** (`0.58 ms` vs `64.95 ms`).
- **Documentation & tests:** Created `docs/CNN_TRAINING.md`; updated `README.md` and `docs/PROJECT_PROGRESS.md`; added `tests/test_cnn_config.py` and `tests/test_cnn_pipeline.py` (CI-safe via `importorskip("torch")` / `importorskip("sklearn")`).

---

## Verification Results

- **Phase 1 baseline:** Ruff passed; Pytest `44 passed`.
- **Phase 2 baseline:** Ruff passed; Pytest `60 passed`.
- **Phase 3 baseline:** Ruff passed; Pytest `73 passed`.
- **Phase 4 baseline:** Ruff passed; Pytest `89 passed`.
- **Phase 5 Ruff lint (`python -m ruff check .`):** Passed (`All checks passed!`).
- **Phase 5 Ruff format (`python -m ruff format --check .`):** Passed (`70 files already formatted`).
- **Phase 5 Pytest (`python -m pytest -q --basetemp <external>`):** Passed (`95 passed`).
- **Host env note:** Use `--threads 4` (physical cores) for PyTorch CPU training/inference on this i5-1135G7 (`~2.2×` faster than 8 hyperthreads, lower arena memory). Set `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1` for mixed NumPy/PyTorch/sklearn imports.
- **Push to `origin main`:** Blocked — `origin` remote is not configured.

---

## Known Blockers & Actions Needed

1. **Missing Git remote (`origin`):** Add the actual GitHub repository URL before pushing:
   ```bash
   git remote add origin <your-CodeAlpha_HandwrittenCharacterRecognition-url>
   git push -u origin main
   ```
2. **Host virtual memory & `C:` free space:** `FreeVirtualMemory` stayed `~630–796 MiB` (causing one transient allocator OOM at Epoch 4 before clean resume), and `C:` is near full (`D:` has `~45 GB` free). Keep artifacts/scratch on `D:`.

---

## Next Phase — Phase 6: Final Official Test Evaluation & Model Finalization

**Prerequisites (all met locally):**
- Validated EMNIST ByClass official test partition (`116,323` samples) remains **100% untouched**.
- Selected CNN checkpoint (`artifacts/models/cnn/best/`, `cnn_wce_aug_s150k`, `val_macro_f1 = 0.7376`, `val_acc = 0.8602`, `1.03 MB`) plus classical reference (`artifacts/models/classical/best/`, `random_forest_s30k`, `val_macro_f1 = 0.5442`, `val_acc = 0.7565`).
- Shared `ImagePreprocessor` (`v1.0.0`) verified across training, validation, and single-image inference.

**Phase 6 scope (do NOT start until instructed):**
1. Perform one-time final evaluation of the selected CNN (and reference classical model) on the untouched official `116,323`-sample test partition.
2. Freeze final inference contract and model card metrics before Phase 7 Streamlit app development.
