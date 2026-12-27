# InkVision Project Progress & Handoff Log

This file is the authoritative phase-by-phase handoff record for **InkVision — Handwritten Character Recognition** (`CodeAlpha_HandwrittenCharacterRecognition`).

---

## Current Status

- **Active Phase:** Phase 8 Follow-Up — GitHub Release, CI Fix & README Correction (24 commits pushed to public `origin/main`; CI collection error fixed; public deployment, model hosting & license selection pending)
- **Phase 1 Status:** Complete (`789c5fe`, `3329677`)
- **Phase 2 Status:** Complete (`cf6a822`, `349b01e`, `d3ef6f4`)
- **Phase 3 Status:** Complete (`670e4aa`, `7281b6f`, `5976664`)
- **Phase 4 Status:** Complete (`aea8509`, `7e40144`, `d81415c`)
- **Phase 5 Status:** Complete (`46b071a`, `3e57ec7`, `fde3eed`, `a796890`)
- **Phase 6 Status:** Complete (`56f1db1`, `52177f3`, `d1b9237`)
- **Phase 7 Status:** Complete (`ac669ab`, `87e3aeb`, `c65e4d4`, `12cdb71`)
- **Phase 8 Status:** Complete and pushed (`6c87188`, `3b63868`); initial CI run `52101129399` failed on `torch`-free pytest collection and is fixed via lazy exports below
- **Dataset Downloaded & Validated:** Yes — official EMNIST ByClass (`697,932` train / `116,323` test / `814,255` total)
- **Preprocessing & DataLoaders Implemented:** Yes (`v1.0.0`, `unit_scale` `[0.0, 1.0]`, oriented `uint8` memmap cache)
- **Models Evaluated on Official Test (ONCE):** Yes — frozen `cnn_wce_aug_s150k` (`test_acc = 0.8607`, `macro_f1 = 0.7335`, `weighted_f1 = 0.8490`, `ECE = 0.0139`, `1.03 MB`) selected over `random_forest_s30k` (`test_acc = 0.7559`, `macro_f1 = 0.5431`, `weighted_f1 = 0.7266`, `401.05 MB`).
- **Streamlit App Built:** Yes (`app/streamlit_app.py`; local QA & live user-journey verified; not publicly deployed)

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

## Phase 6 Deliverables Completed

- **Evaluation & calibration package (`src/inkvision/evaluation/`):**
  - `calibration.py` — `stable_softmax`, `compute_nll`, validation-only `fit_temperature_scaler` (bounded NLL minimization), `compute_calibration_metrics` (ECE, MCE, NLL, Brier, reliability bins, correct vs incorrect stats).
  - `final_eval.py` — `ensure_single_shot_guard`, `sha256_file`, `collect_cnn_logits`, `analyze_lookalike_clusters`, `select_representative_misclassifications`, `benchmark_callable_latency`, `write_json`.
  - `visualization.py` — darkroom Pillow `render_raw_confusion_matrix_heatmap`, `render_per_class_f1_chart`, `render_misclassified_gallery`, `render_calibration_chart`.
- **Decoupled inference interface (`src/inkvision/inference/`):**
  - `schemas.py` — `PredictionCandidate`, `PredictionResult`, `format_readable_character_name`.
  - `predictor.py` — `InkVisionPredictor` (`from_artifact_dir`, `predict`, `predict_batch`, `get_model_info`), `get_default_predictor` (thread-safe cache), `clear_predictor_cache`. Zero imports of training code, scikit-learn, or joblib (enforced by AST test).
- **One-shot runner:** `scripts/evaluate_final_test.py` (froze & SHA-256 verified both candidates into `selection_freeze.json` BEFORE opening official test; fitted `T=0.995929` strictly on validation; evaluated each candidate once on all `116,323` test samples).
- **Official test results (`116,323` samples: `57,918` digit / `31,346` upper / `27,059` lower):**
  - **`cnn_wce_aug_s150k` (final default model):** `acc=0.8607`, `macro_prec=0.7645`, `macro_rec=0.7358`, **`macro_f1=0.7335`**, `weighted_f1=0.8490` (`digit=0.9439`, `upper=0.8311`, `lower=0.7170`), `ECE 0.0143→0.0139`, `NLL 0.3785→0.3784`, `1.03 MB`, `0.61 ms` single / `7,712 img/s` batch-64 (`channels_last`, `th=4`); `InkVisionPredictor` end-to-end `0.72 ms` single / `5,578 img/s` batch-64.
  - `random_forest_s30k` (retained classical reference): `acc=0.7559`, `macro_prec=0.6707`, `macro_rec=0.5215`, `macro_f1=0.5431`, `weighted_f1=0.7266` (`digit=0.9151`, `upper=0.6154`, `lower=0.5777`), `401.05 MB` uncompressed, `13.73 ms` single / `2,682 img/s` batch-64.
- **Artifact hashes (git-ignored):** CNN `1fcff701...08a9`, calibration JSON `3f97b68f...06cd`, RF `53e41457...be48`.
- **Charts & reports:** `artifacts/evaluation/final/` (`final_test_report.json`, `final_model_manifest.json`, `selection_freeze.json`, `comparison_summary.csv`, per-class CSVs, reports, confusion matrices, and 7 visually verified PNG figures).
- **Documentation & tests:** Created `docs/FINAL_EVALUATION.md`; updated `README.md` and `docs/PROJECT_PROGRESS.md`; added `tests/test_final_eval_and_calibration.py` and `tests/test_inference.py`.

---

## Phase 7 Deliverables Completed

- **Modular Streamlit application (`app/`):**
  - `app/streamlit_app.py` — thin entry point, `st.set_page_config`, `@st.cache_resource` predictor caching (avoiding caching transient missing-model failures), session-state orchestration, `Draw Character` / `Upload Image` workspace.
  - `app/config.py` — upload limits (`5 MB`, PNG/JPG/JPEG), `INKVISION_MODEL_DIR` override, decimal SI `format_bytes`, verified Phase 6 evaluation snapshot loader (`artifacts/evaluation/final/` with documented fallback).
  - `app/errors.py` — typed UI validation exceptions and non-leaky user messages.
  - `app/image_io.py` — in-memory PNG/JPG/JPEG validation (EXIF transpose, alpha flattening, decompression-bomb cap, corrupt-file rejection), canvas PNG data URL decoder, single-pass `prepare_analysis_views` reusing shared `inkvision.preprocessing.validation` helpers with bit-for-bit parity, nearest-neighbor `28×28` and Prussian-ink tensor preview renderers.
  - `app/service.py` — `ModelStatus`, `TopKDisplayRow`, `AmbiguityNotice`, `RecognitionResponse`, `run_recognition` delegating strictly to `InkVisionPredictor`.
  - `app/theme.py` — editorial warm off-white paper (`#F4F1EA`) & graphite (`#1E2126`) design system, Prussian fountain-pen blue (`#1D4263`) & Drafting Amber (`#E0A33A`) accents, `Instrument Serif` / `IBM Plex Sans` / `IBM Plex Mono`, `compact_html` / `render_html` (eliminating CommonMark indented HTML code-block parsing), responsive `840px`/`680px` breakpoints, `prefers-reduced-motion`.
  - `app/components/` — `canvas.py` (native `st.components.v2.component` mouse/touch/stylus HTML5 canvas with calligraphy guides behind the ink layer, nib weights `14/20/26 px`, Undo/Clear, zero extra third-party fork), `header.py`, `results.py`, `analysis.py`, `sections.py` (`How It Works`, `Model Information`, `About the Dataset`, `Limitations`).
- **Deployment config & dependency update:** `.streamlit/config.toml` (`maxUploadSize = 5`, light warm-paper theme, `gatherUsageStats = false`), bumped `streamlit>=1.53,<2` in `pyproject.toml` and `requirements.txt`.
- **Documentation & screenshot:** Created `docs/USER_GUIDE.md` and `docs/DEPLOYMENT.md`; captured verified desktop screenshot `docs/assets/inkvision_workspace.png`; updated `README.md` and `docs/PROJECT_PROGRESS.md`.
- **Tests:** Added `tests/test_app_logic.py` (CI-safe pure Python/NumPy/Pillow tests) and `tests/test_app_streamlit.py` (service caching, parity, and Streamlit `AppTest` startup + graceful missing-model tests).
- **Live browser QA findings caught & fixed:**
  1. Eliminated CommonMark `<pre><code>` escaping inside Top-5 ranked bars and model comparison table rows via `compact_html` / `render_html`.
  2. Fixed `768px` tablet horizontal overflow in `Draw Character` mode via single-column collapse below `840px`.
  3. Aligned `01 · CAPTURE` / `02 · OUTPUT` horizontal dividers on a single line.
  4. Added subtle backdrop behind the canvas empty hint text.
  5. Switched `h2.iv-section-title` / `h3` selectors to descendant combinators matching Streamlit's wrapped `data-testid="stHeadingWithActionElements"` DOM (`15.2 px` uppercase eyebrow confirmed) and hid injected anchor icons inside custom plates.

---

## Phase 8 Final Audit & Release Status

- **Audit report:** [FINAL_AUDIT.md](FINAL_AUDIT.md)
- **Release notes:** [RELEASE_NOTES.md](RELEASE_NOTES.md)
- **Completed locally:**
  - Verified full SHA-256 artifact chain (`best_checkpoint.pt`, `calibration.json`, `random_forest_s30k/model.joblib`, `emnist_manifest.json`, `class_mapping.json`) against `selection_freeze.json`, `model_metadata.json`, and `final_model_manifest.json`.
  - Verified zero hardcoded paths, zero unsafe deserialization (`weights_only=True`), zero network calls in `app/` and `src/inkvision/inference/`, zero secrets in tracked files or Git history, and zero committed datasets/weights.
  - Profiled CPU runtime (`39.8 ms` cold model load+warmup, `1.97 ms` mean `280×280` PIL → Top-5, `2.24 MB` peak Python heap, `484.5 ms` cold `AppTest` / `24.2 ms` warm rerun).
  - Ran ad hoc `mypy` (`0` errors in `app/`, `54` annotation-narrowing errors in `src/inkvision/`; not configured in CI).
  - Verified TOML/YAML configs (`.streamlit/config.toml`, `pyproject.toml`, `.github/workflows/tests.yml`).
  - Updated stale documentation (`docs/ARCHITECTURE.md`, `docs/PREPROCESSING.md`, `docs/DESIGN_SYSTEM.md`, `docs/DEPLOYMENT.md`, `README.md`) and `pyproject.toml` classifier (`3 - Alpha`).
- **Unavailable checks (honestly noted):** `pip-audit`, `safety`, and `bandit` are not installed; GitHub Actions and Python `3.12` CI have not executed on GitHub due to missing `origin` remote.

---

## Verification Results

- **Phase 1 baseline:** Ruff passed; Pytest `44 passed`.
- **Phase 2 baseline:** Ruff passed; Pytest `60 passed`.
- **Phase 3 baseline:** Ruff passed; Pytest `73 passed`.
- **Phase 4 baseline:** Ruff passed; Pytest `89 passed`.
- **Phase 5 baseline:** Ruff passed; Pytest `95 passed`.
- **Phase 6 baseline:** Ruff passed (`79 files`); Pytest `101 passed`.
- **Phase 7 Ruff lint (`python -m ruff check .`):** Passed (`All checks passed!`).
- **Phase 7 Ruff format (`python -m ruff format --check .`):** Passed (`96 files already formatted`).
- **Phase 7 Pytest (`python -m pytest -q --basetemp <external>`):** Passed (`111 passed`, `0 failed`).
- **Phase 7 Live Browser QA (`http://127.0.0.1:8501`):** Passed desktop (`1280×800`), tablet (`768×1024`), and mobile (`390×844`) checks with zero JS console errors; interactive drawing canvas recognized a hand-drawn `'7'` at `99.9%` calibrated confidence (`2.66 ms` CPU).
- **Host env note:** Use `--threads 4` for PyTorch CPU inference/training on this i5-1135G7. Set single-thread BLAS env vars for mixed NumPy/PyTorch/sklearn runs.
- **Push to `origin main`:** Complete (`https://github.com/Shreyansh-Dev369/CodeAlpha_HandwrittenCharacterRecognition`, public repo; initial 24 commits through `3b63868` verified on remote).
- **GitHub Actions CI (Python `3.12`):** Run `52101129399` (`3b63868`) and `52101501848` (`00eca12`) failed `pytest` collection (eager `torch` imports and missing repo root in `pythonpath`). Fixed via `134ea40` (PEP 562 lazy exports in `inkvision/inference/__init__.py`, `inkvision/models/cnn/__init__.py`, `app/service.py`) and `5f191c7` (`pythonpath = ["src", "."]`). **Run `52101694844` (`5f191c7d0ed225800e7d6baff3f47340df08f8b3`) passed all checks (`Ruff lint`, `Ruff format check`, `Run pytest`).**

---

## Known Blockers & Actions Needed

1. **Model artifact hosting for Streamlit Community Cloud:** `artifacts/models/cnn/best/` (`1.03 MB` checkpoint + `12.6 KB` metadata + `1.1 KB` calibration) is git-ignored per repository policy. Approve either a GitHub Release / Hugging Face Hub SHA-256-verified fetch OR an explicit `.gitignore` allowlist before public deployment.
2. **Source-code `LICENSE` remains undecided:** Not yet selected or created without owner approval (dataset terms are documented separately in `docs/DATASET_CARD.md`).
3. **Public deployment:** Streamlit Community Cloud authorization and deployment remain pending.
4. **GitHub repository UI metadata:** Description and topics are recommended in the release report (not applied automatically via GitHub UI).
5. **Host virtual memory & `C:` free space:** `FreeVirtualMemory` stays tight and `C:` is near full (`~1.67 GB` free; `D:` has `~41.66 GB` free). Keep artifacts/scratch on `D:`.

---

## Final State (Phase 8 Release Follow-Up)

InkVision `v0.1.0` is pushed to public GitHub (`main` → `origin/main`). Public cloud deployment, model artifact hosting, and source-code license selection remain pending owner decisions.
