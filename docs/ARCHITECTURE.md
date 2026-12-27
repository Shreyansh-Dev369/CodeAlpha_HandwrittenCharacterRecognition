# InkVision System Architecture

This document describes the end-to-end architecture for **InkVision — Handwritten Character Recognition** (`CodeAlpha_HandwrittenCharacterRecognition`) as implemented through Phase 8.

## 1. Implementation Status Summary

| Component | Path | Status |
|---|---|---|
| Package metadata & packaging | `pyproject.toml`, `src/inkvision/__init__.py` | Implemented |
| Centralized configuration & constants | `src/inkvision/config.py` | Implemented |
| Domain exception hierarchy | `src/inkvision/exceptions.py` | Implemented |
| Repository path management | `src/inkvision/utils/paths.py` | Implemented |
| Reproducibility seed helper | `src/inkvision/utils/seed.py` | Implemented |
| Logging configuration | `src/inkvision/utils/logging.py` | Implemented |
| CI workflow (Ruff + Pytest) | `.github/workflows/tests.yml` | Implemented |
| Dataset ingestion, IDX parsing, orientation & validation | `src/inkvision/data/`, `scripts/acquire_emnist.py`, `scripts/validate_emnist.py` | Implemented |
| Image preprocessing, memmap cache, loaders, augmentation & EDA | `src/inkvision/preprocessing/`, `scripts/explore_emnist.py` | Implemented |
| Classical ML baselines & persistence | `src/inkvision/models/classical/`, `scripts/train_classical_baselines.py` | Implemented |
| PyTorch CNN architecture, training & checkpointing | `src/inkvision/models/cnn/`, `scripts/train_cnn.py` | Implemented |
| Calibration & one-shot final evaluation | `src/inkvision/evaluation/`, `scripts/evaluate_final_test.py` | Implemented |
| Decoupled inference interface | `src/inkvision/inference/` | Implemented |
| Modular Streamlit web application | `app/streamlit_app.py`, `app/components/`, `app/service.py`, `app/image_io.py`, `app/theme.py` | Implemented (local) |
| Unit, pipeline, inference & Streamlit `AppTest` suite | `tests/test_*.py` | Implemented (`111` tests) |
| Public cloud deployment & `origin` push | GitHub remote / Streamlit Community Cloud | Pending (see `docs/DEPLOYMENT.md`) |

## 2. End-to-End Architecture Flow

```mermaid
flowchart LR
    RAW["EMNIST ByClass (data/raw)"]
    DATA["data/ (IDX + mapping verification)"]
    PREP["preprocessing/ (ImagePreprocessor v1.0.0)"]
    CML["models/classical/ (baselines)"]
    CNN["models/cnn/ (InkVisionCNN)"]
    EVAL["evaluation/ (calibration + final test)"]
    ART["artifacts/ (weights + manifests, git-ignored)"]
    INF["inference/ (InkVisionPredictor)"]
    UI["app/ (Streamlit + v2 HTML5 Canvas)"]

    RAW --> DATA --> PREP
    PREP --> CML --> EVAL
    PREP --> CNN --> EVAL
    CML --> ART
    CNN --> ART
    EVAL --> ART
    ART --> INF
    PREP --> INF
    INF --> UI
```

## 3. Subsystems

### 3.1 Dataset Ingestion (`src/inkvision/data/`)
- **Target dataset:** EMNIST ByClass (62 classes: 10 digits, 26 uppercase letters, 26 lowercase letters; `28×28` grayscale images).
- **Source policy:** Obtained from the official NIST release or `torchvision.datasets.EMNIST` wrapper referencing it. No raw dataset files are stored in Git.
- **Partition integrity:** Preserve the official EMNIST train and test partitions. Any validation split is carved exclusively from the official training partition with a fixed random seed, keeping the official test split isolated for final evaluation.
- **Mandatory verification checks (Phase 2):**
  - Verify exact image orientation (EMNIST raw binary images are stored transposed/rotated relative to upright reading orientation).
  - Verify exact integer-index-to-character mapping from the official mapping file rather than assuming ASCII order.
  - Record class counts and split sizes in `data/metadata/` without committing raw images.

### 3.2 Image Preprocessing (`src/inkvision/preprocessing/`)
Training and inference must share a single canonical preprocessing contract to eliminate train-serve skew. Two entry adapters converge on the same `28×28` normalized tensor:
1. **EMNIST dataset path:** Apply the verified orientation correction, scale pixel values consistently, and convert to float tensors/arrays.
2. **User input path (canvas / upload):** Convert to grayscale (Pillow), detect/normalize polarity so foreground ink matches EMNIST foreground convention, locate stroke bounding box (OpenCV headless where contour/bounding-box logic is justified), aspect-ratio-preserving resize, center padding onto a `28×28` frame, and apply the identical normalization used during training.

### 3.3 Classical ML Pipeline (`src/inkvision/models/`)
- Establishes credible non-deep-learning reference baselines on the same verified partitions before investing in CNN tuning.
- Candidate scikit-learn models: linear classifier (Logistic Regression / LinearSVC) and feature-engineered or dimensionality-reduced baseline (e.g., PCA or histogram-based features with a linear or margin classifier).
- Exact model choices, subsampling decisions (if compute-bound), and hyperparameters will be recorded in `configs/` during the baseline phase.

### 3.4 PyTorch CNN Training Pipeline (`src/inkvision/models/`, `src/inkvision/training/`)
- Single deep-learning framework: **PyTorch** (no TensorFlow).
- Reproducible seeding via `inkvision.utils.seed.set_global_seed`.
- Structured progression from a compact baseline CNN to a stronger regularized CNN architecture (batch normalization, dropout, moderate spatial augmentation suitable for upright characters — avoiding flips or large rotations that turn `6` into `9`, `b` into `d`, or `p` into `q`).
- Validation-based checkpoint selection, learning-rate scheduling, and early stopping tracked cleanly via `logging`.

### 3.5 Evaluation Methodology (`src/inkvision/evaluation/`)
Because EMNIST ByClass is heavily class-imbalanced and mixes visually ambiguous glyphs:
- Report **overall accuracy** alongside **macro F1** and **weighted F1** across all 62 classes.
- Break down metrics by character group: digits (`0–9`), uppercase (`A–Z`), and lowercase (`a–z`).
- Compute confusion matrix diagnostics and list top confused pairs (such as `0/O/o`, `1/I/l`, `5/S/s`).
- Measure single-sample CPU inference latency and artifact file size to verify Streamlit deployment viability.

### 3.6 Model Artifact Management (`artifacts/`)
- All trained weights, scalers, checkpoints, and large generated arrays are excluded from Git via `.gitignore`.
- Every promoted model bundle will pair its serialized weights (`.pt` / `.joblib`) with a lightweight JSON manifest storing:
  - Model name and architecture identifier.
  - Preprocessing version and normalization parameters.
  - Verified class-index-to-character mapping reference.
  - Training seed, config snapshot, and Git commit SHA.
  - Verified validation and test metrics.

### 3.7 Inference Architecture (`src/inkvision/inference/`)
- Loads a validated artifact bundle once and exposes a typed prediction interface returning Top-K `(class_index, label, group, probability)` records plus the exact `28×28` preprocessed image for UI inspection.
- Raises explicit `ArtifactError` or `DatasetNotReadyError` exceptions when required files are missing or incompatible rather than failing silently.

### 3.8 Streamlit Application Integration (`app/`)
- Thin presentation layer calling `inkvision.inference` and `inkvision.preprocessing`; no training logic or duplicated transforms live inside `app/`.
- Caches loaded model bundles via Streamlit resource caching (`@st.cache_resource`).
- Styled strictly according to `docs/DESIGN_SYSTEM.md`.

### 3.9 Deployment Architecture
- Primary target: **Streamlit Community Cloud** on CPU, using Python `3.12` (`.python-version`) and `opencv-python-headless` to avoid system GUI library dependencies (`libGL.so`).
- Only inference-sized assets (or downloaded release artifacts fetched safely at startup) should be wired into production deployment; raw EMNIST data is never bundled into the deployed app.

## 4. Architectural Constraints & Non-Goals
- Single-character scope only (no word/sentence segmentation or OCR transcription).
- No database, user accounts, or persistent upload storage; all user inputs stay in memory.
- No Hydra/YAML config sprawl; typed stdlib dataclasses remain the configuration source of truth.
- `app/` and `src/inkvision/inference/` maintain zero imports of training code, `scikit-learn`, `joblib`, `matplotlib`, or `opencv`.
- No raw datasets or trained weights committed to Git without an approved hosting exception (see [DEPLOYMENT.md](DEPLOYMENT.md)).
