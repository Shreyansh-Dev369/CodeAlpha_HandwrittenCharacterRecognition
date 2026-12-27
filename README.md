# InkVision — Handwritten Character Recognition

**InkVision** is an **isolated handwritten character recognition** project (single character per run across **62 classes** — digits `0–9`, uppercase `A–Z`, lowercase `a–z` — **not** word or sentence transcription) built for the **CodeAlpha Machine Learning Internship** (`CodeAlpha_HandwrittenCharacterRecognition`). It targets the **EMNIST ByClass** dataset using classical scikit-learn baselines, a calibrated PyTorch CNN (`InkVisionCNN`), and a modular Streamlit web interface.

> **Current Status — Repository Live on GitHub (Public Deployment Pending):** Remote setup and GitHub push are complete (**24** commits pushed on `main` to the **public** repository [CodeAlpha_HandwrittenCharacterRecognition](https://github.com/Shreyansh-Dev369/CodeAlpha_HandwrittenCharacterRecognition)). Phases 1–8 are complete locally (`111` tests passing locally, Ruff clean, SHA-256 artifact chain verified). Final default model: **`cnn_wce_aug_s150k`** (`1.03 MB`, official test acc **`86.07%`**, macro F1 **`0.7335`**, weighted F1 **`0.8490`**, calibrated `ECE = 0.0139`, **`1.97 ms`** end-to-end `280×280` PIL → Top-5 / **`0.72 ms`** canonical `28×28` on CPU). **Pending:** public Streamlit deployment, model artifact hosting (`1.03 MB` git-ignored bundle), and source-code license selection. See [docs/FINAL_AUDIT.md](docs/FINAL_AUDIT.md), [docs/RELEASE_NOTES.md](docs/RELEASE_NOTES.md), and [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

---

## Objectives

1. Ingest and rigorously verify **EMNIST ByClass** orientation, official train/test partitions, and 62-class label mappings.
2. Benchmark classical scikit-learn baselines before iterating on PyTorch CNN architectures.
3. Evaluate models honestly across imbalanced classes using accuracy, macro/weighted F1, per-group scores (digits, uppercase, lowercase), and confusion analysis.
4. Serve predictions through a single shared preprocessing pipeline and a disciplined, custom-styled Streamlit interface.

## Implemented Capabilities

- **Dataset verification pipeline** *(Implemented — Phase 2)*: resumable official acquisition, MD5/SHA-256 verification, streaming IDX parsing, transpose orientation check, exact duplicate/overlap auditing, and diagnostic preview grids.
- **Shared preprocessing & EDA pipeline** *(Implemented — Phase 3)*: single `ImagePreprocessor` (`(N, 1, 28, 28)` and `(N, 784)` `float32`, `unit_scale` `[0, 1]`), oriented `uint8` memmap cache, deterministic stratified train/val split, PyTorch `DataLoader`s, disabled-by-default safe augmentation, and 6 real diagnostic plots. See [docs/PREPROCESSING.md](docs/PREPROCESSING.md) and [docs/DATA_EXPLORATION.md](docs/DATA_EXPLORATION.md).
- **Classical ML baselines** *(Implemented — Phase 4)*: modular `src/inkvision/models/classical/` pipeline (config, split-isolation guards, training, prediction, evaluation, atomic checksum-verified persistence with `mmap_mode="r"`, JSON/CSV tracking, and 4 Pillow diagnostic charts). Validation best: `random_forest_s30k` (`val_acc = 0.7565`, `macro_f1 = 0.5442`, `weighted_f1 = 0.7273`, trained on 30k stratified train subset); compact full-train reference: `linear_svm_sgd_a1e5` (`val_acc = 0.6895`, `macro_f1 = 0.4883`, `1.00 MB`). See [docs/CLASSICAL_ML_RESULTS.md](docs/CLASSICAL_ML_RESULTS.md).
- **Final evaluation, calibration & inference interface** *(Implemented — Phase 6)*: frozen single-shot official test evaluation (`116,323` samples), validation-only temperature scaling (`T=0.9959`, test `ECE=0.0139`), `channels_last` CPU optimization (`7,712 img/s` batched), 7 diagnostic figures, and decoupled `InkVisionPredictor` (`src/inkvision/inference/`). See [docs/FINAL_EVALUATION.md](docs/FINAL_EVALUATION.md).
- **Streamlit Digital Writing Laboratory** *(Implemented — Phase 7)*: modular `app/` workspace (`app/streamlit_app.py`, `app/components/`, `app/service.py`, `app/image_io.py`, `app/theme.py`) featuring a native `st.components.v2.component` mouse/touch/stylus drawing canvas with calligraphy guide lines, in-memory PNG/JPG/JPEG upload validation, cached `InkVisionPredictor` inference, Top-5 calibrated probability readout, nearest-neighbor `28×28` & tensor analysis views, lookalike ambiguity warnings, and verified reference tabs. See [docs/USER_GUIDE.md](docs/USER_GUIDE.md) and [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## Running the Streamlit Application

```bash
# Install runtime stack (Python 3.12 recommended; >=3.11,<3.15 supported)
pip install -r requirements.txt
pip install --no-deps -e .

# Run locally (expects artifacts/models/cnn/best/ or INKVISION_MODEL_DIR)
streamlit run app/streamlit_app.py
```

- **Supported input formats:** Live HTML5 drawing canvas (`280×280` dark ink on white paper) and in-memory file uploads (**PNG, JPG, JPEG**, grayscale or RGB, up to **5 MB**). No accounts, database, or persistent upload storage.
- **Model limitations:** Recognizes **one isolated character** per run (not words or sentences). Official test accuracy is **`86.07%`** (`0.7335` Macro F1); `79.66%` of errors stem from digit–letter lookalikes (`1/I/l`, `0/O/o`, `5/S/s`, `2/Z/z`) and scale-normalized case pairs (`o` F1 `0.0000`, `s` F1 `0.0045`). Calibrated confidence is not a guarantee of correctness.
- **Deployment status:** Streamlit Community Cloud config (`.streamlit/config.toml`) and the `1.04 MB` finalized `InkVisionCNN` inference bundle (`artifacts/models/cnn/best/`) are tracked via an explicit `.gitignore` allowlist (all datasets, training checkpoints, and classical models remain ignored). See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

![InkVision Streamlit Recognition Workspace](docs/assets/inkvision_workspace.png)

### Example Predictions (Verified Local Live-Model Run)

Synthetic `280×280` single-character inputs run locally through `app/service.py` + `cnn_wce_aug_s150k`:

| Input | Source | Top-1 Prediction | Calibrated Conf. | Diagnostic Notice |
|---|---|---|---:|---|
| Drawn `'7'` | Canvas PNG | `digit '7'` | `99.9%` | None |
| Drawn `'3'` | Canvas PNG | `digit '3'` | `100.0%` | None |
| Drawn `'0'` | Uploaded PNG | `digit '0'` | `75.9%` | `Lookalike group detected (0 / O / o)` |
| Drawn `'T'` | Uploaded JPEG | `uppercase 'T'` | `99.6%` | None (polarity inverted automatically) |
| Blank sheet | Uploaded PNG | — | — | `No ink detected` |

## Technology Stack

| Layer | Selection |
|---|---|
| Language | Python (`3.12` target; `>=3.11,<3.15` supported) |
| Data & Numerics | NumPy, Pandas |
| Imaging | Pillow, OpenCV (`opencv-python-headless` where justified) |
| Classical ML | Scikit-learn |
| Deep Learning | PyTorch & Torchvision (single framework; no TensorFlow) |
| Visualization | Matplotlib |
| Web Interface | Streamlit (`>=1.53,<2`, native Components v2 canvas) |
| Tooling & CI | Pytest, Ruff, Git, GitHub Actions |

## Architecture Overview

```text
app/            Modular Streamlit web app (streamlit_app.py, components/, service, image_io, theme)
src/inkvision/  Core package (config, exceptions, utils, data, preprocessing, models, evaluation, inference)
configs/        Reserved for future experiment configs
scripts/        CLI orchestration scripts (acquisition, validation, exploration, training, final eval)
tests/          Unit & Streamlit AppTest suite
data/           Git-ignored raw/interim/processed/metadata directories
artifacts/      Git-ignored model weights and evaluation outputs
docs/           Architecture, design system, user guide, deployment guide, evaluation reports
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full system diagram, implemented-vs-planned matrix, and pipeline design.

## Quick Development Setup

```bash
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate

pip install -e ".[dev]"
ruff check .
ruff format --check .
pytest
```

See [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) for full ML/app installation commands and Windows notes.

## License

- **Repository source code:** Source-code license remains undecided — no `LICENSE` file has been selected or committed without owner approval.
- **EMNIST ByClass dataset:** Subject to the NIST attribution and U.S. government public-domain / AS-IS terms summarized below and in [docs/DATASET_CARD.md](docs/DATASET_CARD.md).

## Dataset Attribution & Licensing

InkVision is designed for the **EMNIST ByClass** dataset:

- **Citation:** Cohen, G., Afshar, S., Tapson, J., & van Schaik, A. (2017). *EMNIST: an extension of MNIST to handwritten letters.* [arXiv:1702.05373](https://arxiv.org/abs/1702.05373).
- **Official source:** [NIST EMNIST Dataset](https://www.nist.gov/itl/products-and-services/emnist-dataset), derived from [NIST Special Database 19](https://www.nist.gov/srd/nist-special-database-19).
- **Licensing note:** Derived from U.S. government (NIST) data subject to 17 U.S.C. § 105 (not copyrighted within the United States / public domain in the U.S.) and distributed **AS IS** without warranty. Users remain responsible for verifying compliance in their jurisdiction.
- **Verified dataset summary:** `697,932` train / `116,323` test (`814,255` total) across `62` classes (`10` digits, `26` uppercase, `26` lowercase), `28×28` `uint8` `[0, 255]`, `20.20×` max/min imbalance (`1` vs `j`), verified `np.swapaxes(image, -2, -1)` upright orientation. See [docs/DATASET_CARD.md](docs/DATASET_CARD.md) for checksums, exact class counts, overlap findings, and limitations.
- **Repository policy:** Raw EMNIST files (`data/raw/emnist/`), generated metadata JSONs (`data/metadata/`), and preview images (`artifacts/diagnostics/`) are **not** committed to Git. Class indices come strictly from official `emnist-byclass-mapping.txt`.

## Documentation

- [Project Progress & Handoff](docs/PROJECT_PROGRESS.md)
- [Final Quality & Security Audit](docs/FINAL_AUDIT.md)
- [Release Notes (v0.1.0)](docs/RELEASE_NOTES.md)
- [User Guide](docs/USER_GUIDE.md)
- [Deployment Guide](docs/DEPLOYMENT.md)
- [Dataset Card (EMNIST ByClass)](docs/DATASET_CARD.md)
- [Preprocessing Pipeline](docs/PREPROCESSING.md)
- [Data Exploration Report](docs/DATA_EXPLORATION.md)
- [Classical ML Baseline Results](docs/CLASSICAL_ML_RESULTS.md)
- [CNN Architecture & Training](docs/CNN_TRAINING.md)
- [Final Official Test Evaluation](docs/FINAL_EVALUATION.md)
- [System Architecture](docs/ARCHITECTURE.md)
- [Design System](docs/DESIGN_SYSTEM.md)
- [Development Guide](docs/DEVELOPMENT.md)
