# InkVision — Handwritten Character Recognition

**InkVision** is a 62-class handwritten character recognition project built for the **CodeAlpha Machine Learning Internship** (`CodeAlpha_HandwrittenCharacterRecognition`). It targets the **EMNIST ByClass** dataset (digits `0–9`, uppercase `A–Z`, lowercase `a–z`) using classical machine-learning baselines, PyTorch convolutional neural networks, and a planned Streamlit web interface.

> **Current Status — Phase 6 (Final Official Test Evaluation Complete):** Frozen candidates evaluated **once** on all **`116,323` official EMNIST ByClass test samples** after validation-only temperature calibration (`T = 0.9959`). Final default model: **`cnn_wce_aug_s150k`** (`InkVisionCNN`, `1.03 MB`, test acc **`0.8607`**, macro F1 **`0.7335`**, weighted F1 **`0.8490`**, `ECE = 0.0139`, **`0.72 ms`** end-to-end CPU single-image via `InkVisionPredictor`) vs `random_forest_s30k` (test acc `0.7559`, macro F1 `0.5431`, `401.05 MB`). See [docs/FINAL_EVALUATION.md](docs/FINAL_EVALUATION.md). **Streamlit UI not yet built.**

---

## Objectives

1. Ingest and rigorously verify **EMNIST ByClass** orientation, official train/test partitions, and 62-class label mappings.
2. Benchmark classical scikit-learn baselines before iterating on PyTorch CNN architectures.
3. Evaluate models honestly across imbalanced classes using accuracy, macro/weighted F1, per-group scores (digits, uppercase, lowercase), and confusion analysis.
4. Serve predictions through a single shared preprocessing pipeline and a disciplined, custom-styled Streamlit interface.

## Planned Capabilities

- **Dataset verification pipeline** *(Implemented — Phase 2)*: resumable official acquisition, MD5/SHA-256 verification, streaming IDX parsing, transpose orientation check, exact duplicate/overlap auditing, and diagnostic preview grids.
- **Shared preprocessing & EDA pipeline** *(Implemented — Phase 3)*: single `ImagePreprocessor` (`(N, 1, 28, 28)` and `(N, 784)` `float32`, `unit_scale` `[0, 1]`), oriented `uint8` memmap cache, deterministic stratified train/val split, PyTorch `DataLoader`s, disabled-by-default safe augmentation, and 6 real diagnostic plots. See [docs/PREPROCESSING.md](docs/PREPROCESSING.md) and [docs/DATA_EXPLORATION.md](docs/DATA_EXPLORATION.md).
- **Classical ML baselines** *(Implemented — Phase 4)*: modular `src/inkvision/models/classical/` pipeline (config, split-isolation guards, training, prediction, evaluation, atomic checksum-verified persistence with `mmap_mode="r"`, JSON/CSV tracking, and 4 Pillow diagnostic charts). Validation best: `random_forest_s30k` (`val_acc = 0.7565`, `macro_f1 = 0.5442`, `weighted_f1 = 0.7273`, trained on 30k stratified train subset); compact full-train reference: `linear_svm_sgd_a1e5` (`val_acc = 0.6895`, `macro_f1 = 0.4883`, `1.00 MB`). **Official test evaluation is deferred to Phase 6.** See [docs/CLASSICAL_ML_RESULTS.md](docs/CLASSICAL_ML_RESULTS.md).
- **Final evaluation, calibration & inference interface** *(Implemented — Phase 6)*: frozen single-shot official test evaluation (`116,323` samples), validation-only temperature scaling (`T=0.9959`, test `ECE=0.0139`), `channels_last` CPU optimization (`7,712 img/s` batched), 7 diagnostic figures, and decoupled `InkVisionPredictor` (`src/inkvision/inference/`). See [docs/FINAL_EVALUATION.md](docs/FINAL_EVALUATION.md).
- **Streamlit Digital Writing Laboratory** *(Planned)*: interactive drawing canvas, image upload, Top-K predictions, and tensor preview styled per [docs/DESIGN_SYSTEM.md](docs/DESIGN_SYSTEM.md).

## Technology Stack

| Layer | Selection |
|---|---|
| Language | Python (`3.12` target; `>=3.11,<3.15` supported) |
| Data & Numerics | NumPy, Pandas |
| Imaging | Pillow, OpenCV (`opencv-python-headless` where justified) |
| Classical ML | Scikit-learn |
| Deep Learning | PyTorch & Torchvision (single framework; no TensorFlow) |
| Visualization | Matplotlib |
| Web Interface | Streamlit (planned) |
| Tooling & CI | Pytest, Ruff, Git, GitHub Actions |

## Architecture Overview

```text
app/            Planned Streamlit UI (not yet built)
src/inkvision/  Core package (config, exceptions, utils, and planned ML subpackages)
configs/        Reserved for future experiment configs
scripts/        Reserved for future CLI entry points
tests/          Unit tests (imports, config, paths, seed, logging, structure)
data/           Git-ignored raw/interim/processed/metadata directories
artifacts/      Git-ignored model weights and evaluation outputs
docs/           Architecture, design system, development guide, progress handoff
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

## Dataset Attribution & Licensing

InkVision is designed for the **EMNIST ByClass** dataset:

- **Citation:** Cohen, G., Afshar, S., Tapson, J., & van Schaik, A. (2017). *EMNIST: an extension of MNIST to handwritten letters.* [arXiv:1702.05373](https://arxiv.org/abs/1702.05373).
- **Official source:** [NIST EMNIST Dataset](https://www.nist.gov/itl/products-and-services/emnist-dataset), derived from [NIST Special Database 19](https://www.nist.gov/srd/nist-special-database-19).
- **Licensing note:** Derived from U.S. government (NIST) data subject to 17 U.S.C. § 105 (not copyrighted within the United States / public domain in the U.S.) and distributed **AS IS** without warranty. Users remain responsible for verifying compliance in their jurisdiction.
- **Verified dataset summary:** `697,932` train / `116,323` test (`814,255` total) across `62` classes (`10` digits, `26` uppercase, `26` lowercase), `28×28` `uint8` `[0, 255]`, `20.20×` max/min imbalance (`1` vs `j`), verified `np.swapaxes(image, -2, -1)` upright orientation. See [docs/DATASET_CARD.md](docs/DATASET_CARD.md) for checksums, exact class counts, overlap findings, and limitations.
- **Repository policy:** Raw EMNIST files (`data/raw/emnist/`), generated metadata JSONs (`data/metadata/`), and preview images (`artifacts/diagnostics/`) are **not** committed to Git. Class indices come strictly from official `emnist-byclass-mapping.txt`.

## Documentation

- [Project Progress & Handoff](docs/PROJECT_PROGRESS.md)
- [Dataset Card (EMNIST ByClass)](docs/DATASET_CARD.md)
- [Preprocessing Pipeline](docs/PREPROCESSING.md)
- [Data Exploration Report](docs/DATA_EXPLORATION.md)
- [Classical ML Baseline Results](docs/CLASSICAL_ML_RESULTS.md)
- [CNN Architecture & Training](docs/CNN_TRAINING.md)
- [Final Official Test Evaluation](docs/FINAL_EVALUATION.md)
- [System Architecture](docs/ARCHITECTURE.md)
- [Design System](docs/DESIGN_SYSTEM.md)
- [Development Guide](docs/DEVELOPMENT.md)
