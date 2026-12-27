# InkVision — Handwritten Character Recognition

**InkVision** is a 62-class handwritten character recognition project built for the **CodeAlpha Machine Learning Internship** (`CodeAlpha_HandwrittenCharacterRecognition`). It targets the **EMNIST ByClass** dataset (digits `0–9`, uppercase `A–Z`, lowercase `a–z`) using classical machine-learning baselines, PyTorch convolutional neural networks, and a planned Streamlit web interface.

> **Current Status — Phase 1 (Foundation Complete):** Repository layout, core Python package, configuration, logging, reproducibility utilities, documentation, unit tests, and CI are established. **No dataset has been downloaded, no models have been trained, no accuracy metrics exist, and the Streamlit application has not been built yet.**

---

## Objectives

1. Ingest and rigorously verify **EMNIST ByClass** orientation, official train/test partitions, and 62-class label mappings.
2. Benchmark classical scikit-learn baselines before iterating on PyTorch CNN architectures.
3. Evaluate models honestly across imbalanced classes using accuracy, macro/weighted F1, per-group scores (digits, uppercase, lowercase), and confusion analysis.
4. Serve predictions through a single shared preprocessing pipeline and a disciplined, custom-styled Streamlit interface.

## Planned Capabilities

- **Dataset verification pipeline** *(Planned — Phase 2)*: orientation checks, mapping validation, and class distribution metadata.
- **Shared preprocessing module** *(Planned)*: consistent `28×28` grayscale normalization shared between training and user canvas/upload inference.
- **Classical ML baselines** *(Planned)*: scikit-learn reference models evaluated on official partitions.
- **PyTorch CNN training & evaluation** *(Planned)*: reproducible training, early stopping, confusion analysis, and JSON artifact manifests.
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
- **Repository policy:** Raw dataset files are **not** committed to Git and have **not** been downloaded in Phase 1. Class indices are not assumed to match ASCII values and will be verified directly in Phase 2.

## Documentation

- [Project Progress & Handoff](docs/PROJECT_PROGRESS.md)
- [System Architecture](docs/ARCHITECTURE.md)
- [Design System](docs/DESIGN_SYSTEM.md)
- [Development Guide](docs/DEVELOPMENT.md)
