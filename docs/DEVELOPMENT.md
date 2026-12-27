# InkVision Development Guide

## 1. Prerequisites
- **Git**
- **Python 3.12** (recommended target matching `.python-version`, CI, and typical Streamlit Community Cloud deployments; `pyproject.toml` allows `>=3.11,<3.15`).
  - *Note:* Initial Phase 1 verification on this workstation ran under Python `3.14.6`.

## 2. Environment Setup

Create and activate an isolated virtual environment from the repository root.

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

**macOS / Linux (bash):**
```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

## 3. Dependency Installation

InkVision separates lightweight foundation/dev tools from the heavier ML and Streamlit runtime stack.

**Phase 1 foundation checks (fast, no PyTorch/Streamlit download):**
```bash
pip install -e ".[dev]"
```
Alternatively, install dev dependencies directly from `requirements-dev.txt`:
```bash
pip install -r requirements-dev.txt
```

**Full ML + Streamlit runtime stack (needed in later phases):**
```bash
pip install -r requirements.txt
pip install --no-deps -e .
```
Or via extras defined in `pyproject.toml`:
```bash
pip install -e ".[ml,app,dev]"
```

Notes on package choices:
- **PyTorch only** is used for deep learning (no TensorFlow).
- **`opencv-python-headless`** is specified instead of `opencv-python` so headless Linux servers and Streamlit Community Cloud do not require `libGL`.
- **`requirements.txt`** and `[project.optional-dependencies]` in `pyproject.toml` must be kept synchronized when dependencies change.

## 4. Quality Checks (Lint, Format, Tests)

Run all checks from the repository root (if `ruff` or `pytest` are not on `PATH`, prefix with `python -m`):

```bash
# Lint check
ruff check .

# Format check (or drop --check to auto-format)
ruff format --check .

# Unit tests
pytest
```

On Windows without activated Scripts on `PATH`:
```powershell
python -m ruff check .
python -m ruff format --check .
python -m pytest
```

The GitHub Actions workflow (`.github/workflows/tests.yml`) runs these same three checks on pushes and pull requests targeting `main` without downloading datasets or training models.

## 5. Directory Overview

| Path | Purpose |
|---|---|
| `app/` | Reserved for the planned Streamlit web app (`streamlit_app.py`, `components/`) |
| `src/inkvision/` | Installable Python package (config, exceptions, utils, and planned ML subpackages) |
| `configs/` | Reserved for future experiment configuration files |
| `scripts/` | Reserved for future CLI entry points (download, train, evaluate) |
| `tests/` | Pytest suite covering package foundation and future pipeline contracts |
| `data/` | Git-ignored local data folders (`raw/`, `interim/`, `processed/`, `metadata/`) |
| `artifacts/` | Git-ignored model weights, checkpoints, and evaluation outputs |
| `docs/` | Architecture, design system, development guide, and phase handoff log |
| `.github/workflows/` | GitHub Actions CI definitions |

For module-level responsibilities and planned pipeline design, see [ARCHITECTURE.md](ARCHITECTURE.md).

## 6. Git Hygiene
- Never commit raw or processed datasets (`data/*/*` except `.gitkeep`).
- Never commit trained weights, checkpoints, numpy arrays, or logs (`artifacts/*`, `*.pt`, `*.pth`, `*.joblib`, `*.log`).
- Never commit virtual environments (`.venv/`) or secrets (`.env`, `.streamlit/secrets.toml`).
- Inspect `git status` and `git diff` before staging and keep commits scoped and meaningful.
