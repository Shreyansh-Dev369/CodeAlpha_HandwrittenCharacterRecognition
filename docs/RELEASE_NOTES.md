# InkVision Release Notes — `v0.1.0` (Local Release Candidate)

> **Date:** `2026-12-27`
> **Status:** Complete and audited locally on branch `main`. **Not pushed to GitHub and not publicly deployed** (see [DEPLOYMENT.md](DEPLOYMENT.md) and [FINAL_AUDIT.md](FINAL_AUDIT.md)).

---

## Summary

`v0.1.0` delivers **InkVision — Handwritten Character Recognition Lab** (`CodeAlpha_HandwrittenCharacterRecognition`), an end-to-end 62-class isolated handwritten character recognition system built on **EMNIST ByClass** (`0–9`, `A–Z`, `a–z`) using classical scikit-learn baselines, a compact calibrated PyTorch CNN (`InkVisionCNN`), and a modular Streamlit web interface.

---

## Highlights by Phase

- **Phase 1 — Foundation:** Typed stdlib configuration, exception hierarchy, root-relative path resolver, reproducible seeding, logging, CI workflow (`.github/workflows/tests.yml`), and design/architecture docs.
- **Phase 2 — Dataset Acquisition & Verification:** Resumable official NIST EMNIST ByClass download (`697,932` train / `116,323` test / `814,255` total), MD5/SHA-256 verification, streaming IDX parser, official 62-class mapping validation, and transpose orientation fix (`np.swapaxes(image, -2, -1)`).
- **Phase 3 — Shared Preprocessing & EDA:** Versioned `ImagePreprocessor` (`v1.0.0`, `unit_scale` `[0.0, 1.0]`), oriented `uint8` memmap cache, deterministic stratified train/val split, PyTorch `DataLoader`s, safe disabled-by-default augmentation, and 6 diagnostic charts.
- **Phase 4 — Classical ML Baselines:** Modular scikit-learn pipeline (`Dummy`, `SGDClassifier` Logistic Regression & Linear SVM, `RandomForestClassifier`). Validation best: `random_forest_s30k` (`val_acc = 0.7565`, `macro_f1 = 0.5442`).
- **Phase 5 — PyTorch CNN:** `InkVisionCNN` (`252,638` params, `32→64→96`, `AdaptiveAvgPool2d(3×3)`), CPU `channels_last` optimization, `weights_only=True` checkpointing, and controlled wCE+Aug ablation (`cnn_wce_aug_s150k`, `val_macro_f1 = 0.7376`, `1.03 MB`).
- **Phase 6 — One-Shot Final Evaluation & Calibration:** Pre-registered SHA-256 freeze, validation-only temperature scaling (`T = 0.995929`), single evaluation on all `116,323` official test samples (`acc = 0.8607`, `macro_f1 = 0.7335`, `weighted_f1 = 0.8490`, `ECE = 0.0139`), and decoupled `InkVisionPredictor` (`src/inkvision/inference/`).
- **Phase 7 — Streamlit Application:** Warm off-white paper & graphite editorial workspace (`app/streamlit_app.py`), native `st.components.v2.component` mouse/touch/stylus HTML5 canvas with calligraphy guide lines, in-memory PNG/JPG/JPEG upload (`5 MB`), Top-5 calibrated readout, nearest-neighbor `28×28` & tensor previews, lookalike ambiguity cues, reference tabs, and live browser QA across desktop/tablet/mobile.
- **Phase 8 — Final Audit & Documentation:** SHA-256 artifact chain check, import/path/secret/history audit, CPU performance & heap profiling, live-model user-journey verification, ad hoc `mypy` run (`0` errors in `app/`, `54` annotation notes in `src/inkvision/`), stale-doc updates, and release audit reports.

---

## Verification Snapshot

- `ruff check .` — passed
- `ruff format --check .` — passed (`96 files already formatted`)
- `pytest` — `111 passed`, `0 failed`
- Artifact chain — all SHA-256 hashes verified locally (`cnn_wce_aug_s150k`, `calibration.json`, `random_forest_s30k`, `emnist_manifest.json`, `class_mapping.json`)
- Pending external steps — attach GitHub `origin`, approve `1.03 MB` model artifact hosting strategy, choose a repo `LICENSE`, push `main`, verify Python `3.12` CI, and deploy to Streamlit Community Cloud.
