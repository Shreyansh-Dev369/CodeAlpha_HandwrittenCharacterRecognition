# InkVision Final Quality, ML Integrity & Security Audit (Phase 8)

> **Audit date:** `2026-12-27`
> **Repository / Target Name:** `CodeAlpha_HandwrittenCharacterRecognition` (**InkVision**)
> **Audited branch / base commit:** `main` @ `12cdb71` (Phases 1–7 complete locally; `22` commits)
> **Release status:** **Pushed to public GitHub repository** ([CodeAlpha_HandwrittenCharacterRecognition](https://github.com/Shreyansh-Dev369/CodeAlpha_HandwrittenCharacterRecognition), `24` initial commits through `3b63868`). **NOT publicly deployed yet** (see Section 4 blockers).

---

## 1. Passed Checks

### 1.1 Repository, Configuration & Architecture
- **Phases 1–7 completeness:** Verified all `22` commits on `main`, modular layout across `src/inkvision/`, `app/`, `scripts/`, `tests/`, and `docs/`.
- **Config parsing:** `pyproject.toml`, `.streamlit/config.toml`, `.github/workflows/tests.yml`, and `.python-version` (`3.12`) parsed cleanly via `tomllib` / `yaml.safe_load`.
- **Decoupled inference & UI imports:** AST scan confirmed `app/` and `src/inkvision/inference/` have **zero** imports of `sklearn`, `joblib`, `matplotlib`, `cv2`, `scipy`, `training`, or `tensorflow`.
- **Hardcoded path scan:** Zero absolute host paths (`C:\`, `D:\`, `/home/`, `/Users/`) found in tracked Python source files.
- **No dataset downloads at startup:** Zero `requests`/`urllib`/`httpx`/`socket`/`fetch` calls in `app/` or `src/inkvision/inference/`.
- **Zero `mypy` errors in `app/`:** `0` type errors across the entire Streamlit application layer.
- **Documentation updates applied in Phase 8:** Fixed stale Phase 1/2/3 status notices in `docs/ARCHITECTURE.md`, `docs/PREPROCESSING.md`, `docs/DESIGN_SYSTEM.md`, updated `pyproject.toml` classifier to `3 - Alpha`, added verified local example predictions & repo-license note to `README.md`.

### 1.2 Machine Learning Integrity & Checksum Chain
- **Dataset verified:** EMNIST ByClass (`emnist_manifest.json`, `integrity_passed: true`, `697,932` train / `116,323` test / `814,255` total).
- **62-class mapping verified:** `model_metadata.json["class_records"] == class_mapping.json["classes"]`, contiguous indices `0–61` (`10` digits, `26` uppercase, `26` lowercase).
- **Partition & leakage guards verified:**
  - `model_metadata.json["train_config"]["test_partition_used"] == False`
  - `model_metadata.json["split"]["official_test_accessed"] == False`
  - `selection_freeze.json["official_test_accessed_before_freeze"] == False`
  - `calibration.json["fitted_on_split"] == "val"` (`T = 0.995929`)
- **Cryptographic SHA-256 chain verified directly against files on disk:**
  - `best_checkpoint.pt` (`1,031,221` bytes): `1fcff701c3d542ad551846d68d958ffe2e38eea4da0ee60be19cdcfcadc008a9` — matches `selection_freeze.json`, `model_metadata.json`, `calibration.json`, and `final_model_manifest.json`.
  - `calibration.json` (`1,071` bytes): `3f97b68f8474fdf72edc65754acea614e69f13cc1d58f093e70c10f03cbf06cd` — matches `final_model_manifest.json`.
  - `random_forest_s30k/model.joblib` (`401,054,834` bytes): `53e4145741cb9bda975310e060c6a9eca8934f111d99cf619517e31418cbbe48` — matches `selection_freeze.json`.
  - `emnist_manifest.json` & `class_mapping.json` SHA-256 match `final_model_manifest.json`.
- **Preprocessing parity verified:** `model_metadata.json["preprocessing"] == final_model_manifest.json["preprocessing"]` (`v1.0.0`, `unit_scale`), and live `app/image_io.py` matches `ImagePreprocessor.preprocess_for_inference` bit-for-bit (`np.testing.assert_array_equal`).
- **UI metric parity verified:** All 8 key official test & calibration fields in `app/config.py:VERIFIED_FINAL_MODEL_METRICS` match `final_model_manifest.json["official_test_metrics_summary"]` to `<1e-6`.

### 1.3 Security & Hygiene
- **Secret scan (tracked files + full Git history):** `0` hits for AWS keys, GitHub tokens, API keys, private keys, or inline credentials. Zero `secrets.toml` tracked.
- **Git history binary scan:** Zero `.pt`, `.pth`, `.ckpt`, `.joblib`, `.pkl`, `.npy`, `.npz`, `.gz`, `.zip`, `.env`, `.pem`, or `.key` files ever committed across all `22` commits.
- **Unsafe deserialization / execution scan:** Zero `eval(`, `exec(`, `os.system`, `pickle.load`, `yaml.load`, or `shell=True` calls in tracked code. `torch.load` explicitly uses `weights_only=True` (`src/inkvision/models/cnn/checkpoint.py:182`).
- **Upload & canvas safety:** Extension whitelist (`.png`, `.jpg`, `.jpeg`), magic/PIL format check, `5 MB` cap (UI + `.streamlit/config.toml`), `4096×4096` decompression-bomb guard, strict base64 validation, `html.escape` on all dynamic HTML strings, zero persistent upload storage.

### 1.4 Testing, Lint & Live Application Verification
- **Ruff lint (`ruff check .`):** Passed (`All checks passed!`).
- **Ruff format (`ruff format --check .`):** Passed (`96 files already formatted`).
- **Full pytest suite (`pytest`):** Passed (`111 passed`, `0 failed`; 8 pre-existing `joblib`/`NumPy 2.5` `DeprecationWarning`s in `test_classical_pipeline.py`).
- **End-to-end live-model user journey:** Passed — canvas `'7'` (`99.9%`), empty-canvas rejection, canvas `'3'` (`100.0%`), PNG `'0'` (`75.9%` with `Lookalike group detected (0 / O / o)`), JPEG `'T'` (`99.6%`, polarity inverted), invalid `.webp` / corrupt `.png` / empty `.jpg` rejection, blank white PNG (`is_blank=True`, `No ink detected`).
- **Live browser QA (Phase 7):** Verified `http://127.0.0.1:8501` across desktop (`1280×800`), tablet (`768×1024`), and mobile (`390×844`) with zero JS console errors; screenshot saved at `docs/assets/inkvision_workspace.png`.

### 1.5 Performance Measurements (Local CPU Host)
Hardware: Windows 11, `Intel64 Family 6 Model 140 Stepping 1` (i5-1135G7, 4 cores / 8 logical), CPU only (`cuda: False`), Python `3.14.6`, `torch 2.14.0+cpu`, `threads=4`, `channels_last`.
- **Model load + warmup:** `39.8 ms` (`tracemalloc` Python heap: `0.20 MB` cur / `2.24 MB` peak).
- **End-to-end inference (`280×280` PIL → Top-5, `n=50`):** `1.97 ms` mean / `1.93 ms` median / `3.12 ms` p95 (Phase 6 canonical `28×28` benchmark: `0.72 ms` mean; model-only `0.61 ms` / `7,712 img/s` batch-64).
- **Heap after inference:** `0.33 MB` cur / `2.24 MB` peak (Python-tracked allocations; native PyTorch C++ allocator RSS not separately measurable via `psapi` on this build).
- **`AppTest` cold first run (incl. cached model load):** `484.5 ms` (`0` exceptions); warm rerun: `24.2 ms`.
- **Inference bundle size:** `1.04 MB` total (`1,031,221` B weights + `12,581` B metadata + `1,071` B calibration).

---

## 2. Failed / Non-Passing Checks

- **`mypy src/inkvision app --ignore-missing-imports` (ad hoc; NOT configured in CI or `pyproject.toml`):** Exited `1` with **`54` annotation errors inside `src/inkvision/`** and **`0` errors inside `app/`**. Most findings are strict `dict[str, object]` → `int(...)`/`float(...)` narrowing across visualization/evaluation scripts rather than runtime bugs. Left unrefactored to avoid regression risk in verified ML/eval code; listed as optional future typing cleanup.

---

## 3. Checks Not Performed (Tooling / Environment Unavailable)

- **Automated dependency CVE scanning (`pip-audit`, `safety`):** Not installed in this environment; vulnerability status of installed packages is **not** certified.
- **Static security linting (`bandit`):** Not installed in this environment (replaced only by targeted AST/regex checks documented in Section 1.3; does not constitute a full SAST audit).
- **GitHub Actions CI (Run `52101129399`, commit `3b63868`):** `Ruff lint` and `Ruff format check` **passed** on Python `3.12`; `Run pytest` **failed** (`exit code 2` collection error because `inkvision/inference/__init__.py` and `inkvision/models/cnn/__init__.py` eagerly imported `torch` in the `.[data,dev]` CI environment, alongside `app/service.py`). **Fixed post-audit** via PEP 562 lazy module exports and verified locally with a blocked-optional-dependencies CI simulation (`CI_SIM_EXIT=0`). Pending confirmation on the next GitHub Actions run after push.
- **Live public Streamlit Community Cloud deployment:** Not performed (blocked by missing remote, model hosting decision, and account authorization).

---

## 4. Deployment & Release Blockers

1. **Model artifact hosting strategy (`artifacts/*` git-ignored):** Remote setup and GitHub push are **complete** (`origin/main`), but clean clones do not include `artifacts/models/cnn/best/` (`1.03 MB` checkpoint + metadata + calibration). Before public deployment, choose either:
   - **Option 1 (recommended):** Host the 3 files in a versioned GitHub Release or Hugging Face Hub repo and add a SHA-256-verified startup fetcher targeting `INKVISION_MODEL_DIR`.
   - **Option 2:** Explicitly approve a `.gitignore` allowlist exception for the `1.03 MB` finalized inference bundle after confirming redistribution preference.
2. **Source-code `LICENSE` remains undecided:** EMNIST ByClass attribution/licensing is documented in `docs/DATASET_CARD.md` and `README.md`, but no license has been chosen for the project's own source code without owner approval.
3. **Manual Streamlit Community Cloud authorization:** Requires signing in at `share.streamlit.io` and creating the app pointing to `app/streamlit_app.py` (Python `3.12`).

---

## 5. Known Limitations & Minor Tech Debt

- **Isolated single-character scope:** No multi-character segmentation or word/sentence transcription.
- **Lookalike ambiguity ceiling:** `79.66%` of CNN official test errors stem from digit–letter lookalikes (`1/I/l`: `3,782`; `0/O/o`: `3,303`; `5/S/s`: `910`; `2/Z/z`: `456`) and exact case pairs (`'o'` F1 `0.0000`, `'s'` F1 `0.0045`).
- **Training subset budget:** Final CNN trained `5` epochs on `150,000 / 628,142` stratified training samples on CPU.
- **External web fonts:** `app/theme.py` references Google Fonts (`Instrument Serif`, `IBM Plex Sans`, `IBM Plex Mono`) with safe local fallbacks if blocked.
- **Minor tech debt:** Optional `mypy` narrowing for `src/inkvision/` (`54` findings, `0` in `app/`), optional inference-only cloud requirements file to omit `scikit-learn`/`matplotlib`/`opencv` from Streamlit Cloud builds, and pre-existing `joblib`/`NumPy 2.5` `DeprecationWarning` in `test_classical_pipeline.py`.
