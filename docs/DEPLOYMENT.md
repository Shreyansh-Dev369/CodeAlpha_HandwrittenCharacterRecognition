# InkVision Deployment Guide (Streamlit Community Cloud)

> **Status:** Verified locally in Phase 8 (`app/streamlit_app.py`, `.streamlit/config.toml`, `pyproject.toml`, `requirements.txt`). **Not publicly deployed yet.** Manual GitHub remote setup, artifact hosting approval, and Streamlit Community Cloud authorization remain required (see Section 3).

---

## 1. Runtime Configuration Summary

| Setting | Value | Source |
|---|---|---|
| Entry point | `app/streamlit_app.py` | Repo root |
| Python target | `3.12` | `.python-version` (`requires-python = ">=3.11,<3.15"`) |
| Runtime dependencies | `requirements.txt` (`streamlit>=1.53,<2`, `torch>=2.4,<3`, `pillow`, `numpy`, `pandas`, `opencv-python-headless`) | Repo root |
| Streamlit config | `.streamlit/config.toml` (`maxUploadSize = 5`, `headless = true`, `gatherUsageStats = false`, custom warm-paper theme) | Repo root |
| Drawing canvas | Native `st.components.v2.component` (zero third-party canvas fork dependency) | `app/components/canvas.py` |
| Persistent storage | None (in-memory only; no DB, auth, or secrets required) | `app/image_io.py` |

Note on `opencv-python-headless`: avoids `libGL.so` errors on headless Linux containers such as Streamlit Community Cloud.

Note on PyTorch CPU footprint: `app/streamlit_app.py` runs inference strictly on CPU with `channels_last` and `num_threads=4` (`0.72 ms` end-to-end single-image latency measured locally). No GPU is required.

---

## 2. Model Artifact Verification & Size Check

Locally verified finalized inference bundle at `artifacts/models/cnn/best/`:

| File | Size | SHA-256 | Role |
|---|---:|---|---|
| `best_checkpoint.pt` | `1,031,221` bytes (**`1.03 MB`**) | `1fcff701c3d542ad551846d68d958ffe2e38eea4da0ee60be19cdcfcadc008a9` | Final `InkVisionCNN` weights (`cnn_wce_aug_s150k`) |
| `model_metadata.json` | `12,581` bytes (`12.6 KB`) | embedded checksum reference | Architecture, preprocessing `v1.0.0`, 62-class mapping |
| `calibration.json` | `1,071` bytes (`1.1 KB`) | `3f97b68f8474fdf72edc65754acea614e69f13cc1d58f093e70c10f03cbf06cd` | Validation-fitted temperature (`T=0.995929`) |

**Total inference bundle size:** **`~1.04 MB`** — easily within Streamlit Community Cloud RAM, disk, and Git size limits. The raw EMNIST dataset (`~203 MB`) and retained Random Forest baseline (`401.05 MB`) are **never** needed for app deployment.

---

## 3. Current Deployment Blockers (Must Be Resolved in Phase 8)

Do **not** claim the application is publicly deployed or ready for unattended clean-clone deployment until these two items are resolved:

1. **Missing Git remote (`origin`):**
   - `git remote -v` is currently empty. Streamlit Community Cloud deploys from a connected GitHub repository branch (`origin main`).
   - Action needed: attach the intended GitHub repository URL and push `main`.
2. **Model artifact hosting strategy (git-ignored `artifacts/*`):**
   - By existing repository policy (`.gitignore`), `artifacts/*` and `*.pt` are **not** committed to Git.
   - A clean clone on Streamlit Community Cloud therefore lacks `artifacts/models/cnn/best/`, causing the app to boot cleanly into its explicit **`Model Artifact Unavailable`** fallback state (with **Recognize Character** disabled).
   - **Approved options to choose in Phase 8 (do not bypass policy silently):**
     - **Option 1 (Recommended — clean Git history):** Publish the 3 files (`best_checkpoint.pt`, `model_metadata.json`, `calibration.json`) as a versioned **GitHub Release** asset (or **Hugging Face Hub** model repo) and add a SHA-256-verified startup fetcher into `INKVISION_MODEL_DIR`.
     - **Option 2 (Explicit `.gitignore` exception):** Approve committing only the `1.03 MB` finalized inference bundle under a dedicated tracked directory (e.g., `models/release/` or an explicit allowlist in `.gitignore`) after confirming licensing/redistribution approval for weights trained on EMNIST ByClass (NIST SD19, U.S. public domain / AS-IS; see [DATASET_CARD.md](DATASET_CARD.md)).

### Optional `INKVISION_MODEL_DIR` Override
`app/config.py:resolve_model_dir()` checks:
1. Explicit argument (programmatic / tests)
2. `INKVISION_MODEL_DIR` environment variable
3. Repository default `artifacts/models/cnn/best`

No secrets are required for basic local or self-hosted operation.

---

## 4. Streamlit Community Cloud Setup Steps (Once Blockers Are Resolved)

1. Push the finalized repository (with the chosen artifact strategy) to GitHub `main`.
2. Sign in to [share.streamlit.io](https://share.streamlit.io) and select **Create app**.
3. Set:
   - **Repository:** `<owner>/CodeAlpha_HandwrittenCharacterRecognition`
   - **Branch:** `main`
   - **Main file path:** `app/streamlit_app.py`
   - **Python version:** `3.12` (matching `.python-version`)
4. If using an external model directory path on a self-hosted container, set `INKVISION_MODEL_DIR` in App Settings → Secrets / Environment.
5. **Deploy**, then verify:
   - Masthead displays **`Model Ready · InkVisionCNN v1.0.0`** and **`Calibrated (T=0.996)`**.
   - Drawing a character and uploading a PNG/JPEG both produce Top-5 rankings and `28×28` analysis previews.
   - Invalid files and empty submissions render clean error alerts rather than stack traces.

---

## 5. Measured Local Runtime Profile & Dependency Notes

Measured on Windows 11 (`Intel64 Family 6 Model 140 Stepping 1`, i5-1135G7 CPU only, Python `3.14.6`, `torch 2.14.0+cpu`, `threads=4`, `channels_last`):

- **Model cold load + warmup:** `39.8 ms` (`tracemalloc` Python heap: `0.20 MB` current, `2.24 MB` peak)
- **End-to-end single-image inference (`280×280` PIL → Top-5, n=50):** `1.97 ms` mean / `1.93 ms` median / `3.12 ms` p95 (Python heap after inference: `0.33 MB` current, `2.24 MB` peak; canonical `28×28` benchmark in Phase 6: `0.72 ms` mean)
- **`AppTest` cold first run (including cached model load):** `484.5 ms` (`0` exceptions)
- **`AppTest` warm rerun:** `24.2 ms` (`0` exceptions)
- **External font loading:** `app/theme.py` imports `Instrument Serif`, `IBM Plex Sans`, and `IBM Plex Mono` from Google Fonts with local serif/sans/monospace fallbacks if outbound CSS access is blocked.

`requirements.txt` currently includes `scikit-learn` and `matplotlib` for full ML reproducibility. On Streamlit Community Cloud, you can keep `requirements.txt` unified or optionally trim cloud installs to an inference-only requirements file (`numpy`, `pandas`, `pillow`, `torch`, `streamlit>=1.53,<2`) if build time or image size matters — the app itself (`app/` + `src/inkvision/inference/`) has **zero** dependency on `scikit-learn`, `joblib`, `matplotlib`, or `opencv`.
