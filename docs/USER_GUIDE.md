# InkVision User Guide

**InkVision** is a single-character handwritten recognition lab built on the **EMNIST ByClass** dataset (62 classes: digits `0–9`, uppercase `A–Z`, and lowercase `a–z`).

---

## 1. Running the Application Locally

Ensure Python (`>=3.11,<3.15`) and the runtime dependencies (`requirements.txt`) are installed, and that the finalized model artifact exists at `artifacts/models/cnn/best/`:

```powershell
# Activate your virtual environment first if using one
python -m streamlit run app/streamlit_app.py
```

Open the local URL printed by Streamlit (by default `http://127.0.0.1:8501`).

> **Note on model artifacts:** The default checkpoint (`best_checkpoint.pt`, `1.03 MB`), `model_metadata.json`, and `calibration.json` are git-ignored. Set `INKVISION_MODEL_DIR` if your model bundle resides outside `artifacts/models/cnn/best/`.

---

## 2. Recognizing a Handwritten Character

### Option A — Draw Character
1. Select **Draw Character** in the Input Workspace.
2. Write **one centered digit or letter** inside the drafting frame using mouse, touch, or stylus.
   - Faint guide lines (`ASC`, `X-HT`, `BASE`, `DESC`, center axis) sit **behind** the ink canvas to help keep proportions consistent; they are never exported to the model.
3. Choose a nib weight if desired: **Fine** (`14 px`), **Med** (`20 px`, default), or **Bold** (`26 px`).
4. Use **Undo** to remove the last stroke or **Clear** to erase the canvas.
5. Click **Recognize Character** to run preprocessing and inference.

### Option B — Upload Image
1. Select **Upload Image** in the Input Workspace.
2. Upload a **PNG, JPG, or JPEG** image (grayscale or RGB, up to **5 MB**).
   - Transparent PNG backgrounds are automatically flattened over white.
   - Animated images use only the first frame.
   - EXIF orientation metadata is applied automatically.
3. Inspect the inline preview and metadata strip (format, mode, dimensions, file size).
4. Click **Recognize Character**.

All uploads and canvas exports are processed strictly **in memory**. InkVision uses no accounts, databases, or persistent upload storage.

---

## 3. Reading the Results

### Prediction Readout (Top-1 & Top-5)
- **Predicted glyph** is shown in monospace (`IBM Plex Mono`) alongside its explicit group tag (`digit`, `uppercase`, or `lowercase`) and class index (`00–61`) so lookalikes such as `0`/`O`/`o` and `1`/`I`/`l` remain visually unambiguous.
- **Top-5 Ranked Candidates** show relative calibrated probabilities across the five strongest classes from the 62-class output.
- **Calibration note:** The default model uses validation-fitted temperature scaling (`T = 0.9959`, official test `ECE = 0.0139`). High confidence indicates strong similarity to EMNIST training glyphs — **never a guarantee of correctness**.

### Image Analysis Strip
1. **Original Input:** Bounded preview of your drawing or uploaded file plus format, mode, dimensions, and byte size.
2. **Preprocessed 28×28:** Exact nearest-neighbor view of the centered `uint8` frame created by the shared `ImagePreprocessor` (`v1.0.0`), noting whether light-background polarity inversion was applied and how many pixels are active.
3. **Model-Ready Tensor:** Nearest-neighbor Prussian-ink visualization of the `(1, 1, 28, 28)` `float32` `unit_scale` `[0.0, 1.0]` array passed directly to `InkVisionCNN`.

### Ambiguity & Validation Notices
InkVision flags conditions that warrant extra care:
- **No ink detected** — empty or overly faint canvas/upload.
- **Case ambiguity** — top-1 and top-2 differ only by case (e.g., `O` vs `o`, `S` vs `s`).
- **Lookalike group detected** — top candidates fall in `0/O/o`, `1/I/l`, `5/S/s`, or `2/Z/z`.
- **Low model confidence** — top-1 probability below `55%`.

---

## 4. Tips for Best Results

- Draw **one isolated character** centered inside the inner dashed box.
- Avoid tiny dots or extremely thin strokes that vanish when downscaled to `20×20` inside `28×28`.
- For photographed paper, crop tightly around a single glyph under even lighting with minimal shadow or background clutter.
- Remember that digits and letters share visually identical shapes when isolated — check the Top-5 ranking whenever writing `0`/`O`/`o`, `1`/`I`/`l`, `5`/`S`/`s`, `2`/`Z`/`z`, `c`/`C`, `m`/`M`, `p`/`P`, `u`/`U`, or `s`/`S`.

---

## 5. Known Scope & Limitations

- Recognizes **one isolated character per run** (not words, lines, or sentences).
- Model performance on the untouched `116,323`-sample EMNIST ByClass test set is **`86.07%` accuracy** and **`0.7335` Macro F1** (`Digits 94.39%`, `Uppercase 83.11%`, `Lowercase 71.70%`).
- `79.66%` of test errors arise from digit–letter lookalikes and scale-normalized case pairs (`o` F1 `0.0000`, `s` F1 `0.0045`).
- See the **Limitations** tab in the app or [FINAL_EVALUATION.md](FINAL_EVALUATION.md) for measured cluster counts.

---

## 6. Troubleshooting

| Symptom | Resolution |
|---|---|
| `Model Artifact Unavailable` banner | Verify `artifacts/models/cnn/best/` contains `best_checkpoint.pt`, `model_metadata.json`, and `calibration.json`, or set `INKVISION_MODEL_DIR`. |
| `Unsupported file type` error | Convert the image to `.png`, `.jpg`, or `.jpeg` (WebP, GIF, BMP, SVG, and HEIC are not supported). |
| `File size exceeds the 5.0 MB limit` | Crop/resize the image around a single character and re-export. |
| `No ink detected` after drawing | Use **Med** or **Bold** nib weight and draw continuous dark strokes inside the frame. |
| Stale prediction after clearing | Clicking **Clear** inside the canvas toolbar or **Reset** clears the prior canvas prediction automatically. |
