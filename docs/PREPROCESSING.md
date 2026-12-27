# InkVision Image Preprocessing Pipeline

> **Pipeline version:** `1.0.0` (`inkvision.preprocessing.PREPROCESSING_VERSION`)
> **Status:** Implemented, tested, and shared across classical ML, PyTorch CNN training/evaluation, `InkVisionPredictor`, and the Streamlit application.

---

## 1. Design Principles

1. **Single shared contract:** Classical ML, PyTorch CNN training, validation, test evaluation, and future Streamlit inference all converge on `inkvision.preprocessing.ImagePreprocessor`.
2. **Reuse verified orientation:** EMNIST IDX storage transposition (`np.swapaxes(image, -2, -1)`) is reused directly from Phase 2 (`inkvision.data.orientation.orient_emnist_image`).
3. **Preserve thin anti-aliased strokes:** Data exploration confirms `32.86%` of EMNIST pixels are anti-aliased midtones (`1–254`); aggressive binarization and morphological distortion are avoided.
4. **Zero validation/test leakage:** Default normalization uses fixed scaling (`[0, 255] → [0.0, 1.0]`). Optional standardization statistics can only be computed via `fit_train_normalization_stats` on training batches.
5. **Memory efficiency:** Oriented `uint8` arrays are cached once via NumPy memory mapping (`data/interim/emnist/`), avoiding redundant `float32` copies (`~2.2 GB` avoided) or separate flattened `(N, 784)` disk files.

## 2. Canonical Representations

| Consumer | Shape | Dtype | Range (`unit_scale`) | Entry Point |
|---|---|---|---|---|
| Dataset single image | `(1, 28, 28)` | `float32` | `[0.0, 1.0]` | `ImagePreprocessor.preprocess_dataset_image` |
| CNN batch / DataLoader | `(N, 1, 28, 28)` | `float32` | `[0.0, 1.0]` | `create_dataloaders` / `preprocess_batch(flatten=False)` |
| Classical ML batch | `(N, 784)` | `float32` | `[0.0, 1.0]` | `iter_flattened_batches` / `preprocess_batch(flatten=True)` |
| Streamlit inference | `(1, 1, 28, 28)` | `float32` | `[0.0, 1.0]` | `ImagePreprocessor.preprocess_for_inference` |

## 3. Normalization Strategy

- **Default (`mode="unit_scale"`):** `x.astype(np.float32) / 255.0` → exact bounded range `[0.0, 1.0]`.
  - Independent of dataset statistics (zero risk of val/test leakage).
  - Preserves sparse pure-zero backgrounds (`66.78%` of EMNIST pixels) and smooth anti-aliased stroke edges.
- **Optional (`mode="standardize"`):** `(x / 255.0 - mean) / std`, requiring finite `mean` and positive `std` fitted strictly from the training split. Not enabled by default so baseline comparisons stay simple and transparent.

## 4. User Input Adaptation (Canvas / Upload)

When processing arbitrary drawings or uploaded images (`adapt_user_image`):
1. Convert source image to grayscale `uint8` (`L`). For `RGBA`/`LA` images, transparent strokes composite against white if ink is dark, or black if ink is bright.
2. Adapt polarity via median border intensity (`adapt_polarity_to_emnist`): if the border median exceeds `127`, invert (`255 - x`) so the result matches EMNIST's bright-stroke-on-black convention.
3. Crop active foreground pixels (`> 0.08 * 255`), returning an all-zero `28×28` frame safely for blank inputs.
4. Preserve aspect ratio while resizing to fit inside a `20×20` box using Pillow `BICUBIC` resampling, then center on a `28×28` zero background.
5. Pass the resulting canonical `28×28` `uint8` frame through the **exact same** `preprocess_dataset_image` normalization step used during training.

## 5. Partitioning, Memmap Cache & DataLoaders

- **Oriented cache (`data/interim/emnist/`, git-ignored):**
  - `train_images_oriented_uint8.npy` (`547,178,816` bytes, `(697932, 28, 28)`)
  - `train_labels_uint8.npy` (`698,060` bytes)
  - `test_images_oriented_uint8.npy` (`91,197,360` bytes, `(116323, 28, 28)`)
  - `test_labels_uint8.npy` (`116,451` bytes)
  - Total: `639,190,687` bytes (~609.6 MiB). Opened read-only (`mmap_mode="r"`).
- **Stratified train/val split (`create_train_val_indices`):** Deterministic, seeded partition carved strictly from the official `697,932`-sample training set (default `val_fraction=0.1`). The official `116,323`-sample test set is never split, shuffled, or used for fitting.
- **Classical ML iteration (`iter_flattened_batches`):** Yields `(B, 784)` `float32` batches without duplicating the dataset in RAM.
- **PyTorch loaders (`create_dataloaders`):**
  - Reproducible `torch.Generator` seeded per run.
  - `shuffle=True` strictly on `train`; `False` on `val` and `test`.
  - `num_workers=0` default (safe on Windows and low-RAM CPU hosts).
  - `pin_memory=torch.cuda.is_available()`.
  - Passing `transform` to `val` or `test` raises `ConfigurationError`.

## 6. Augmentation Policy

Configured via `AugmentationConfig` and **disabled by default** (`enabled=False`) until justified experimentally:
- **Allowed (training only):** small rotations (`<= 15°`, default `8°`), mild translations (`<= 15%`, default `8%`), slight scaling (`[0.75, 1.25]`, default `(0.92, 1.08)`), optional mild Gaussian noise (`<= 0.1`, default `0.0`, clamped to `[0, 1]`).
- **Disallowed:** horizontal/vertical flips and large rotations, which convert distinct character classes into each other (`6↔9`, `b↔d`, `p↔q`, `M↔W`, `N↔Z`).
- Validation and test sets never receive augmentation.

## 7. Known Limitations

- Center-of-mass vs. bounding-box centering: bounding-box centering is simple and robust, but extreme aspect-ratio cursive glyphs (e.g., wide `m` at `w/h = 6.50`) shrink vertically when fitted into `20×20`.
- Single-character scope: multi-character segmentation is outside InkVision's preprocessing pipeline.
- Threshold sensitivity on photographed paper: unevenly lit photos with shadows may fail simple median-border polarity inversion; the Streamlit app should note best-effort clean single-character input guidance.
