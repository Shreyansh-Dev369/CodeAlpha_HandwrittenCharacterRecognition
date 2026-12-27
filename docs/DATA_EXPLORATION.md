# EMNIST ByClass Data Exploration

All statistics and charts below were generated directly from the verified oriented EMNIST ByClass dataset (`697,932` train / `116,323` test / `814,255` total) using `scripts/explore_emnist.py`. Diagnostic PNG charts are stored under git-ignored `artifacts/diagnostics/exploration/` and summary JSON at `data/metadata/exploration_summary.json`.

---

## 1. Execution & Memory Measurements

| Step | Duration | Notes |
|---|---:|---|
| Oriented `uint8` memmap cache build | `10.00 s` | `639,190,687` bytes total under `data/interim/emnist/` |
| Full 814,255-image exploration + 6 PNG charts | `24.91 s` | Streaming `chunk_size=8192` |
| Peak Python heap (`tracemalloc`) | `64.92 MB` | Avoids `~2.19 GB` naive `float32` train copy |

## 2. Class Distribution & Split Alignment

- **`class_distribution.png`:** Displays all 62 classes colored by group (digits amber, uppercase blue, lowercase green).
  - Digits represent `49.49%` of samples (`402,953`), uppercase `27.06%` (`220,304`), lowercase `23.46%` (`190,998`).
  - Severe imbalance of **20.20×** between majority class `1` (`44,704` total) and minority class `j` (`2,213` total).
  - Within letters, high-frequency English glyphs (`O`, `S`, `e`, `l`, `r`, `t`) strongly outnumber rare glyphs (`G`, `K`, `Q`, `Z`, `f`, `j`, `p`).
- **`train_test_distribution.png`:** Normalized per-class shares align tightly between the official train and test partitions (each class falls close to `~85.7%` train / `~14.3%` test). No severe distribution shift exists between splits.

## 3. Pixel Intensity Distribution

Measured across all `uint8` pixels (`[0, 255]`) in `pixel_intensity_distribution.png`:

| Partition | Pure Zero (`0`) | Anti-Aliased Midtones (`1–254`) | Saturated (`255`) |
|---|---:|---:|---:|
| Train (`697,932`) | 66.78% (`0.667790`) | 32.86% (`0.328557`) | 0.37% (`0.003653`) |
| Test (`116,323`) | 66.77% (`0.667699`) | 32.86% (`0.328617`) | 0.37% (`0.003684`) |

**Key takeaway:** Almost one-third of all pixels are anti-aliased intermediate values (`1–254`), and fewer than `0.4%` hit `255`. The log-scale histogram also reveals a periodic comb pattern introduced by NIST's original resampling/interpolation onto `28×28`. This directly supports using smooth `[0, 1]` scaling (`unit_scale`) instead of hard thresholding or aggressive sharpening.

## 4. Character Shape & Stroke Variation

Active foreground pixels (`> 0` out of `784`) and tight bounding boxes across all images:

| Split | Active Pixels Mean ± Std | Min / P05 / Median / P95 / Max | Mean BBox (H × W) | Mean Aspect (`W / H`) |
|---|---:|---:|---:|---:|
| Train | `260.45 ± 66.97` | `52 / 147.0 / 261.0 / 370.0 / 516` | `24.07 × 20.64` | `0.879` |
| Test | `260.52 ± 66.96` | `62 / 147.0 / 261.0 / 370.0 / 498` | `24.07 × 20.65` | `0.880` |

Train partition breakdown by character group:

| Group | Mean Active Pixels ± Std | Mean BBox (H × W) | Mean Aspect (`W / H`) |
|---|---:|---:|---:|
| Digits (`0–9`) | `257.63 ± 62.55` | `24.69 × 19.89` | `0.815` |
| Uppercase (`A–Z`) | `270.00 ± 66.99` | `23.54 × 22.00` | `0.961` |
| Lowercase (`a–z`) | `255.39 ± 74.44` | `23.38 × 20.67` | `0.919` |

**Key takeaway:** Lowercase letters show the widest stroke-density variance (`std = 74.44`), reflecting differences between thin single-stroke glyphs (`i`, `l`, `j`) and wide multi-stroke glyphs (`m`, `w`).

## 5. Ambiguous Characters & Mean Templates

- **`ambiguous_pairs_gallery.png`** (first 6 train samples per glyph across `0/O/o`, `1/I/l`, `5/S/s`, `2/Z/z`, `C/c`, `P/p`):
  - Isolated `0`, `O`, and `o` are frequently indistinguishable without context.
  - Slanted vertical bars dominate `1`, `I`, and `l` (only occasionally showing serifs on `I`).
  - Case pairs like `C/c`, `P/p`, `S/s`, and `Z/z` appear scaled to fill the same `28×28` canvas, erasing relative baseline/cap-height cues.
- **`mean_glyph_templates.png`** (pixel-wise mean across all training samples for all 62 classes):
  - Confirms consistent upright alignment and centering across all 62 classes.
  - Clearly highlights pairs with near-identical spatial silhouettes (`O/o`, `C/c`, `S/s`, `P/p`, `U/u`, `V/v`, `W/w`, `X/x`, `Z/z`, `1/I/l`) and bimodal handwriting styles (e.g., open vs. looped `g`, straight vs. crossed `7`/`Z`).

## 6. Atypical & Difficult Samples

Observed in `atypical_samples.png` (official train split):
- **Sparsest ink:** `i` (`px=52`), `l` (`px=52`), `i` (`px=59`) — very thin vertical strokes with detached dots on `i`.
- **Densest ink:** `8` (`px=516`), `e` (`px=513`), `8` (`px=503`) — thick strokes nearly filling the `28×28` frame.
- **Narrowest aspect (`w/h`):** `l` (`0.08`), `I` (`0.12`), `l` (`0.12`).
- **Widest aspect (`w/h`):** `m` (`6.50`), `m` (`4.50`), `m` (`4.33`) — heavily flattened cursive strokes.
- **Occasional scan artifacts:** Some training samples include stray underline fragments (visible in sample 3 of lowercase `s` in `ambiguous_pairs_gallery.png`).

## 7. Modeling Implications for Phases 4–5

1. Report **macro F1**, **weighted F1**, and **per-group accuracy** alongside raw accuracy because digits dominate `49.49%` of samples and `1` outnumbers `j` by `20.20×`.
2. Expect irreducible confusion ceilings across case-invariant/near-identical pairs (`0/O/o`, `1/I/l`, `5/S/s`, `2/Z/z`, `C/c`, `P/p`, `W/w`, `X/x`); surface Top-K predictions and explicit group tags in the future Streamlit UI.
3. Preserve anti-aliased gray values in `[0, 1]` and avoid flips or large rotations if augmentation is enabled during CNN experiments.

## 8. Reproducing Exploration

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:PYTHONPATH = "src"
python scripts/explore_emnist.py
```
