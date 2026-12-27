# InkVision Final Official Test Evaluation & Model Selection (Phase 6)

> **Experimental Integrity:** Both candidate models were **frozen and SHA-256 verified** in `artifacts/evaluation/final/selection_freeze.json` **before** opening the official EMNIST ByClass test partition. Temperature scaling was fitted strictly on the `69,790`-sample validation split. Each frozen candidate was evaluated **exactly once** on the untouched **`116,323`-sample official test partition**. No hyperparameters were tuned, retrained, or re-selected using test metrics.

---

## 1. Frozen Candidates & Provenance

| Role | Candidate Run ID | Model Family | Artifact Path (Git-Ignored) | SHA-256 | Size | Preprocessing |
|---|---|---|---|---|---:|---|
| Classical candidate | `random_forest_s30k` | `RandomForestClassifier` (80 trees, depth 24, 30k train subset) | `artifacts/models/classical/best/model.joblib` | `53e4145741cb9bda975310e060c6a9eca8934f111d99cf619517e31418cbbe48` | `401.05 MB`¹ | `v1.0.0`, `unit_scale`, `(N, 784)` |
| CNN candidate | **`cnn_wce_aug_s150k`** ★ | `InkVisionCNN` (`252,638` params, 150k train subset, wCE+Aug) | `artifacts/models/cnn/best/best_checkpoint.pt` | `1fcff701c3d542ad551846d68d958ffe2e38eea4da0ee60be19cdcfcadc008a9` | `1.03 MB` | `v1.0.0`, `unit_scale`, `(N, 1, 28, 28)` |
| Calibration sidecar | Temperature scalar (`T=0.995929`) | NLL-minimized on **val** (`69,790` samples) | `artifacts/models/cnn/best/calibration.json` | `3f97b68f8474fdf72edc65754acea614e69f13cc1d58f093e70c10f03cbf06cd` | `<1 KB` | Original `.pt` preserved unmodified |

¹ Uncompressed `compress=0` archive for low-RAM `mmap_mode="r"` reload (`24.40 MB` when `zlib`-compressed).

- **Dataset manifest (`data/metadata/emnist_manifest.json`):** verified EMNIST ByClass (`integrity_passed: true`, archive MD5 `58c8d27c78d21e728a6bc7b3cc06412e`, archive SHA-256 `fb9bb67e33772a9cc0b895e4ecf36d2cf35be8b709693c3564cea2a019fcda8e`).
- **Official test partition counts:** `116,323` total samples — Digits (`0–9`): **`57,918`** (`49.79%`), Uppercase (`A–Z`): **`31,346`** (`26.95%`), Lowercase (`a–z`): **`27,059`** (`23.26%`).
- **Software & hardware:** Windows 11, `11th Gen Intel(R) Core(TM) i5-1135G7 @ 2.40GHz` (`4` cores / `8` logical), CPU only (`cuda: False`), Python `3.14.6`, `torch 2.14.0+cpu`, `scikit-learn 1.9.0`, `numpy 2.5.2`, `scipy 1.18.1`, `pillow 12.3.0`, `torch_num_threads=4`, BLAS threads capped to `1`.

---

## 2. Official Test Results vs. Validation Results

### 2.1 Overall Generalization Comparison

| Candidate | Split | Samples | Accuracy | Macro Prec | Macro Rec | **Macro F1** | Weighted F1 | Full Eval Time |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`cnn_wce_aug_s150k`** ★ | Validation | `69,790` | `0.8602` | `0.7749` | `0.7384` | `0.7376` | `0.8485` | `10.44 s` |
| **`cnn_wce_aug_s150k`** ★ | **Official Test** | **`116,323`** | **`0.8607`** | **`0.7645`** | **`0.7358`** | **`0.7335`** | **`0.8490`** | `18.03 s` |
| `random_forest_s30k` | Validation | `69,790` | `0.7565` | `0.6568` | `0.5225` | `0.5442` | `0.7273` | `6.65 s` |
| `random_forest_s30k` | **Official Test** | **`116,323`** | `0.7559` | `0.6707` | `0.5215` | `0.5431` | `0.7266` | `5.36 s` |

**Validation-to-test generalization:** Both frozen models generalized within `±0.0041` Macro F1 and `±0.0006` Accuracy of their validation scores — confirming zero validation overfitting and zero test leakage.

**Test delta (`cnn_wce_aug_s150k` vs. `random_forest_s30k`):**
- Test Macro F1: **`+0.1904`** (`0.7335` vs `0.5431`)
- Test Accuracy: **`+0.1049`** (`0.8607` vs `0.7559`)
- Test Weighted F1: **`+0.1224`** (`0.8490` vs `0.7266`)
- Total errors reduced from `28,399` (`24.41%`) to `16,201` (`13.93%`) — **`42.95%` fewer errors**.

### 2.2 Per-Group Official Test Performance

| Model | Group | Test Support | Correct | Errors | Accuracy | Error Share | OvR Macro F1 | Pred → Digit | Pred → Upper | Pred → Lower |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`cnn_wce_aug_s150k`** | Digits (`0–9`) | `57,918` | `54,667` | `3,251` | **`0.9439`** | `20.07%` | **`0.9254`** | **`173`** | `1,785` | `1,293` |
| **`cnn_wce_aug_s150k`** | Uppercase (`A–Z`) | `31,346` | `26,053` | `5,293` | **`0.8311`** | `32.67%` | **`0.8333`** | `3,474` | **`349`** | `1,470` |
| **`cnn_wce_aug_s150k`** | Lowercase (`a–z`) | `27,059` | `19,402` | `7,657` | **`0.7170`** | `47.26%` | **`0.5598`** | `2,672` | `4,551` | **`434`** |
| `random_forest_s30k` | Digits (`0–9`) | `57,918` | `53,000` | `4,918` | `0.9151` | `17.32%` | `0.8430` | `1,815` | `2,082` | `1,021` |
| `random_forest_s30k` | Uppercase (`A–Z`) | `31,346` | `19,291` | `12,055` | `0.6154` | `42.45%` | `0.6000` | `7,862` | `1,558` | `2,635` |
| `random_forest_s30k` | Lowercase (`a–z`) | `27,059` | `15,633` | `11,426` | `0.5777` | `40.23%` | `0.3708` | `5,674` | `4,425` | `1,327` |

Within-group errors for the CNN total only **`956`** out of `116,323` test images (**`0.82%`**), versus `4,700` (`4.04%`) for `random_forest_s30k`.

---

## 3. CPU Inference Optimization, Latency & Throughput Benchmarks

Measured on the **exact same `64` official test samples** using warmed-up repeated timing (`CPU: i5-1135G7`, `threads=4`):

| Runtime / Candidate | Warmup | Repeats (1 / 64) | Single Mean | Single Median | Single p95 | Batch-64 Mean | Batch-64 (/img) | Throughput | Artifact Size |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`InkVisionCNN` (`channels_last`, `th=4`)** | `10` | `50 / 25` | **`0.61 ms`** | **`0.57 ms`** | **`0.89 ms`** | **`8.30 ms`** | **`0.13 ms`** | **`7,712.2 img/s`** | **`1.03 MB`** |
| `InkVisionCNN` (`NCHW`, `th=4`) | `10` | `50 / 25` | `0.68 ms` | `0.65 ms` | `0.87 ms` | `13.96 ms` | `0.22 ms` | `4,584.5 img/s` | `1.03 MB` |
| `InkVisionPredictor` end-to-end (PIL→Top-5) | `5` | `40 / 15` | `0.72 ms` | `0.65 ms` | `1.33 ms` | `11.47 ms` | `0.18 ms` | `5,578.1 img/s` | `1.03 MB` |
| `random_forest_s30k` (`mmap_mode="r"`) | `5` | `15 / 10` | `13.73 ms` | `12.88 ms` | `17.56 ms` | `23.86 ms` | `0.37 ms` | `2,682.4 img/s` | `401.05 MB`¹ |

¹ `24.40 MB` when `zlib`-compressed (unusable via `joblib.load` on this host without `MemoryError`). Process RSS delta via `psapi.GetProcessMemoryInfo` returned `None` on this Python/Windows build and is omitted rather than estimated.

- **Measured CPU optimization:** Switching `InkVisionCNN` CPU inference from `NCHW` to `channels_last` (`NHWC` oneDNN kernels) increased batch-64 throughput by **`1.68×`** (`4,584.5 → 7,712.2 img/s`) and lowered single-image mean latency by **`10.9%`** (`0.68 → 0.61 ms`), with identical argmax predictions on all 64 samples and max `float32` logit delta `4.77e-06`.
- **End-to-end inference interface (`src/inkvision/inference/`):** Full PIL → `ImagePreprocessor` → `channels_last` CNN → temperature-scaled softmax → Top-5 formatting runs in **`0.72 ms` mean** single-image (`5,578 img/s` batched), with zero dependency on training code or scikit-learn.
- **Deployment complexity:** The CNN requires PyTorch CPU (~1.03 MB model artifact, lazy cached singleton); Random Forest requires scikit-learn + joblib + a 401 MB uncompressed mmap file (or a higher-RAM host to decompress `24.40 MB`) with no calibrated probabilities on top-speed `predict`.

---

## 4. Official Test Error Analysis (`cnn_wce_aug_s150k`, `16,201` Errors)

### 4.1 Error Taxonomy

| Category | `cnn_wce_aug_s150k` Count (Share) | `random_forest_s30k` Count (Share) |
|---|---:|---:|
| Ambiguous digit–letter (`0/O/o`, `1/I/l`, `5/S/s`, …) | `7,935` (**`48.98%`**) | `9,633` (`33.92%`) |
| Exact upper/lower case pair (`m/M`, `s/S`, `c/C`, …) | `4,970` (**`30.68%`**) | `4,110` (`14.47%`) |
| Same-group other confusions | `956` (`5.90%`) | `4,700` (`16.55%`) |
| Other cross-group confusions | `2,340` (`14.44%`) | `9,956` (`35.06%`) |
| **Total errors (`116,323` test)** | **`16,201` (`13.93%`)** | `28,399` (`24.41%`) |

**`79.66%`** (`12,905 / 16,201`) of all CNN official test errors stem from digit–letter lookalikes (`48.98%`) and scale-normalized case pairs (`30.68%`).

### 4.2 Lookalike Cluster Audit (Measured Official Test Counts)

| Cluster | CNN Total Confusions | Top CNN Directional Pairs (rate of true class) | RF Total Confusions |
|---|---:|---|---:|
| **`1 / I / l`** (worst cluster!) | **`3,782`** | `l→1`: `1,478` (`58.3%`), `I→1`: `916` (`44.7%`), `1→l`: `793` (`12.5%`), `l→I`: `230` (`9.1%`) | `3,681` |
| **`0 / O / o`** | **`3,303`** | `O→0`: `2,054` (`49.4%`), `0→O`: `806` (`13.9%`), `o→0`: `237` (`50.9%`), `o→O`: `206` (`44.2%`) | `3,316` |
| `5 / S / s` | `910` | `s→S`: `392` (`89.7%`), `5→S`: `308` (`5.9%`), `S→5`: `184` (`5.2%`), `s→5`: `25` (`5.7%`) | `1,507` |
| `2 / Z / z` | `456` | `z→Z`: `154` (`34.1%`), `2→Z`: `88` (`1.5%`), `2→z`: `70` (`1.2%`), `z→2`: `64` (`14.2%`) | `692` |

Measured data confirms `1/I/l` (`3,782`) and `0/O/o` (`3,303`) dominate lookalike confusions (`43.73%` of all errors combined!), while CNN cut `5/S/s` errors by `39.6%` (`1,507 → 910`) and `2/Z/z` errors by `34.1%` (`692 → 456`) compared to Random Forest.

### 4.3 Top 15 Measured Confused Pairs & Weakest/Strongest Classes (`cnn_wce_aug_s150k`)

- **Top 15 confused pairs (count, % of true class):** `O→0` (`2,054`, `49.4%`), `l→1` (`1,478`, `58.3%`), `I→1` (`916`, `44.7%`), `0→O` (`806`, `13.9%`), `1→l` (`793`, `12.5%`), `m→M` (`430`, `92.7%`), `s→S` (`392`, `89.7%`), `u→U` (`379`, `78.6%`), `c→C` (`376`, `87.0%`), `f→F` (`332`, `83.0%`), `5→S` (`308`, `5.9%`), `p→P` (`279`, `75.8%`), `o→0` (`237`, `50.9%`), `q→9` (`232`, `45.9%`), `l→I` (`230`, `9.1%`).
- **Weakest 15 classes (test F1, support):** `'o'` (`0.0000`, `466`), `'s'` (`0.0045`, `437`), `'m'` (`0.1081`, `464`), `'c'` (`0.1402`, `432`), `'f'` (`0.1640`, `400`), `'u'` (`0.2232`, `482`), `'p'` (`0.2886`, `368`), `'l'` (`0.3503`, `2,535`), `'y'` (`0.3961`, `381`), `'q'` (`0.4651`, `505`), `'i'` (`0.4822`, `427`), `'v'` (`0.4836`, `468`), `'I'` (`0.5216`, `2,048`), `'z'` (`0.5457`, `451`), `'O'` (`0.5673`, `4,156`).
- **Strongest 10 classes (test F1, support):** `'3'` (`0.9930`, `5,969`), `'7'` (`0.9894`, `6,139`), `'8'` (`0.9775`, `5,633`), `'e'` (`0.9775`, `4,092`), `'6'` (`0.9742`, `5,705`), `'d'` (`0.9721`, `1,683`), `'4'` (`0.9690`, `5,619`), `'2'` (`0.9642`, `5,869`), `'r'` (`0.9640`, `2,320`), `'E'` (`0.9617`, `851`).
- **Visual inspection of real misclassifications (`misclassified_examples_gallery.png`):** Top-confidence mistakes (`m→M` at `99.1%`, `u→U` at `99.6%`, `f→F` at `98.0%`, `p→P` at `96.4%`, `s→S` at `94.0%`, `c→C` at `92.0%`, `O→0` at `91.2%`) are visually indistinguishable isolated glyphs without surrounding word/baseline context.

---

## 5. Probability Calibration & Confidence Analysis

Single-parameter temperature scaling (`T = 0.995929`) was fitted strictly on validation logits (`69,790` samples) by bounded NLL minimization. Because `T ≈ 1.0`, argmax predictions are 100% unchanged and raw logits were already well-calibrated due to dropout, batch norm, and mild class weighting:

| Split & Mode | ECE (15 bins) | MCE | NLL | Brier | Mean Conf (Correct) | Mean Conf (Incorrect) | Median Conf (Correct / Incorrect) |
|---|---:|---:|---:|---:|---:|---:|---|
| Validation — raw softmax | `0.0152` | `0.1729` | `0.3804` | `0.1993` | `0.8865` | `0.6179` | `0.9855 / 0.5945` |
| Validation — temp-scaled (`T=0.9959`) | **`0.0150`** | `0.1735` | **`0.3804`** | **`0.1993`** | `0.8870` | `0.6188` | `0.9858 / 0.5956` |
| Official Test — raw softmax | `0.0143` | `0.1169` | `0.3785` | `0.1982` | `0.8867` | `0.6165` | `0.9858 / 0.5929` |
| Official Test — temp-scaled (`T=0.9959`) | **`0.0139`** | `0.1427` | **`0.3784`** | **`0.1982`** | `0.8872` | `0.6173` | `0.9861 / 0.5939` |

Correct predictions average **`+0.270`** higher confidence than incorrect predictions (`0.887` vs `0.617`), and calibrated probabilities (`calibrated=True` in `InkVisionPredictor`) track true accuracy tightly across `[0.23, 0.99]`.

---

## 6. Final Model Decision & Application Interface

- **Selected default application model:** **`cnn_wce_aug_s150k`** (`artifacts/models/cnn/best/`, `1.03 MB` checkpoint + `calibration.json`).
- **Retained classical reference:** `random_forest_s30k` remains preserved at `artifacts/models/classical/best/` for benchmark reproducibility.
- **Why CNN wins decisively:** Better official test Macro F1 (`+0.1904`), Accuracy (`+0.1049`), and Weighted F1 (`+0.1224`); `389×` smaller uncompressed artifact (`1.03 MB` vs `401.05 MB`); `22.6×` faster single-image CPU latency (`0.61 ms` vs `13.73 ms`); `2.88×` higher batch-64 throughput (`7,712` vs `2,682 img/s`); calibrated probabilities (`ECE = 0.0139`); and clean decoupling from training/scikit-learn via `InkVisionPredictor`.
- **Stable inference interface:** `inkvision.inference.InkVisionPredictor` (`predict`, `predict_batch`, `get_default_predictor`, `get_model_info`), returning typed `PredictionResult` / Top-5 `PredictionCandidate` with readable labels (`digit '0'`, `uppercase 'O'`, `lowercase 'o'`), explicit `calibrated` flag, `is_blank_input` indicator, and SHA-256 verification.

---

## 7. Artifacts & Figures (Git-Ignored)

- `artifacts/evaluation/final/`:
  - `selection_freeze.json`, `final_test_report.json`, `final_model_manifest.json`, `comparison_summary.csv`
  - `cnn_test_per_class.csv`, `cnn_test_classification_report.txt`, `cnn_test_confusion_matrix.npy`
  - `rf_test_per_class.csv`, `rf_test_classification_report.txt`, `rf_test_confusion_matrix.npy`
- `artifacts/evaluation/final/figures/`:
  - `final_model_comparison.png`, `confusion_matrix_raw.png`, `confusion_matrix_normalized.png`, `per_class_f1_performance.png`, `weakest_classes_and_pairs.png`, `misclassified_examples_gallery.png`, `calibration_reliability_diagram.png`.
- Note: Per repository policy, `artifacts/*` are not committed to Git. To reproduce the script once on a fresh machine with the artifacts present, run `scripts/evaluate_final_test.py` (which enforces a single-shot guard unless `--force-rerun-reason` is passed).

---

## 8. Known Limitations

1. **Isolated-glyph ambiguity ceiling:** Without surrounding characters or baseline height, `o` (`0.0000` F1), `s` (`0.0045` F1), `m` (`0.1081`), `c` (`0.1402`), `f` (`0.1640`), `O/0`, and `I/l/1` remain fundamentally ambiguous; the Streamlit UI must always present Top-5 candidates and explicit group tags.
2. **Training subset & epochs:** `cnn_wce_aug_s150k` trained for `5` epochs on `150,000` samples (`23.88%` of `628,142`) on CPU. Full-data or longer-schedule training could further improve non-ambiguous classes (not pursued in Phase 6 to keep official test untouched during selection).
3. **Domain shift for user inputs:** Drawn canvas strokes and photographed paper can differ in thickness, skew, and lighting from NIST SD19 glyphs; clean single-character input guidance remains essential in Phase 7.
