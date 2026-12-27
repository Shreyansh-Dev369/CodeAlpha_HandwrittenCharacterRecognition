# InkVision Classical ML Baseline Results (Phase 4)

> **Evaluation Scope:** All metrics reported below were measured strictly on a stratified **validation** split carved from the official EMNIST ByClass training partition (`628,142` train / `69,790` val). **The official `116,323`-sample test partition was never loaded, fitted on, tuned against, or evaluated in Phase 4** and remains isolated for final post-selection evaluation in Phase 6.

---

## 1. Experimental Methodology

- **Dataset & manifest:** Validated EMNIST ByClass (`emnist-byclass`, `integrity_passed: true`, archive MD5 `58c8d27c78d21e728a6bc7b3cc06412e`, archive SHA-256 `fb9bb67e33772a9cc0b895e4ecf36d2cf35be8b709693c3564cea2a019fcda8e`), using official 62-class mapping (`data/metadata/class_mapping.json`) and verified upright transpose orientation (`np.swapaxes(image, -2, -1)`).
- **Split strategy:** Reused Phase 3's deterministic stratified splitter (`inkvision.preprocessing.dataset.create_train_val_indices`, `val_fraction=0.1`, `seed=42`) strictly inside the official `697,932`-sample training set:
  - Train pool: `628,142` samples (`sha256: e56280cb856ff90a687233ea952d4563b9fcad1dfa029117120b0daf7e1a4e0b`)
  - Validation split: `69,790` samples (`sha256: ac361aee7d7c846ea3e62a78c39da59280629fd44e1bf27327b5bfe0694dc5eb`)
  - Official test split (`116,323`): untouched (`official_test_accessed: false`).
- **Feature representation & preprocessing:** Shared `ImagePreprocessor` (`v1.0.0`, `unit_scale` `[0, 255] → [0.0, 1.0]`, flattened `784` `float32` pixel features). All optional scaling (`StandardScaler`) was wrapped inside a scikit-learn `Pipeline` and fitted strictly on training batches via `partial_fit`.
- **Memory & throughput engineering:**
  - Host environment: Windows 11 (`11th Gen Intel Core i5-1135G7`, 4 cores / 8 logical, ~7.8 GiB RAM, `~630–755 MiB` free virtual memory during runs).
  - Full `628,142 × 784` `float32` materialization (`~1.97 GB`) or `float64` (`~3.94 GB`) is infeasible on this host. Therefore, `LogisticRegression` (`logreg_lbfgs`) and `LinearSVC` (`linear_svc`) are implemented in `src/inkvision/models/classical/models.py` for higher-RAM environments, while the Phase 4 full-train runs used streaming mini-batch `SGDClassifier` (`loss="log_loss"` for Logistic Regression, `loss="hinge"` for Linear SVM, `average=True`, `epochs=3`, `batch_size=4096`).
  - For `unit_scale` SGD runs, each `(4096, 784)` batch was converted to `scipy.sparse.csr_matrix` during `partial_fit` (EMNIST is `66.78%` pure zeros), skipping zero multiplications identically to dense SGD updates and cutting wall time substantially.
  - `RandomForestClassifier` (`n_estimators=80`, `max_depth=24`, `min_samples_leaf=2`, `max_features="sqrt"`, `n_jobs=2`) used a deterministic stratified `30,000`-sample subset (`create_stratified_subset`) drawn strictly from the `628,142`-sample train pool, and was evaluated on the exact same full `69,790`-sample validation split.
- **Software environment:** Python `3.14.6`, `numpy 2.5.2`, `scipy 1.18.1`, `scikit-learn 1.9.0`, `joblib 1.5.3`, `pandas 3.0.5`, `pillow 12.3.0`; BLAS thread caps `OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=MKL_NUM_THREADS=1`.
- **Model selection criterion:** Validation **Macro F1** (with validation Accuracy as tie-breaker), reflecting the `20.20×` class imbalance between `1` and `j`.

---

## 2. Models Evaluated & Actual Validation Metrics

Sorted by descending validation Macro F1 across the **exact same `69,790` validation samples**:

| Run ID | Model Family | Scaler | Train Samples | Epochs | Val Acc | Macro Prec | Macro Rec | **Macro F1** | Weighted F1 | Digit Acc | Upper Acc | Lower Acc | Train Time | Peak Heap | Artifact Size |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`random_forest_s30k`** ★ | `RandomForestClassifier` | `none` | `30,000` | 1 | **0.7565** | **0.6568** | **0.5225** | **0.5442** | **0.7273** | **0.9170** | **0.6203** | **0.5756** | `61.39 s` | n/a¹ | `401.05 MB`² |
| `linear_svm_sgd_a1e5` | `SGDClassifier(hinge)` | `none` | `628,142` | 3 | 0.6895 | 0.5535 | 0.4765 | 0.4883 | 0.6615 | 0.8591 | 0.5531 | 0.4899 | `166.00 s` | `70.7 MB` | `1.00 MB` |
| `logreg_sgd_a1e4` | `SGDClassifier(log_loss)` | `none` | `628,142` | 3 | 0.6905 | 0.5752 | 0.4727 | 0.4867 | 0.6595 | 0.8648 | 0.5494 | 0.4866 | `178.41 s` | `70.6 MB` | `1.07 MB` |
| `logreg_sgd_a1e5` | `SGDClassifier(log_loss)` | `none` | `628,142` | 3 | 0.6884 | 0.5372 | 0.4749 | 0.4865 | 0.6603 | 0.8589 | 0.5497 | 0.4894 | `409.27 s` | `70.7 MB` | `1.08 MB` |
| `linear_svm_sgd_a1e4` | `SGDClassifier(hinge)` | `none` | `628,142` | 3 | 0.6894 | 0.5472 | 0.4713 | 0.4828 | 0.6598 | 0.8617 | 0.5483 | 0.4892 | `166.93 s` | `70.7 MB` | `1.01 MB` |
| `logreg_sgd_std_a1e3` | `SGDClassifier(log_loss)` | `standard` | `628,142` | 3 | 0.6584 | 0.5332 | 0.4352 | 0.4484 | 0.6333 | 0.8249 | 0.5127 | 0.4759 | `625.29 s` | `57.8 MB` | `0.54 MB` |
| `dummy_majority` | `DummyClassifier(most_frequent)` | `none` | `628,142` | 1 | 0.0550 | 0.0009 | 0.0161 | 0.0017 | 0.0057 | 0.1112 | 0.0000 | 0.0000 | `0.06 s` | `31.9 MB` | `0.00 MB` |

¹ Peak heap was not retained for `random_forest_s30k` because its experiment record was finalized after reloading the saved artifact in a separate process (see Section 5).
² Original `compress=3` archive was `24.40 MB` (`24,404,837` bytes, SHA-256 `39183ae714bf7552de303db8e55114b653bbcc986586199575ad8bd8abba3558`). Resaved uncompressed (`compress=0`, `401,054,834` bytes) so `joblib.load(..., mmap_mode="r")` reloads cleanly on low-RAM hosts without `zlib` buffering `MemoryError`.

### Key Comparative Observations

1. **All learned models beat the majority baseline massively:** `dummy_majority` predicts class `1` everywhere (`val_acc = 0.0550`, `macro_f1 = 0.0017`). Even linear SGD models lift accuracy by `+63.5` points and Macro F1 by `+48.7` points.
2. **Non-linear interaction beats linear hyperplanes decisively:** Despite training on only `4.78%` (`30,000 / 628,142`) of the available training pool, `random_forest_s30k` outperforms the best full-train linear model (`linear_svm_sgd_a1e5`) by **`+0.0559` Macro F1**, **`+0.0670` Accuracy**, and **`+0.0659` Weighted F1**. Hand-drawn glyphs have strong pixel-conjunction and shift-variation patterns that linear templates cannot separate.
3. **`unit_scale` `[0, 1]` beats train-only `StandardScaler`:** `logreg_sgd_a1e4` (`unit_scale`, CSR) beat `logreg_sgd_std_a1e3` (train-only `StandardScaler`, dense) by **`+0.0321` Accuracy** and **`+0.0383` Macro F1**, while training **`3.5×` faster** (`178.41 s` vs `625.29 s`). Scaling sparse near-zero border pixels amplifies stroke-position noise and destroys sparsity.
4. **Logistic Regression vs. Linear SVM are nearly tied:** On full `628,142` samples, `linear_svm_sgd_a1e5` edges out `logreg_sgd_a1e4` on Macro F1 (`0.4883` vs `0.4867`) and Weighted F1 (`0.6615` vs `0.6595`), while `logreg_sgd_a1e4` edges out on Accuracy (`0.6905` vs `0.6895`) and produces calibrated probabilities directly.
5. **Accuracy masks severe class-imbalance failure:** Every model exhibits a `19–22` percentage-point gap between validation Accuracy and Macro F1, directly confirming Phase 3's warning.

---

## 3. Selected Baseline & Rationale

- **Selected best validation baseline:** **`random_forest_s30k`** (saved at git-ignored `artifacts/models/classical/best/`).
- **Selection rationale:** Highest validation Macro F1 (`0.544216`), highest validation Accuracy (`0.756484`), highest Weighted F1 (`0.727312`), and best accuracy across all three character groups (digits `0.9170`, uppercase `0.6203`, lowercase `0.5756`).
- **Compact linear reference:** `linear_svm_sgd_a1e5` (`macro_f1 = 0.4883`, `1.00 MB`) and `logreg_sgd_a1e4` (`macro_f1 = 0.4867`, `1.07 MB`, probabilities) remain stored under `artifacts/models/classical/` as lightweight full-train reference baselines demonstrating the `400×` size-vs-accuracy tradeoff.
- **Artifact verification:** Reloading `artifacts/models/classical/best/` with `load_classical_artifact(..., mmap_mode="r", verify_checksum=True)` verified the SHA-256 checksum, schema `1.0.0`, input width `784`, class count `62`, identical predictions on the 64-sample round-trip batch, and an exact match across all `69,790` validation samples (`0.756484` accuracy, `0.544216` Macro F1).

---

## 4. Error Analysis (`random_forest_s30k`, `16,995` Validation Errors)

### 4.1 Per-Group Performance & Error Destinations

| Group | Classes | Val Support | Correct | Errors | Accuracy | Share of All Errors | OvR Macro F1 | Pred → Digit | Pred → Upper | Pred → Lower |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Digits (`0–9`) | 10 | `34,503` | `31,638` | `2,865` | **0.9170** | `16.86%` | `0.8444` | `1,000` | `1,243` | `622` |
| Uppercase (`A–Z`) | 26 | `18,895` | `11,721` | `7,174` | `0.6203` | **42.21%** | `0.6032` | **`4,641`** | `921` | `1,612` |
| Lowercase (`a–z`) | 26 | `16,392` | `9,436` | `6,956` | `0.5756` | **40.93%** | **`0.3698`** | **`3,513`** | **`2,645`** | `798` |

**Systematic pattern:** Letters account for **`83.14%`** (`14,130 / 16,995`) of all validation errors despite being only `50.56%` of validation samples. Moreover, `64.69%` of uppercase errors (`4,641 / 7,174`) and `50.50%` of lowercase errors (`3,513 / 6,956`) collapse onto **digit** predictions — a direct consequence of un-reweighted `49.49%` digit class prevalence combined with visually overlapping glyphs.

### 4.2 Error Taxonomy

| Category | `random_forest_s30k` Count (Share) | `linear_svm_sgd_a1e5` Count (Share) | `logreg_sgd_a1e4` Count (Share) |
|---|---:|---:|---:|
| Ambiguous digit–letter (`0/O/o`, `1/I/l`, `2/Z/z`, `5/S/s`, `6/G/b`, `8/B`, `9/g/q`) | `5,714` (**33.62%**) | `5,759` (`26.58%`) | `5,819` (`26.94%`) |
| Exact upper/lower case pair (`c/C`, `m/M`, `o/O`, `s/S`, `u/U`, `p/P`, …) | `2,459` (**14.47%**) | `2,038` (`9.41%`) | `1,963` (`9.09%`) |
| Same-group other confusions | `2,719` (`16.00%`) | `4,629` (`21.36%`) | `4,592` (`21.26%`) |
| Other cross-group confusions (e.g., `D→0`) | `6,103` (`35.91%`) | `9,241` (`42.65%`) | `9,223` (`42.71%`) |
| **Total errors (`69,790` val)** | **`16,995` (`24.35%`)** | `21,667` (`31.05%`) | `21,597` (`30.95%`) |

Almost half (**`48.09%`**) of the best classical model's errors come from just two structural EMNIST ambiguities: digit-vs-letter lookalikes (`33.62%`) and scale-normalized case pairs (`14.47%`).

### 4.3 Weakest 15 & Strongest 10 Classes (`random_forest_s30k`)

- **Weakest 15 classes (by F1):** `'c'` (`0.0000`, `n=285`), `'o'` (`0.0000`, `n=275`), `'q'` (`0.0000`, `n=299`), `'s'` (`0.0000`, `n=270`), `'g'` (`0.0054`, `n=369`), `'u'` (`0.0266`, `n=283`), `'m'` (`0.0569`, `n=264`), `'f'` (`0.0794`, `n=256`), `'y'` (`0.0909`, `n=236`), `'Z'` (`0.1293`, `n=270`), `'p'` (`0.1848`, `n=245`), `'z'` (`0.2175`, `n=272`), `'l'` (`0.2181`, `n=1532`), `'i'` (`0.2643`, `n=272`), `'v'` (`0.2794`, `n=291`).
  - Fourteen of the fifteen weakest classes are **lowercase letters** — four (`c`, `o`, `q`, `s`) achieved zero true positives! The same collapse appears in linear models (`linear_svm_sgd_a1e5` also scored `0.000` on `o` and `s`, and `0.007` on `c` and `m`).
- **Strongest 10 classes (by F1):** `'7'` (`0.9328`), `'6'` (`0.9000`), `'3'` (`0.8984`), `'9'` (`0.8880`), `'r'` (`0.8672`), `'n'` (`0.8659`), `'e'` (`0.8639`), `'8'` (`0.8576`), `'2'` (`0.8568`), `'4'` (`0.8563`).
  - Structurally distinct lowercase letters (`r`, `n`, `e`) join digits in the top 10, proving that the failure mode is **ambiguity + class prior**, not an inability to recognize letters in general.

### 4.4 Top 20 Most Confused Character Pairs (`random_forest_s30k`)

| Rank | True → Pred | Count | % of True Class | Category |
|---:|---|---:|---:|---|
| 1 | `O` → `0` | `1,165` | `46.6%` | Ambiguous digit–letter |
| 2 | `l` → `1` | `1,141` | `74.5%` | Ambiguous digit–letter |
| 3 | `I` → `1` | `569` | `47.6%` | Ambiguous digit–letter |
| 4 | `0` → `O` | `519` | `15.0%` | Ambiguous digit–letter |
| 5 | `S` → `5` | `384` | `18.5%` | Ambiguous digit–letter |
| 6 | `5` → `S` | `290` | `9.2%` | Ambiguous digit–letter |
| 7 | `m` → `M` | `240` | `90.9%` | Exact case pair |
| 8 | `u` → `U` | `229` | `80.9%` | Exact case pair |
| 9 | `Z` → `2` | `210` | `77.8%` | Ambiguous digit–letter |
| 10 | `c` → `C` | `205` | `71.9%` | Exact case pair |
| 11 | `1` → `l` | `202` | `5.3%` | Ambiguous digit–letter |
| 12 | `s` → `S` | `195` | `72.2%` | Exact case pair |
| 13 | `z` → `2` | `187` | `68.8%` | Ambiguous digit–letter |
| 14 | `q` → `9` | `176` | `58.9%` | Ambiguous digit–letter |
| 15 | `D` → `0` | `166` | `36.4%` | Other cross-group (shape lookalike) |
| 16 | `p` → `P` | `154` | `62.9%` | Exact case pair |
| 17 | `b` → `6` | `150` | `29.1%` | Ambiguous digit–letter |
| 18 | `g` → `9` | `147` | `39.8%` | Ambiguous digit–letter |
| 19 | `B` → `8` | `143` | `36.9%` | Ambiguous digit–letter |
| 20 | `o` → `0` | `141` | `51.3%` | Ambiguous digit–letter |

### 4.5 Diagnostic Visualizations (Git-Ignored)

All four charts were generated via Pillow using InkVision's darkroom palette under `artifacts/experiments/classical/figures/`:
- `model_comparison.png` — validation Accuracy, Macro F1, and Weighted F1 across all 7 runs.
- `confusion_matrix_best.png` — `62×62` row-normalized (`log1p`) confusion matrix for `random_forest_s30k` (clearly showing the parallel lowercase→uppercase off-diagonal and dominant digit-column attractors).
- `group_and_error_breakdown.png` — per-group accuracy comparison and `random_forest_s30k` error taxonomy.
- `weakest_classes_and_pairs.png` — 15 weakest classes by F1 and top 15 confused `(true → pred)` pairs.

---

## 5. Limitations & Operational Observations

1. **Flat pixel features ignore 2D spatial structure:** Treating `28×28` images as unordered `784`-vectors forfeits translation invariance and local stroke geometry; convolutional layers (Phase 5) directly target this bottleneck.
2. **Severe imbalance drives minority collapse:** Without class weighting or balanced sampling, rare lowercase classes (`c`, `o`, `q`, `s`) collapse onto majority lookalikes (`C`, `0`, `9`, `S`). Phase 5 should evaluate class weighting / focal or balanced monitoring explicitly.
3. **Irreducible case ambiguity:** Because EMNIST crops and scales every glyph to fill `28×28`, pairs like `C/c`, `O/o`, `S/s`, `M/m`, and `U/u` often lack absolute height cues. Top-K predictions will remain essential in the Streamlit UI.
4. **Resource-bounded Random Forest subset & artifact size:** `random_forest_s30k` trained on `30,000` samples (`4.78%` of train) and expanded to `401.05 MB` uncompressed (`24.40 MB` `compress=3` hit `MemoryError` during simultaneous in-process decompression on this host's `~755 MiB` free virtual RAM). Storing `compress=0` with `mmap_mode="r"` resolved reloading reliably.
5. **Library warnings observed:**
   - `joblib 1.5.3` + `NumPy 2.5.2`: emits `DeprecationWarning: Setting the shape on a NumPy array has been deprecated`.
   - `scikit-learn 1.9.0` `SGDClassifier(n_jobs=4)`: emits repeated `UserWarning: sklearn.utils.parallel.delayed should be used...` during `partial_fit` (this warning I/O overhead inflated `logreg_sgd_a1e5` runtime from `~170 s` to `409.27 s`).
6. **Validation-only metrics:** Official test evaluation (`116,323` samples) is intentionally deferred until after CNN modeling and final model selection (Phase 6).

---

## 6. Reproducing Phase 4

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:PYTHONPATH = "src"
python scripts/train_classical_baselines.py --epochs 3 --rf-subset-size 30000 --batch-size 4096 --seed 42
```

Machine-readable outputs are written to git-ignored `artifacts/experiments/classical/`:
- `results_summary.csv` — full comparison table across all 7 runs.
- `suite_summary.json` — split provenance, manifest hashes, preprocessing spec, software env, and best-model error analysis.
- `<run_id>/` — `experiment_record.json`, `classification_report.txt`, `per_class_metrics.csv`, and `confusion_matrix.npy`.
- `artifacts/models/classical/best/` — persisted selected model (`model.joblib` + `metadata.json` with SHA-256 checksum).
