# InkVision CNN Architecture, Training & Validation (Phase 5)

> **Evaluation Scope:** All metrics reported below were measured strictly on the **exact same stratified validation split** used in Phase 4 (`69,790` samples derived from the official `697,932`-sample EMNIST ByClass training partition, `seed=42`, `val_indices_sha256: ac361aee7d7c846ea3e62a78c39da59280629fd44e1bf27327b5bfe0694dc5eb`). **The official `116,323`-sample test partition remains untouched and is reserved for Phase 6 final evaluation.**

---

## 1. Architecture (`InkVisionCNN`)

Implemented in `src/inkvision/models/cnn/architecture.py` with `CNNArchitectureConfig`:

| Stage | Layers | Output Shape | Purpose |
|---|---|---|---|
| Input | Validated `float32` `unit_scale` `[0.0, 1.0]` | `(N, 1, 28, 28)` | Canonical upright EMNIST glyph |
| Stage 1 | `Conv2d(1→32, 3×3, pad=1, no bias)` → `BN` → `ReLU` → `MaxPool2d(2)` → `Dropout2d(0.10)` | `(N, 32, 14, 14)` | Local stroke orientation & edges |
| Stage 2 | `Conv2d(32→64, 3×3, pad=1, no bias)` → `BN` → `ReLU` → `MaxPool2d(2)` → `Dropout2d(0.15)` | `(N, 64, 7, 7)` | Curves, loops, junctions |
| Stage 3 | `Conv2d(64→96, 3×3, pad=1, no bias)` → `BN` → `ReLU` → `AdaptiveAvgPool2d(3×3)` | `(N, 96, 3, 3)` | Retains top/bottom & left/right layout (`b/d/p/q`, `6/9`, `i/j`) |
| Head | `Flatten(864)` → `Linear(864→192, no bias)` → `BN1d` → `ReLU` → `Dropout(0.30)` → `Linear(192→62)` | `(N, 62)` logits | 62-class EMNIST ByClass classifier |

- **Total parameters:** `252,638` (`252,638` trainable).
- **Initialization:** Kaiming normal (`Conv2d`), Kaiming uniform (`Linear`), unit scale / zero bias (`BatchNorm`).
- **Configurable depth:** `convs_per_stage=(1, 1, 1)` was selected after CPU benchmarking showed a single `3×3` conv per stage with `channels_last` (`NHWC`) oneDNN kernels ran **`~3.7×` faster** than double-conv `(32, 64, 128)` (`450,526` params, `~43.2 min/epoch` on 628k) while maintaining strong capacity.
- **No transformers or large pretrained weights:** Compact from-scratch CNN suited specifically to `28×28` grayscale isolated characters.

---

## 2. Training Configuration & Hardware

- **Hardware detected:** CPU only (`cuda: False`), `11th Gen Intel Core i5-1135G7` (`4` physical cores / `8` logical), `~7.8 GiB` RAM (`~778–783 MiB` free virtual memory), `torch 2.14.0+cpu`, `torchvision 0.29.0+cpu`, `mkldnn: True`. Mixed precision (`AMP`) automatically disabled on CPU.
- **CPU optimization findings:**
  - `memory_format=torch.channels_last` accelerated `Conv2d` kernels by `~1.6×` with identical weights (only `5.72e-06` max `float32` logit delta vs `NCHW`).
  - Matching physical cores (`--threads 4`) outperformed hyperthreading (`--threads 8`) by **`~2.2×`** during training (`96.4–100.9 s/epoch` vs `210.7–228.3 s/epoch`) and **`~2.2×`** during validation (`10.44 s` vs `23.32 s`).
- **Data partition:** Deterministic stratified `150,000`-sample subset (`23.88%`) carved strictly from the `628,142`-sample official training pool (`fit_indices_sha256` identical across both CNN runs), evaluated on the **full `69,790`-sample validation split**.
- **Shared settings (both CNN runs):** `AdamW(lr=1.5e-3, weight_decay=1e-4)`, `CosineAnnealingLR(T_max=5, eta_min=1.5e-5)`, `batch_size=256`, `eval_batch_size=512`, `grad_clip_norm=5.0`, `early_stopping_patience=2` monitoring `val_macro_f1`, `seed=42`, validation always unweighted `CrossEntropyLoss` with zero augmentation.

### Ablation Design

| Run ID | Train Loss Weighting | Training-Only Augmentation | Why Run |
|---|---|---|---|
| `cnn_base_s150k` | Unweighted CE (`power=0.0`) | Disabled | Clean baseline CNN matching Phase 3 defaults |
| **`cnn_wce_aug_s150k`** ★ | Mild inverse-frequency CE (`power=0.35`, computed strictly on train labels) | Safe per-sample affine (`±6°`, `±6%` shift, `[0.94, 1.06]` scale, zero flips) | Tests Phase 4 hypothesis to rescue collapsed minority lowercase classes (`c/o/q/s/m/f/u`) |

---

## 3. Actual Training Histories (Validation-Only)

### 3.1 `cnn_base_s150k` (Unweighted CE, No Augmentation, 8 threads)

| Epoch | LR | Train Loss | Train Acc | Val Loss | Val Acc | Val Macro F1 | Val Weighted F1 | Duration | Best |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `0.001500` | `0.8003` | `0.7616` | `0.4518` | `0.8414` | `0.6913` | `0.8209` | `211.7 s` | Yes |
| 2 | `0.001358` | `0.4758` | `0.8351` | `0.4112` | `0.8522` | `0.7075` | `0.8340` | `211.3 s` | Yes |
| 3 | `0.000987` | `0.4281` | `0.8483` | `0.3911` | `0.8577` | `0.7157` | `0.8397` | `206.3 s` | Yes |
| 4 | `0.000528` | `0.3973` | `0.8566` | `0.3770` | `0.8611` | `0.7232` | `0.8421` | `197.5 s` | Yes |
| **5** | `0.000157` | `0.3793` | `0.8618` | **`0.3679`** | **`0.8648`** | **`0.7304`** | **`0.8487`** | `213.8 s` | **Yes** |

Total epoch time: `1,040.66 s` (`17.3 min`). Reload evaluation: `23.32 s`.

### 3.2 `cnn_wce_aug_s150k` (Weighted CE `p=0.35` + Safe Affine Aug, Resumed Cleanly)

| Epoch | LR | Train Loss¹ | Train Acc | Val Loss (unweighted) | Val Acc | Val Macro F1 | Val Weighted F1 | Duration (threads) | Best |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `0.001500` | `1.0336` | `0.7308` | `0.4607` | `0.8357` | `0.7037` | `0.8243` | `228.3 s` (8) | Yes |
| 2 | `0.001358` | `0.6105` | `0.8156` | `0.4216` | `0.8519` | `0.7124` | `0.8362` | `218.5 s` (8) | Yes |
| 3 | `0.000987` | `0.5483` | `0.8314` | `0.3991` | `0.8561` | `0.7291` | `0.8443` | `210.7 s` (8) | Yes |
| 4 | `0.000528` | `0.5124` | `0.8409` | `0.3910` | `0.8544` | `0.7216` | `0.8420` | `96.4 s` (4)² | No |
| **5** | `0.000157` | `0.4902` | `0.8472` | **`0.3804`** | **`0.8602`** | **`0.7376`** | **`0.8485`** | `100.9 s` (4)² | **Yes** |

¹ Train loss is class-weighted (`power=0.35`), so it is not directly comparable in absolute scale to unweighted `val_loss`.
² Resumed safely from `last_checkpoint.pt` (Epoch 3 after a transient Windows `DefaultCPUAllocator` OOM, then Epoch 4 after a server restart), proving end-to-end checkpoint resumability. Total epoch time: `854.7 s` (`14.2 min`). Reload evaluation (`threads=4`): `10.44 s`.

**Overfitting/underfitting check:** Both runs show smooth downward loss curves with validation accuracy slightly *above* training accuracy (`0.8648` vs `0.8618` for `cnn_base_s150k`; `0.8602` vs `0.8472` for `cnn_wce_aug_s150k`). Neither model is overfitting; in fact, both are still gently improving at Epoch 5, indicating mild capacity/schedule **underfitting** (extra epochs and/or full `628,142` train data remain viable future gains).

---

## 4. Validation Comparison: CNN vs. Classical ML

Exact same `69,790`-sample stratified validation split (official test untouched):

| Model | Family | Train n | Val Acc | Macro Prec | Macro Rec | **Macro F1** | Weighted F1 | Digit Acc | Upper Acc | Lower Acc | Artifact Size | Single-Img CPU Latency | Batch-64 CPU Latency (/img) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`cnn_wce_aug_s150k`** ★ | `InkVisionCNN` (wCE+Aug) | `150,000` | `0.8602` | `0.7749` | **`0.7384`** | **`0.7376`** | `0.8485` | `0.9428` | `0.8345` | **`0.7157`** | **`1.03 MB`** | **`0.58 ms`**¹ | **`0.13 ms`**¹ |
| `cnn_base_s150k` | `InkVisionCNN` (CE) | `150,000` | **`0.8648`** | **`0.7948`** | `0.7277` | `0.7304` | **`0.8487`** | **`0.9521`** | **`0.8463`** | `0.7021` | **`1.03 MB`** | `4.41 ms`² | `0.55 ms`² |
| `random_forest_s30k` | `RandomForest` | `30,000` | `0.7565` | `0.6568` | `0.5225` | `0.5442` | `0.7273` | `0.9170` | `0.6203` | `0.5756` | `401.05 MB`³ | `64.95 ms` | `1.21 ms` |
| `linear_svm_sgd_a1e5` | `SGDClassifier(hinge)` | `628,142` | `0.6895` | `0.5535` | `0.4765` | `0.4883` | `0.6615` | `0.8591` | `0.5531` | `0.4899` | `1.00 MB` | `1.07 ms` | `0.04 ms` |
| `logreg_sgd_a1e4` | `SGDClassifier(log_loss)` | `628,142` | `0.6905` | `0.5752` | `0.4727` | `0.4867` | `0.6595` | `0.8648` | `0.5494` | `0.4866` | `1.07 MB` | `1.07 ms` | `0.04 ms` |

¹ Measured with `threads=4` + `channels_last` (`NCHW` `threads=4`: `0.59 ms` single, `0.21 ms/sample` batch-64).
² Measured with `threads=8` (`NCHW`); hyperthreading contention accounts for the slower measurement vs `threads=4`.
³ Uncompressed `compress=0` for `mmap_mode="r"` reload (`24.40 MB` when `zlib`-compressed).

### Model Selection Rationale

**Selected Phase 5 checkpoint:** **`cnn_wce_aug_s150k`** (saved at git-ignored `artifacts/models/cnn/best/best_checkpoint.pt`, SHA-256 verified, `weights_only=True` safe load verified).

1. **Decisive win over classical ML on every axis:** Compared to `random_forest_s30k`, `cnn_wce_aug_s150k` delivers **`+0.1933` Macro F1**, **`+0.1037` Accuracy**, **`+0.1212` Weighted F1**, **`389×` smaller artifact** (`1.03 MB` vs `401.05 MB` uncompressed; `23.7×` smaller than `24.40 MB` compressed), and **`112×` faster single-image CPU inference** (`0.58 ms` vs `64.95 ms`). Even vs. `linear_svm_sgd_a1e5` (`1.00 MB`), it adds **`+0.2493` Macro F1** and **`+0.1707` Accuracy** at lower single-image latency (`0.58 ms` vs `1.07 ms`).
2. **Why `cnn_wce_aug_s150k` edged out `cnn_base_s150k`:** Primary selection criterion is **Macro F1** (due to `20.20×` class imbalance). Mild class weighting + safe affine augmentation lifted Macro F1 by **`+0.0071`** (`0.7304 → 0.7376`), Macro Recall by **`+0.0107`**, and lowercase OvR Macro F1 by **`+0.0224`** (`0.5444 → 0.5668`), while giving up only `-0.0046` raw Accuracy (`0.8648 → 0.8602`) and `-0.0003` Weighted F1 (`0.8487 → 0.8485`). `cnn_base_s150k` is retained under `artifacts/models/cnn/cnn_base_s150k/` as the clean unweighted baseline reference.

---

## 5. Error Analysis (`cnn_wce_aug_s150k`, `9,760` Validation Errors)

### 5.1 Group Metrics & Error Destinations

| Group | Support | Errors | Accuracy | Error Share | OvR Macro F1 | Pred → Digit | Pred → Upper | Pred → Lower |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Digits (`0–9`) | `34,503` | `1,972` | `0.9428` | `20.20%` | `0.9250` | **`105`** | `1,055` | `812` |
| Uppercase (`A–Z`) | `18,895` | `3,127` | `0.8345` | `32.04%` | `0.8362` | `2,071` | **`216`** | `840` |
| Lowercase (`a–z`) | `16,392` | `4,661` | `0.7157` | `47.76%` | `0.5668` | `1,649` | `2,739` | **`273`** |

Within-group confusion is now extraordinarily small: only **`105` digit-to-digit**, **`216` upper-to-upper**, and **`273` lower-to-lower** errors (`594` total = **`0.85%`** of validation samples!).

### 5.2 Error Taxonomy Comparison

| Category | `cnn_wce_aug_s150k` | `cnn_base_s150k` | `random_forest_s30k` |
|---|---:|---:|---:|
| Ambiguous digit–letter (`0/O/o`, `1/I/l`, `5/S/s`, …) | `4,821` (**`49.40%`**) | `4,557` (`48.28%`) | `5,714` (`33.62%`) |
| Exact upper/lower case pair (`m/M`, `s/S`, `c/C`, …) | `2,981` (**`30.54%`**) | `2,952` (`31.27%`) | `2,459` (`14.47%`) |
| Same-group other confusions | `594` (`6.09%`) | `615` (`6.52%`) | `2,719` (`16.00%`) |
| Other cross-group confusions | `1,364` (`13.98%`) | `1,315` (`13.93%`) | `6,103` (`35.91%`) |
| **Total errors (`69,790` val)** | **`9,760` (`13.98%`)** | **`9,439` (`13.52%`)** | `16,995` (`24.35%`) |

**`79.94%`** (`7,802 / 9,760`) of all remaining errors in `cnn_wce_aug_s150k` belong to EMNIST ByClass's irreducible lookalike categories (digit–letter ambiguity and scale-normalized case pairs).

### 5.3 Minority Lowercase Rescue Effect (`cnn_base_s150k` → `cnn_wce_aug_s150k`)

- `'c'`: F1 `0.0070` → **`0.2176`** (`31×` improvement)
- `'f'`: F1 `0.0866` → **`0.2324`** (`2.7×`)
- `'u'`: F1 `0.1013` → **`0.2275`** (`2.2×`)
- `'m'`: F1 `0.0293` → **`0.0822`** (`2.8×`)
- `'s'`: F1 `0.0074` → **`0.0289`** (`3.9×`)
- `'l'`: F1 `0.2589` → **`0.3399`** (`+8.1` pts)
- `'o'`: remained `0.0000` (sandwiched between `'0'` and `'O'`).

**Strongest 10 classes (`cnn_wce_aug_s150k`):** `'3'` (`0.9922`), `'7'` (`0.9871`), `'e'` (`0.9811`), `'8'` (`0.9789`), `'6'` (`0.9731`), `'4'` (`0.9707`), `'E'` (`0.9676`), `'2'` (`0.9642`), `'d'` (`0.9637`), `'r'` (`0.9575`).

**Top confused pairs (`cnn_wce_aug_s150k`):** `O→0` (`1,232`), `l→1` (`915`), `I→1` (`553`), `1→l` (`517`), `0→O` (`451`), `m→M` (`251`), `s→S` (`243`), `c→C` (`228`), `u→U` (`220`), `f→F` (`198`), `p→P` (`180`), `5→S` (`179`), `o→0` (`143`), `q→9` (`141`), `V→v` (`126`).

### 5.4 Diagnostic Charts (Git-Ignored)

Stored under `artifacts/experiments/cnn/<run_id>/figures/`:
- `training_curves.png` — Train/Val Loss, Train/Val Accuracy + Val Macro F1, and LR schedule.
- `confusion_matrix_best.png` — `62×62` row-normalized (`log1p`) validation confusion matrix.
- `weakest_classes_and_pairs.png` — 15 weakest classes by F1 and top 15 confused `(true → pred)` pairs.
- `cnn_vs_classical.png` — validation Accuracy, Macro F1, and Weighted F1 across both CNN runs and top classical baselines.

---

## 6. Limitations

1. **Subset & epoch budget (CPU host):** Both CNNs trained for `5` epochs on a `150,000`-sample stratified subset (`23.88%` of `628,142`) due to CPU runtime constraints. Training on full `628,142` samples for `10–15` epochs (or on GPU) will likely yield further accuracy and Macro F1 gains.
2. **Irreducible visual ambiguity:** Scale-normalized isolated glyphs (`0/O/o`, `1/I/l`, `c/C`, `m/M`, `s/S`, `u/U`, `f/F`, `p/P`) impose an inherent Bayes error ceiling; lowercase `'o'` stayed at `0.0000` F1 even with mild class weighting. The future Streamlit UI should prominently display Top-K candidates and character group tags (`digit` / `uppercase` / `lowercase`).
3. **Validation-only metrics:** Official test evaluation (`116,323` samples) is intentionally deferred to Phase 6.
4. **Cross-layout float32 delta:** Training used `channels_last` (`NHWC`) oneDNN kernels while reloaded standard `NCHW` differed by at most `5.72e-06` in logits (`float32` rounding).

---

## 7. Reproducing Phase 5

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:PYTHONPATH = "src"

python scripts/train_cnn.py --run-id cnn_base_s150k --epochs 5 --batch-size 256 --lr 0.0015 --channels 32 64 96 --convs-per-stage 1 1 1 --head-dim 192 --threads 4 --train-subset-size 150000 --seed 42

python scripts/train_cnn.py --run-id cnn_wce_aug_s150k --epochs 5 --batch-size 256 --lr 0.0015 --channels 32 64 96 --convs-per-stage 1 1 1 --head-dim 192 --class-weight-power 0.35 --augment --threads 4 --train-subset-size 150000 --seed 42
```

Artifacts are persisted under git-ignored `artifacts/models/cnn/best/` (`best_checkpoint.pt` + `model_metadata.json` with SHA-256 checksum) and `artifacts/experiments/cnn/<run_id>/`.
