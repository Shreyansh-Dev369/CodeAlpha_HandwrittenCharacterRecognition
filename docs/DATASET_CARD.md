# Dataset Card: EMNIST ByClass

This document records verified acquisition metadata, validation findings, orientation handling, licensing considerations, and known limitations for the **EMNIST ByClass** dataset used in **InkVision**.

---

## 1. Source, Version & Attribution

- **Dataset:** EMNIST (Extended MNIST), **`byclass`** split
- **Official NIST page:** <https://www.nist.gov/itl/products-and-services/emnist-dataset>
- **Source archive URL:** <https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip>
- **Underlying source collection:** [NIST Special Database 19](https://www.nist.gov/srd/nist-special-database-19)
- **Archive `Last-Modified` header:** `Thu, 14 Mar 2024 11:53:53 GMT`
- **Archive `ETag`:** `"217bae92-6139d8b9ca42b"`
- **Archive size:** `561,753,746` bytes (deleted after checksum verification and selective ByClass extraction to avoid duplicate storage)
- **Downloaded (UTC):** `2026-12-27T08:54:46.990598+00:00`
- **Primary citation:**
  > Cohen, G., Afshar, S., Tapson, J., & van Schaik, A. (2017). *EMNIST: an extension of MNIST to handwritten letters.* arXiv:1702.05373.

## 2. Checksums

NIST does not publish a separate checksum manifest on the EMNIST landing page; the archive MD5 was verified against `torchvision.datasets.EMNIST.md5` (`58c8d27c78d21e728a6bc7b3cc06412e`).

| File | Size (bytes) | MD5 | SHA-256 |
|---|---:|---|---|
| `gzip.zip` *(archive, removed after extraction)* | 561,753,746 | `58c8d27c78d21e728a6bc7b3cc06412e` | `fb9bb67e33772a9cc0b895e4ecf36d2cf35be8b709693c3564cea2a019fcda8e` |
| `emnist-byclass-train-images-idx3-ubyte.gz` | 173,367,313 | `712dda0bd6f00690f32236ae4325c377` | `9e21987f03a6eb8b870187e785883ddad96947299587908f1a7ec2ca0f4be5f0` |
| `emnist-byclass-train-labels-idx1-ubyte.gz` | 491,603 | `ee299a3ee5faf5c31e9406763eae7e43` | `f7ef403d48dc18a89dae0d83d11ee69cecb6e1c12c3a961d03712e495c02a8fa` |
| `emnist-byclass-test-images-idx3-ubyte.gz` | 28,908,322 | `1435209e34070a9002867a9ab50160d7` | `5ec835bd5d5b1a66378a132e727fef20fe994b3cc666899befcca5ac766f50cd` |
| `emnist-byclass-test-labels-idx1-ubyte.gz` | 81,839 | `7a0f934bd176c798ecba96b36fda6657` | `501e305eeeacb093b162592d80e8a2632040872360fa6d85cfcb2200d91ca92a` |
| `emnist-byclass-mapping.txt` | 447 | `0af0d73f3862db7e9ebf7e9a3a1bbb89` | `68fa9091ed325830418b5a8d732f32316e54a480b9f8994a161abb4eddd0d078` |

Total extracted ByClass footprint: `202,849,524` bytes (~193.5 MiB) under git-ignored `data/raw/emnist/`.

## 3. Original Purpose & Licensing

- **Original purpose:** Benchmark extension of MNIST to handwritten English alphanumeric characters derived from scanned NIST Special Database 19 forms, preserving the unbalanced real-world class frequencies of those forms.
- **Licensing & restrictions:** Derived from U.S. government (NIST) work subject to 17 U.S.C. § 105 (not protected by copyright within the United States / public domain in the U.S.) and provided **"AS IS"** without warranties of merchantability, fitness, or accuracy. Because EMNIST also incorporates Western Sydney University curation and redistributes historical form-derived samples, this repository does **not** claim the dataset is cleared for unrestricted commercial use; downstream users remain responsible for legal compliance in their jurisdiction.

## 4. Schema, Partitions & Verified Integrity

- **Format:** Official gzip-compressed IDX binary (`idx3-ubyte` magic `2051`, `idx1-ubyte` magic `2049`) + official `emnist-byclass-mapping.txt`.
- **Classes:** **62** (`10` digits, `26` uppercase letters, `26` lowercase letters); no missing classes.
- **Image dimensions & dtype:** `28 × 28` single-channel grayscale, `uint8`, range `[0, 255]`.
- **Official partitions preserved:** No reshuffling or replacement of the official test split.

| Partition | Images | Labels | Share | Pixel Mean / Std (`uint8`) | Pixel Mean / Std (`[0,1]`) | Invalid Labels | Blank / All-255 | Within-Split Exact Dup Records |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 697,932 | 697,932 | 85.71% | 44.2660 / 84.5712 | 0.173592 / 0.331652 | 0 | 0 / 0 | 9 |
| Test | 116,323 | 116,323 | 14.29% | 44.2711 / 84.5716 | 0.173612 / 0.331653 | 0 | 0 / 0 | 0 |
| **Total** | **814,255** | **814,255** | **100.00%** | — | — | **0** | **0 / 0** | **9** |

- **Cross-partition exact image hash overlap** (128-bit BLAKE2b over raw `uint8` pixels):
  - Shared unique image hashes between train and test: **5**
  - Test records matching a train hash: **5** (`0.0043%` of test split)
  - Matching label: **2** | Conflicting label: **3**
  - Official partitions are left unmodified so benchmark results remain comparable; this overlap is documented as a minor known artifact.

## 5. Orientation Handling & Label Mapping

- **Label mapping source:** Parsed directly from official `emnist-byclass-mapping.txt` (`<class_index> <ascii_code>`), never assumed from raw ASCII order (notice indices `10–35` map to `A–Z` (`65–90`) and `36–61` map to `a–z` (`97–122`) with a gap between ASCII `57`→`65` and `90`→`97`).
- **Orientation transform:** Raw EMNIST IDX images are stored transposed relative to upright human reading orientation (Cohen et al., 2017). `inkvision.data.orientation.orient_emnist_image` applies `np.swapaxes(image, -2, -1)` (equivalent to rotating 90° clockwise then flipping horizontally).
- **Visual verification:** Verified on generated previews under git-ignored `artifacts/diagnostics/`:
  - `emnist_orientation_check.png` — raw IDX vs. transposed view across `2, 3, 4, 5, 7, A, B, E, F, G, R, a, b, g, q`. All transformed glyphs render upright.
  - `emnist_class_samples.png` — all 62 official classes (`00–61`) plus visually ambiguous pairs (`0/O/o`, `1/I/l`, `5/S/s`, `2/Z/z`).

## 6. Group Totals & Class Imbalance

| Group | Classes | Train | Test | Total | Share of Total |
|---|---:|---:|---:|---:|---:|
| Digits (`0–9`) | 10 | 345,035 | 57,918 | 402,953 | 49.49% |
| Uppercase (`A–Z`) | 26 | 188,958 | 31,346 | 220,304 | 27.06% |
| Lowercase (`a–z`) | 26 | 163,939 | 27,059 | 190,998 | 23.46% |

- **Majority class:** index `1` (`1`) — `38,374` train / `6,330` test / `44,704` total.
- **Minority class:** index `45` (`j`) — `1,896` train / `317` test / `2,213` total.
- **Max/min imbalance ratio:** `20.24×` (train), `19.97×` (test), `20.20×` (total).

### Complete 62-Class Distribution

| Idx | ASCII | Char | Group | Train | Test | Total | Train % of Class |
|---:|---:|---|---|---:|---:|---:|---:|
| 0 | 48 | `0` | digit | 34,585 | 5,778 | 40,363 | 85.68% |
| 1 | 49 | `1` | digit | 38,374 | 6,330 | 44,704 | 85.84% |
| 2 | 50 | `2` | digit | 34,203 | 5,869 | 40,072 | 85.35% |
| 3 | 51 | `3` | digit | 35,143 | 5,969 | 41,112 | 85.48% |
| 4 | 52 | `4` | digit | 33,535 | 5,619 | 39,154 | 85.65% |
| 5 | 53 | `5` | digit | 31,416 | 5,190 | 36,606 | 85.82% |
| 6 | 54 | `6` | digit | 34,232 | 5,705 | 39,937 | 85.72% |
| 7 | 55 | `7` | digit | 35,754 | 6,139 | 41,893 | 85.35% |
| 8 | 56 | `8` | digit | 33,946 | 5,633 | 39,579 | 85.77% |
| 9 | 57 | `9` | digit | 33,847 | 5,686 | 39,533 | 85.62% |
| 10 | 65 | `A` | uppercase | 6,407 | 1,062 | 7,469 | 85.78% |
| 11 | 66 | `B` | uppercase | 3,878 | 648 | 4,526 | 85.68% |
| 12 | 67 | `C` | uppercase | 10,094 | 1,739 | 11,833 | 85.30% |
| 13 | 68 | `D` | uppercase | 4,562 | 779 | 5,341 | 85.41% |
| 14 | 69 | `E` | uppercase | 4,934 | 851 | 5,785 | 85.29% |
| 15 | 70 | `F` | uppercase | 9,182 | 1,440 | 10,622 | 86.44% |
| 16 | 71 | `G` | uppercase | 2,517 | 447 | 2,964 | 84.92% |
| 17 | 72 | `H` | uppercase | 3,152 | 521 | 3,673 | 85.82% |
| 18 | 73 | `I` | uppercase | 11,946 | 2,048 | 13,994 | 85.37% |
| 19 | 74 | `J` | uppercase | 3,762 | 626 | 4,388 | 85.73% |
| 20 | 75 | `K` | uppercase | 2,468 | 382 | 2,850 | 86.60% |
| 21 | 76 | `L` | uppercase | 5,076 | 810 | 5,886 | 86.24% |
| 22 | 77 | `M` | uppercase | 9,002 | 1,485 | 10,487 | 85.84% |
| 23 | 78 | `N` | uppercase | 8,237 | 1,351 | 9,588 | 85.91% |
| 24 | 79 | `O` | uppercase | 24,983 | 4,156 | 29,139 | 85.74% |
| 25 | 80 | `P` | uppercase | 8,347 | 1,397 | 9,744 | 85.66% |
| 26 | 81 | `Q` | uppercase | 2,605 | 413 | 3,018 | 86.32% |
| 27 | 82 | `R` | uppercase | 5,073 | 809 | 5,882 | 86.25% |
| 28 | 83 | `S` | uppercase | 20,764 | 3,508 | 24,272 | 85.55% |
| 29 | 84 | `T` | uppercase | 9,820 | 1,576 | 11,396 | 86.17% |
| 30 | 85 | `U` | uppercase | 12,602 | 2,002 | 14,604 | 86.29% |
| 31 | 86 | `V` | uppercase | 4,637 | 796 | 5,433 | 85.35% |
| 32 | 87 | `W` | uppercase | 4,695 | 806 | 5,501 | 85.35% |
| 33 | 88 | `X` | uppercase | 2,771 | 432 | 3,203 | 86.51% |
| 34 | 89 | `Y` | uppercase | 4,743 | 798 | 5,541 | 85.60% |
| 35 | 90 | `Z` | uppercase | 2,701 | 464 | 3,165 | 85.34% |
| 36 | 97 | `a` | lowercase | 10,033 | 1,644 | 11,677 | 85.92% |
| 37 | 98 | `b` | lowercase | 5,159 | 853 | 6,012 | 85.81% |
| 38 | 99 | `c` | lowercase | 2,854 | 432 | 3,286 | 86.85% |
| 39 | 100 | `d` | lowercase | 10,177 | 1,683 | 11,860 | 85.81% |
| 40 | 101 | `e` | lowercase | 24,631 | 4,092 | 28,723 | 85.75% |
| 41 | 102 | `f` | lowercase | 2,561 | 400 | 2,961 | 86.49% |
| 42 | 103 | `g` | lowercase | 3,687 | 589 | 4,276 | 86.23% |
| 43 | 104 | `h` | lowercase | 8,738 | 1,479 | 10,217 | 85.52% |
| 44 | 105 | `i` | lowercase | 2,725 | 427 | 3,152 | 86.45% |
| 45 | 106 | `j` | lowercase | 1,896 | 317 | 2,213 | 85.68% |
| 46 | 107 | `k` | lowercase | 2,491 | 466 | 2,957 | 84.24% |
| 47 | 108 | `l` | lowercase | 15,318 | 2,535 | 17,853 | 85.80% |
| 48 | 109 | `m` | lowercase | 2,645 | 464 | 3,109 | 85.08% |
| 49 | 110 | `n` | lowercase | 11,418 | 1,898 | 13,316 | 85.75% |
| 50 | 111 | `o` | lowercase | 2,749 | 466 | 3,215 | 85.51% |
| 51 | 112 | `p` | lowercase | 2,448 | 368 | 2,816 | 86.93% |
| 52 | 113 | `q` | lowercase | 2,994 | 505 | 3,499 | 85.57% |
| 53 | 114 | `r` | lowercase | 14,105 | 2,320 | 16,425 | 85.88% |
| 54 | 115 | `s` | lowercase | 2,699 | 437 | 3,136 | 86.07% |
| 55 | 116 | `t` | lowercase | 18,262 | 2,965 | 21,227 | 86.03% |
| 56 | 117 | `u` | lowercase | 2,830 | 482 | 3,312 | 85.45% |
| 57 | 118 | `v` | lowercase | 2,910 | 468 | 3,378 | 86.15% |
| 58 | 119 | `w` | lowercase | 2,697 | 467 | 3,164 | 85.24% |
| 59 | 120 | `x` | lowercase | 2,822 | 470 | 3,292 | 85.72% |
| 60 | 121 | `y` | lowercase | 2,365 | 381 | 2,746 | 86.13% |
| 61 | 122 | `z` | lowercase | 2,725 | 451 | 3,176 | 85.80% |

## 7. Known Limitations & Intended Use

- **Severe class imbalance (`20.20×`):** Raw accuracy alone over-weights digits (`49.49%` of data). Downstream evaluation must report macro F1 and per-group metrics alongside overall accuracy.
- **Irreducible visual ambiguity:** Single isolated `28×28` glyphs cannot always distinguish `0 / O / o`, `1 / I / l`, `5 / S / s`, `2 / Z / z`, `C / c`, `P / p`, `W / w`, `X / x` without linguistic context.
- **Domain gap vs. live canvas input:** EMNIST glyphs are bright strokes on black backgrounds, centered and resized from scanned 1990s NIST paper forms. Mouse/touch drawings and smartphone photos will require careful shared preprocessing in Phase 3.
- **Minor exact hash overlap:** `5` test hashes (`2` same-label, `3` conflicting-label) match training hashes, and `9` extra duplicate records appear inside train.
- **Intended use:** Educational, research, and single-character optical recognition benchmarking inside InkVision. Not validated for safety-critical OCR, legal document parsing, or cursive/multi-character words.

## 8. Reproducing Metadata & Previews

Generated metadata JSON files (`data/metadata/*.json`) and preview grids (`artifacts/diagnostics/*.png`) are git-ignored and reproducible from the verified local dataset:

```powershell
$env:PYTHONPATH = "src"
python scripts/acquire_emnist.py
python scripts/validate_emnist.py
```
