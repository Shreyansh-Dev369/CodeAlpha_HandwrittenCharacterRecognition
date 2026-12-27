"""Streaming data exploration and Pillow diagnostic charts for EMNIST ByClass."""

from __future__ import annotations

import json
import math
import tracemalloc
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from inkvision.data.idx import parse_mapping_file
from inkvision.exceptions import DatasetValidationError
from inkvision.utils.logging import get_logger

logger = get_logger("preprocessing.exploration")

# InkVision Design System tokens (docs/DESIGN_SYSTEM.md)
_BG = (14, 15, 17)
_SURFACE = (20, 22, 26)
_PLATE = (27, 30, 36)
_RULE = (42, 47, 56)
_RULE_STRONG = (61, 68, 82)
_FG = (242, 239, 233)
_SECONDARY = (200, 195, 184)
_MUTED = (145, 142, 134)
_AMBER = (224, 163, 58)
_INFO = (122, 176, 212)
_OK = (111, 191, 115)


def _load_font(size: int) -> ImageFont.ImageFont:
    for candidate in ("DejaVuSansMono.ttf", "consola.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _group_color(group: str) -> tuple[int, int, int]:
    if group == "digit":
        return _AMBER
    if group == "uppercase":
        return _INFO
    return _OK


def _compute_split_exploration(
    images: np.ndarray,
    labels: np.ndarray,
    *,
    num_classes: int,
    chunk_size: int = 8192,
    collect_templates: bool = False,
) -> dict[str, object]:
    """Stream over oriented ``uint8`` images calculating pixel, stroke, and atypical stats."""
    n = int(images.shape[0])
    histogram = np.zeros(256, dtype=np.int64)
    active_pixels_per_sample = np.empty(n, dtype=np.int32)
    bbox_h = np.empty(n, dtype=np.uint8)
    bbox_w = np.empty(n, dtype=np.uint8)
    aspect_ratio = np.empty(n, dtype=np.float32)

    template_sum = np.zeros((num_classes, 28, 28), dtype=np.float64) if collect_templates else None
    template_count = np.zeros(num_classes, dtype=np.int64) if collect_templates else None

    for start in range(0, n, chunk_size):
        stop = min(start + chunk_size, n)
        batch = np.asarray(images[start:stop], dtype=np.uint8)
        batch_labels = np.asarray(labels[start:stop], dtype=np.int64)

        histogram += np.bincount(batch.ravel(), minlength=256)
        mask = batch > 0
        active_pixels_per_sample[start:stop] = mask.reshape(stop - start, -1).sum(axis=1)

        row_any = mask.any(axis=2)
        col_any = mask.any(axis=1)
        idx_vec = np.arange(28, dtype=np.int32)
        y_min = np.where(row_any, idx_vec[None, :], 28).min(axis=1)
        y_max = np.where(row_any, idx_vec[None, :], -1).max(axis=1)
        x_min = np.where(col_any, idx_vec[None, :], 28).min(axis=1)
        x_max = np.where(col_any, idx_vec[None, :], -1).max(axis=1)

        h = np.maximum(0, y_max - y_min + 1).astype(np.uint8)
        w = np.maximum(0, x_max - x_min + 1).astype(np.uint8)
        bbox_h[start:stop] = h
        bbox_w[start:stop] = w
        aspect_ratio[start:stop] = w.astype(np.float32) / np.maximum(1.0, h.astype(np.float32))

        if template_sum is not None and template_count is not None:
            for cls in np.unique(batch_labels):
                sel = batch_labels == cls
                template_sum[cls] += batch[sel].astype(np.float64).sum(axis=0)
                template_count[cls] += int(sel.sum())

    total_pixels = int(histogram.sum())
    zero_frac = float(histogram[0] / total_pixels) if total_pixels else 0.0
    sat_frac = float(histogram[255] / total_pixels) if total_pixels else 0.0
    mid_frac = max(0.0, 1.0 - zero_frac - sat_frac)

    stats: dict[str, object] = {
        "samples": n,
        "histogram_256": histogram.tolist(),
        "pixel_fractions": {
            "pure_zero_background": round(zero_frac, 6),
            "anti_aliased_midtones_1_254": round(mid_frac, 6),
            "saturated_255_foreground": round(sat_frac, 6),
        },
        "active_pixels_gt0": {
            "mean": round(float(active_pixels_per_sample.mean()), 2),
            "std": round(float(active_pixels_per_sample.std()), 2),
            "min": int(active_pixels_per_sample.min()),
            "p05": round(float(np.percentile(active_pixels_per_sample, 5)), 1),
            "median": round(float(np.median(active_pixels_per_sample)), 1),
            "p95": round(float(np.percentile(active_pixels_per_sample, 95)), 1),
            "max": int(active_pixels_per_sample.max()),
        },
        "bbox": {
            "mean_height": round(float(bbox_h.mean()), 2),
            "mean_width": round(float(bbox_w.mean()), 2),
            "mean_aspect_w_over_h": round(float(aspect_ratio.mean()), 3),
        },
    }

    if collect_templates and template_sum is not None and template_count is not None:
        templates = np.divide(
            template_sum,
            np.maximum(1, template_count)[:, None, None],
        )
        # Also extract atypical examples (2 sparsest, 2 densest, 2 narrowest, 2 widest).
        sparse_idx = np.argsort(active_pixels_per_sample)[:3].tolist()
        dense_idx = np.argsort(active_pixels_per_sample)[-3:][::-1].tolist()
        narrow_idx = np.argsort(aspect_ratio)[:3].tolist()
        wide_idx = np.argsort(aspect_ratio)[-3:][::-1].tolist()
        stats["_arrays"] = {
            "active_pixels": active_pixels_per_sample,
            "bbox_h": bbox_h,
            "bbox_w": bbox_w,
            "aspect": aspect_ratio,
            "templates": templates,
            "atypical_indices": {
                "sparsest": sparse_idx,
                "densest": dense_idx,
                "narrowest": narrow_idx,
                "widest": wide_idx,
            },
        }
    return stats


def _render_class_distribution(
    class_records: list[dict[str, object]],
    train_counts: np.ndarray,
    test_counts: np.ndarray,
    output_path: Path,
) -> Path:
    width, height = 1360, 720
    pad_l, pad_r, pad_t, pad_b = 78, 36, 78, 76
    img = Image.new("RGB", (width, height), _BG)
    draw = ImageDraw.Draw(img)
    title_font = _load_font(17)
    label_font = _load_font(11)
    small_font = _load_font(10)

    draw.text(
        (28, 18), "EMNIST ByClass — 62-Class Sample Distribution (Total)", fill=_FG, font=title_font
    )
    draw.text(
        (28, 42),
        "Digits (amber) | Uppercase (blue) | Lowercase (green) — Max/Min imbalance 20.20x (1 vs j)",
        fill=_MUTED,
        font=label_font,
    )

    totals = train_counts + test_counts
    max_val = int(totals.max())
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    draw.rectangle([pad_l, pad_t, width - pad_r, height - pad_b], fill=_SURFACE, outline=_RULE)

    for tick in range(0, 5):
        val = round(max_val * tick / 4)
        y = height - pad_b - int(plot_h * tick / 4)
        draw.line([(pad_l, y), (width - pad_r, y)], fill=_RULE, width=1)
        draw.text((16, y - 6), f"{val:,}", fill=_MUTED, font=small_font)

    bar_step = plot_w / len(class_records)
    bar_w = max(6, int(bar_step * 0.72))
    for i, rec in enumerate(class_records):
        val = int(totals[i])
        bar_h = int(plot_h * val / max_val)
        x0 = int(pad_l + i * bar_step + (bar_step - bar_w) / 2)
        y0 = height - pad_b - bar_h
        draw.rectangle(
            [x0, y0, x0 + bar_w, height - pad_b - 1], fill=_group_color(str(rec["group"]))
        )
        draw.text((x0 + 1, height - pad_b + 8), str(rec["character"]), fill=_FG, font=small_font)
        if i % 5 == 0:
            draw.text((x0, height - pad_b + 24), f"{i:02d}", fill=_MUTED, font=small_font)

    img.save(output_path)
    return output_path


def _render_train_test_share(
    class_records: list[dict[str, object]],
    train_counts: np.ndarray,
    test_counts: np.ndarray,
    output_path: Path,
) -> Path:
    width, height = 1360, 620
    pad_l, pad_r, pad_t, pad_b = 78, 36, 78, 66
    img = Image.new("RGB", (width, height), _BG)
    draw = ImageDraw.Draw(img)
    title_font = _load_font(17)
    label_font = _load_font(11)
    small_font = _load_font(10)

    draw.text(
        (28, 18),
        "Train vs. Test Normalized Class Share (%)",
        fill=_FG,
        font=title_font,
    )
    draw.text(
        (28, 42),
        "Amber: Train share (697,932) | Blue: Test share (116,323) — Aligned official partitions",
        fill=_MUTED,
        font=label_font,
    )

    train_share = 100.0 * train_counts / train_counts.sum()
    test_share = 100.0 * test_counts / test_counts.sum()
    max_val = float(max(train_share.max(), test_share.max())) * 1.08

    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    draw.rectangle([pad_l, pad_t, width - pad_r, height - pad_b], fill=_SURFACE, outline=_RULE)

    for tick in range(0, 5):
        val = max_val * tick / 4
        y = height - pad_b - int(plot_h * tick / 4)
        draw.line([(pad_l, y), (width - pad_r, y)], fill=_RULE, width=1)
        draw.text((18, y - 6), f"{val:.1f}%", fill=_MUTED, font=small_font)

    step = plot_w / len(class_records)
    sub_w = max(2, int(step * 0.36))
    for i, rec in enumerate(class_records):
        cx = int(pad_l + i * step + 2)
        h_tr = int(plot_h * train_share[i] / max_val)
        h_te = int(plot_h * test_share[i] / max_val)
        draw.rectangle([cx, height - pad_b - h_tr, cx + sub_w, height - pad_b - 1], fill=_AMBER)
        draw.rectangle(
            [cx + sub_w + 1, height - pad_b - h_te, cx + 2 * sub_w + 1, height - pad_b - 1],
            fill=_INFO,
        )
        draw.text((cx, height - pad_b + 8), str(rec["character"]), fill=_FG, font=small_font)

    img.save(output_path)
    return output_path


def _render_pixel_histogram(
    train_hist: list[int],
    test_hist: list[int],
    train_fracs: dict[str, float],
    output_path: Path,
) -> Path:
    width, height = 1120, 520
    pad_l, pad_r, pad_t, pad_b = 84, 36, 82, 64
    img = Image.new("RGB", (width, height), _BG)
    draw = ImageDraw.Draw(img)
    title_font = _load_font(17)
    label_font = _load_font(11)
    small_font = _load_font(10)

    draw.text(
        (28, 18),
        "Pixel Intensity Distribution (log10 pixel count, uint8 0-255)",
        fill=_FG,
        font=title_font,
    )
    draw.text(
        (28, 42),
        f"Train: {train_fracs['pure_zero_background'] * 100:.2f}% zero bg | "
        f"{train_fracs['anti_aliased_midtones_1_254'] * 100:.2f}% anti-aliased midtones | "
        f"{train_fracs['saturated_255_foreground'] * 100:.2f}% saturated 255",
        fill=_SECONDARY,
        font=label_font,
    )

    tr = np.asarray(train_hist, dtype=np.float64)
    te = np.asarray(test_hist, dtype=np.float64)
    tr_log = np.log10(np.maximum(1.0, tr))
    te_log = np.log10(np.maximum(1.0, te))
    max_log = float(math.ceil(max(tr_log.max(), te_log.max())))

    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    draw.rectangle([pad_l, pad_t, width - pad_r, height - pad_b], fill=_SURFACE, outline=_RULE)

    for power in range(0, int(max_log) + 1):
        y = height - pad_b - int(plot_h * power / max_log)
        draw.line([(pad_l, y), (width - pad_r, y)], fill=_RULE, width=1)
        draw.text((16, y - 6), f"10^{power}", fill=_MUTED, font=small_font)

    for val in (0, 32, 64, 96, 128, 160, 192, 224, 255):
        x = int(pad_l + plot_w * val / 255)
        draw.line([(x, height - pad_b), (x, height - pad_b + 5)], fill=_RULE_STRONG, width=1)
        draw.text((x - 10, height - pad_b + 10), str(val), fill=_MUTED, font=small_font)

    step = plot_w / 256.0
    for val in range(256):
        x0 = int(pad_l + val * step)
        x1 = max(x0 + 1, int(pad_l + (val + 1) * step))
        y_tr = height - pad_b - int(plot_h * tr_log[val] / max_log)
        draw.rectangle([x0, y_tr, x1, height - pad_b - 1], fill=_AMBER)
        y_te = height - pad_b - int(plot_h * te_log[val] / max_log)
        draw.line([(x0, y_te), (x1, y_te)], fill=_INFO, width=2)

    img.save(output_path)
    return output_path


def _render_atypical_and_ambiguous(
    train_images: np.ndarray,
    train_labels: np.ndarray,
    class_records: list[dict[str, object]],
    atypical_indices: dict[str, list[int]],
    active_pixels: np.ndarray,
    aspect: np.ndarray,
    output_dir: Path,
) -> tuple[Path, Path]:
    label_font = _load_font(12)
    title_font = _load_font(16)
    small_font = _load_font(10)
    scale = 3
    tile = 28 * scale
    pad = 12

    # 1. Atypical / difficult samples
    categories = ["sparsest", "densest", "narrowest", "widest"]
    aw = 170 + 3 * (tile + pad) + pad
    ah = 68 + len(categories) * (tile + 34) + pad
    aimg = Image.new("RGB", (aw, ah), _BG)
    adraw = ImageDraw.Draw(aimg)
    adraw.text((pad, 14), "Atypical & Extreme EMNIST Train Samples", fill=_FG, font=title_font)
    adraw.text(
        (pad, 38),
        "Extreme ink density and aspect ratio (train split)",
        fill=_MUTED,
        font=small_font,
    )

    for r, cat in enumerate(categories):
        y0 = 68 + r * (tile + 34)
        adraw.text((pad, y0 + tile // 2 - 6), cat.upper(), fill=_AMBER, font=label_font)
        for c, sample_idx in enumerate(atypical_indices[cat]):
            x0 = 150 + c * (tile + pad)
            arr = np.asarray(train_images[sample_idx], dtype=np.uint8)
            cls = int(train_labels[sample_idx])
            ch = str(class_records[cls]["character"])
            timg = Image.fromarray(arr, mode="L").resize((tile, tile), Image.Resampling.NEAREST)
            adraw.rectangle(
                [x0 - 1, y0 - 1, x0 + tile, y0 + tile], fill=_PLATE, outline=_RULE_STRONG
            )
            aimg.paste(timg.convert("RGB"), (x0, y0))
            metric = (
                f"px={int(active_pixels[sample_idx])}"
                if cat in ("sparsest", "densest")
                else f"w/h={float(aspect[sample_idx]):.2f}"
            )
            adraw.text((x0 + 2, y0 + tile + 4), f"{ch} ({metric})", fill=_FG, font=small_font)

    atypical_path = output_dir / "atypical_samples.png"
    aimg.save(atypical_path)

    # 2. Ambiguous characters gallery (6 samples per confusable glyph)
    char_to_idx = {str(r["character"]): int(r["class_index"]) for r in class_records}
    ambig_chars = ["0", "O", "o", "1", "I", "l", "5", "S", "s", "2", "Z", "z", "C", "c", "P", "p"]
    k = 6
    gw = 100 + k * (tile // 3 * 2 + 8) + pad
    small_tile = tile // 3 * 2  # 56px
    gh = 68 + len(ambig_chars) * (small_tile + 10) + pad
    gimg = Image.new("RGB", (gw, gh), _BG)
    gdraw = ImageDraw.Draw(gimg)
    gdraw.text(
        (pad, 14),
        "Visually Ambiguous Characters — Intra-Class Variation",
        fill=_FG,
        font=title_font,
    )
    gdraw.text(
        (pad, 38),
        "First 6 official train instances per confusable glyph (oriented upright)",
        fill=_MUTED,
        font=small_font,
    )

    for r, ch in enumerate(ambig_chars):
        cls = char_to_idx[ch]
        grp = str(class_records[cls]["group"])
        y0 = 68 + r * (small_tile + 10)
        gdraw.text(
            (pad, y0 + small_tile // 2 - 6),
            f"{ch} [{grp[0].upper()}]",
            fill=_group_color(grp),
            font=label_font,
        )
        matches = np.flatnonzero(train_labels == cls)[:k]
        for c, idx in enumerate(matches):
            x0 = 90 + c * (small_tile + 8)
            arr = np.asarray(train_images[int(idx)], dtype=np.uint8)
            timg = Image.fromarray(arr, mode="L").resize(
                (small_tile, small_tile), Image.Resampling.NEAREST
            )
            gdraw.rectangle(
                [x0 - 1, y0 - 1, x0 + small_tile, y0 + small_tile],
                fill=_PLATE,
                outline=_RULE,
            )
            gimg.paste(timg.convert("RGB"), (x0, y0))

    ambig_path = output_dir / "ambiguous_pairs_gallery.png"
    gimg.save(ambig_path)
    return atypical_path, ambig_path


def _render_mean_templates(
    templates: np.ndarray,
    class_records: list[dict[str, object]],
    output_path: Path,
) -> Path:
    scale = 3
    tile = 28 * scale
    pad = 10
    cols = 13
    rows = math.ceil(len(class_records) / cols)
    width = pad + cols * (tile + pad)
    height = 68 + rows * (tile + 24) + pad

    img = Image.new("RGB", (width, height), _BG)
    draw = ImageDraw.Draw(img)
    title_font = _load_font(16)
    small_font = _load_font(10)

    draw.text(
        (pad, 14),
        "Mean Glyph Templates — All 62 Classes (Official Train)",
        fill=_FG,
        font=title_font,
    )
    draw.text(
        (pad, 38),
        "Pixel-wise mean intensity across train samples per class (centering & stroke overlap)",
        fill=_MUTED,
        font=small_font,
    )

    for i, rec in enumerate(class_records):
        r = i // cols
        c = i % cols
        x0 = pad + c * (tile + pad)
        y0 = 68 + r * (tile + 24)
        tmpl = templates[i]
        t_max = float(tmpl.max())
        norm = (tmpl / t_max * 255.0) if t_max > 0 else tmpl
        arr = np.clip(np.rint(norm), 0, 255).astype(np.uint8)
        timg = Image.fromarray(arr, mode="L").resize((tile, tile), Image.Resampling.NEAREST)
        draw.rectangle([x0 - 1, y0 - 1, x0 + tile, y0 + tile], fill=_PLATE, outline=_RULE)
        img.paste(timg.convert("RGB"), (x0, y0))
        draw.text(
            (x0 + 2, y0 + tile + 3), f"{i:02d}:{rec['character']}", fill=_SECONDARY, font=small_font
        )

    img.save(output_path)
    return output_path


def run_data_exploration(
    train_images: np.ndarray,
    train_labels: np.ndarray,
    test_images: np.ndarray,
    test_labels: np.ndarray,
    mapping_path: Path,
    output_dir: Path,
    *,
    chunk_size: int = 8192,
) -> dict[str, object]:
    """Compute real EMNIST ByClass exploration statistics and save diagnostic PNG charts."""
    tracemalloc.start()
    index_to_cp = parse_mapping_file(mapping_path)
    num_classes = len(index_to_cp)
    if num_classes != 62:
        raise DatasetValidationError(f"Expected 62 classes in mapping, found {num_classes}.")

    class_records: list[dict[str, object]] = []
    for idx in range(num_classes):
        ch = chr(index_to_cp[idx])
        grp = "digit" if ch.isdigit() else ("uppercase" if ch.isupper() else "lowercase")
        class_records.append({"class_index": idx, "character": ch, "group": grp})

    logger.info("Exploring oriented train split (%d images)...", train_images.shape[0])
    train_stats = _compute_split_exploration(
        train_images,
        train_labels,
        num_classes=num_classes,
        chunk_size=chunk_size,
        collect_templates=True,
    )
    arrays = train_stats.pop("_arrays")  # type: ignore[assignment]

    logger.info("Exploring oriented test split (%d images)...", test_images.shape[0])
    test_stats = _compute_split_exploration(
        test_images,
        test_labels,
        num_classes=num_classes,
        chunk_size=chunk_size,
        collect_templates=False,
    )

    train_counts = np.bincount(np.asarray(train_labels, dtype=np.int64), minlength=num_classes)
    test_counts = np.bincount(np.asarray(test_labels, dtype=np.int64), minlength=num_classes)

    # Stroke & bounding-box breakdown per group (digit / uppercase / lowercase)
    group_stats: dict[str, dict[str, float]] = {}
    group_of_class = np.array([str(r["group"]) for r in class_records])
    label_groups = group_of_class[np.asarray(train_labels, dtype=np.int64)]
    for grp in ("digit", "uppercase", "lowercase"):
        sel = label_groups == grp
        group_stats[grp] = {
            "mean_active_pixels": round(float(arrays["active_pixels"][sel].mean()), 2),  # type: ignore[index]
            "std_active_pixels": round(float(arrays["active_pixels"][sel].std()), 2),  # type: ignore[index]
            "mean_bbox_height": round(float(arrays["bbox_h"][sel].mean()), 2),  # type: ignore[index]
            "mean_bbox_width": round(float(arrays["bbox_w"][sel].mean()), 2),  # type: ignore[index]
            "mean_aspect_w_over_h": round(float(arrays["aspect"][sel].mean()), 3),  # type: ignore[index]
        }

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    logger.info("Rendering exploration diagnostic charts into %s...", out)

    p_dist = _render_class_distribution(
        class_records, train_counts, test_counts, out / "class_distribution.png"
    )
    p_share = _render_train_test_share(
        class_records, train_counts, test_counts, out / "train_test_distribution.png"
    )
    p_hist = _render_pixel_histogram(
        train_stats["histogram_256"],  # type: ignore[arg-type]
        test_stats["histogram_256"],  # type: ignore[arg-type]
        train_stats["pixel_fractions"],  # type: ignore[arg-type]
        out / "pixel_intensity_distribution.png",
    )
    p_atypical, p_ambig = _render_atypical_and_ambiguous(
        train_images,
        np.asarray(train_labels, dtype=np.int64),
        class_records,
        arrays["atypical_indices"],  # type: ignore[index]
        arrays["active_pixels"],  # type: ignore[index]
        arrays["aspect"],  # type: ignore[index]
        out,
    )
    p_tmpl = _render_mean_templates(
        arrays["templates"],  # type: ignore[index]
        class_records,
        out / "mean_glyph_templates.png",
    )

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Record sample-level summary without dumping 256-bin raw arrays into headline JSON.
    train_summary = {k: v for k, v in train_stats.items() if k != "histogram_256"}
    test_summary = {k: v for k, v in test_stats.items() if k != "histogram_256"}

    return {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "train": train_summary,
        "test": test_summary,
        "group_stroke_stats_train": group_stats,
        "peak_python_heap_mb": round(peak_bytes / (1024 * 1024), 2),
        "charts": {
            "class_distribution": str(p_dist),
            "train_test_distribution": str(p_share),
            "pixel_intensity_distribution": str(p_hist),
            "atypical_samples": str(p_atypical),
            "ambiguous_pairs_gallery": str(p_ambig),
            "mean_glyph_templates": str(p_tmpl),
        },
    }


def write_exploration_summary(path: Path, summary: dict[str, object]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return target
