"""Compact Pillow diagnostic charts for classical ML evaluation and error analysis."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# InkVision Design System tokens (matching docs/DESIGN_SYSTEM.md and exploration.py)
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
_ERR = (224, 122, 116)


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


def _blend(
    c0: tuple[int, int, int],
    c1: tuple[int, int, int],
    t: float,
) -> tuple[int, int, int]:
    clamped = max(0.0, min(1.0, t))
    return (
        round(c0[0] + (c1[0] - c0[0]) * clamped),
        round(c0[1] + (c1[1] - c0[1]) * clamped),
        round(c0[2] + (c1[2] - c0[2]) * clamped),
    )


def render_model_comparison_chart(
    run_summaries: list[dict[str, object]],
    output_path: Path,
) -> Path:
    """Render horizontal grouped bar chart comparing validation Accuracy, Macro F1, Weighted F1."""
    row_h = 62
    header_h = 92
    footer_h = 56
    width = 1120
    height = header_h + max(1, len(run_summaries)) * row_h + footer_h
    left = 290
    right = 90
    bar_area = width - left - right

    img = Image.new("RGB", (width, height), _BG)
    draw = ImageDraw.Draw(img)
    f_title = _load_font(22)
    f_sub = _load_font(13)
    f_lbl = _load_font(13)
    f_num = _load_font(12)

    draw.text((28, 22), "Classical ML Baselines — Validation Comparison", fill=_FG, font=f_title)
    draw.text(
        (28, 52),
        "EMNIST ByClass stratified validation split (official test partition untouched)",
        fill=_MUTED,
        font=f_sub,
    )

    # Legend
    legend_items = [("Accuracy", _AMBER), ("Macro F1", _INFO), ("Weighted F1", _OK)]
    lx = width - 380
    for label, color in legend_items:
        draw.rectangle((lx, 30, lx + 14, 44), fill=color)
        draw.text((lx + 20, 29), label, fill=_SECONDARY, font=f_num)
        lx += 120

    # Grid lines
    for tick in (0.0, 0.25, 0.50, 0.75, 1.0):
        gx = int(left + tick * bar_area)
        draw.line((gx, header_h - 8, gx, height - footer_h + 6), fill=_RULE, width=1)
        draw.text((gx - 16, height - footer_h + 14), f"{tick:.2f}", fill=_MUTED, font=f_num)

    for idx, row in enumerate(run_summaries):
        y0 = header_h + idx * row_h
        is_best = bool(row.get("selected_best", False))
        if is_best:
            draw.rectangle((16, y0 + 2, width - 16, y0 + row_h - 4), fill=_PLATE, outline=_AMBER)
        else:
            draw.line((20, y0 + row_h - 2, width - 20, y0 + row_h - 2), fill=_RULE, width=1)

        run_label = str(row["run_id"])
        if is_best:
            run_label = f"* {run_label}"
        draw.text((28, y0 + 12), run_label, fill=_FG if is_best else _SECONDARY, font=f_lbl)
        n_fit = int(row.get("train_samples_fitted", 0))
        dur = float(row.get("train_duration_seconds", 0.0))
        draw.text((28, y0 + 32), f"n={n_fit:,} | {dur:.1f}s", fill=_MUTED, font=f_num)

        metrics_vals = [
            (float(row["val_accuracy"]), _AMBER, 8),
            (float(row["val_macro_f1"]), _INFO, 24),
            (float(row["val_weighted_f1"]), _OK, 40),
        ]
        for val, color, dy in metrics_vals:
            bw = max(1, round(max(0.0, min(1.0, val)) * bar_area))
            draw.rectangle((left, y0 + dy, left + bw, y0 + dy + 11), fill=color)
            tx = min(width - 68, left + bw + 6)
            draw.text((tx, y0 + dy - 1), f"{val:.4f}", fill=_SECONDARY, font=f_num)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    return out


def render_confusion_matrix_heatmap(
    confusion_matrix: np.ndarray,
    class_records: list[dict[str, object]],
    title: str,
    output_path: Path,
) -> Path:
    """Render 62x62 row-normalized confusion matrix using a log-compressed amber ramp."""
    cm = np.asarray(confusion_matrix, dtype=np.float64)
    n = cm.shape[0]
    row_sums = np.maximum(1.0, cm.sum(axis=1, keepdims=True))
    norm = cm / row_sums

    cell = 11
    grid = n * cell
    left = 72
    top = 86
    width = max(760, left + grid + 110)
    height = max(420, top + grid + 64)

    img = Image.new("RGB", (width, height), _BG)
    draw = ImageDraw.Draw(img)
    f_title = _load_font(20)
    f_sub = _load_font(12)
    f_tick = _load_font(9)

    draw.text((24, 20), title, fill=_FG, font=f_title)
    draw.text(
        (24, 48),
        "Row-normalized (true class on Y, predicted on X) · log1p intensity highlights confusions",
        fill=_MUTED,
        font=f_sub,
    )

    scale = math.log1p(1.0 * 40.0)
    for r in range(n):
        for c in range(n):
            v = float(norm[r, c])
            if v <= 0.0:
                color = _SURFACE
            else:
                t = math.log1p(v * 40.0) / scale
                if r == c:
                    color = _blend(_SURFACE, _OK, t)
                else:
                    color = _blend(_PLATE, _AMBER if v < 0.2 else _ERR, min(1.0, t * 1.15))
            x0 = left + c * cell
            y0 = top + r * cell
            draw.rectangle((x0, y0, x0 + cell - 1, y0 + cell - 1), fill=color)

    # Group boundaries (10 digits, 26 uppercase, 26 lowercase)
    for boundary in (10, 36):
        if boundary < n:
            bx = left + boundary * cell
            by = top + boundary * cell
            draw.line((bx, top, bx, top + grid), fill=_RULE_STRONG, width=2)
            draw.line((left, by, left + grid, by), fill=_RULE_STRONG, width=2)

    draw.rectangle((left - 1, top - 1, left + grid, top + grid), outline=_RULE_STRONG, width=1)

    for rec in class_records:
        idx = int(rec["class_index"])
        char = str(rec["character"])
        px = left + idx * cell + 2
        py = top + idx * cell + 1
        draw.text((px, top + grid + 5), char, fill=_SECONDARY, font=f_tick)
        draw.text((left - 14, py), char, fill=_SECONDARY, font=f_tick)

    # Group labels
    draw.text((left + 20, top + grid + 26), "DIGITS (0-9)", fill=_AMBER, font=f_sub)
    draw.text((left + 190, top + grid + 26), "UPPERCASE (A-Z)", fill=_INFO, font=f_sub)
    draw.text((left + 490, top + grid + 26), "LOWERCASE (a-z)", fill=_OK, font=f_sub)

    # Compact ramp legend
    lx = left + grid + 18
    draw.text((lx, top), "Error", fill=_SECONDARY, font=f_sub)
    for step in range(120):
        t = 1.0 - step / 119.0
        col = _blend(_PLATE, _AMBER if t < 0.6 else _ERR, t)
        draw.line((lx, top + 22 + step, lx + 18, top + 22 + step), fill=col)
    draw.text((lx + 24, top + 20), "high", fill=_MUTED, font=f_tick)
    draw.text((lx + 24, top + 132), "low", fill=_MUTED, font=f_tick)

    draw.text((lx, top + 172), "Diag", fill=_SECONDARY, font=f_sub)
    for step in range(120):
        t = 1.0 - step / 119.0
        col = _blend(_SURFACE, _OK, t)
        draw.line((lx, top + 194 + step, lx + 18, top + 194 + step), fill=col)
    draw.text((lx + 24, top + 192), "1.0", fill=_MUTED, font=f_tick)
    draw.text((lx + 24, top + 304), "0.0", fill=_MUTED, font=f_tick)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    return out


def render_group_and_error_chart(
    run_summaries: list[dict[str, object]],
    best_metrics: dict[str, Any],
    best_run_id: str,
    output_path: Path,
) -> Path:
    """Two-panel chart: per-group accuracy across models and best-model error taxonomy."""
    width = 1160
    height = max(460, 120 + len(run_summaries) * 52)
    img = Image.new("RGB", (width, height), _BG)
    draw = ImageDraw.Draw(img)
    f_title = _load_font(20)
    f_sub = _load_font(12)
    f_lbl = _load_font(12)

    draw.text((24, 20), "Per-Group Accuracy & Systematic Error Breakdown", fill=_FG, font=f_title)
    draw.text(
        (24, 48),
        f"Left: validation accuracy by character group | Right: {best_run_id} error taxonomy",
        fill=_MUTED,
        font=f_sub,
    )

    # Left panel: per-group accuracy
    lp_left = 225
    lp_w = 360
    lp_top = 98
    row_h = 48

    for lbl, col, ox in (("Digits", _AMBER, 0), ("Upper", _INFO, 85), ("Lower", _OK, 170)):
        draw.rectangle((lp_left + ox, 76, lp_left + ox + 10, 86), fill=col)
        draw.text((lp_left + ox + 15, 74), lbl, fill=_SECONDARY, font=f_lbl)

    for idx, row in enumerate(run_summaries):
        y = lp_top + idx * row_h
        name = str(row["run_id"])
        if len(name) > 25:
            name = name[:24] + "…"
        draw.text((24, y + 12), name, fill=_SECONDARY, font=f_lbl)
        vals = [
            (float(row["digit_accuracy"]), _AMBER, 4),
            (float(row["uppercase_accuracy"]), _INFO, 17),
            (float(row["lowercase_accuracy"]), _OK, 30),
        ]
        for val, col, dy in vals:
            bw = max(1, round(val * lp_w))
            draw.rectangle((lp_left, y + dy, lp_left + bw, y + dy + 9), fill=col)
            draw.text((lp_left + bw + 6, y + dy - 2), f"{val:.3f}", fill=_MUTED, font=f_lbl)

    # Divider
    draw.line((658, 76, 658, height - 30), fill=_RULE, width=1)

    # Right panel: error taxonomy of best model
    eb = best_metrics["error_breakdown"]
    total_err = int(eb["total_errors"])
    rx = 690
    rw = 410
    draw.text((rx, 74), f"Best Model Errors (n = {total_err:,})", fill=_FG, font=f_sub)

    categories = [
        ("Exact case pair (e.g. C/c, O/o)", eb["exact_case_pair_confusions"], _AMBER),
        ("Ambiguous digit-letter (0/O, 1/l)", eb["ambiguous_digit_letter_confusions"], _INFO),
        ("Same-group other errors", eb["same_group_other_confusions"], _OK),
        ("Other cross-group errors", eb["other_cross_group_confusions"], _ERR),
    ]
    cy = 114
    for label, entry, col in categories:
        count = int(entry["count"])
        share = float(entry["share_of_errors"])
        draw.text((rx, cy), label, fill=_SECONDARY, font=f_lbl)
        draw.rectangle((rx, cy + 20, rx + rw, cy + 40), fill=_SURFACE, outline=_RULE)
        bw = max(1, round(share * rw)) if count > 0 else 0
        if bw > 0:
            draw.rectangle((rx, cy + 20, rx + bw, cy + 40), fill=col)
        draw.text((rx + 8, cy + 46), f"{count:,} ({share * 100:.2f}%)", fill=_MUTED, font=f_lbl)
        cy += 78

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    return out


def render_weakest_and_confused_chart(
    best_metrics: dict[str, Any],
    best_run_id: str,
    output_path: Path,
) -> Path:
    """Two-panel chart: 15 weakest classes by F1 and top 15 confused character pairs."""
    weakest = list(best_metrics["weakest_classes"])[:15]
    pairs = list(best_metrics["top_confused_pairs"])[:15]

    rows = max(len(weakest), len(pairs), 1)
    width = 1160
    height = 128 + rows * 32
    img = Image.new("RGB", (width, height), _BG)
    draw = ImageDraw.Draw(img)
    f_title = _load_font(20)
    f_sub = _load_font(12)
    f_lbl = _load_font(12)

    draw.text((24, 20), f"Error Analysis — {best_run_id}", fill=_FG, font=f_title)
    draw.text(
        (24, 48),
        "Left: 15 weakest classes by validation F1 | Right: top 15 confused (true -> pred) pairs",
        fill=_MUTED,
        font=f_sub,
    )

    # Left panel
    draw.text((24, 80), "Weakest Classes (F1)", fill=_FG, font=f_sub)
    lx = 125
    lw = 350
    for idx, cls_info in enumerate(weakest):
        y = 108 + idx * 32
        char = str(cls_info["character"])
        grp = str(cls_info["group"])
        f1 = float(cls_info["f1"])
        sup = int(cls_info["support"])
        draw.text((24, y + 3), f"'{char}' ({grp[:3]})", fill=_SECONDARY, font=f_lbl)
        draw.rectangle((lx, y + 4, lx + lw, y + 20), fill=_SURFACE)
        bw = max(1, round(f1 * lw)) if f1 > 0 else 0
        if bw > 0:
            draw.rectangle((lx, y + 4, lx + bw, y + 20), fill=_group_color(grp))
        draw.text((lx + lw + 8, y + 3), f"{f1:.3f} (n={sup})", fill=_MUTED, font=f_lbl)

    draw.line((598, 78, 598, height - 24), fill=_RULE, width=1)

    # Right panel
    draw.text((624, 80), "Most Confused Pairs (count)", fill=_FG, font=f_sub)
    rx = 755
    rw = 270
    max_cnt = max((int(p["count"]) for p in pairs), default=1)
    for idx, pair in enumerate(pairs):
        y = 108 + idx * 32
        t_ch = str(pair["true_char"])
        p_ch = str(pair["pred_char"])
        cnt = int(pair["count"])
        rate = float(pair["rate_of_true_class"]) * 100.0
        col = (
            _AMBER
            if pair["is_case_pair"]
            else (_INFO if pair["is_ambiguous_digit_letter"] else _ERR)
        )
        draw.text((624, y + 3), f"'{t_ch}' -> '{p_ch}'", fill=_SECONDARY, font=f_lbl)
        draw.rectangle((rx, y + 4, rx + rw, y + 20), fill=_SURFACE)
        bw = max(1, round((cnt / max_cnt) * rw)) if cnt > 0 else 0
        if bw > 0:
            draw.rectangle((rx, y + 4, rx + bw, y + 20), fill=col)
        draw.text((rx + rw + 8, y + 3), f"{cnt:,} ({rate:.1f}%)", fill=_MUTED, font=f_lbl)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    return out
