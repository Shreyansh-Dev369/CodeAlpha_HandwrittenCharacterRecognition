"""Darkroom Pillow charts for official test evaluation, calibration, and error inspection."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from inkvision.models.classical.visualization import (
    _AMBER,
    _BG,
    _ERR,
    _FG,
    _INFO,
    _MUTED,
    _OK,
    _PLATE,
    _RULE,
    _RULE_STRONG,
    _SECONDARY,
    _SURFACE,
    _blend,
    _group_color,
    _load_font,
)


def render_raw_confusion_matrix_heatmap(
    confusion_matrix: np.ndarray,
    class_records: list[dict[str, object]],
    title: str,
    output_path: Path,
) -> Path:
    """Render 62x62 raw-count confusion matrix with log1p intensity scaling."""
    cm = np.asarray(confusion_matrix, dtype=np.float64)
    n = cm.shape[0]
    max_val = max(1.0, float(cm.max()))
    denom = math.log1p(max_val)

    cell = 11
    grid = n * cell
    left = 72
    top = 86
    width = max(780, left + grid + 116)
    height = max(440, top + grid + 64)

    img = Image.new("RGB", (width, height), _BG)
    draw = ImageDraw.Draw(img)
    f_title = _load_font(20)
    f_sub = _load_font(12)
    f_tick = _load_font(9)

    draw.text((24, 20), title, fill=_FG, font=f_title)
    draw.text(
        (24, 48),
        f"Raw test sample counts (log1p scale, max cell = {int(max_val):,}) · True Y vs Pred X",
        fill=_MUTED,
        font=f_sub,
    )

    for r in range(n):
        for c in range(n):
            v = float(cm[r, c])
            if v <= 0.0:
                color = _SURFACE
            else:
                t = math.log1p(v) / denom
                color = _blend(_SURFACE, _OK, t) if r == c else _blend(_PLATE, _AMBER, t)
                if r != c and v >= 200:
                    color = _blend(_AMBER, _ERR, min(1.0, (v - 200) / max(1.0, max_val * 0.25)))
            x0 = left + c * cell
            y0 = top + r * cell
            draw.rectangle((x0, y0, x0 + cell - 1, y0 + cell - 1), fill=color)

    for boundary in (10, 36):
        if boundary < n:
            bx = left + boundary * cell
            by = top + boundary * cell
            draw.line((bx, top, bx, top + grid), fill=_RULE_STRONG, width=2)
            draw.line((left, by, left + grid, by), fill=_RULE_STRONG, width=2)
    draw.rectangle((left - 1, top - 1, left + grid, top + grid), outline=_RULE_STRONG, width=1)

    for rec in class_records:
        idx = int(rec["class_index"])
        ch = str(rec["character"])
        draw.text((left + idx * cell + 2, top + grid + 5), ch, fill=_SECONDARY, font=f_tick)
        draw.text((left - 14, top + idx * cell + 1), ch, fill=_SECONDARY, font=f_tick)

    draw.text((left + 20, top + grid + 26), "DIGITS (0-9)", fill=_AMBER, font=f_sub)
    draw.text((left + 190, top + grid + 26), "UPPERCASE (A-Z)", fill=_INFO, font=f_sub)
    draw.text((left + 490, top + grid + 26), "LOWERCASE (a-z)", fill=_OK, font=f_sub)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    return out


def render_per_class_f1_chart(
    per_class: list[dict[str, object]],
    title: str,
    output_path: Path,
) -> Path:
    """Render vertical bar chart of official test F1 across all 62 classes grouped cleanly."""
    n = len(per_class)
    bar_w = 14
    gap = 4
    left = 68
    right = 32
    top = 92
    bottom = 92
    chart_h = 360
    width = max(900, left + n * (bar_w + gap) + right)
    height = top + chart_h + bottom

    img = Image.new("RGB", (width, height), _BG)
    draw = ImageDraw.Draw(img)
    f_title = _load_font(20)
    f_sub = _load_font(12)
    f_tick = _load_font(10)

    draw.text((24, 20), title, fill=_FG, font=f_title)
    draw.text(
        (24, 48),
        "Per-class official test F1-score (amber = digits, blue = uppercase, green = lowercase)",
        fill=_MUTED,
        font=f_sub,
    )

    mean_f1 = float(np.mean([float(r["f1"]) for r in per_class])) if per_class else 0.0
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        gy = round(top + chart_h - tick * chart_h)
        draw.line((left, gy, width - right, gy), fill=_RULE, width=1)
        draw.text((22, gy - 6), f"{tick:.2f}", fill=_MUTED, font=f_tick)

    for idx, rec in enumerate(per_class):
        f1 = float(rec["f1"])
        ch = str(rec["character"])
        grp = str(rec["group"])
        x0 = left + idx * (bar_w + gap)
        bh = max(1, round(f1 * chart_h)) if f1 > 0 else 0
        if bh > 0:
            draw.rectangle(
                (x0, top + chart_h - bh, x0 + bar_w, top + chart_h), fill=_group_color(grp)
            )
        else:
            draw.rectangle((x0, top + chart_h - 2, x0 + bar_w, top + chart_h), fill=_ERR)
        draw.text((x0 + 3, top + chart_h + 6), ch, fill=_SECONDARY, font=f_tick)

    mean_y = round(top + chart_h - mean_f1 * chart_h)
    draw.line((left, mean_y, width - right, mean_y), fill=_ERR, width=1)
    label_text = f"Macro F1 = {mean_f1:.3f}"
    draw.rectangle(
        (width - right - 122, mean_y - 22, width - right, mean_y - 4),
        fill=_BG,
        outline=_ERR,
    )
    draw.text((width - right - 115, mean_y - 19), label_text, fill=_ERR, font=f_tick)

    for boundary, label, col in (
        (10, "DIGITS", _AMBER),
        (36, "UPPERCASE", _INFO),
    ):
        if boundary < n:
            bx = left + boundary * (bar_w + gap) - gap // 2
            draw.line((bx, top, bx, top + chart_h + 24), fill=_RULE_STRONG, width=1)
        if label == "DIGITS":
            draw.text((left + 44, top + chart_h + 36), label, fill=col, font=f_sub)
        else:
            draw.text((left + 320, top + chart_h + 36), label, fill=col, font=f_sub)
    draw.text((left + 800, top + chart_h + 36), "LOWERCASE", fill=_OK, font=f_sub)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    return out


def render_misclassified_gallery(
    samples: list[dict[str, object]],
    title: str,
    output_path: Path,
) -> Path:
    """Render a grid of representative real misclassified test glyphs."""
    cols = 6
    rows = max(1, math.ceil(len(samples) / cols))
    tile_w = 176
    tile_h = 166
    pad = 16
    header_h = 84
    width = pad + cols * (tile_w + pad)
    height = header_h + rows * (tile_h + pad) + 16

    img = Image.new("RGB", (width, height), _BG)
    draw = ImageDraw.Draw(img)
    f_title = _load_font(20)
    f_sub = _load_font(12)
    f_lbl = _load_font(12)
    f_meta = _load_font(11)

    draw.text((20, 20), title, fill=_FG, font=f_title)
    draw.text(
        (20, 48),
        "Real official test misclassifications covering the highest-count confused character pairs",
        fill=_MUTED,
        font=f_sub,
    )

    for idx, sample in enumerate(samples):
        r, c = divmod(idx, cols)
        x0 = pad + c * (tile_w + pad)
        y0 = header_h + r * (tile_h + pad)
        draw.rectangle((x0, y0, x0 + tile_w, y0 + tile_h), fill=_PLATE, outline=_RULE)

        glyph = Image.fromarray(sample["image"], mode="L").resize(
            (88, 88), resample=Image.Resampling.NEAREST
        )
        gx = x0 + (tile_w - 88) // 2
        gy = y0 + 14
        draw.rectangle((gx - 2, gy - 2, gx + 89, gy + 89), outline=_RULE_STRONG)
        img.paste(glyph.convert("RGB"), (gx, gy))

        t_ch, p_ch = str(sample["true_char"]), str(sample["pred_char"])
        conf = float(sample["confidence"]) * 100.0
        draw.text((x0 + 14, y0 + 112), f"True '{t_ch}' -> Pred '{p_ch}'", fill=_FG, font=f_lbl)
        draw.text(
            (x0 + 14, y0 + 134),
            f"conf {conf:.1f}%  #{int(sample['test_index'])}",
            fill=_MUTED,
            font=f_meta,
        )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    return out


def render_calibration_chart(
    raw_cal: dict[str, Any],
    temp_cal: dict[str, Any],
    raw_probs: np.ndarray,
    y_true: np.ndarray,
    temperature: float,
    output_path: Path,
) -> Path:
    """Two-panel chart: reliability diagram (raw vs temp-scaled) & confidence distribution."""
    width = 1160
    height = 520
    img = Image.new("RGB", (width, height), _BG)
    draw = ImageDraw.Draw(img)
    f_title = _load_font(20)
    f_sub = _load_font(12)
    f_lbl = _load_font(11)

    draw.text(
        (24, 20),
        "Confidence Calibration & Reliability (Official Test, T Fitted on Val Only)",
        fill=_FG,
        font=f_title,
    )
    draw.text(
        (24, 48),
        f"Raw ECE={raw_cal['ece']:.4f} (NLL={raw_cal['nll']:.4f})  |  "
        f"Temp-scaled (T={temperature:.3f}) ECE={temp_cal['ece']:.4f} (NLL={temp_cal['nll']:.4f})",
        fill=_MUTED,
        font=f_sub,
    )

    # Left panel: reliability diagram
    lx0, ly0, lx1, ly1 = 68, 100, 540, 456
    lw, lh = lx1 - lx0, ly1 - ly0
    draw.rectangle((lx0, ly0, lx1, ly1), fill=_SURFACE, outline=_RULE)
    draw.text((lx0, ly0 - 20), "Reliability Diagram", fill=_FG, font=f_sub)

    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        px = round(lx0 + tick * lw)
        py = round(ly1 - tick * lh)
        draw.line((px, ly0, px, ly1), fill=_RULE, width=1)
        draw.line((lx0, py, lx1, py), fill=_RULE, width=1)
        draw.text((px - 10, ly1 + 8), f"{tick:.2f}", fill=_MUTED, font=f_lbl)
        draw.text((lx0 - 38, py - 6), f"{tick:.2f}", fill=_MUTED, font=f_lbl)
    draw.line((lx0, ly1, lx1, ly0), fill=_RULE_STRONG, width=2)

    for _label, cal, col in (
        ("Raw softmax", raw_cal, _AMBER),
        (f"Temp-scaled T={temperature:.2f}", temp_cal, _OK),
    ):
        pts = []
        for b in cal["bins"]:
            if int(b["count"]) < 10:
                continue
            px = round(lx0 + float(b["avg_confidence"]) * lw)
            py = round(ly1 - float(b["accuracy"]) * lh)
            pts.append((px, py))
        if len(pts) >= 2:
            draw.line(pts, fill=col, width=2)
        for px, py in pts:
            draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill=col)

    draw.rectangle((lx0 + 16, ly0 + 16, lx0 + 28, ly0 + 28), fill=_AMBER)
    draw.text((lx0 + 34, ly0 + 15), "Raw softmax", fill=_SECONDARY, font=f_lbl)
    draw.rectangle((lx0 + 16, ly0 + 36, lx0 + 28, ly0 + 48), fill=_OK)
    draw.text(
        (lx0 + 34, ly0 + 35), f"Temp-scaled (T={temperature:.3f})", fill=_SECONDARY, font=f_lbl
    )
    draw.text((lx0 + lw // 2 - 50, ly1 + 28), "Mean Confidence", fill=_SECONDARY, font=f_lbl)

    # Right panel: confidence histogram (correct vs incorrect, raw softmax)
    rx0, ry0, rx1, ry1 = 626, 100, 1126, 456
    rw, rh = rx1 - rx0, ry1 - ry0
    draw.rectangle((rx0, ry0, rx1, ry1), fill=_SURFACE, outline=_RULE)
    draw.text(
        (rx0, ry0 - 20),
        "Confidence Distribution (Correct vs Incorrect, Raw Softmax)",
        fill=_FG,
        font=f_sub,
    )

    preds = np.argmax(raw_probs, axis=1)
    confs = raw_probs[np.arange(raw_probs.shape[0]), preds]
    correct = preds == y_true
    bins = np.linspace(0.0, 1.0, 21)
    hist_ok, _ = np.histogram(confs[correct], bins=bins)
    hist_err, _ = np.histogram(confs[~correct], bins=bins)
    max_h = max(1, int(max(hist_ok.max(), hist_err.max())))
    bw = rw / 20.0

    for i in range(20):
        x_left = round(rx0 + i * bw)
        x_mid = round(rx0 + (i + 0.5) * bw)
        x_right = round(rx0 + (i + 1) * bw) - 1
        h_ok = round((int(hist_ok[i]) / max_h) * (rh - 24))
        h_er = round((int(hist_err[i]) / max_h) * (rh - 24))
        if h_ok > 0:
            draw.rectangle((x_left + 1, ry1 - h_ok, x_mid, ry1), fill=_OK)
        if h_er > 0:
            draw.rectangle((x_mid, ry1 - h_er, x_right, ry1), fill=_ERR)

    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        px = round(rx0 + tick * rw)
        draw.text((px - 10, ry1 + 8), f"{tick:.2f}", fill=_MUTED, font=f_lbl)
    draw.rectangle((rx0 + 16, ry0 + 16, rx0 + 28, ry0 + 28), fill=_OK)
    draw.text(
        (rx0 + 34, ry0 + 15),
        f"Correct (mean={raw_cal['mean_confidence_correct']:.3f})",
        fill=_SECONDARY,
        font=f_lbl,
    )
    draw.rectangle((rx0 + 16, ry0 + 36, rx0 + 28, ry0 + 48), fill=_ERR)
    draw.text(
        (rx0 + 34, ry0 + 35),
        f"Incorrect (mean={raw_cal['mean_confidence_incorrect']:.3f})",
        fill=_SECONDARY,
        font=f_lbl,
    )
    draw.text((rx0 + rw // 2 - 42, ry1 + 28), "Top-1 Confidence", fill=_SECONDARY, font=f_lbl)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    return out
