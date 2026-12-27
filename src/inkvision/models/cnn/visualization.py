"""Darkroom Pillow charts for CNN training curves and CNN-vs-classical comparisons."""

from __future__ import annotations

from pathlib import Path
from typing import Any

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
    _SECONDARY,
    _SURFACE,
    _load_font,
)


def _draw_polyline_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    *,
    title: str,
    epochs: list[int],
    series: list[tuple[str, list[float], tuple[int, int, int]]],
    y_min: float | None = None,
    y_max: float | None = None,
    fmt: str = ".3f",
) -> None:
    x0, y0, x1, y1 = box
    f_sub = _load_font(13)
    f_tick = _load_font(11)

    draw.rectangle(box, fill=_SURFACE, outline=_RULE, width=1)
    draw.text((x0 + 14, y0 + 10), title, fill=_FG, font=f_sub)

    # Legend on top right of panel.
    lx = x1 - 14
    for label, _, col in reversed(series):
        tw = len(label) * 7 + 22
        lx -= tw
        draw.rectangle((lx, y0 + 12, lx + 12, y0 + 22), fill=col)
        draw.text((lx + 16, y0 + 10), label, fill=_SECONDARY, font=f_tick)
        lx -= 10

    pl, pt, pr, pb = x0 + 62, y0 + 42, x1 - 22, y1 - 30
    pw, ph = max(10, pr - pl), max(10, pb - pt)

    all_vals = [v for _, vals, _ in series for v in vals]
    lo = min(all_vals) if y_min is None else y_min
    hi = max(all_vals) if y_max is None else y_max
    if hi <= lo:
        hi = lo + 1.0
    pad = (hi - lo) * 0.08 if y_min is None or y_max is None else 0.0
    lo_p = lo - pad if y_min is None else y_min
    hi_p = hi + pad if y_max is None else y_max

    for step in range(5):
        frac = step / 4.0
        gy = round(pb - frac * ph)
        val = lo_p + frac * (hi_p - lo_p)
        draw.line((pl, gy, pr, gy), fill=_RULE, width=1)
        draw.text((x0 + 10, gy - 6), f"{val:{fmt}}", fill=_MUTED, font=f_tick)

    n = len(epochs)
    for i, ep in enumerate(epochs):
        gx = round(pl + (0.5 if n == 1 else i / (n - 1)) * pw)
        draw.text((gx - 4, pb + 8), str(ep), fill=_MUTED, font=f_tick)

    for _, vals, col in series:
        pts = []
        for i, val in enumerate(vals):
            px = round(pl + (0.5 if n == 1 else i / (n - 1)) * pw)
            t = max(0.0, min(1.0, (val - lo_p) / (hi_p - lo_p)))
            py = round(pb - t * ph)
            pts.append((px, py))
        if len(pts) >= 2:
            draw.line(pts, fill=col, width=2)
        for px, py in pts:
            draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill=col)


def render_training_curves_chart(
    history: list[dict[str, Any]],
    title: str,
    output_path: Path,
) -> Path:
    """Render Loss, Accuracy/Macro-F1, and Learning Rate curves across training epochs."""
    width = 1160
    height = 760
    img = Image.new("RGB", (width, height), _BG)
    draw = ImageDraw.Draw(img)
    f_title = _load_font(22)
    f_sub = _load_font(12)

    draw.text((28, 20), title, fill=_FG, font=f_title)
    draw.text(
        (28, 50),
        "Measured on isolated EMNIST ByClass train/validation split (official test untouched)",
        fill=_MUTED,
        font=f_sub,
    )

    epochs = [int(r["epoch"]) for r in history]
    tr_loss = [float(r["train_loss"]) for r in history]
    va_loss = [float(r["val_loss"]) for r in history]
    tr_acc = [float(r["train_accuracy"]) for r in history]
    va_acc = [float(r["val_accuracy"]) for r in history]
    va_f1 = [float(r["val_macro_f1"]) for r in history]
    lrs = [float(r["learning_rate"]) for r in history]

    _draw_polyline_panel(
        draw,
        (28, 86, 566, 404),
        title="Loss (Cross-Entropy)",
        epochs=epochs,
        series=[("Train Loss", tr_loss, _AMBER), ("Val Loss", va_loss, _ERR)],
        fmt=".3f",
    )
    _draw_polyline_panel(
        draw,
        (594, 86, 1132, 404),
        title="Accuracy & Macro F1",
        epochs=epochs,
        series=[
            ("Train Acc", tr_acc, _AMBER),
            ("Val Acc", va_acc, _OK),
            ("Val Macro F1", va_f1, _INFO),
        ],
        y_min=max(0.0, min(*tr_acc, *va_acc, *va_f1) - 0.05),
        y_max=min(1.0, max(*tr_acc, *va_acc, *va_f1) + 0.03),
        fmt=".3f",
    )
    _draw_polyline_panel(
        draw,
        (28, 428, 1132, 728),
        title="Learning Rate Schedule",
        epochs=epochs,
        series=[("LR", lrs, _INFO)],
        y_min=0.0,
        fmt=".5f",
    )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    return out


def render_cnn_vs_classical_chart(
    comparison_rows: list[dict[str, object]],
    output_path: Path,
    *,
    title: str = "CNN vs. Classical ML — Validation Comparison",
    subtitle: str = (
        "Identical 69,790-sample stratified validation split (official test partition untouched)"
    ),
) -> Path:
    """Compare CNN checkpoint(s) against Phase 4 classical ML baselines."""
    row_h = 64
    header_h = 92
    footer_h = 56
    width = 1140
    height = header_h + max(1, len(comparison_rows)) * row_h + footer_h
    left = 348
    right = 90
    bar_area = width - left - right

    img = Image.new("RGB", (width, height), _BG)
    draw = ImageDraw.Draw(img)
    f_title = _load_font(22)
    f_sub = _load_font(12)
    f_lbl = _load_font(13)
    f_num = _load_font(12)

    draw.text((28, 22), title, fill=_FG, font=f_title)
    draw.text((28, 52), subtitle, fill=_MUTED, font=f_sub)

    lx = width - 380
    for label, col in (("Accuracy", _AMBER), ("Macro F1", _INFO), ("Weighted F1", _OK)):
        draw.rectangle((lx, 30, lx + 14, 44), fill=col)
        draw.text((lx + 20, 29), label, fill=_SECONDARY, font=f_num)
        lx += 120

    for tick in (0.0, 0.25, 0.50, 0.75, 1.0):
        gx = round(left + tick * bar_area)
        draw.line((gx, header_h - 8, gx, height - footer_h + 6), fill=_RULE, width=1)
        draw.text((gx - 16, height - footer_h + 14), f"{tick:.2f}", fill=_MUTED, font=f_num)

    for idx, row in enumerate(comparison_rows):
        y0 = header_h + idx * row_h
        is_best = bool(row.get("selected_best", False))
        if is_best:
            draw.rectangle((16, y0 + 2, width - 16, y0 + row_h - 4), fill=_PLATE, outline=_AMBER)
        else:
            draw.line((20, y0 + row_h - 2, width - 20, y0 + row_h - 2), fill=_RULE, width=1)

        label = f"* {row['label']}" if is_best else str(row["label"])
        draw.text((28, y0 + 12), label, fill=_FG if is_best else _SECONDARY, font=f_lbl)
        draw.text((28, y0 + 34), str(row.get("subtitle", "")), fill=_MUTED, font=f_num)

        for val, col, dy in (
            (float(row["val_accuracy"]), _AMBER, 8),
            (float(row["val_macro_f1"]), _INFO, 24),
            (float(row["val_weighted_f1"]), _OK, 40),
        ):
            bw = max(1, round(max(0.0, min(1.0, val)) * bar_area))
            draw.rectangle((left, y0 + dy, left + bw, y0 + dy + 11), fill=col)
            draw.text(
                (min(width - 68, left + bw + 6), y0 + dy - 1),
                f"{val:.4f}",
                fill=_SECONDARY,
                font=f_num,
            )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    return out
