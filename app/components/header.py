"""Editorial graphite masthead header for InkVision."""

from __future__ import annotations

import html

from app.config import APP_SUBTITLE, APP_TITLE, DATASET_INFO
from app.service import ModelStatus
from app.theme import render_html


def render_header(status: ModelStatus, *, test_accuracy: float, test_macro_f1: float) -> None:
    """Render the InkVision identity bar, model status, and compact dataset strip."""
    if status.ready:
        dot_cls = "iv-dot-ok"
        badge_text = f"Model Ready · {status.model_name} v{status.model_version}"
        cal_text = (
            f"Calibrated (T={status.temperature:.3f})" if status.calibrated else "Uncalibrated"
        )
        model_detail = f"{status.run_id or status.model_name} ({status.size_label})"
    else:
        dot_cls = "iv-dot-err"
        badge_text = "Model Unavailable"
        cal_text = "Artifact missing"
        model_detail = "See Model Information / Deployment"

    safe_title = html.escape(APP_TITLE)
    safe_subtitle = html.escape(APP_SUBTITLE)
    safe_badge = html.escape(badge_text)
    safe_model = html.escape(model_detail)
    safe_cal = html.escape(cal_text)
    safe_ds = html.escape(DATASET_INFO["name"])

    markup = f"""
    <header class="iv-masthead" role="banner">
      <div class="iv-masthead-top">
        <div class="iv-wordmark-group">
          <h1 class="iv-wordmark">{safe_title}</h1>
          <p class="iv-subtitle">{safe_subtitle}</p>
        </div>
        <div class="iv-status-badge" role="status" aria-live="polite">
          <span class="iv-dot {dot_cls}" aria-hidden="true"></span>
          <span>{safe_badge}</span>
        </div>
      </div>
      <div class="iv-masthead-meta">
        <span>Active Model: <strong>{safe_model}</strong></span>
        <span>Dataset: <strong>{safe_ds} · {DATASET_INFO["num_classes"]} classes</strong></span>
        <span>
          Official Test:
          <strong>{test_accuracy * 100:.2f}% Acc · {test_macro_f1:.4f} Macro F1</strong>
        </span>
        <span>Calibration: <strong>{safe_cal}</strong></span>
      </div>
    </header>
    """
    render_html(markup)
