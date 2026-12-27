"""Graphite specimen readout plate displaying Top-1 prediction and Top-5 ranking."""

from __future__ import annotations

import html

from app.service import RecognitionResponse
from app.theme import render_html


def render_prediction_panel(
    response: RecognitionResponse | None,
    *,
    error_message: str | None = None,
) -> None:
    """Render the prediction readout, Top-5 ranked comparison bars, and ambiguity cues."""
    render_html(
        """
        <div class="iv-section-header">
          <h2 class="iv-section-title">Prediction Readout</h2>
          <span class="iv-section-index">02 · Output</span>
        </div>
        """
    )

    if error_message:
        safe_err = html.escape(error_message)
        render_html(
            f"""
            <div class="iv-notice iv-notice-error" role="alert">
              <strong>Input / Recognition Error</strong>
              {safe_err}
            </div>
            """
        )

    if response is None:
        render_html(
            """
            <div class="iv-plate-empty">
              <div class="iv-plate-empty-glyph">Aa</div>
              <p class="iv-plate-empty-title">Awaiting a single character</p>
              <p class="iv-plate-empty-text">
                Draw a digit or letter on the left or upload a PNG/JPEG image, then select
                <strong>Recognize Character</strong> to inspect the top-5 ranked predictions
                and the preprocessed 28&times;28 input.
              </p>
            </div>
            """
        )
        return

    res = response.result
    safe_char = html.escape(res.predicted_character)
    safe_name = html.escape(res.predicted_readable_name.capitalize())
    safe_group = html.escape(res.predicted_group)
    cal_badge = "Calibrated Prob." if res.calibrated else "Raw Softmax"

    rank_rows_html: list[str] = []
    for row in response.top_k_rows:
        row_cls = "iv-rank-row iv-rank-row-top1" if row.is_top1 else "iv-rank-row"
        bar_cls = "iv-bar-fill iv-bar-fill-top1" if row.is_top1 else "iv-bar-fill"
        safe_row_char = html.escape(row.character)
        safe_row_name = html.escape(row.readable_name)
        width = max(row.bar_width_pct, 0.5) if row.confidence > 0 else 0.0
        rank_rows_html.append(
            f"""
            <div class="{row_cls}" aria-label="{row.rank_tag}: {safe_row_name}, {row.pct_label}">
              <div class="iv-rank-glyph">{safe_row_char}</div>
              <div class="iv-rank-mid">
                <div class="iv-rank-label">
                  <span>{safe_row_name}</span>
                  <span class="iv-rank-idx">#{row.class_index:02d}</span>
                </div>
                <div class="iv-bar-track" role="presentation">
                  <div class="{bar_cls}" style="width:{width:.2f}%;"></div>
                </div>
              </div>
              <div class="iv-rank-pct">{row.pct_label}</div>
            </div>
            """
        )

    safe_note = html.escape(response.confidence_note)

    render_html(
        f"""
        <div class="iv-plate" role="region" aria-label="Recognition result">
          <div class="iv-plate-top">
            <span>Specimen · Class {res.predicted_class:02d} / 61</span>
            <span>CPU {res.latency_ms:.2f} ms</span>
          </div>
          <div class="iv-hero-result">
            <div class="iv-glyph-box" aria-hidden="true">{safe_char}</div>
            <div class="iv-hero-meta">
              <div class="iv-group-tag">{safe_group}</div>
              <div class="iv-readable-name">{safe_name}</div>
              <div class="iv-confidence-line">
                <strong>{res.confidence * 100:.1f}%</strong> · {html.escape(cal_badge)}
              </div>
            </div>
          </div>
          <div class="iv-topk-header">
            <span>Top-5 Ranked Candidates</span>
            <span>Class Index / Prob.</span>
          </div>
          {"".join(rank_rows_html)}
          <div class="iv-caveat-inline">{safe_note}</div>
        </div>
        """
    )

    if response.ambiguity_notice is not None:
        notice = response.ambiguity_notice
        notice_cls = "iv-notice iv-notice-warning" if notice.level == "warning" else "iv-notice"
        render_html(
            f"""
            <div class="{notice_cls}" role="note">
              <strong>{html.escape(notice.title)}</strong>
              {html.escape(notice.detail)}
            </div>
            """
        )
