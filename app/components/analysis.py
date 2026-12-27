"""Image analysis strip displaying original input, 28x28 crop, and tensor representation."""

from __future__ import annotations

import base64
import html
from io import BytesIO

import streamlit as st
from PIL import Image

from app.config import format_bytes
from app.image_io import render_emnist_preview_image, render_tensor_heatmap_image
from app.service import RecognitionResponse
from app.theme import render_html


def _pil_to_png_data_uri(image: Image.Image) -> str:
    buffer = BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def render_analysis_panel(response: RecognitionResponse | None) -> None:
    """Render side-by-side input, preprocessed 28x28, and normalized tensor views."""
    render_html(
        """
        <div class="iv-section-header" style="margin-top: 1.5rem;">
          <h2 class="iv-section-title">Image Analysis</h2>
          <span class="iv-section-index">03 · Preprocessing v1.0.0</span>
        </div>
        """
    )

    if response is None:
        render_html(
            """
            <div class="iv-input-instructions" style="margin-top: 0;">
              After recognition, this strip displays your original input alongside the exact
              centered <strong>28&times;28</strong> frame and the normalized
              <code>(1, 1, 28, 28)</code> <code>float32</code> tensor passed to
              <code>InkVisionCNN</code>.
            </div>
            """
        )
        return

    analysis = response.analysis
    meta = response.input_meta
    orig_uri = _pil_to_png_data_uri(analysis.original_preview)
    emnist_uri = _pil_to_png_data_uri(
        render_emnist_preview_image(analysis.adapted_28_uint8, scale=8)
    )
    tensor_uri = _pil_to_png_data_uri(
        render_tensor_heatmap_image(analysis.tensor_nchw[0, 0], scale=8)
    )

    polarity_label = (
        "Inverted light paper → dark bg" if analysis.polarity_inverted else "Kept dark bg"
    )
    src_name = html.escape(str(meta.get("filename", "input")))
    src_dims = f"{int(meta.get('width', 0))}&times;{int(meta.get('height', 0))} px"
    src_mode = html.escape(str(meta.get("mode", "")))
    src_fmt = html.escape(str(meta.get("format", "")))
    src_size = format_bytes(int(meta.get("size_bytes", 0)))

    col1, col2, col3 = st.columns(3, gap="medium")

    with col1:
        render_html(
            f"""
            <div class="iv-analysis-card">
              <div class="iv-analysis-head">
                <span>Original Input</span>
                <span>{src_fmt}</span>
              </div>
              <div class="iv-analysis-frame">
                <img src="{orig_uri}" alt="Original input image preview" />
              </div>
              <div class="iv-analysis-caption">
                {src_name}<br/>
                {src_dims} · mode {src_mode} · {src_size}
              </div>
            </div>
            """
        )

    with col2:
        render_html(
            f"""
            <div class="iv-analysis-card">
              <div class="iv-analysis-head">
                <span>Preprocessed 28&times;28</span>
                <span>uint8</span>
              </div>
              <div class="iv-analysis-frame">
                <img
                  src="{emnist_uri}"
                  class="iv-pixelated"
                  alt="Centered 28 by 28 EMNIST-style grayscale preview"
                />
              </div>
              <div class="iv-analysis-caption">
                {html.escape(polarity_label)}<br/>
                Centered 20&times;20 box · {analysis.active_pixel_count}/784 active px
                ({analysis.active_fraction * 100:.1f}%)
              </div>
            </div>
            """
        )

    with col3:
        render_html(
            f"""
            <div class="iv-analysis-card">
              <div class="iv-analysis-head">
                <span>Model-Ready Tensor</span>
                <span>float32</span>
              </div>
              <div class="iv-analysis-frame">
                <img
                  src="{tensor_uri}"
                  class="iv-pixelated"
                  alt="Normalized model-ready tensor heatmap"
                />
              </div>
              <div class="iv-analysis-caption">
                Shape (1, 1, 28, 28) · {html.escape(analysis.normalization_mode)}<br/>
                Range [{analysis.tensor_min:.2f}, {analysis.tensor_max:.2f}] · nearest-neighbor view
              </div>
            </div>
            """
        )

    notes = meta.get("notes") or []
    if notes:
        items_html = " ".join(html.escape(str(n)) for n in notes)
        render_html(
            f"""
            <div class="iv-notice" role="status">
              <strong>Input Validation Notes</strong>
              {items_html}
            </div>
            """
        )
