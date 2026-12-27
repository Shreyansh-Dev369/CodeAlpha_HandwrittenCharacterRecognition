"""Secondary documentation views: How It Works, Model Info, Dataset, and Limitations."""

from __future__ import annotations

import html

import streamlit as st

from app.config import DATASET_INFO, EvaluationSnapshot, format_bytes
from app.service import ModelStatus
from app.theme import render_html


def _render_how_it_works() -> None:
    render_html(
        """
        <div class="iv-step-grid">
          <div class="iv-step-cell">
            <div class="iv-step-num">STAGE 01 · PREPROCESSING</div>
            <h3 class="iv-step-title">Shared 28&times;28 Normalization</h3>
            <p class="iv-step-desc">
              Drawings and uploaded PNG/JPEG images enter the exact same
              <code>ImagePreprocessor</code> (<code>v1.0.0</code>) used in evaluation:
              grayscale conversion, border-median polarity adaptation to dark background,
              aspect-preserving 20&times;20 crop &amp; center bicubic resize, and
              <code>unit_scale</code> normalization to <code>[0.0, 1.0]</code>.
            </p>
          </div>
          <div class="iv-step-cell">
            <div class="iv-step-num">STAGE 02 · INFERENCE</div>
            <h3 class="iv-step-title">InkVisionCNN Forward Pass</h3>
            <p class="iv-step-desc">
              A compact 3-stage convolutional network (<code>32 → 64 → 96</code> channels,
              <code>252,638</code> parameters) extracts local strokes, loops, and spatial layout
              via <code>AdaptiveAvgPool2d(3&times;3)</code> before a regularized linear head.
              Loaded once per session using CPU <code>channels_last</code> layout.
            </p>
          </div>
          <div class="iv-step-cell">
            <div class="iv-step-num">STAGE 03 · CALIBRATION</div>
            <h3 class="iv-step-title">62-Class Ranked Output</h3>
            <p class="iv-step-desc">
              Logits pass through validation-fitted temperature scaling
              (<code>T = 0.9959</code>) and map to verified EMNIST ByClass labels
              (<code>0&ndash;9</code>, <code>A&ndash;Z</code>, <code>a&ndash;z</code>) rather than
              raw ASCII offsets. The interface ranks the top 5 candidates and flags known
              lookalike pairs.
            </p>
          </div>
        </div>
        <table class="iv-table" aria-label="InkVisionCNN architecture summary">
          <thead>
            <tr>
              <th>Stage</th>
              <th>Layers</th>
              <th>Output Shape</th>
              <th>Role</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Input</td>
              <td class="iv-mono">float32 unit_scale [0, 1]</td>
              <td class="iv-mono">(N, 1, 28, 28)</td>
              <td>Centered upright single character</td>
            </tr>
            <tr>
              <td>Stage 1</td>
              <td class="iv-mono">Conv 1→32 (3&times;3) · BN · ReLU · Pool2 · Drop 0.10</td>
              <td class="iv-mono">(N, 32, 14, 14)</td>
              <td>Local stroke angles and edges</td>
            </tr>
            <tr>
              <td>Stage 2</td>
              <td class="iv-mono">Conv 32→64 (3&times;3) · BN · ReLU · Pool2 · Drop 0.15</td>
              <td class="iv-mono">(N, 64, 7, 7)</td>
              <td>Curves, loops, and junctions</td>
            </tr>
            <tr>
              <td>Stage 3</td>
              <td class="iv-mono">Conv 64→96 (3&times;3) · BN · ReLU · AdaptAvgPool 3&times;3</td>
              <td class="iv-mono">(N, 96, 3, 3)</td>
              <td>Spatial orientation (b/d/p/q, 6/9)</td>
            </tr>
            <tr>
              <td>Head</td>
              <td class="iv-mono">Linear 864→192 · BN · ReLU · Drop 0.30 · Linear 62</td>
              <td class="iv-mono">(N, 62)</td>
              <td>EMNIST ByClass logits</td>
            </tr>
          </tbody>
        </table>
        """
    )


def _render_model_info(status: ModelStatus, snapshot: EvaluationSnapshot) -> None:
    m = snapshot.metrics
    comp_rows_html: list[str] = []
    for row in snapshot.comparison_rows:
        selected = str(row.get("selected_final", "")).lower() == "true"
        cls = " class='iv-row-selected'" if selected else ""
        role = "Selected Default" if selected else "Classical Reference"
        try:
            size_lbl = format_bytes(int(row.get("size_bytes", "0")))
        except ValueError:
            size_lbl = str(row.get("size_bytes", "n/a"))
        acc_val = float(row.get("test_accuracy", 0.0)) * 100
        mf1_val = float(row.get("test_macro_f1", 0.0))
        wf1_val = float(row.get("test_weighted_f1", 0.0))
        lat_val = float(row.get("single_mean_ms", 0.0))
        comp_rows_html.append(
            f"""
            <tr{cls}>
              <td class="iv-mono">{html.escape(str(row.get("candidate", "")))}</td>
              <td>{html.escape(str(row.get("model_name", "")))} · {role}</td>
              <td class="iv-mono">{acc_val:.2f}%</td>
              <td class="iv-mono">{mf1_val:.4f}</td>
              <td class="iv-mono">{wf1_val:.4f}</td>
              <td class="iv-mono">{size_lbl}</td>
              <td class="iv-mono">{lat_val:.2f} ms</td>
            </tr>
            """
        )

    sha_short = html.escape(status.checksum_short or str(m["checkpoint_sha256"])[:12])
    runtime_state = "Loaded (cached CPU session)" if status.ready else "Unavailable locally"
    ece_cal = f"ECE {m['test_ece_calibrated']:.4f} (T={m['temperature']:.4f})"
    params_line = (
        f"v{html.escape(str(m['model_version']))} · "
        f"{m['total_params']:,} params · SHA-256 {sha_short}..."
    )
    budget_line = (
        f"{m['train_subset_samples']:,} stratified train / "
        f"{m['val_samples']:,} val · {m['epochs']} epochs (weighted CE + affine aug)"
    )
    group_line = (
        f"Digits 0&ndash;9: {m['digit_accuracy'] * 100:.2f}% · "
        f"Uppercase A&ndash;Z: {m['upper_accuracy'] * 100:.2f}% · "
        f"Lowercase a&ndash;z: {m['lower_accuracy'] * 100:.2f}%"
    )

    render_html(
        f"""
        <div class="iv-metric-strip">
          <div class="iv-metric-cell">
            <div class="iv-metric-label">Test Accuracy</div>
            <div class="iv-metric-value">{m["test_accuracy"] * 100:.2f}%</div>
            <div class="iv-metric-sub">{m["test_samples"]:,} official test samples</div>
          </div>
          <div class="iv-metric-cell">
            <div class="iv-metric-label">Test Macro F1</div>
            <div class="iv-metric-value">{m["test_macro_f1"]:.4f}</div>
            <div class="iv-metric-sub">Equal weight across 62 classes</div>
          </div>
          <div class="iv-metric-cell">
            <div class="iv-metric-label">Test Weighted F1</div>
            <div class="iv-metric-value">{m["test_weighted_f1"]:.4f}</div>
            <div class="iv-metric-sub">{ece_cal}</div>
          </div>
          <div class="iv-metric-cell">
            <div class="iv-metric-label">Artifact &amp; Speed</div>
            <div class="iv-metric-value">{format_bytes(m["artifact_size_bytes"])}</div>
            <div class="iv-metric-sub">{m["end_to_end_single_ms"]:.2f} ms end-to-end CPU</div>
          </div>
        </div>

        <table class="iv-table" aria-label="Frozen candidate official test comparison">
          <thead>
            <tr>
              <th>Run ID</th>
              <th>Architecture &amp; Role</th>
              <th>Test Acc</th>
              <th>Macro F1</th>
              <th>Weighted F1</th>
              <th>Size</th>
              <th>1-Img CPU</th>
            </tr>
          </thead>
          <tbody>
            {"".join(comp_rows_html)}
          </tbody>
        </table>

        <table class="iv-table" aria-label="Per-group official test accuracy and metadata">
          <thead>
            <tr>
              <th>Attribute</th>
              <th>Verified Value</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Runtime Status</td>
              <td class="iv-mono">{html.escape(runtime_state)}</td>
            </tr>
            <tr>
              <td>Model Version &amp; Params</td>
              <td class="iv-mono">{params_line}</td>
            </tr>
            <tr>
              <td>Training Budget</td>
              <td class="iv-mono">{budget_line}</td>
            </tr>
            <tr>
              <td>Per-Group Official Test Accuracy</td>
              <td class="iv-mono">{group_line}</td>
            </tr>
            <tr>
              <td>Metrics Source</td>
              <td class="iv-mono">{html.escape(snapshot.source_label)}</td>
            </tr>
          </tbody>
        </table>
        """
    )


def _render_dataset_info() -> None:
    ds = DATASET_INFO
    split_sub = f"{ds['train_samples']:,} / {ds['test_samples']:,} official"
    class_sub = (
        f"{ds['digits_count']} digits · {ds['uppercase_count']} upper · "
        f"{ds['lowercase_count']} lower"
    )
    imbal_sub = f"Majority '{ds['majority_class']}' vs minority '{ds['minority_class']}'"
    citation_html = html.escape(ds["citation"])
    arxiv_url = html.escape(ds["arxiv_url"])
    official_url = html.escape(ds["official_page"])
    orient_html = html.escape(ds["orientation_transform"])
    license_html = html.escape(ds["licensing_note"])

    render_html(
        f"""
        <div class="iv-metric-strip">
          <div class="iv-metric-cell">
            <div class="iv-metric-label">Total Samples</div>
            <div class="iv-metric-value">{ds["total_samples"]:,}</div>
            <div class="iv-metric-sub">28&times;28 grayscale uint8</div>
          </div>
          <div class="iv-metric-cell">
            <div class="iv-metric-label">Train / Test Split</div>
            <div class="iv-metric-value">698k / 116k</div>
            <div class="iv-metric-sub">{split_sub}</div>
          </div>
          <div class="iv-metric-cell">
            <div class="iv-metric-label">Classes</div>
            <div class="iv-metric-value">{ds["num_classes"]}</div>
            <div class="iv-metric-sub">{class_sub}</div>
          </div>
          <div class="iv-metric-cell">
            <div class="iv-metric-label">Imbalance Ratio</div>
            <div class="iv-metric-value">{ds["imbalance_ratio"]:.2f}&times;</div>
            <div class="iv-metric-sub">{imbal_sub}</div>
          </div>
        </div>

        <table class="iv-table" aria-label="EMNIST ByClass attribution and schema">
          <tbody>
            <tr>
              <td>Dataset</td>
              <td>
                <strong>{html.escape(ds["name"])}</strong>
                &mdash; derived from {html.escape(ds["source_collection"])}
              </td>
            </tr>
            <tr>
              <td>Primary Citation</td>
              <td>
                {citation_html}
                <a href="{arxiv_url}" target="_blank" rel="noopener noreferrer">arXiv</a>
              </td>
            </tr>
            <tr>
              <td>Official Source</td>
              <td>
                <a href="{official_url}" target="_blank" rel="noopener noreferrer">
                  NIST EMNIST Dataset Page
                </a>
              </td>
            </tr>
            <tr>
              <td>Orientation Transform</td>
              <td class="iv-mono">{orient_html} (raw IDX files are stored transposed)</td>
            </tr>
            <tr>
              <td>Label Mapping</td>
              <td>
                Verified strictly from official <code>emnist-byclass-mapping.txt</code>
                (indices 0&ndash;61, non-contiguous ASCII).
              </td>
            </tr>
            <tr>
              <td>Licensing Notice</td>
              <td>{license_html}</td>
            </tr>
          </tbody>
        </table>
        """
    )


def _render_limitations(snapshot: EvaluationSnapshot) -> None:
    stats = snapshot.metrics["lookalike_stats"]
    cluster_rows = "".join(
        f"""
        <tr>
          <td class="iv-mono">{html.escape(str(item["cluster"]))}</td>
          <td class="iv-mono">{int(item["confusions"]):,}</td>
          <td>{html.escape(str(item["note"]))}</td>
        </tr>
        """
        for item in stats
    )
    render_html(
        f"""
        <div class="iv-limit-grid">
          <div class="iv-limit-item">
            <h3 class="iv-limit-title">Single isolated character only</h3>
            <p class="iv-limit-desc">
              InkVision classifies one centered glyph per run. It does <strong>not</strong>
              segment words, perform handwriting-to-sentence transcription, or interpret
              multi-character inputs.
            </p>
          </div>
          <div class="iv-limit-item">
            <h3 class="iv-limit-title">Ambiguous handwriting &amp; case pairs</h3>
            <p class="iv-limit-desc">
              79.66% of official test errors come from digit&ndash;letter lookalikes (48.98%) and
              exact upper/lower case pairs (30.68%). Without baseline context, lowercase
              <code>o</code> (0.0000 F1) and <code>s</code> (0.0045 F1) are indistinguishable from
              <code>0/O</code> and <code>S</code>.
            </p>
          </div>
          <div class="iv-limit-item">
            <h3 class="iv-limit-title">Confidence is not a guarantee</h3>
            <p class="iv-limit-desc">
              Temperature scaling keeps average confidence well calibrated (test ECE 0.0139),
              yet visually identical lookalikes can still trigger high-confidence mistakes.
              Always check the runner-up candidates.
            </p>
          </div>
          <div class="iv-limit-item">
            <h3 class="iv-limit-title">Domain &amp; image-quality sensitivity</h3>
            <p class="iv-limit-desc">
              EMNIST glyphs come from scanned 1990s NIST paper forms. Mouse/touch strokes,
              shadows, uneven paper lighting, clutter, or heavy skew can shift predictions.
              Model trained on a 150k/628k CPU subset (5 epochs).
            </p>
          </div>
        </div>

        <table
          class="iv-table"
          style="margin-top: 0.9rem;"
          aria-label="Measured lookalike confusions on official test set"
        >
          <thead>
            <tr>
              <th>Lookalike Cluster</th>
              <th>Official Test Confusions (CNN)</th>
              <th>Dominant Directions</th>
            </tr>
          </thead>
          <tbody>
            {cluster_rows}
          </tbody>
        </table>
        """
    )


def render_info_sections(status: ModelStatus, snapshot: EvaluationSnapshot) -> None:
    """Render concise reference sections using flat underline tabs."""
    render_html(
        """
        <div class="iv-section-header" style="margin-top: 2rem;">
          <h2 class="iv-section-title">Reference &amp; Methodology</h2>
          <span class="iv-section-index">04 · Lab Notes</span>
        </div>
        """
    )
    tab_how, tab_model, tab_data, tab_limits = st.tabs(
        ["How It Works", "Model Information", "About the Dataset", "Limitations"]
    )
    with tab_how:
        _render_how_it_works()
    with tab_model:
        _render_model_info(status, snapshot)
    with tab_data:
        _render_dataset_info()
    with tab_limits:
        _render_limitations(snapshot)


def render_footer() -> None:
    """Render quiet editorial footer with privacy and scope reminders."""
    render_html(
        """
        <footer class="iv-footer" role="contentinfo">
          <span>InkVision · Handwritten Character Recognition Lab (CodeAlpha ML Internship)</span>
          <span>Inputs stay in memory only · No accounts, database, or upload storage</span>
        </footer>
        """
    )
