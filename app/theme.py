"""Editorial Digital Writing Laboratory theme tokens and CSS injection."""

from __future__ import annotations

import streamlit as st

INKVISION_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600&family=Instrument+Serif&display=swap');

:root {
    --bg-paper: #F4F1EA;
    --bg-sheet: #FAF8F4;
    --bg-well: #ECE7DD;
    --bg-graphite: #1E2126;
    --bg-graphite-elevated: #272B32;
    --border-rule: #D4CDC0;
    --border-strong: #9E9689;
    --border-graphite: #393F4A;
    --ink-primary: #1A1D21;
    --ink-secondary: #484B52;
    --ink-muted: #5F6268;
    --paper-ink: #F4F1EA;
    --paper-secondary: #CAC5BA;
    --paper-muted: #A39E93;
    --accent-ink: #1D4263;
    --accent-ink-hover: #16334D;
    --accent-steel: #7FA7CC;
    --accent-amber: #E0A33A;
    --accent-ochre: #8C5614;
    --status-ok: #26643A;
    --status-ok-dark: #7BC985;
    --status-warn-bg: #F3EAD6;
    --status-warn-border: #A87624;
    --status-warn-text: #593A0C;
    --status-info-bg: #E8EEF3;
    --status-info-border: #396285;
    --status-info-text: #1B3B56;
    --status-err-bg: #F5E6E5;
    --status-err-border: #9E3330;
    --status-err-text: #6B1F1D;
    --font-display: 'Instrument Serif', Georgia, 'Times New Roman', serif;
    --font-body: 'IBM Plex Sans', system-ui, -apple-system, 'Segoe UI', sans-serif;
    --font-mono: 'IBM Plex Mono', ui-monospace, 'SFMono-Regular', Menlo, monospace;
}

/* Base paper viewport & container width */
html, body, .stApp {
    background-color: var(--bg-paper) !important;
    color: var(--ink-primary) !important;
    font-family: var(--font-body) !important;
}

.block-container {
    max-width: 1180px !important;
    padding-top: 1.5rem !important;
    padding-bottom: 2.5rem !important;
    padding-left: 1.5rem !important;
    padding-right: 1.5rem !important;
}

/* Hide noisy Streamlit default chrome while keeping accessibility intact */
#MainMenu, footer {
    visibility: hidden;
    height: 0;
}
header[data-testid="stHeader"] {
    background-color: var(--bg-paper) !important;
    height: 2.2rem !important;
}

/* Typography defaults */
h1, h2, h3, h4, p, li, label, span {
    font-family: var(--font-body);
}

/* Focus accessibility */
button:focus-visible,
[role="tab"]:focus-visible,
input:focus-visible,
summary:focus-visible,
a:focus-visible {
    outline: 2px solid var(--accent-ink) !important;
    outline-offset: 2px !important;
}

/* Masthead */
.iv-masthead {
    background-color: var(--bg-graphite);
    color: var(--paper-ink);
    border: 1px solid var(--border-graphite);
    padding: 1.35rem 1.75rem 1.15rem 1.75rem;
    margin-bottom: 1.35rem;
}

.iv-masthead-top {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    justify-content: space-between;
    gap: 1rem;
    padding-bottom: 0.9rem;
    border-bottom: 1px solid var(--border-graphite);
}

.iv-wordmark-group {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    gap: 0.85rem;
}

.iv-masthead h1.iv-wordmark {
    font-family: var(--font-display) !important;
    font-size: 2.55rem !important;
    font-weight: 400 !important;
    line-height: 1.0 !important;
    letter-spacing: -0.01em !important;
    color: var(--paper-ink) !important;
    margin: 0 !important;
    padding: 0 !important;
}

.iv-subtitle {
    font-family: var(--font-body);
    font-size: 0.92rem;
    font-weight: 400;
    color: var(--paper-secondary);
    letter-spacing: 0.01em;
    margin: 0;
}

.iv-status-badge {
    font-family: var(--font-mono);
    font-size: 0.72rem;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    padding: 0.3rem 0.6rem;
    border: 1px solid var(--border-graphite);
    background-color: var(--bg-graphite-elevated);
    color: var(--paper-ink);
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    white-space: nowrap;
}

.iv-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    display: inline-block;
    flex-shrink: 0;
}
.iv-dot-ok { background-color: var(--status-ok-dark); }
.iv-dot-err { background-color: #F08A84; }

.iv-masthead-meta {
    display: flex;
    flex-wrap: wrap;
    gap: 0.6rem 1.8rem;
    padding-top: 0.75rem;
    font-family: var(--font-mono);
    font-size: 0.72rem;
    color: var(--paper-muted);
    font-variant-numeric: tabular-nums;
}
.iv-masthead-meta strong {
    color: var(--paper-secondary);
    font-weight: 500;
}

/* Section eyebrows & rules */
.iv-section-header {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 0.75rem;
    border-bottom: 1px solid var(--border-rule);
    padding-bottom: 0.45rem;
    margin-bottom: 0.95rem;
    min-height: 1.6rem;
}
div.iv-section-header [data-testid="stHeadingWithActionElements"],
div.iv-step-cell [data-testid="stHeadingWithActionElements"],
div.iv-limit-item [data-testid="stHeadingWithActionElements"],
div.iv-masthead [data-testid="stHeadingWithActionElements"] {
    display: inline-flex !important;
    align-items: baseline !important;
    width: auto !important;
    margin: 0 !important;
    padding: 0 !important;
}
div.iv-section-header [data-testid="stHeaderActionElements"],
div.iv-step-cell [data-testid="stHeaderActionElements"],
div.iv-limit-item [data-testid="stHeaderActionElements"],
div.iv-masthead [data-testid="stHeaderActionElements"] {
    display: none !important;
}
div.iv-section-header h2.iv-section-title {
    font-family: var(--font-mono) !important;
    font-size: 0.76rem !important;
    font-weight: 600 !important;
    line-height: 1.25 !important;
    letter-spacing: 0.09em !important;
    text-transform: uppercase !important;
    color: var(--ink-primary) !important;
    margin: 0 !important;
    padding: 0 !important;
    white-space: nowrap !important;
}
.iv-section-index {
    font-family: var(--font-mono);
    font-size: 0.68rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--ink-muted);
    white-space: nowrap;
    flex-shrink: 0;
}

/* Primary sheet container hints */
.iv-input-instructions {
    font-size: 0.84rem;
    line-height: 1.5;
    color: var(--ink-secondary);
    background-color: var(--bg-well);
    border-left: 2px solid var(--accent-ink);
    padding: 0.55rem 0.85rem;
    margin: 0.25rem 0 0.85rem 0;
}

.iv-upload-meta {
    font-family: var(--font-mono);
    font-size: 0.72rem;
    color: var(--ink-secondary);
    border: 1px solid var(--border-rule);
    background-color: var(--bg-sheet);
    padding: 0.5rem 0.7rem;
    margin-top: 0.55rem;
    font-variant-numeric: tabular-nums;
}

/* Specimen readout plate (graphite surface) */
.iv-plate {
    background-color: var(--bg-graphite);
    color: var(--paper-ink);
    border: 1px solid var(--border-graphite);
    padding: 1.25rem 1.4rem 1.15rem 1.4rem;
}

.iv-plate-empty {
    background-color: var(--bg-sheet);
    color: var(--ink-secondary);
    border: 1px dashed var(--border-strong);
    padding: 2.2rem 1.5rem;
    text-align: center;
}
.iv-plate-empty-glyph {
    font-family: var(--font-display);
    font-size: 3rem;
    line-height: 1;
    color: var(--border-strong);
    margin-bottom: 0.65rem;
}
.iv-plate-empty-title {
    font-size: 0.96rem;
    font-weight: 600;
    color: var(--ink-primary);
    margin: 0 0 0.35rem 0;
}
.iv-plate-empty-text {
    font-size: 0.84rem;
    line-height: 1.5;
    color: var(--ink-muted);
    max-width: 340px;
    margin: 0 auto;
}

.iv-plate-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-family: var(--font-mono);
    font-size: 0.68rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--paper-muted);
    border-bottom: 1px solid var(--border-graphite);
    padding-bottom: 0.55rem;
    margin-bottom: 1rem;
}

.iv-hero-result {
    display: flex;
    align-items: center;
    gap: 1.2rem;
    margin-bottom: 1rem;
}

.iv-glyph-box {
    width: 96px;
    height: 96px;
    flex-shrink: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    background-color: var(--bg-graphite-elevated);
    border: 1px solid var(--accent-amber);
    font-family: var(--font-mono);
    font-size: 4.1rem;
    font-weight: 500;
    line-height: 1;
    color: var(--paper-ink);
}

.iv-hero-meta {
    min-width: 0;
    flex: 1;
}

.iv-group-tag {
    display: inline-block;
    font-family: var(--font-mono);
    font-size: 0.66rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    padding: 0.16rem 0.48rem;
    border: 1px solid var(--accent-amber);
    color: var(--accent-amber);
    margin-bottom: 0.35rem;
}

.iv-readable-name {
    font-family: var(--font-display);
    font-size: 1.85rem;
    line-height: 1.08;
    color: var(--paper-ink);
    margin: 0 0 0.25rem 0;
}

.iv-confidence-line {
    font-family: var(--font-mono);
    font-size: 0.86rem;
    color: var(--paper-secondary);
    font-variant-numeric: tabular-nums;
}
.iv-confidence-line strong {
    color: var(--accent-amber);
    font-weight: 600;
}

/* Top-5 ranked bars on graphite plate */
.iv-topk-header {
    font-family: var(--font-mono);
    font-size: 0.68rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--paper-muted);
    border-top: 1px solid var(--border-graphite);
    padding-top: 0.85rem;
    margin-bottom: 0.55rem;
    display: flex;
    justify-content: space-between;
}

.iv-rank-row {
    display: grid;
    grid-template-columns: 44px minmax(0, 1fr) 54px;
    gap: 0.55rem;
    align-items: center;
    padding: 0.36rem 0.45rem;
    margin-bottom: 0.25rem;
    background-color: transparent;
}
.iv-rank-row-top1 {
    background-color: rgba(224, 163, 58, 0.11);
    border-left: 2px solid var(--accent-amber);
}
.iv-rank-glyph {
    font-family: var(--font-mono);
    font-size: 0.95rem;
    font-weight: 600;
    color: var(--paper-ink);
    text-align: center;
    background-color: var(--bg-graphite-elevated);
    border: 1px solid var(--border-graphite);
    padding: 0.12rem 0;
}
.iv-rank-row-top1 .iv-rank-glyph {
    border-color: var(--accent-amber);
    color: var(--accent-amber);
}
.iv-rank-mid {
    min-width: 0;
}
.iv-rank-label {
    font-family: var(--font-body);
    font-size: 0.78rem;
    color: var(--paper-secondary);
    display: flex;
    justify-content: space-between;
    margin-bottom: 0.22rem;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.iv-rank-idx {
    font-family: var(--font-mono);
    font-size: 0.66rem;
    color: var(--paper-muted);
    margin-left: 0.4rem;
}
.iv-bar-track {
    width: 100%;
    height: 4px;
    background-color: #313640;
    overflow: hidden;
}
.iv-bar-fill {
    height: 100%;
    background-color: var(--accent-steel);
}
.iv-bar-fill-top1 {
    background-color: var(--accent-amber);
}
.iv-rank-pct {
    font-family: var(--font-mono);
    font-size: 0.78rem;
    text-align: right;
    color: var(--paper-secondary);
    font-variant-numeric: tabular-nums;
}
.iv-rank-row-top1 .iv-rank-pct {
    color: var(--accent-amber);
    font-weight: 600;
}

.iv-caveat-inline {
    margin-top: 0.85rem;
    padding-top: 0.65rem;
    border-top: 1px solid var(--border-graphite);
    font-size: 0.74rem;
    line-height: 1.45;
    color: var(--paper-muted);
}

/* Status & ambiguity notices */
.iv-notice {
    border-left: 3px solid var(--status-info-border);
    background-color: var(--status-info-bg);
    color: var(--status-info-text);
    padding: 0.65rem 0.85rem;
    margin: 0.75rem 0 0 0;
    font-size: 0.81rem;
    line-height: 1.48;
}
.iv-notice-warning {
    border-left-color: var(--status-warn-border);
    background-color: var(--status-warn-bg);
    color: var(--status-warn-text);
}
.iv-notice-error {
    border-left-color: var(--status-err-border);
    background-color: var(--status-err-bg);
    color: var(--status-err-text);
}
.iv-notice strong {
    display: block;
    font-family: var(--font-mono);
    font-size: 0.71rem;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-bottom: 0.18rem;
}

/* Analysis plate */
.iv-analysis-card {
    background-color: var(--bg-sheet);
    border: 1px solid var(--border-rule);
    padding: 0.75rem;
    height: 100%;
}
.iv-analysis-head {
    display: flex;
    justify-content: space-between;
    font-family: var(--font-mono);
    font-size: 0.67rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--ink-muted);
    margin-bottom: 0.5rem;
    border-bottom: 1px solid var(--border-rule);
    padding-bottom: 0.32rem;
}
.iv-analysis-frame {
    background-color: var(--bg-well);
    border: 1px solid var(--border-rule);
    padding: 0.5rem;
    display: flex;
    align-items: center;
    justify-content: center;
    min-height: 184px;
}
.iv-analysis-frame img {
    max-width: 100%;
    max-height: 168px;
    width: auto;
    height: auto;
    display: block;
}
.iv-analysis-frame img.iv-pixelated {
    image-rendering: pixelated;
    image-rendering: crisp-edges;
    width: 168px;
    height: 168px;
}
.iv-analysis-caption {
    font-family: var(--font-mono);
    font-size: 0.69rem;
    color: var(--ink-secondary);
    margin-top: 0.48rem;
    line-height: 1.4;
    font-variant-numeric: tabular-nums;
}

/* Editorial info tables & metric blocks */
.iv-metric-strip {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    border-top: 1px solid var(--border-rule);
    border-left: 1px solid var(--border-rule);
    margin-bottom: 1rem;
    background-color: var(--bg-sheet);
}
.iv-metric-cell {
    padding: 0.85rem 0.95rem;
    border-right: 1px solid var(--border-rule);
    border-bottom: 1px solid var(--border-rule);
}
.iv-metric-label {
    font-family: var(--font-mono);
    font-size: 0.67rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--ink-muted);
    margin-bottom: 0.25rem;
}
.iv-metric-value {
    font-family: var(--font-mono);
    font-size: 1.35rem;
    font-weight: 600;
    color: var(--ink-primary);
    font-variant-numeric: tabular-nums;
    line-height: 1.1;
}
.iv-metric-sub {
    font-size: 0.74rem;
    color: var(--ink-secondary);
    margin-top: 0.18rem;
}

.iv-table {
    width: 100%;
    border-collapse: collapse;
    background-color: var(--bg-sheet);
    border: 1px solid var(--border-rule);
    font-size: 0.82rem;
    margin-bottom: 0.9rem;
}
.iv-table th {
    font-family: var(--font-mono);
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: var(--ink-secondary);
    background-color: var(--bg-well);
    text-align: left;
    padding: 0.55rem 0.75rem;
    border-bottom: 1px solid var(--border-rule);
}
.iv-table td {
    padding: 0.52rem 0.75rem;
    border-bottom: 1px solid var(--border-rule);
    color: var(--ink-primary);
    vertical-align: top;
    font-variant-numeric: tabular-nums;
}
.iv-table tr:last-child td {
    border-bottom: none;
}
.iv-table tr.iv-row-selected td {
    background-color: #EAEFF4;
    font-weight: 500;
}
.iv-table .iv-mono {
    font-family: var(--font-mono);
    font-size: 0.77rem;
}

.iv-step-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    border-top: 1px solid var(--border-rule);
    border-left: 1px solid var(--border-rule);
    background-color: var(--bg-sheet);
    margin-bottom: 1rem;
}
.iv-step-cell {
    padding: 1rem 1.05rem;
    border-right: 1px solid var(--border-rule);
    border-bottom: 1px solid var(--border-rule);
}
.iv-step-num {
    font-family: var(--font-mono);
    font-size: 0.68rem;
    letter-spacing: 0.08em;
    color: var(--accent-ink);
    margin-bottom: 0.3rem;
}
div.iv-step-cell h3.iv-step-title {
    font-family: var(--font-body) !important;
    font-size: 0.94rem !important;
    font-weight: 600 !important;
    line-height: 1.3 !important;
    color: var(--ink-primary) !important;
    margin: 0 0 0.35rem 0 !important;
    padding: 0 !important;
}
.iv-step-desc {
    font-size: 0.82rem;
    line-height: 1.5;
    color: var(--ink-secondary);
    margin: 0;
}

.iv-limit-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.85rem;
}
.iv-limit-item {
    background-color: var(--bg-sheet);
    border: 1px solid var(--border-rule);
    border-left: 2px solid var(--accent-ochre);
    padding: 0.85rem 1rem;
}
div.iv-limit-item h3.iv-limit-title {
    font-family: var(--font-body) !important;
    font-size: 0.88rem !important;
    font-weight: 600 !important;
    line-height: 1.3 !important;
    color: var(--ink-primary) !important;
    margin: 0 0 0.28rem 0 !important;
    padding: 0 !important;
}
.iv-limit-desc {
    font-size: 0.81rem;
    line-height: 1.5;
    color: var(--ink-secondary);
    margin: 0;
}

/* Native Streamlit button, radio & tab refinement */
div.stButton > button {
    border-radius: 2px !important;
    font-family: var(--font-body) !important;
    font-size: 0.86rem !important;
    font-weight: 500 !important;
    border: 1px solid var(--border-strong) !important;
    background-color: var(--bg-sheet) !important;
    color: var(--ink-primary) !important;
    min-height: 2.45rem !important;
    transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
}
div.stButton > button:hover {
    background-color: var(--bg-well) !important;
    border-color: var(--ink-primary) !important;
}
div.stButton > button[kind="primary"] {
    background-color: var(--accent-ink) !important;
    border-color: var(--accent-ink) !important;
    color: #FAF8F4 !important;
}
div.stButton > button[kind="primary"]:hover {
    background-color: var(--accent-ink-hover) !important;
    border-color: var(--accent-ink-hover) !important;
}
div.stButton > button:disabled {
    opacity: 0.55 !important;
}

div[data-testid="stFileUploader"] section {
    border-radius: 2px !important;
    background-color: var(--bg-sheet) !important;
    border: 1px dashed var(--border-strong) !important;
}

div[data-baseweb="tab-list"] {
    border-bottom: 1px solid var(--border-rule) !important;
    gap: 1.25rem !important;
}
button[data-baseweb="tab"] {
    font-family: var(--font-mono) !important;
    font-size: 0.74rem !important;
    letter-spacing: 0.06em !important;
    text-transform: uppercase !important;
    color: var(--ink-muted) !important;
    padding: 0.6rem 0.1rem !important;
    background: transparent !important;
    border-bottom: 2px solid transparent !important;
    border-radius: 0 !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: var(--accent-ink) !important;
    border-bottom-color: var(--accent-ink) !important;
}

div[data-testid="stSegmentedControl"] button,
div[role="radiogroup"] label {
    font-family: var(--font-body) !important;
    font-size: 0.84rem !important;
}

/* Footer */
.iv-footer {
    margin-top: 2rem;
    padding-top: 0.9rem;
    border-top: 1px solid var(--border-rule);
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 0.5rem 1.5rem;
    font-family: var(--font-mono);
    font-size: 0.7rem;
    color: var(--ink-muted);
}

/* Responsive breakpoints */
@media (max-width: 900px) {
    .iv-metric-strip {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    .iv-step-grid {
        grid-template-columns: 1fr;
    }
}

@media (max-width: 840px) {
    div[data-testid="stHorizontalBlock"] {
        flex-direction: column !important;
        gap: 1.25rem !important;
    }
    div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
        width: 100% !important;
        flex: 1 1 100% !important;
        min-width: 0 !important;
    }
}

div[data-testid="stColumn"] {
    min-width: 0 !important;
}
html, body, .stApp {
    overflow-x: clip !important;
}

@media (max-width: 680px) {
    .block-container {
        padding-left: 0.85rem !important;
        padding-right: 0.85rem !important;
        padding-top: 1rem !important;
    }
    .iv-masthead {
        padding: 1rem 1.1rem 0.95rem 1.1rem;
    }
    .iv-wordmark {
        font-size: 2.0rem;
    }
    .iv-hero-result {
        flex-direction: column;
        align-items: flex-start;
        gap: 0.85rem;
    }
    .iv-glyph-box {
        width: 82px;
        height: 82px;
        font-size: 3.4rem;
    }
    .iv-metric-strip {
        grid-template-columns: 1fr;
    }
    .iv-limit-grid {
        grid-template-columns: 1fr;
    }
}

@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        transition: none !important;
        animation: none !important;
    }
}
</style>
"""


def compact_html(markup: str) -> str:
    """Strip leading indentation so CommonMark never parses HTML blocks as code."""
    return "\n".join(line.lstrip() for line in markup.splitlines() if line.strip())


def render_html(markup: str) -> None:
    """Render trusted HTML markup cleanly inside Streamlit."""
    st.markdown(compact_html(markup), unsafe_allow_html=True)


def apply_theme() -> None:
    """Inject the InkVision editorial CSS design system once per page render."""
    render_html(INKVISION_CSS)
