"""Interactive HTML5 drawing canvas built on Streamlit Custom Components v2."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import streamlit as st

_CANVAS_COMPONENT_NAME = "inkvision_drawing_canvas"

_CANVAS_HTML = """
<div class="iv-canvas-shell">
  <div
    class="iv-canvas-stage"
    id="ivStage"
    role="application"
    aria-label="Handwritten character drawing canvas"
  >
    <div class="iv-guide-layer" aria-hidden="true">
      <div class="iv-guide iv-guide-asc"><span class="iv-guide-tag">ASC</span></div>
      <div class="iv-guide iv-guide-x"><span class="iv-guide-tag">X-HT</span></div>
      <div class="iv-guide iv-guide-base"><span class="iv-guide-tag">BASE</span></div>
      <div class="iv-guide iv-guide-desc"><span class="iv-guide-tag">DESC</span></div>
      <div class="iv-guide-mid-v"></div>
      <div class="iv-guide-box"></div>
    </div>
    <canvas id="ivCanvas" width="560" height="560" aria-label="Draw one character here"></canvas>
    <div class="iv-empty-hint" id="ivEmptyHint">
      <span>Draw one character inside the frame</span>
    </div>
  </div>
  <div class="iv-canvas-bar">
    <div class="iv-stroke-group" role="group" aria-label="Ink stroke weight">
      <span class="iv-bar-label">Nib</span>
      <button
        type="button"
        class="iv-nib-btn"
        data-width="14"
        aria-pressed="false"
        title="Fine stroke (14px)"
      >Fine</button>
      <button
        type="button"
        class="iv-nib-btn iv-active"
        data-width="20"
        aria-pressed="true"
        title="Medium stroke (20px)"
      >Med</button>
      <button
        type="button"
        class="iv-nib-btn"
        data-width="26"
        aria-pressed="false"
        title="Bold stroke (26px)"
      >Bold</button>
    </div>
    <div class="iv-action-group">
      <button
        type="button"
        class="iv-tool-btn"
        id="ivUndoBtn"
        disabled
        aria-label="Undo last stroke"
      >Undo</button>
      <button
        type="button"
        class="iv-tool-btn"
        id="ivClearBtn"
        disabled
        aria-label="Clear drawing canvas"
      >Clear</button>
    </div>
  </div>
  <div class="iv-canvas-status">
    <span id="ivStatusText" aria-live="polite">0 strokes · empty</span>
    <span class="iv-status-dim">280 &times; 280 px · dark ink</span>
  </div>
</div>
"""

_CANVAS_CSS = """
:host {
  display: block;
  width: 100%;
  font-family: 'IBM Plex Sans', system-ui, -apple-system, 'Segoe UI', sans-serif;
}

.iv-canvas-shell {
  width: 100%;
  max-width: 340px;
  margin: 0 auto;
  min-width: 0;
  box-sizing: border-box;
}

.iv-canvas-stage {
  position: relative;
  width: 100%;
  aspect-ratio: 1 / 1;
  background-color: #FCFBF8;
  border: 1px solid #9E9689;
  box-sizing: border-box;
  overflow: hidden;
  user-select: none;
  -webkit-user-select: none;
}

.iv-canvas-stage:focus-within {
  border-color: #1D4263;
}

.iv-guide-layer {
  position: absolute;
  inset: 0;
  pointer-events: none;
}

.iv-guide {
  position: absolute;
  left: 0;
  right: 0;
  border-top: 1px dashed #DFD9CE;
}

.iv-guide-asc { top: 14%; }
.iv-guide-x { top: 35%; }
.iv-guide-base {
  top: 76%;
  border-top: 1px solid #CFC7B8;
}
.iv-guide-desc { top: 89%; }

.iv-guide-tag {
  position: absolute;
  left: 6px;
  top: -12px;
  font-family: 'IBM Plex Mono', ui-monospace, monospace;
  font-size: 9px;
  letter-spacing: 0.08em;
  color: #B4AC9E;
  text-transform: uppercase;
}

.iv-guide-mid-v {
  position: absolute;
  top: 0;
  bottom: 0;
  left: 50%;
  border-left: 1px dashed #E5DFD5;
}

.iv-guide-box {
  position: absolute;
  inset: 14%;
  border: 1px dotted #DDD7CB;
}

#ivCanvas {
  position: relative;
  z-index: 2;
  width: 100%;
  height: 100%;
  display: block;
  cursor: crosshair;
  touch-action: none;
}

.iv-empty-hint {
  position: absolute;
  inset: 0;
  z-index: 1;
  display: flex;
  align-items: center;
  justify-content: center;
  text-align: center;
  padding: 1.5rem;
  font-family: 'IBM Plex Mono', ui-monospace, monospace;
  font-size: 11px;
  letter-spacing: 0.04em;
  color: #9A9386;
  pointer-events: none;
}

.iv-empty-hint.iv-hidden {
  display: none;
}

.iv-empty-hint span {
  background-color: rgba(252, 251, 248, 0.92);
  padding: 2px 7px;
}

.iv-canvas-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-top: 8px;
}

.iv-stroke-group,
.iv-action-group {
  display: inline-flex;
  align-items: center;
  gap: 4px;
}

.iv-bar-label {
  font-family: 'IBM Plex Mono', ui-monospace, monospace;
  font-size: 10px;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: #5F6268;
  margin-right: 4px;
}

.iv-nib-btn,
.iv-tool-btn {
  font-family: 'IBM Plex Mono', ui-monospace, monospace;
  font-size: 11px;
  letter-spacing: 0.03em;
  padding: 5px 10px;
  min-height: 30px;
  border-radius: 2px;
  border: 1px solid #C8C0B2;
  background-color: #FAF8F4;
  color: #1A1D21;
  cursor: pointer;
  transition: background-color 120ms ease, border-color 120ms ease, color 120ms ease;
}

.iv-nib-btn:hover,
.iv-tool-btn:hover:not(:disabled) {
  background-color: #ECE7DD;
  border-color: #1A1D21;
}

.iv-nib-btn.iv-active {
  background-color: #1E2126;
  border-color: #1E2126;
  color: #F4F1EA;
}

.iv-tool-btn:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}

.iv-nib-btn:focus-visible,
.iv-tool-btn:focus-visible {
  outline: 2px solid #1D4263;
  outline-offset: 2px;
}

.iv-canvas-status {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-top: 6px;
  font-family: 'IBM Plex Mono', ui-monospace, monospace;
  font-size: 10.5px;
  color: #5F6268;
  font-variant-numeric: tabular-nums;
}

.iv-status-dim {
  color: #77736A;
}

@media (max-width: 480px) {
  .iv-canvas-bar {
    gap: 6px;
  }
  .iv-nib-btn,
  .iv-tool-btn {
    padding: 5px 8px;
    min-height: 34px;
  }
}

@media (prefers-reduced-motion: reduce) {
  .iv-nib-btn,
  .iv-tool-btn {
    transition: none;
  }
}
"""

_CANVAS_JS = """
const LOGICAL_SIZE = 280;
const DISPLAY_SCALE = 2;
const INK_COLOR = '#121417';

export default function(component) {
  const { data, setStateValue, parentElement } = component;
  const root = parentElement;
  const canvas = root.getElementById('ivCanvas');
  const emptyHint = root.getElementById('ivEmptyHint');
  const undoBtn = root.getElementById('ivUndoBtn');
  const clearBtn = root.getElementById('ivClearBtn');
  const statusText = root.getElementById('ivStatusText');
  const nibButtons = Array.from(root.querySelectorAll('.iv-nib-btn'));

  if (!canvas) return undefined;

  const ctx = canvas.getContext('2d');
  if (!canvas.__ivState) {
    const exportCanvas = document.createElement('canvas');
    exportCanvas.width = LOGICAL_SIZE;
    exportCanvas.height = LOGICAL_SIZE;
    canvas.__ivState = {
      strokes: [],
      currentStroke: null,
      drawing: false,
      strokeWidth: Number(data?.stroke_width) || 20,
      clearToken: Number(data?.clear_token) || 0,
      exportCanvas,
      exportCtx: exportCanvas.getContext('2d'),
      bound: false,
    };
  }

  const state = canvas.__ivState;
  state.setStateValue = setStateValue;

  function drawStrokeOnContext(targetCtx, stroke, scale) {
    const pts = stroke.points;
    if (!pts || pts.length === 0) return;
    targetCtx.save();
    targetCtx.strokeStyle = INK_COLOR;
    targetCtx.fillStyle = INK_COLOR;
    targetCtx.lineCap = 'round';
    targetCtx.lineJoin = 'round';
    targetCtx.lineWidth = stroke.width * scale;

    if (pts.length === 1) {
      targetCtx.beginPath();
      targetCtx.arc(pts[0].x * scale, pts[0].y * scale, (stroke.width * scale) / 2, 0, Math.PI * 2);
      targetCtx.fill();
      targetCtx.restore();
      return;
    }

    targetCtx.beginPath();
    targetCtx.moveTo(pts[0].x * scale, pts[0].y * scale);
    for (let i = 1; i < pts.length - 1; i += 1) {
      const midX = (pts[i].x + pts[i + 1].x) * 0.5;
      const midY = (pts[i].y + pts[i + 1].y) * 0.5;
      targetCtx.quadraticCurveTo(pts[i].x * scale, pts[i].y * scale, midX * scale, midY * scale);
    }
    const last = pts[pts.length - 1];
    targetCtx.lineTo(last.x * scale, last.y * scale);
    targetCtx.stroke();
    targetCtx.restore();
  }

  function redrawDisplay() {
    ctx.clearRect(0, 0, LOGICAL_SIZE * DISPLAY_SCALE, LOGICAL_SIZE * DISPLAY_SCALE);
    for (const s of state.strokes) {
      drawStrokeOnContext(ctx, s, DISPLAY_SCALE);
    }
    if (state.currentStroke) {
      drawStrokeOnContext(ctx, state.currentStroke, DISPLAY_SCALE);
    }
    const count = state.strokes.length;
    emptyHint.classList.toggle('iv-hidden', count > 0 || Boolean(state.currentStroke));
    undoBtn.disabled = count === 0;
    clearBtn.disabled = count === 0;
    if (count === 0) {
      statusText.textContent = '0 strokes · empty';
    } else if (count === 1) {
      statusText.textContent = '1 stroke · ready';
    } else {
      statusText.textContent = `${count} strokes · ready`;
    }
  }

  function exportPayload() {
    const eCtx = state.exportCtx;
    eCtx.fillStyle = '#FFFFFF';
    eCtx.fillRect(0, 0, LOGICAL_SIZE, LOGICAL_SIZE);
    for (const s of state.strokes) {
      drawStrokeOnContext(eCtx, s, 1);
    }
    const hasInk = state.strokes.length > 0;
    const dataUrl = hasInk ? state.exportCanvas.toDataURL('image/png') : '';
    state.setStateValue('canvas_state', {
      data_url: dataUrl,
      has_ink: hasInk,
      stroke_count: state.strokes.length,
      stroke_width: state.strokeWidth,
    });
  }

  function syncNibButtons() {
    for (const btn of nibButtons) {
      const w = Number(btn.getAttribute('data-width'));
      const active = w === state.strokeWidth;
      btn.classList.toggle('iv-active', active);
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    }
  }

  function getLogicalPoint(evt) {
    const rect = canvas.getBoundingClientRect();
    const x = ((evt.clientX - rect.left) / rect.width) * LOGICAL_SIZE;
    const y = ((evt.clientY - rect.top) / rect.height) * LOGICAL_SIZE;
    return {
      x: Math.max(0, Math.min(LOGICAL_SIZE, x)),
      y: Math.max(0, Math.min(LOGICAL_SIZE, y)),
    };
  }

  function onPointerDown(evt) {
    if (evt.button !== undefined && evt.button !== 0 && evt.pointerType === 'mouse') return;
    evt.preventDefault();
    if (canvas.setPointerCapture) {
      try { canvas.setPointerCapture(evt.pointerId); } catch (_) {}
    }
    state.drawing = true;
    state.currentStroke = {
      width: state.strokeWidth,
      points: [getLogicalPoint(evt)],
    };
    redrawDisplay();
  }

  function onPointerMove(evt) {
    if (!state.drawing || !state.currentStroke) return;
    evt.preventDefault();
    const pt = getLogicalPoint(evt);
    const pts = state.currentStroke.points;
    const prev = pts[pts.length - 1];
    const dx = pt.x - prev.x;
    const dy = pt.y - prev.y;
    if (dx * dx + dy * dy >= 0.8) {
      pts.push(pt);
      redrawDisplay();
    }
  }

  function finishStroke(evt) {
    if (!state.drawing) return;
    state.drawing = false;
    if (evt && canvas.releasePointerCapture) {
      try { canvas.releasePointerCapture(evt.pointerId); } catch (_) {}
    }
    if (state.currentStroke && state.currentStroke.points.length > 0) {
      state.strokes.push(state.currentStroke);
    }
    state.currentStroke = null;
    redrawDisplay();
    exportPayload();
  }

  function onUndoClick() {
    if (state.strokes.length === 0) return;
    state.strokes.pop();
    redrawDisplay();
    exportPayload();
  }

  function onClearClick() {
    state.strokes = [];
    state.currentStroke = null;
    state.drawing = false;
    redrawDisplay();
    exportPayload();
  }

  const incomingClearToken = Number(data?.clear_token) || 0;
  if (incomingClearToken !== state.clearToken) {
    state.clearToken = incomingClearToken;
    state.strokes = [];
    state.currentStroke = null;
    state.drawing = false;
  }

  if (!state.bound) {
    state.handlers = {
      onPointerDown,
      onPointerMove,
      finishStroke,
      onUndoClick,
      onClearClick,
      nibHandlers: [],
    };
    canvas.addEventListener('pointerdown', onPointerDown);
    canvas.addEventListener('pointermove', onPointerMove);
    canvas.addEventListener('pointerup', finishStroke);
    canvas.addEventListener('pointercancel', finishStroke);
    canvas.addEventListener('pointerleave', finishStroke);
    undoBtn.addEventListener('click', onUndoClick);
    clearBtn.addEventListener('click', onClearClick);
    for (const btn of nibButtons) {
      const handler = () => {
        state.strokeWidth = Number(btn.getAttribute('data-width')) || 20;
        syncNibButtons();
      };
      btn.addEventListener('click', handler);
      state.handlers.nibHandlers.push([btn, handler]);
    }
    state.bound = true;
  }

  syncNibButtons();
  redrawDisplay();

  return () => {
    if (!state.bound || !state.handlers) return;
    canvas.removeEventListener('pointerdown', state.handlers.onPointerDown);
    canvas.removeEventListener('pointermove', state.handlers.onPointerMove);
    canvas.removeEventListener('pointerup', state.handlers.finishStroke);
    canvas.removeEventListener('pointercancel', state.handlers.finishStroke);
    canvas.removeEventListener('pointerleave', state.handlers.finishStroke);
    undoBtn.removeEventListener('click', state.handlers.onUndoClick);
    clearBtn.removeEventListener('click', state.handlers.onClearClick);
    for (const [btn, handler] of state.handlers.nibHandlers) {
      btn.removeEventListener('click', handler);
    }
    state.bound = false;
  };
}
"""

_CANVAS_COMPONENT = st.components.v2.component(
    _CANVAS_COMPONENT_NAME,
    html=_CANVAS_HTML,
    css=_CANVAS_CSS,
    js=_CANVAS_JS,
    isolate_styles=True,
)


@dataclass(frozen=True)
class CanvasSnapshot:
    """State snapshot returned to Python from the interactive drawing canvas."""

    data_url: str | None
    has_ink: bool
    stroke_count: int
    stroke_width: int


def parse_canvas_state(raw_state: Any) -> CanvasSnapshot:
    """Safely normalize the bidirectional component return value."""
    if not isinstance(raw_state, dict):
        return CanvasSnapshot(data_url=None, has_ink=False, stroke_count=0, stroke_width=20)
    data_url_raw = raw_state.get("data_url")
    data_url = str(data_url_raw) if isinstance(data_url_raw, str) and data_url_raw else None
    stroke_count = max(0, int(raw_state.get("stroke_count") or 0))
    has_ink = bool(raw_state.get("has_ink")) and data_url is not None and stroke_count > 0
    stroke_width = int(raw_state.get("stroke_width") or 20)
    return CanvasSnapshot(
        data_url=data_url,
        has_ink=has_ink,
        stroke_count=stroke_count,
        stroke_width=stroke_width,
    )


def render_drawing_canvas(
    *,
    key: str = "inkvision_canvas",
    clear_token: int = 0,
    default_stroke_width: int = 20,
) -> CanvasSnapshot:
    """Mount the interactive drawing canvas and return its latest PNG snapshot."""
    result = _CANVAS_COMPONENT(
        key=key,
        data={
            "clear_token": int(clear_token),
            "stroke_width": int(default_stroke_width),
        },
        default={
            "canvas_state": {
                "data_url": "",
                "has_ink": False,
                "stroke_count": 0,
                "stroke_width": int(default_stroke_width),
            }
        },
        on_canvas_state_change=lambda: None,
    )
    raw = getattr(result, "canvas_state", None) if result is not None else None
    return parse_canvas_state(raw)
