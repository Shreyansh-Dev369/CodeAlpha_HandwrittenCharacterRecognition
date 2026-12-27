"""InkVision — Handwritten Character Recognition Lab (Streamlit entry point)."""

from __future__ import annotations

import html
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import streamlit as st  # noqa: E402

from app.components import (  # noqa: E402
    render_analysis_panel,
    render_drawing_canvas,
    render_footer,
    render_header,
    render_info_sections,
    render_prediction_panel,
)
from app.config import (  # noqa: E402
    APP_PAGE_ICON,
    APP_TITLE,
    DEFAULT_TOP_K,
    MAX_UPLOAD_BYTES,
    SUPPORTED_UPLOAD_EXTENSIONS,
    format_bytes,
    load_evaluation_snapshot,
    resolve_model_dir,
)
from app.errors import (  # noqa: E402
    InputValidationError,
    ModelUnavailableError,
    format_user_error,
)
from app.image_io import (  # noqa: E402
    ValidatedInputImage,
    decode_canvas_data_url,
    validate_uploaded_bytes,
)
from app.service import (  # noqa: E402
    ModelStatus,
    RecognitionResponse,
    build_model_status,
    run_recognition,
)
from app.theme import apply_theme, render_html  # noqa: E402
from inkvision.exceptions import ArtifactError, InkVisionError  # noqa: E402
from inkvision.inference import InkVisionPredictor, get_default_predictor  # noqa: E402


@st.cache_resource(show_spinner=False)
def _load_cached_predictor(model_dir_str: str) -> InkVisionPredictor:
    """Load and warm up the finalized InkVisionPredictor once per server process."""
    return get_default_predictor(
        model_dir_str,
        device="cpu",
        num_threads=4,
        use_channels_last=True,
    )


def _get_predictor_and_status() -> tuple[InkVisionPredictor | None, ModelStatus]:
    """Resolve model artifacts safely without caching transient missing-model failures."""
    model_dir = resolve_model_dir()
    if not model_dir.is_dir():
        return None, build_model_status(
            None,
            model_dir=model_dir,
            error_message=(
                f"Model directory not found: `{model_dir}`. "
                "See docs/DEPLOYMENT.md to place or configure the finalized checkpoint."
            ),
        )
    try:
        predictor = _load_cached_predictor(str(model_dir))
        return predictor, build_model_status(predictor, model_dir=model_dir)
    except (ArtifactError, InkVisionError, OSError, RuntimeError) as exc:
        return None, build_model_status(
            None,
            model_dir=model_dir,
            error_message=format_user_error(exc),
        )


@st.cache_data(show_spinner=False)
def _get_evaluation_snapshot():
    """Cache read-only evaluation metadata across UI reruns."""
    return load_evaluation_snapshot()


def _init_session_state() -> None:
    st.session_state.setdefault("canvas_clear_token", 0)
    st.session_state.setdefault("last_response", None)
    st.session_state.setdefault("last_error", None)
    st.session_state.setdefault("last_source", None)
    st.session_state.setdefault("uploader_key_seq", 0)


def _clear_prediction_state() -> None:
    st.session_state["last_response"] = None
    st.session_state["last_error"] = None
    st.session_state["last_source"] = None


def _render_input_workspace(
    predictor: InkVisionPredictor | None,
    status: ModelStatus,
) -> None:
    render_html(
        """
        <div class="iv-section-header">
          <h2 class="iv-section-title">Input Workspace</h2>
          <span class="iv-section-index">01 · Capture</span>
        </div>
        """
    )

    mode = st.radio(
        "Input method",
        options=["Draw Character", "Upload Image"],
        horizontal=True,
        label_visibility="collapsed",
        key="input_mode",
    )

    validated_input: ValidatedInputImage | None = None
    input_error: str | None = None
    active_source = "canvas" if mode == "Draw Character" else "upload"
    canvas_has_ink = False

    if active_source == "canvas":
        render_html(
            """
            <div class="iv-input-instructions">
              Write <strong>one centered digit or letter</strong> inside the drafting guides.
              Use the baseline for capitals and digits; keep strokes continuous and bold enough
              to remain crisp after resizing to 28&times;28.
            </div>
            """
        )
        snapshot = render_drawing_canvas(
            key="inkvision_canvas",
            clear_token=int(st.session_state["canvas_clear_token"]),
            default_stroke_width=20,
        )
        canvas_has_ink = snapshot.has_ink
        if not canvas_has_ink and st.session_state.get("last_source") == "canvas":
            _clear_prediction_state()

        if canvas_has_ink and snapshot.data_url:
            try:
                validated_input = decode_canvas_data_url(snapshot.data_url)
            except InputValidationError as exc:
                input_error = format_user_error(exc)
    else:
        max_mb = MAX_UPLOAD_BYTES / (1024 * 1024)
        render_html(
            f"""
            <div class="iv-input-instructions">
              Upload a clean image containing <strong>one isolated character</strong>.
              Accepted formats: <strong>PNG, JPG, JPEG</strong> (grayscale or RGB, up to
              {max_mb:.0f} MB). Images remain strictly in memory and are never saved to disk.
            </div>
            """
        )
        uploaded = st.file_uploader(
            "Upload handwritten character image",
            type=list(SUPPORTED_UPLOAD_EXTENSIONS),
            accept_multiple_files=False,
            help="Supports PNG, JPG, and JPEG images up to 5 MB.",
            key=f"char_uploader_{st.session_state['uploader_key_seq']}",
        )
        if uploaded is None:
            if st.session_state.get("last_source") == "upload":
                _clear_prediction_state()
        else:
            try:
                validated_input = validate_uploaded_bytes(uploaded.getvalue(), uploaded.name)
                st.image(
                    validated_input.image,
                    caption=f"Uploaded preview · {validated_input.filename}",
                    width=260,
                )
                safe_meta = (
                    f"{html.escape(validated_input.image_format)} · "
                    f"mode {html.escape(validated_input.original_mode)} · "
                    f"{validated_input.width}&times;{validated_input.height} px · "
                    f"{format_bytes(validated_input.size_bytes)}"
                )
                render_html(f'<div class="iv-upload-meta">{safe_meta}</div>')
            except InputValidationError as exc:
                input_error = format_user_error(exc)
                render_html(
                    f"""
                    <div class="iv-notice iv-notice-error" role="alert">
                      <strong>Upload Validation Failed</strong>
                      {html.escape(input_error)}
                    </div>
                    """
                )

    btn_recognize, btn_reset = st.columns([3, 1], gap="small")
    with btn_recognize:
        recognize_clicked = st.button(
            "Recognize Character",
            type="primary",
            use_container_width=True,
            disabled=(not status.ready),
            key="recognize_btn",
        )
    with btn_reset:
        reset_clicked = st.button(
            "Reset",
            use_container_width=True,
            key="reset_btn",
        )

    if reset_clicked:
        _clear_prediction_state()
        if active_source == "canvas":
            st.session_state["canvas_clear_token"] = int(st.session_state["canvas_clear_token"]) + 1
        else:
            st.session_state["uploader_key_seq"] = int(st.session_state["uploader_key_seq"]) + 1
        st.rerun()

    if recognize_clicked:
        if input_error:
            st.session_state["last_response"] = None
            st.session_state["last_error"] = input_error
            st.session_state["last_source"] = active_source
        elif validated_input is None:
            hint = (
                "Draw a character on the canvas before clicking Recognize Character."
                if active_source == "canvas"
                else "Upload a valid PNG, JPG, or JPEG image first."
            )
            st.session_state["last_response"] = None
            st.session_state["last_error"] = hint
            st.session_state["last_source"] = active_source
        else:
            try:
                with st.spinner("Analyzing character…"):
                    response = run_recognition(
                        predictor,
                        validated_input,
                        top_k=DEFAULT_TOP_K,
                    )
                st.session_state["last_response"] = response
                st.session_state["last_error"] = None
                st.session_state["last_source"] = active_source
            except (InputValidationError, ModelUnavailableError, InkVisionError) as exc:
                st.session_state["last_response"] = None
                st.session_state["last_error"] = format_user_error(exc)
                st.session_state["last_source"] = active_source


def main() -> None:
    """Configure and render the InkVision Streamlit workspace."""
    st.set_page_config(
        page_title=f"{APP_TITLE} — Handwritten Character Recognition Lab",
        page_icon=APP_PAGE_ICON,
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    apply_theme()
    _init_session_state()

    snapshot = _get_evaluation_snapshot()
    predictor, status = _get_predictor_and_status()

    render_header(
        status,
        test_accuracy=float(snapshot.metrics["test_accuracy"]),
        test_macro_f1=float(snapshot.metrics["test_macro_f1"]),
    )

    if not status.ready and status.error_message:
        render_html(
            f"""
            <div class="iv-notice iv-notice-error" role="alert" style="margin-bottom: 1rem;">
              <strong>Model Artifact Unavailable</strong>
              {html.escape(status.error_message)}
            </div>
            """
        )

    col_input, col_output = st.columns([1.15, 1.0], gap="large")
    with col_input:
        _render_input_workspace(predictor, status)

    active_response: RecognitionResponse | None = st.session_state.get("last_response")
    active_error: str | None = st.session_state.get("last_error")

    with col_output:
        render_prediction_panel(active_response, error_message=active_error)

    render_analysis_panel(active_response)
    render_info_sections(status, snapshot)
    render_footer()


if __name__ == "__main__":
    main()
