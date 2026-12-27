"""Modular UI components for the InkVision Streamlit application."""

from app.components.analysis import render_analysis_panel
from app.components.canvas import render_drawing_canvas
from app.components.header import render_header
from app.components.results import render_prediction_panel
from app.components.sections import render_footer, render_info_sections

__all__ = [
    "render_analysis_panel",
    "render_drawing_canvas",
    "render_footer",
    "render_header",
    "render_info_sections",
    "render_prediction_panel",
]
