"""Plotly figure builders that need testable behaviour (no Streamlit import).

Every chart is forced to SVG rendering: plotly express silently switches scatter/line traces to
WebGL (``scattergl``) above 1000 points, and in a browser without WebGL (hardware acceleration off,
blocklisted GPU, remote desktop, locked-down kiosk) such a chart is a blank grey rectangle.
"""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from lidinspect import analytics

# Okabe-Ito colour-blind-safe palette, one colour per defect class
COLORS = {"oversize": "#E69F00", "oval": "#56B4E9", "dent": "#CC79A7", "scratch": "#009E73"}


def control_chart(insp: pd.DataFrame, spec) -> go.Figure | None:
    """Measured diameter per lid with mean ± 3σ and the spec limits, coloured by defect class.

    Returns None when there is nothing to plot (the caller shows an st.info instead of a blank chart).
    """
    d = insp.dropna(subset=["diameter_mm", "ts"])
    if d.empty:
        return None
    fig = px.scatter(d, x="ts", y="diameter_mm", color="defect_class", opacity=0.6,
                     render_mode="svg",  # never scattergl: see module docstring
                     color_discrete_map={**COLORS, "good": "#999999"},
                     category_orders={"defect_class": ["good", *analytics.DEFECT_ORDER]},
                     title="Diameter per lid with mean ± 3σ (solid) and spec limits (dashed)")
    fig.update_traces(marker=dict(size=6))
    if len(d) > 1:  # sigma needs at least two lids
        for y in analytics.spc_limits(d):
            if pd.notna(y):
                fig.add_hline(y=y, line_color="black", line_width=1)
    nom, tol = spec.outer_diameter_mm, spec.tol_diameter_mm
    for y in (nom - tol, nom + tol):
        fig.add_hline(y=y, line_dash="dash", line_color="crimson")
    fig.update_yaxes(title_text="diameter (mm)")
    return fig
