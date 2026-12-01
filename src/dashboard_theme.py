"""Shared visual theme and presentation helpers for the Streamlit dashboard."""

from __future__ import annotations

from html import escape
from typing import Any, Sequence

import plotly.graph_objects as go
import streamlit as st

NAVY = "#070b16"
CYAN = "#22d3ee"
BLUE = "#3b82f6"
PURPLE = "#a78bfa"
TEXT = "#e6f1ff"
MUTED = "#91a4bc"


def apply_theme() -> None:
    """Apply the shared dark-glass visual language."""
    st.markdown(
        """
        <style>
        :root {
            --sentinel-bg: #070b16;
            --sentinel-panel: rgba(15, 25, 43, 0.78);
            --sentinel-border: rgba(34, 211, 238, 0.18);
            --sentinel-cyan: #22d3ee;
            --sentinel-blue: #3b82f6;
            --sentinel-purple: #a78bfa;
            --sentinel-text: #e6f1ff;
            --sentinel-muted: #91a4bc;
        }
        .stApp {
            background:
                radial-gradient(ellipse at 12% 0%, rgba(34, 211, 238, .10), transparent 34%),
                radial-gradient(ellipse at 94% 7%, rgba(124, 58, 237, .12), transparent 30%),
                linear-gradient(145deg, #070b16 0%, #0a1020 52%, #080d19 100%);
            color: var(--sentinel-text);
            font-family: Inter, "Segoe UI", sans-serif;
        }
        [data-testid="stHeader"] { background: transparent; }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0b1323 0%, #080d19 100%);
            border-right: 1px solid rgba(34, 211, 238, .14);
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label {
            border-radius: 9px;
            transition: background-color .18s ease, color .18s ease;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
            background: rgba(34, 211, 238, .08);
            color: var(--sentinel-cyan);
        }
        .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1500px; }
        h1, h2, h3 { letter-spacing: -.025em; }
        .sentinel-brand {
            color: var(--sentinel-text);
            font-size: 1.18rem;
            font-weight: 750;
            letter-spacing: .12em;
        }
        .sentinel-brand span { color: var(--sentinel-cyan); }
        .sentinel-page-header {
            padding: 1.3rem 1.5rem;
            margin: 0 0 1.25rem 0;
            border: 1px solid var(--sentinel-border);
            border-radius: 16px;
            background:
                linear-gradient(110deg, rgba(15, 25, 43, .9), rgba(11, 19, 34, .68)),
                radial-gradient(circle at 100% 0%, rgba(34, 211, 238, .12), transparent 45%);
            box-shadow: 0 0 28px rgba(34, 211, 238, .045);
        }
        .sentinel-eyebrow {
            color: var(--sentinel-cyan);
            font-size: .72rem;
            font-weight: 700;
            letter-spacing: .17em;
            text-transform: uppercase;
            margin-bottom: .35rem;
        }
        .sentinel-page-title {
            color: var(--sentinel-text);
            font-size: clamp(1.7rem, 3vw, 2.45rem);
            font-weight: 750;
            line-height: 1.12;
            margin: 0;
        }
        .sentinel-page-description {
            color: var(--sentinel-muted);
            margin-top: .55rem;
            margin-bottom: 0;
        }
        .sentinel-section-title {
            color: var(--sentinel-text);
            font-size: 1.08rem;
            font-weight: 680;
            margin: 1.15rem 0 .75rem 0;
            padding-left: .7rem;
            border-left: 2px solid var(--sentinel-cyan);
        }
        .sentinel-metric-card {
            min-height: 105px;
            padding: 1rem 1.1rem;
            margin-bottom: .75rem;
            border: 1px solid var(--sentinel-border);
            border-radius: 13px;
            background: linear-gradient(145deg, rgba(18, 30, 50, .9), rgba(10, 17, 31, .76));
            box-shadow: inset 0 1px rgba(255,255,255,.025), 0 8px 24px rgba(0,0,0,.12);
        }
        .sentinel-metric-label {
            color: var(--sentinel-muted);
            font-size: .78rem;
            font-weight: 600;
            letter-spacing: .06em;
            text-transform: uppercase;
        }
        .sentinel-metric-value {
            color: var(--sentinel-text);
            font-size: clamp(1.35rem, 2vw, 1.8rem);
            font-weight: 740;
            line-height: 1.35;
            overflow-wrap: anywhere;
        }
        .sentinel-status {
            display: inline-flex;
            align-items: center;
            gap: .45rem;
            border: 1px solid currentColor;
            border-radius: 99px;
            padding: .25rem .7rem;
            font-size: .78rem;
            font-weight: 700;
            letter-spacing: .04em;
            background: rgba(255,255,255,.035);
        }
        .sentinel-status::before {
            content: "";
            width: .42rem;
            height: .42rem;
            border-radius: 50%;
            background: currentColor;
            box-shadow: 0 0 9px currentColor;
        }
        .sentinel-status-benign, .sentinel-status-healthy { color: #4ade80; }
        .sentinel-status-malicious, .sentinel-status-critical { color: #fb7185; }
        .sentinel-status-warning, .sentinel-status-processing { color: #fbbf24; }
        .sentinel-status-neutral { color: var(--sentinel-cyan); }
        [data-testid="stMetric"] {
            border: 1px solid var(--sentinel-border);
            border-radius: 12px;
            padding: .9rem 1rem;
            background: var(--sentinel-panel);
            box-shadow: inset 0 1px rgba(255,255,255,.025);
        }
        [data-testid="stMetricLabel"] { color: var(--sentinel-muted); }
        [data-testid="stMetricValue"] { color: var(--sentinel-text); }
        .stButton > button, .stDownloadButton > button {
            border: 1px solid rgba(34, 211, 238, .4);
            border-radius: 9px;
            background: linear-gradient(110deg, rgba(34, 211, 238, .16), rgba(59, 130, 246, .12));
            color: var(--sentinel-text);
            transition: border-color .18s ease, box-shadow .18s ease, transform .18s ease;
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            border-color: var(--sentinel-cyan);
            box-shadow: 0 0 16px rgba(34, 211, 238, .14);
            transform: translateY(-1px);
        }
        [data-testid="stFileUploader"] section {
            border: 1px dashed rgba(34, 211, 238, .35);
            border-radius: 12px;
            background: rgba(12, 21, 37, .55);
        }
        [data-testid="stDataFrame"], [data-testid="stTable"] {
            border: 1px solid var(--sentinel-border);
            border-radius: 10px;
            overflow: hidden;
        }
        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after { transition-duration: .01ms !important; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, description: str = "") -> None:
    """Render a consistent title block; text is escaped before HTML insertion."""
    st.markdown(
        (
            '<div class="sentinel-page-header">'
            '<div class="sentinel-eyebrow">SENTINELAI / SECURITY ANALYTICS</div>'
            f'<h1 class="sentinel-page-title">{escape(title)}</h1>'
            f'<p class="sentinel-page-description">{escape(description)}</p>'
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def render_section_header(title: str) -> None:
    """Render a compact, consistently accented section heading."""
    st.markdown(
        f'<div class="sentinel-section-title">{escape(title)}</div>',
        unsafe_allow_html=True,
    )


def render_metric_cards(metrics: Sequence[tuple[str, object]]) -> None:
    """Render a row of compact dark-glass metric cards."""
    if not metrics:
        return
    for offset in range(0, len(metrics), 4):
        row = metrics[offset : offset + 4]
        columns = st.columns(len(row))
        for column, (label, value) in zip(columns, row):
            column.markdown(
                (
                    '<div class="sentinel-metric-card">'
                    f'<div class="sentinel-metric-label">{escape(str(label))}</div>'
                    f'<div class="sentinel-metric-value">{escape(str(value))}</div>'
                    "</div>"
                ),
                unsafe_allow_html=True,
            )


def render_status_indicator(status: str) -> None:
    """Render a small status pill with a constrained CSS class."""
    normalized = str(status).strip().lower()
    allowed = {
        "benign",
        "malicious",
        "healthy",
        "critical",
        "warning",
        "processing",
    }
    css_class = normalized if normalized in allowed else "neutral"
    st.markdown(
        (
            f'<span class="sentinel-status sentinel-status-{css_class}">'
            f"{escape(str(status))}</span>"
        ),
        unsafe_allow_html=True,
    )


def render_plotly_chart(
    figure: go.Figure,
    *,
    container: Any | None = None,
    **kwargs: Any,
) -> None:
    """Apply common dark chart styling before rendering an existing Plotly figure."""
    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(9,15,27,0.28)",
        font={"color": TEXT, "family": 'Inter, "Segoe UI", sans-serif'},
        title={"font": {"color": TEXT, "size": 16}},
        colorway=[CYAN, BLUE, PURPLE, "#4ade80", "#fbbf24", "#fb7185"],
        margin={"l": 18, "r": 18, "t": 52, "b": 24},
        legend={"bgcolor": "rgba(0,0,0,0)"},
    )
    figure.update_xaxes(
        gridcolor="rgba(145,164,188,0.12)",
        zerolinecolor="rgba(145,164,188,0.18)",
    )
    figure.update_yaxes(
        gridcolor="rgba(145,164,188,0.12)",
        zerolinecolor="rgba(145,164,188,0.18)",
    )
    target = container if container is not None else st
    target.plotly_chart(figure, **kwargs)
