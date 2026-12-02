"""Enterprise UI theme, CSS styling, KPI cards, and Plotly layout helpers."""

from __future__ import annotations

from typing import Any, Dict

import plotly.graph_objects as go
import streamlit as st

THEMES: Dict[str, Dict[str, str]] = {
    "Light": {
        "bg": "#F8FAFC",
        "surface": "#FFFFFF",
        "surface_alt": "#F1F5F9",
        "sidebar_bg": "#0F172A",
        "sidebar_text": "#E2E8F0",
        "sidebar_muted": "#94A3B8",
        "border": "#E2E8F0",
        "text": "#0F172A",
        "text_muted": "#475569",
        "accent": "#2563EB",
        "accent_soft": "#EFF6FF",
        "plotly_template": "plotly_white",
        "grid": "#E2E8F0",
    },
    "Dark": {
        "bg": "#0B1120",
        "surface": "#111827",
        "surface_alt": "#1E293B",
        "sidebar_bg": "#060A14",
        "sidebar_text": "#F1F5F9",
        "sidebar_muted": "#94A3B8",
        "border": "#1F2937",
        "text": "#F8FAFC",
        "text_muted": "#94A3B8",
        "accent": "#3B82F6",
        "accent_soft": "#1E293B",
        "plotly_template": "plotly_dark",
        "grid": "#1F2937",
    },
}


def inject_custom_css(theme_name: str = "Light") -> Dict[str, str]:
    """Inject clean SaaS enterprise CSS supporting Light and Dark modes."""
    t = THEMES.get(theme_name, THEMES["Light"])
    css = f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        }}

        .stApp {{
            background-color: {t["bg"]};
            color: {t["text"]};
        }}

        /* Main container spacing */
        .block-container {{
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1400px;
        }}

        /* Sidebar styling */
        [data-testid="stSidebar"] {{
            background-color: {t["sidebar_bg"]};
            border-right: 1px solid #1E293B;
        }}
        [data-testid="stSidebar"] * {{
            color: {t["sidebar_text"]};
        }}
        [data-testid="stSidebar"] .stRadio > div {{
            gap: 0.25rem;
        }}
        [data-testid="stSidebar"] .stRadio label {{
            padding: 0.55rem 0.85rem;
            border-radius: 8px;
            transition: background 0.15s ease;
            font-weight: 500;
            font-size: 0.92rem;
            cursor: pointer;
        }}
        [data-testid="stSidebar"] .stRadio label:hover {{
            background-color: rgba(59, 130, 246, 0.14);
        }}

        /* Hide default Streamlit footer */
        footer {{visibility: hidden;}}
        #MainMenu {{visibility: hidden;}}

        /* Header Banner */
        .page-header {{
            background: {t["surface"]};
            border: 1px solid {t["border"]};
            border-radius: 12px;
            padding: 1.15rem 1.4rem;
            margin-bottom: 1.25rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.75rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }}
        .page-title {{
            font-size: 1.45rem;
            font-weight: 700;
            color: {t["text"]};
            margin: 0;
            letter-spacing: -0.02em;
        }}
        .page-subtitle {{
            font-size: 0.88rem;
            color: {t["text_muted"]};
            margin: 0.2rem 0 0 0;
        }}
        .source-pill {{
            background: {t["accent_soft"]};
            color: {t["accent"]};
            border: 1px solid {t["accent"]}33;
            padding: 0.32rem 0.75rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            white-space: nowrap;
        }}

        /* KPI Cards */
        .kpi-card {{
            background: {t["surface"]};
            border: 1px solid {t["border"]};
            border-top: 3px solid var(--kpi-accent, {t["accent"]});
            border-radius: 11px;
            padding: 1rem 1.1rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            height: 100%;
        }}
        .kpi-label {{
            font-size: 0.76rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {t["text_muted"]};
            margin-bottom: 0.35rem;
        }}
        .kpi-value {{
            font-size: 1.65rem;
            font-weight: 700;
            color: {t["text"]};
            line-height: 1.15;
            margin-bottom: 0.28rem;
        }}
        .kpi-sub {{
            font-size: 0.78rem;
            color: {t["text_muted"]};
        }}

        /* Section Cards */
        .info-card {{
            background: {t["surface"]};
            border: 1px solid {t["border"]};
            border-radius: 11px;
            padding: 1.1rem 1.25rem;
            margin-bottom: 1rem;
        }}
        .rec-card {{
            background: {t["surface"]};
            border: 1px solid {t["border"]};
            border-left: 4px solid var(--rec-color, {t["accent"]});
            border-radius: 8px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.65rem;
        }}
        .rec-title {{
            font-weight: 600;
            font-size: 0.94rem;
            color: {t["text"]};
            margin-bottom: 0.25rem;
        }}
        .rec-detail {{
            font-size: 0.85rem;
            color: {t["text_muted"]};
            line-height: 1.45;
        }}
        .badge {{
            display: inline-block;
            padding: 0.16rem 0.55rem;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 600;
            margin-right: 0.4rem;
        }}

        /* Tabs polish */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 0.4rem;
            border-bottom: 1px solid {t["border"]};
        }}
        .stTabs [data-baseweb="tab"] {{
            padding: 0.5rem 1rem;
            font-weight: 500;
            border-radius: 8px 8px 0 0;
        }}

        /* Headings */
        h1, h2, h3, h4 {{
            color: {t["text"]} !important;
        }}
        p, label {{
            color: {t["text"]};
        }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)
    return t


def render_page_header(title: str, subtitle: str, dataset_source: str) -> None:
    """Render a consistent enterprise page header."""
    st.markdown(
        f"""
        <div class="page-header">
            <div>
                <div class="page-title">{title}</div>
                <div class="page-subtitle">{subtitle}</div>
            </div>
            <div class="source-pill">Dataset: {dataset_source}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    subtext: str = "",
    accent_color: str = "#2563EB",
) -> None:
    """Render a styled enterprise KPI card."""
    st.markdown(
        f"""
        <div class="kpi-card" style="--kpi-accent: {accent_color};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly_figure(fig: go.Figure, theme: Dict[str, str], height: int = 360) -> go.Figure:
    """Apply uniform typography, transparent surfaces, and theme colors to Plotly figures."""
    fig.update_layout(
        template=theme["plotly_template"],
        height=height,
        margin=dict(l=24, r=20, t=46, b=28),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Inter, -apple-system, BlinkMacSystemFont, sans-serif",
            color=theme["text"],
            size=12,
        ),
        title_font=dict(size=15, color=theme["text"]),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    fig.update_xaxes(gridcolor=theme["grid"], zeroline=False)
    fig.update_yaxes(gridcolor=theme["grid"], zeroline=False)
    return fig
