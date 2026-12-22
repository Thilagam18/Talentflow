"""Reusable SaaS-styled Plotly visualization builders for TalentFlow AI.

Keeps chart rendering strictly separated from analytical computations: every
function accepts already-computed DataFrames or summary dicts and applies the
unified light design system defined in `config.py`.
"""

from __future__ import annotations

from typing import Dict, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

import config

_FONT_FAMILY = "Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif"


def _apply_saas_layout(
    fig: go.Figure,
    title: str,
    subtitle: Optional[str] = None,
    height: int = 420,
) -> go.Figure:
    full_title = (
        f"{title}<br><sup style='color:{config.COLOR_PALETTE['text_muted']}'>{subtitle}</sup>"
        if subtitle
        else title
    )
    fig.update_layout(
        title=dict(text=full_title, x=0.01, xanchor="left", font=dict(size=16, color=config.COLOR_PALETTE["primary"])),
        font=dict(family=_FONT_FAMILY, size=12, color=config.COLOR_PALETTE["text_secondary"]),
        paper_bgcolor=config.COLOR_PALETTE["surface"],
        plot_bgcolor=config.COLOR_PALETTE["surface"],
        height=height,
        margin=dict(l=48, r=28, t=72 if subtitle else 56, b=48),
        hoverlabel=dict(bgcolor="#0F172A", font_color="#FFFFFF", font_size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    fig.update_xaxes(showgrid=False, linecolor=config.COLOR_PALETTE["border"], tickfont=dict(size=11))
    fig.update_yaxes(gridcolor="#F1F5F9", zerolinecolor=config.COLOR_PALETTE["border"], tickfont=dict(size=11))
    return fig


def _empty_figure(title: str, message: str = "No data available for this selection.") -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=13, color=config.COLOR_PALETTE["text_muted"]),
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _apply_saas_layout(fig, title=title, height=320)


def build_kpi_card_data(label: str, value: object, subtitle: str = "") -> Dict[str, str]:
    """Return a clean formatted KPI tuple/dict compatible with UI card components."""
    formatted = f"{value:,}" if isinstance(value, int) else ("—" if value is None else str(value))
    return {"label": label, "value": formatted, "subtitle": subtitle}


def build_bar_chart(
    df: pd.DataFrame,
    x: str,
    y: str,
    title: str,
    *,
    subtitle: Optional[str] = None,
    color: Optional[str] = None,
    x_title: str = "",
    y_title: str = "",
    height: int = 420,
) -> go.Figure:
    """Create a vertical bar chart."""
    if df.empty or x not in df.columns or y not in df.columns:
        return _empty_figure(title)
    fig = px.bar(
        df,
        x=x,
        y=y,
        color=color,
        color_discrete_sequence=list(config.CHART_SEQUENCE),
    )
    fig.update_traces(marker_line_width=0)
    fig.update_xaxes(title_text=x_title)
    fig.update_yaxes(title_text=y_title)
    return _apply_saas_layout(fig, title=title, subtitle=subtitle, height=height)


def build_horizontal_ranking_chart(
    df: pd.DataFrame,
    label_col: str,
    value_col: str,
    title: str,
    *,
    subtitle: Optional[str] = None,
    value_label: str = "Count",
    color_hex: Optional[str] = None,
    height: int = 460,
) -> go.Figure:
    """Create a sorted horizontal ranking bar chart (highest at top)."""
    if df.empty or label_col not in df.columns or value_col not in df.columns:
        return _empty_figure(title)
    plot_df = df.sort_values(value_col, ascending=True)
    fig = go.Figure(
        go.Bar(
            x=plot_df[value_col],
            y=plot_df[label_col],
            orientation="h",
            marker=dict(color=color_hex or config.COLOR_PALETTE["accent"], line=dict(width=0)),
            hovertemplate=f"<b>%{{y}}</b><br>{value_label}: %{{x:,}}<extra></extra>",
        )
    )
    fig.update_xaxes(title_text=value_label, showgrid=True, gridcolor="#F1F5F9")
    fig.update_yaxes(title_text="", showgrid=False)
    return _apply_saas_layout(fig, title=title, subtitle=subtitle, height=height)


def build_donut_chart(
    df: pd.DataFrame,
    label_col: str,
    value_col: str,
    title: str,
    *,
    subtitle: Optional[str] = None,
    height: int = 380,
) -> go.Figure:
    """Create a restrained SaaS-style donut chart."""
    if df.empty or label_col not in df.columns or value_col not in df.columns:
        return _empty_figure(title)
    fig = go.Figure(
        go.Pie(
            labels=df[label_col],
            values=df[value_col],
            hole=0.58,
            marker=dict(colors=list(config.CHART_SEQUENCE)),
            textinfo="percent+label",
            hovertemplate="<b>%{label}</b><br>Count: %{value:,} (%{percent})<extra></extra>",
        )
    )
    return _apply_saas_layout(fig, title=title, subtitle=subtitle, height=height)


def build_line_chart(
    df: pd.DataFrame,
    x: str,
    y: str,
    title: str,
    *,
    color: Optional[str] = None,
    subtitle: Optional[str] = None,
    x_title: str = "Period",
    y_title: str = "Observed Postings",
    height: int = 420,
) -> go.Figure:
    """Create an interactive line chart with markers."""
    if df.empty or x not in df.columns or y not in df.columns:
        return _empty_figure(title)
    fig = px.line(
        df,
        x=x,
        y=y,
        color=color,
        markers=True,
        color_discrete_sequence=list(config.CHART_SEQUENCE),
    )
    fig.update_traces(line=dict(width=2.2), marker=dict(size=5))
    fig.update_xaxes(title_text=x_title)
    fig.update_yaxes(title_text=y_title)
    return _apply_saas_layout(fig, title=title, subtitle=subtitle, height=height)


_ISO2_TO_ISO3: Dict[str, str] = {
    "US": "USA", "GB": "GBR", "CA": "CAN", "IN": "IND", "DE": "DEU", "FR": "FRA",
    "AU": "AUS", "MX": "MEX", "NL": "NLD", "ES": "ESP", "IT": "ITA", "CN": "CHN",
    "PH": "PHL", "BR": "BRA", "MY": "MYS", "IE": "IRL", "ZA": "ZAF", "ID": "IDN",
    "CH": "CHE", "PL": "POL", "SG": "SGP", "JP": "JPN", "SE": "SWE", "NO": "NOR",
    "DK": "DNK", "FI": "FIN", "BE": "BEL", "AT": "AUT", "PT": "PRT", "IL": "ISR",
    "AE": "ARE", "NZ": "NZL", "KR": "KOR", "RO": "ROU", "CZ": "CZE", "UA": "UKR",
    "AR": "ARG", "CO": "COL", "CL": "CHL", "PE": "PER", "TR": "TUR", "HU": "HUN",
    "GR": "GRC", "BG": "BGR", "HK": "HKG", "TW": "TWN", "VN": "VNM", "TH": "THA",
    "SA": "SAU", "EG": "EGY", "NG": "NGA", "KE": "KEN", "PK": "PAK", "BD": "BGD",
    "LU": "LUX", "SK": "SVK", "RS": "SRB", "HR": "HRV", "EE": "EST", "LT": "LTU",
    "LV": "LVA", "SI": "SVN", "CY": "CYP", "MT": "MLT", "IS": "ISL", "CR": "CRI",
}


def build_choropleth_map(
    df: pd.DataFrame,
    country_col: str,
    value_col: str,
    title: str,
    *,
    iso2_col: str = "country_iso2",
    subtitle: Optional[str] = None,
    height: int = 460,
) -> go.Figure:
    """Create a global choropleth map using ISO-3 codes (zero deprecation warnings)."""
    if df.empty or country_col not in df.columns or value_col not in df.columns:
        return _empty_figure(title)

    plot_df = df.copy()
    if iso2_col in plot_df.columns:
        plot_df["_iso3"] = plot_df[iso2_col].astype(str).str.upper().map(_ISO2_TO_ISO3)
        plot_df = plot_df.loc[plot_df["_iso3"].notna()]
    else:
        plot_df["_iso3"] = None

    if not plot_df.empty and plot_df["_iso3"].notna().any():
        fig = px.choropleth(
            plot_df,
            locations="_iso3",
            locationmode="ISO-3",
            color=value_col,
            color_continuous_scale=["#DBEAFE", "#60A5FA", "#2563EB", "#1E3A8A"],
            hover_name=country_col,
            labels={value_col: "Postings"},
        )
    else:
        return _empty_figure(title, "No ISO-3 mappable countries in current selection.")

    fig.update_geos(
        showframe=False,
        showcoastlines=True,
        coastlinecolor="#CBD5E1",
        projection_type="natural earth",
        bgcolor=config.COLOR_PALETTE["surface"],
    )
    return _apply_saas_layout(fig, title=title, subtitle=subtitle, height=height)


def build_heatmap(
    matrix_df: pd.DataFrame,
    title: str,
    *,
    subtitle: Optional[str] = None,
    x_title: str = "Skill",
    y_title: str = "Role / Country",
    height: int = 480,
) -> go.Figure:
    """Create a heatmap from a cross-tabulated matrix DataFrame."""
    if matrix_df.empty:
        return _empty_figure(title)
    fig = go.Figure(
        go.Heatmap(
            z=matrix_df.values,
            x=list(matrix_df.columns),
            y=list(matrix_df.index),
            colorscale=[[0, "#F8FAFC"], [0.35, "#93C5FD"], [1.0, "#1D4ED8"]],
            hovertemplate="<b>%{y}</b> × <b>%{x}</b><br>Mentions: %{z:,}<extra></extra>",
        )
    )
    fig.update_xaxes(title_text=x_title, tickangle=-35)
    fig.update_yaxes(title_text=y_title, autorange="reversed")
    return _apply_saas_layout(fig, title=title, subtitle=subtitle, height=height)


def build_salary_range_chart(
    df: pd.DataFrame,
    label_col: str,
    currency: str,
    title: str,
    *,
    subtitle: Optional[str] = None,
    height: int = 480,
) -> go.Figure:
    """Create a P25–Median–P75 range dumbbell chart within a single currency."""
    needed = {label_col, "p25_annual", "median_annual", "p75_annual", "sample_size"}
    if df.empty or not needed.issubset(df.columns):
        return _empty_figure(title)

    plot_df = df.sort_values("median_annual", ascending=True)
    fig = go.Figure()

    for row in plot_df.itertuples(index=False):
        label = getattr(row, label_col)
        fig.add_trace(
            go.Scatter(
                x=[row.p25_annual, row.p75_annual],
                y=[label, label],
                mode="lines",
                line=dict(color="#93C5FD", width=5),
                showlegend=False,
                hoverinfo="skip",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=plot_df["median_annual"],
            y=plot_df[label_col],
            mode="markers",
            name=f"Median ({currency})",
            marker=dict(color=config.COLOR_PALETTE["accent"], size=10),
            customdata=plot_df[["p25_annual", "p75_annual", "sample_size"]],
            hovertemplate=(
                "<b>%{y}</b><br>"
                f"Median: {currency} %{{x:,.0f}}<br>"
                f"P25–P75: {currency} %{{customdata[0]:,.0f}} – %{{customdata[1]:,.0f}}<br>"
                "Sample n: %{customdata[2]:,}<extra></extra>"
            ),
        )
    )
    fig.update_xaxes(title_text=f"Annualized Salary ({currency})", showgrid=True, gridcolor="#F1F5F9")
    fig.update_yaxes(title_text="", showgrid=False)
    return _apply_saas_layout(fig, title=title, subtitle=subtitle, height=height)


def build_salary_histogram(
    cohort_df: pd.DataFrame,
    currency: str,
    title: str,
    *,
    subtitle: Optional[str] = None,
    nbins: int = 40,
    height: int = 400,
) -> go.Figure:
    """Create a single-currency annualized salary histogram with median marker."""
    if cohort_df.empty or "annualized_mid" not in cohort_df.columns:
        return _empty_figure(title)
    median_val = float(cohort_df["annualized_mid"].median())
    fig = px.histogram(
        cohort_df,
        x="annualized_mid",
        nbins=nbins,
        color_discrete_sequence=[config.COLOR_PALETTE["accent"]],
    )
    fig.add_vline(
        x=median_val,
        line_dash="dash",
        line_color=config.COLOR_PALETTE["secondary"],
        annotation_text=f"Median: {currency} {median_val:,.0f}",
        annotation_position="top right",
    )
    fig.update_xaxes(title_text=f"Annualized Midpoint Salary ({currency})")
    fig.update_yaxes(title_text="Valid Postings")
    return _apply_saas_layout(fig, title=title, subtitle=subtitle, height=height)


def build_cooccurrence_chart(
    pairs_df: pd.DataFrame,
    title: str,
    *,
    subtitle: Optional[str] = None,
    height: int = 480,
) -> go.Figure:
    """Create a horizontal bar ranking of most frequent skill pairs."""
    if pairs_df.empty or not {"skill_a", "skill_b", "cooccurrence_count"}.issubset(pairs_df.columns):
        return _empty_figure(title)
    plot_df = pairs_df.copy()
    plot_df["pair_label"] = plot_df["skill_a"] + " + " + plot_df["skill_b"]
    return build_horizontal_ranking_chart(
        plot_df,
        label_col="pair_label",
        value_col="cooccurrence_count",
        title=title,
        subtitle=subtitle,
        value_label="Postings with both skills",
        color_hex=config.COLOR_PALETTE["secondary"],
        height=height,
    )
