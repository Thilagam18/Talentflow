"""ReportLab PDF intelligence report generator for TalentFlow AI.

Produces clean, executive A4 PDF briefings with vector bar charts, structured
KPI tables, selected filter disclosures, dataset provenance/licenses, and
analytical limitations. Zero external browser/kaleido dependencies required.
"""

from __future__ import annotations

import io
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd
from reportlab.graphics.charts.barcharts import HorizontalBarChart
from reportlab.graphics.shapes import Drawing, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

import config

_NAVY = colors.HexColor("#0F172A")
_BLUE = colors.HexColor("#2563EB")
_TEAL = colors.HexColor("#0D9488")
_SLATE = colors.HexColor("#475569")
_MUTED = colors.HexColor("#64748B")
_BORDER = colors.HexColor("#E2E8F0")
_BG_LIGHT = colors.HexColor("#F8FAFC")


def _styles() -> Dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "eyebrow": ParagraphStyle(
            "TF_Eyebrow",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8,
            textColor=_BLUE,
            spaceAfter=3,
        ),
        "title": ParagraphStyle(
            "TF_Title",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=20,
            leading=24,
            textColor=_NAVY,
            alignment=0,
            spaceAfter=4,
        ),
        "subtitle": ParagraphStyle(
            "TF_Subtitle",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=10,
            leading=14,
            textColor=_SLATE,
            spaceAfter=10,
        ),
        "h2": ParagraphStyle(
            "TF_H2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=12.5,
            textColor=_NAVY,
            spaceBefore=12,
            spaceAfter=5,
        ),
        "body": ParagraphStyle(
            "TF_Body",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9,
            leading=13,
            textColor=_SLATE,
            spaceAfter=5,
        ),
        "small": ParagraphStyle(
            "TF_Small",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8,
            leading=11,
            textColor=_MUTED,
        ),
        "kpi_label": ParagraphStyle(
            "TF_KpiLabel",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=7.5,
            textColor=_MUTED,
            alignment=1,
        ),
        "kpi_value": ParagraphStyle(
            "TF_KpiValue",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=13,
            textColor=_NAVY,
            alignment=1,
        ),
    }


def _kpi_table(kpis: Sequence[Tuple[str, str]], styles: Dict[str, ParagraphStyle]) -> Table:
    if not kpis:
        return Table([[""]])
    cells = [
        [Paragraph(f"<b>{lbl}</b>", styles["kpi_label"]) for lbl, _ in kpis],
        [Paragraph(f"<b>{val}</b>", styles["kpi_value"]) for _, val in kpis],
    ]
    col_width = (A4[0] - 3.6 * cm) / max(len(kpis), 1)
    tbl = Table(cells, colWidths=[col_width] * len(kpis))
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), _BG_LIGHT),
                ("BOX", (0, 0), (-1, -1), 0.75, _BORDER),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, _BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    return tbl


def _styled_df_table(df: pd.DataFrame, max_rows: int = 12) -> Table:
    sub = df.head(max_rows).copy()
    headers = [str(c).replace("_", " ").title() for c in sub.columns]
    rows = [headers]
    for r in sub.itertuples(index=False, name=None):
        formatted_row = []
        for val in r:
            if isinstance(val, float):
                formatted_row.append(f"{val:,.2f}" if abs(val) < 1e6 else f"{val:,.0f}")
            elif isinstance(val, int):
                formatted_row.append(f"{val:,}")
            else:
                text = str(val) if val is not None else "—"
                formatted_row.append(text[:48] + ("…" if len(text) > 48 else ""))
        rows.append(formatted_row)

    total_w = A4[0] - 3.6 * cm
    col_w = total_w / max(len(headers), 1)
    tbl = Table(rows, colWidths=[col_w] * len(headers), repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), _NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 7.5),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 1), (-1, -1), 7.5),
                ("TEXTCOLOR", (0, 1), (-1, -1), _SLATE),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, _BG_LIGHT]),
                ("GRID", (0, 0), (-1, -1), 0.4, _BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return tbl


def _vector_bar_chart(
    title: str,
    labels: List[str],
    values: List[float],
    *,
    bar_color=None,
) -> Drawing:
    """Create a razor-sharp vector horizontal bar chart using ReportLab shapes."""
    width = A4[0] - 3.6 * cm
    height = max(145, 22 * min(len(labels), 10) + 45)
    drawing = Drawing(width, height)
    drawing.add(String(0, height - 12, title, fontName="Helvetica-Bold", fontSize=9.5, fillColor=_NAVY))

    if not labels or not values:
        return drawing

    pairs = list(zip(labels[:10], values[:10]))[::-1]
    chart_labels = [lbl[:28] + ("…" if len(lbl) > 28 else "") for lbl, _ in pairs]
    chart_vals = [float(v) for _, v in pairs]

    bc = HorizontalBarChart()
    bc.x = 135
    bc.y = 18
    bc.width = width - 160
    bc.height = height - 42
    bc.data = [chart_vals]
    bc.categoryAxis.categoryNames = chart_labels
    bc.categoryAxis.labels.fontName = "Helvetica"
    bc.categoryAxis.labels.fontSize = 7.2
    bc.categoryAxis.labels.fillColor = _SLATE
    bc.valueAxis.valueMin = 0
    bc.valueAxis.labels.fontName = "Helvetica"
    bc.valueAxis.labels.fontSize = 7
    bc.valueAxis.labels.fillColor = _MUTED
    bc.bars[0].fillColor = bar_color or _BLUE
    bc.bars[0].strokeColor = None
    drawing.add(bc)
    return drawing


def _safe_text(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def generate_pdf_report(
    *,
    report_title: str,
    subtitle: str,
    filters: Dict[str, str],
    kpis: Sequence[Tuple[str, str]],
    sections: Sequence[Dict[str, object]],
    sources_df: Optional[pd.DataFrame] = None,
    limitations: Sequence[str] = (),
    save_filename: Optional[str] = None,
) -> Tuple[bytes, Optional[Path]]:
    """Build a polished A4 PDF report and return `(pdf_bytes, saved_path)`.

    Each entry in `sections` may contain:
    - `heading`: str
    - `summary`: optional str
    - `table`: optional pd.DataFrame
    - `max_rows`: optional int (default 12)
    - `chart`: optional dict(`title`, `labels`, `values`, `color`="blue"|"teal")
    """
    styles = _styles()
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.6 * cm,
        bottomMargin=1.6 * cm,
        title=report_title,
        author=config.APP_NAME,
    )

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    story = [
        Paragraph(_safe_text(f"{config.APP_NAME.upper()}  ·  INTELLIGENCE BRIEFING"), styles["eyebrow"]),
        Paragraph(_safe_text(report_title), styles["title"]),
        Paragraph(_safe_text(subtitle), styles["subtitle"]),
        Paragraph(
            _safe_text(f"Generated: {generated_at}   |   Platform Version: {config.APP_VERSION}"),
            styles["small"],
        ),
        Spacer(1, 6),
        HRFlowable(width="100%", thickness=1, color=_BORDER, spaceAfter=10),
    ]

    if filters:
        flt_txt = "  |  ".join(f"<b>{_safe_text(k)}:</b> {_safe_text(v)}" for k, v in filters.items())
        story.append(Paragraph(f"<b>Selected Filters —</b> {flt_txt}", styles["body"]))
        story.append(Spacer(1, 6))

    if kpis:
        story.append(_kpi_table(kpis, styles))
        story.append(Spacer(1, 10))

    for sec in sections:
        heading = str(sec.get("heading", ""))
        if heading:
            story.append(Paragraph(_safe_text(heading), styles["h2"]))
        summary = sec.get("summary")
        if summary:
            story.append(Paragraph(_safe_text(str(summary)), styles["body"]))
        chart_spec = sec.get("chart")
        if isinstance(chart_spec, dict) and chart_spec.get("labels"):
            bar_col = _TEAL if chart_spec.get("color") == "teal" else _BLUE
            story.append(
                _vector_bar_chart(
                    str(chart_spec.get("title", "")),
                    list(chart_spec["labels"]),
                    list(chart_spec["values"]),
                    bar_color=bar_col,
                )
            )
            story.append(Spacer(1, 8))
        tbl_df = sec.get("table")
        if isinstance(tbl_df, pd.DataFrame) and not tbl_df.empty:
            story.append(_styled_df_table(tbl_df, max_rows=int(sec.get("max_rows", 12))))
            story.append(Spacer(1, 8))

    if sources_df is not None and not sources_df.empty:
        story.append(Paragraph("Dataset Provenance &amp; Licenses", styles["h2"]))
        cols = [c for c in ("name", "status", "license", "version", "record_count") if c in sources_df.columns]
        if cols:
            story.append(_styled_df_table(sources_df[cols], max_rows=10))
            story.append(Spacer(1, 8))

    if limitations:
        story.append(Paragraph("Data Limitations &amp; Methodology Notes", styles["h2"]))
        for item in limitations:
            story.append(Paragraph(f"• {_safe_text(item)}", styles["body"]))

    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", thickness=0.5, color=_BORDER, spaceAfter=6))
    story.append(
        Paragraph(
            _safe_text(
                f"{config.APP_NAME} — Built strictly from verified public datasets. "
                "No fabricated metrics, salaries, or employment forecasts are included."
            ),
            styles["small"],
        )
    )

    doc.build(story)
    pdf_bytes = buffer.getvalue()

    saved_path: Optional[Path] = None
    if save_filename:
        config.REPORTS_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        safe_name = Path(save_filename).name
        if not safe_name.lower().endswith(".pdf"):
            safe_name += ".pdf"
        saved_path = config.REPORTS_OUTPUT_DIR / safe_name
        saved_path.write_bytes(pdf_bytes)

    return pdf_bytes, saved_path
