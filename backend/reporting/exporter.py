"""§14 & P1 #19 Reporting & Deliverables + §14.3 Validation Handoff Package Compiler.
Generates editable Excel (.xlsx with live formulas & methodology/assumption sheets),
editable PowerPoint (.pptx with native embedded editable charts, tables, audience narratives,
section ordering, adjustable branding, evidence classifications, and assumption/methodology appendices),
CSV, JSON, and Newton-compatible Validation Packages."""
from __future__ import annotations

import csv
import io
import json
from typing import Any

from fastapi import HTTPException
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE
from pptx.util import Inches, Pt

from backend.core.models import utc_now_iso
from backend.core.permissions import assert_project_access
from backend.ingestion.service import get_dataset_detail
from backend.storage.database import db


DEFAULT_NAVY_HEX = "0F2942"
DEFAULT_BLUE_HEX = "1D4ED8"
LIGHT_BG_HEX = "F1F5F9"


def _hex_to_rgb(hex_str: str, fallback: tuple[int, int, int]) -> RGBColor:
    cleaned = (hex_str or "").strip().lstrip("#")
    if len(cleaned) == 6:
        try:
            return RGBColor(int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16))
        except ValueError:
            pass
    return RGBColor(*fallback)


def get_analysis_by_id(analysis_id: str, active_project_id: str | None = None) -> dict[str, Any]:
    with db.connect() as conn:
        row = conn.execute("SELECT * FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail=f"Analysis '{analysis_id}' not found.")
        assert_project_access(row["project_id"], active_project_id, f"analysis '{analysis_id}'")
        return json.loads(row["result_json"])


def _audience_narrative(res: dict[str, Any], audience: str) -> str:
    """Tailor summary emphasis for Executive, Practitioner, or Technical audience using strictly verified fields."""
    base = res.get("executive_summary", "")
    implications = res.get("business_implications") or []
    actions = [a.get("action", "") for a in (res.get("recommended_actions") or []) if a.get("action")]
    meth = res.get("methodology") or {}

    if audience == "Practitioner":
        extra = f" Key next step: {actions[0]}" if actions else ""
        return f"{base}{extra}"
    if audience == "Technical":
        checks = meth.get("quality_checks") or []
        passed = sum(1 for c in checks if c.get("passed"))
        return (
            f"{base} [Method: {meth.get('method_name', '')} via {meth.get('library', '')}; "
            f"n={meth.get('row_count_used', 0):,}; quality checks passed: {passed}/{len(checks)}; "
            f"classification: {res.get('classification', '')}]"
        )
    # Executive default: crisp headline + business implication
    extra = f" Business implication: {implications[0]}" if implications else ""
    return f"{base}{extra}"


def _extract_chart_series_for_pptx(chart_spec: dict[str, Any]) -> tuple[list[str], list[tuple[str, list[float]]], Any] | None:
    """Parse an ECharts ChartSpec into native PowerPoint CategoryChartData series."""
    opt = chart_spec.get("echarts_option") or chart_spec.get("option") or {}
    series_list = opt.get("series") or []
    if not series_list:
        return None

    x_ax = opt.get("xAxis") or {}
    y_ax = opt.get("yAxis") or {}
    if isinstance(x_ax, list):
        x_ax = x_ax[0] if x_ax else {}
    if isinstance(y_ax, list):
        y_ax = y_ax[0] if y_ax else {}

    is_horizontal = y_ax.get("type") == "category" and isinstance(y_ax.get("data"), list)
    categories_raw = y_ax.get("data") if is_horizontal else x_ax.get("data")
    if not isinstance(categories_raw, list) or not categories_raw:
        return None

    # Limit to top 24 categories so embedded charts remain clean & legible
    categories = [str(c)[:28] for c in categories_raw[:24]]
    parsed_series: list[tuple[str, list[float]]] = []
    chart_type = XL_CHART_TYPE.BAR_CLUSTERED if is_horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED

    for s in series_list[:4]:
        s_type = (s.get("type") or "bar").lower()
        if s_type == "line" and not is_horizontal:
            chart_type = XL_CHART_TYPE.LINE
        elif s_type == "scatter":
            continue
        raw_data = s.get("data") or []
        if not isinstance(raw_data, list):
            continue
        vals: list[float] = []
        valid_any = False
        for item in raw_data[: len(categories)]:
            v = item.get("value") if isinstance(item, dict) else item
            if isinstance(v, (int, float)):
                vals.append(float(v))
                valid_any = True
            else:
                vals.append(0.0)
        if valid_any and len(vals) == len(categories):
            parsed_series.append((str(s.get("name") or "Series")[:28], vals))

    if not parsed_series:
        return None
    return categories, parsed_series, chart_type


def build_validation_package(analysis_id: str, active_project_id: str | None = None) -> dict[str, Any]:
    """§14.3 Self-contained Validation Handoff Package for independent review (e.g., Newton Research / data scientist)."""
    res = get_analysis_by_id(analysis_id, active_project_id=active_project_id)
    ds = get_dataset_detail(res["dataset_id"])
    meth = res["methodology"]
    return {
        "schema_version": "isaac.validation_package.v2",
        "exported_at": utc_now_iso(),
        "target_validators": ["Newton Research", "Internal Marketing Science Review"],
        "original_question": res.get("question", ""),
        "analysis_id": res["analysis_id"],
        "evidentiary_classification": res["classification"],
        "reasoning_mode": res.get("reasoning_mode", "deterministic_fallback"),
        "applied_context": res.get("applied_context", {}),
        "disclosed_assumptions": res.get("assumptions", []),
        "dataset_reference": {
            "dataset_id": ds["id"],
            "name": ds["name"],
            "row_count": ds["row_count"],
            "column_count": ds["column_count"],
            "date_range": [ds.get("date_min"), ds.get("date_max")],
            "lineage": ds.get("lineage", {}),
        },
        "column_mappings": ds.get("mappings", []),
        "methodology": {
            "method_id": meth["method_id"],
            "method_name": meth["method_name"],
            "library": meth["library"],
            "function_ref": meth["function_ref"],
            "code_reference": meth.get("code_reference", ""),
            "parameters": meth.get("parameters", {}),
            "transformations": meth.get("transformations", []),
            "assumptions": meth.get("assumptions", []),
            "limitations": meth.get("limitations", []),
            "provenance_hash": meth.get("provenance_hash", ""),
        },
        "diagnostics_and_quality_checks": {
            "diagnostics": meth.get("diagnostics", {}),
            "quality_checks": meth.get("quality_checks", []),
            "numerical_verification": res.get("numerical_verification", {}),
            "warnings": res.get("warnings", []),
            "advanced_science_metadata": (res.get("applied_context") or {}).get("newton_science_metadata", {}),
        },
        "verified_results": {
            "executive_summary": res["executive_summary"],
            "headline_metrics": res.get("headline_metrics", []),
            "tables": res.get("tables", []),
        },
    }


def export_analysis_excel(
    analysis_ids: list[str],
    title: str = "Isaac Analytical Report",
    audience: str = "Executive",
    commentary: str = "",
    active_project_id: str | None = None,
    primary_hex: str = DEFAULT_NAVY_HEX,
    section_commentaries: dict[str, str] | None = None,
) -> bytes:
    """Compile an editable Excel workbook with audience narratives, supporting tables, live Excel formulas, and Methodology/Assumptions tabs."""
    wb = Workbook()
    ws = wb.active
    ws.title = "Executive Summary"

    brand_hex = (primary_hex or DEFAULT_NAVY_HEX).strip().lstrip("#")
    if len(brand_hex) != 6:
        brand_hex = DEFAULT_NAVY_HEX

    navy_fill = PatternFill(start_color=brand_hex, end_color=brand_hex, fill_type="solid")
    sub_fill = PatternFill(start_color=LIGHT_BG_HEX, end_color=LIGHT_BG_HEX, fill_type="solid")
    title_font = Font(name="Calibri", size=16, bold=True, color="FFFFFF")
    hdr_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    bold_font = Font(name="Calibri", size=11, bold=True, color=brand_hex)

    ws.merge_cells("A1:F1")
    ws["A1"] = f"{title} ({audience} View)"
    ws["A1"].font = title_font
    ws["A1"].fill = navy_fill
    ws["A1"].alignment = Alignment(vertical="center", horizontal="left")
    ws.row_dimensions[1].height = 30

    ws["A2"] = f"Generated by Isaac — Always On Analytics | {utc_now_iso()[:19]}Z"
    ws["A2"].font = Font(name="Calibri", size=9, italic=True, color="475569")

    row_ptr = 4
    if commentary.strip():
        ws[f"A{row_ptr}"] = "Analyst Commentary"
        ws[f"A{row_ptr}"].font = bold_font
        ws[f"B{row_ptr}"] = commentary.strip()
        row_ptr += 2

    analyses = [get_analysis_by_id(aid, active_project_id=active_project_id) for aid in analysis_ids]
    section_commentaries = section_commentaries or {}

    # Dedicated Methodology & Assumptions Appendix sheet
    app_ws = wb.create_sheet(title="Methodology & Assumptions")
    app_headers = ["Section", "Analysis Title", "Method", "Library", "Classification", "Rows Used", "Filters Applied", "Assumption / Disclosure", "Source", "Provenance Hash"]
    for c_i, h in enumerate(app_headers, start=1):
        cell = app_ws.cell(row=1, column=c_i, value=h)
        cell.font = hdr_font
        cell.fill = navy_fill
    app_row = 2

    for idx, res in enumerate(analyses, start=1):
        ws[f"A{row_ptr}"] = f"{idx}. {res['title']}"
        ws[f"A{row_ptr}"].font = bold_font
        ws[f"E{row_ptr}"] = f"Evidence: {res['classification']}"
        ws[f"F{row_ptr}"] = f"Reasoning: {res.get('reasoning_mode', 'deterministic_fallback')}"
        row_ptr += 1

        ws.merge_cells(start_row=row_ptr, start_column=1, end_row=row_ptr, end_column=6)
        ws.cell(row=row_ptr, column=1, value=_audience_narrative(res, audience)).alignment = Alignment(wrap_text=True)
        ws.row_dimensions[row_ptr].height = 48
        row_ptr += 1

        sec_note = section_commentaries.get(res["analysis_id"], "").strip()
        if sec_note:
            ws.cell(row=row_ptr, column=1, value="Section Note").font = bold_font
            ws.cell(row=row_ptr, column=2, value=sec_note)
            row_ptr += 1

        # Applied filters disclosure
        filter_sum = (res.get("applied_context") or {}).get("filter_summary", "All dataset rows")
        ws.cell(row=row_ptr, column=1, value="Scope & Filters").fill = sub_fill
        ws.cell(row=row_ptr, column=2, value=filter_sum)
        row_ptr += 1

        # Headline Metrics mini-table (exact parity with application)
        for m in res.get("headline_metrics", []):
            ws.cell(row=row_ptr, column=1, value=m["label"]).fill = sub_fill
            ws.cell(row=row_ptr, column=2, value=m["formatted"])
            ws.cell(row=row_ptr, column=3, value=m["value"] if isinstance(m["value"], (int, float)) else str(m["value"]))
            ws.cell(row=row_ptr, column=4, value=m["classification"])
            row_ptr += 1

        if audience in ("Practitioner", "Technical"):
            for act in res.get("recommended_actions", []):
                ws.cell(row=row_ptr, column=1, value="Recommended Action")
                ws.cell(row=row_ptr, column=2, value=act.get("action", ""))
                row_ptr += 1
        row_ptr += 1

        # Append to Methodology & Assumptions sheet
        meth = res["methodology"]
        assumps = res.get("assumptions") or []
        if assumps:
            for a in assumps:
                app_ws.cell(row=app_row, column=1, value=idx)
                app_ws.cell(row=app_row, column=2, value=res["title"])
                app_ws.cell(row=app_row, column=3, value=meth["method_name"])
                app_ws.cell(row=app_row, column=4, value=meth["library"])
                app_ws.cell(row=app_row, column=5, value=res["classification"])
                app_ws.cell(row=app_row, column=6, value=meth["row_count_used"])
                app_ws.cell(row=app_row, column=7, value=filter_sum)
                app_ws.cell(row=app_row, column=8, value=f"{a.get('name')} = {a.get('value')} ({a.get('rationale', '')})")
                app_ws.cell(row=app_row, column=9, value=a.get("source", ""))
                app_ws.cell(row=app_row, column=10, value=meth.get("provenance_hash", ""))
                app_row += 1
        else:
            app_ws.cell(row=app_row, column=1, value=idx)
            app_ws.cell(row=app_row, column=2, value=res["title"])
            app_ws.cell(row=app_row, column=3, value=meth["method_name"])
            app_ws.cell(row=app_row, column=4, value=meth["library"])
            app_ws.cell(row=app_row, column=5, value=res["classification"])
            app_ws.cell(row=app_row, column=6, value=meth["row_count_used"])
            app_ws.cell(row=app_row, column=7, value=filter_sum)
            app_ws.cell(row=app_row, column=8, value="None (purely observed/estimated from data)")
            app_ws.cell(row=app_row, column=9, value="observed_data")
            app_ws.cell(row=app_row, column=10, value=meth.get("provenance_hash", ""))
            app_row += 1

        # Supporting calculation tables with live Excel SUM/AVERAGE + derived ROAS formulas
        for t_idx, tbl in enumerate(res.get("tables", [])[:3], start=1):
            sheet_name = f"Data_{idx}_{t_idx}"[:31]
            tws = wb.create_sheet(title=sheet_name)
            cols = tbl.get("columns", [])
            rows_data = tbl.get("rows", [])
            tws["A1"] = tbl.get("title", sheet_name)
            tws["A1"].font = bold_font
            for c_i, col in enumerate(cols, start=1):
                cell = tws.cell(row=3, column=c_i, value=col)
                cell.font = hdr_font
                cell.fill = navy_fill
            for r_i, r_obj in enumerate(rows_data, start=4):
                for c_i, col in enumerate(cols, start=1):
                    tws.cell(row=r_i, column=c_i, value=r_obj.get(col))
            if rows_data:
                tot_row = 4 + len(rows_data)
                tws.cell(row=tot_row, column=1, value="Formula Total / Avg").font = bold_font
                spend_col_ltr = None
                rev_col_ltr = None
                for c_i, col in enumerate(cols, start=1):
                    col_ltr = get_column_letter(c_i)
                    clow = col.lower()
                    if "spend" in clow and not spend_col_ltr:
                        spend_col_ltr = col_ltr
                    if ("revenue" in clow or "sales" in clow) and not rev_col_ltr:
                        rev_col_ltr = col_ltr
                    if c_i == 1:
                        continue
                    sample_val = next((r.get(col) for r in rows_data if r.get(col) is not None), None)
                    if isinstance(sample_val, (int, float)):
                        if clow == "roas" and spend_col_ltr and rev_col_ltr:
                            f_cell = tws.cell(row=tot_row, column=c_i, value=f"=IF({spend_col_ltr}{tot_row}>0,{rev_col_ltr}{tot_row}/{spend_col_ltr}{tot_row},0)")
                        else:
                            is_rate = any(tok in clow for tok in ("pct", "rate", "roas", "index", "r2", "rmse", "p_value", "ctr", "cvr", "avg", "mean", "alpha"))
                            fn = "AVERAGE" if is_rate else "SUM"
                            f_cell = tws.cell(row=tot_row, column=c_i, value=f"={fn}({col_ltr}4:{col_ltr}{tot_row - 1})")
                        f_cell.font = bold_font
                        f_cell.fill = sub_fill
            for c_i in range(1, len(cols) + 1):
                tws.column_dimensions[get_column_letter(c_i)].width = 18

    for c_i in range(1, 7):
        ws.column_dimensions[get_column_letter(c_i)].width = 24
    for c_i in range(1, 11):
        app_ws.column_dimensions[get_column_letter(c_i)].width = 22

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def export_analysis_pptx(
    analysis_ids: list[str],
    title: str = "Isaac — Always On Analytics Brief",
    audience: str = "Executive",
    commentary: str = "",
    brand_name: str = "Isaac — Always On Analytics",
    active_project_id: str | None = None,
    primary_hex: str = DEFAULT_NAVY_HEX,
    accent_hex: str = DEFAULT_BLUE_HEX,
    include_methodology_appendix: bool = True,
    section_commentaries: dict[str, str] | None = None,
) -> bytes:
    """Compile an editable PowerPoint (.pptx) deck with embedded native editable charts,
    editable tables, audience narratives, branding, evidence badges, and methodology/assumption appendices."""
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    navy = _hex_to_rgb(primary_hex, (0x0F, 0x29, 0x42))
    blue = _hex_to_rgb(accent_hex, (0x1D, 0x4E, 0xD8))
    slate = RGBColor(0x47, 0x55, 0x69)
    white = RGBColor(0xFF, 0xFF, 0xFF)
    light_bg = RGBColor(0xF1, 0xF5, 0xF9)

    # Slide 1: Cover
    s1 = prs.slides.add_slide(blank_layout)
    bg = s1.shapes.add_shape(1, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = navy
    bg.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.9), Inches(2.0), Inches(11.5), Inches(3.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(36)
    p.font.bold = True
    p.font.color.rgb = white

    p2 = tf.add_paragraph()
    p2.text = f"{brand_name}  |  {audience} Deliverable  |  {utc_now_iso()[:10]}"
    p2.font.size = Pt(16)
    p2.font.color.rgb = RGBColor(0xBF, 0xDB, 0xFE)

    if commentary.strip():
        p3 = tf.add_paragraph()
        p3.text = f"\n{commentary.strip()}"
        p3.font.size = Pt(13)
        p3.font.color.rgb = white

    analyses = [get_analysis_by_id(aid, active_project_id=active_project_id) for aid in analysis_ids]
    section_commentaries = section_commentaries or {}

    for res in analyses:
        slide = prs.slides.add_slide(blank_layout)
        # Top branded bar
        bar = slide.shapes.add_shape(1, Inches(0), Inches(0), Inches(13.333), Inches(0.82))
        bar.fill.solid()
        bar.fill.fore_color.rgb = navy
        bar.line.fill.background()

        hdr = slide.shapes.add_textbox(Inches(0.55), Inches(0.16), Inches(9.7), Inches(0.5))
        hp = hdr.text_frame.paragraphs[0]
        hp.text = res["title"]
        hp.font.size = Pt(19)
        hp.font.bold = True
        hp.font.color.rgb = white

        badge = slide.shapes.add_textbox(Inches(10.2), Inches(0.22), Inches(2.7), Inches(0.4))
        bp = badge.text_frame.paragraphs[0]
        bp.text = f"[{res['classification']}]"
        bp.font.size = Pt(11)
        bp.font.bold = True
        bp.font.color.rgb = RGBColor(0x93, 0xC5, 0xFD)

        # Audience-tailored Executive Summary Box
        sum_box = slide.shapes.add_textbox(Inches(0.55), Inches(0.95), Inches(12.2), Inches(0.95))
        stf = sum_box.text_frame
        stf.word_wrap = True
        sp = stf.paragraphs[0]
        narrative = _audience_narrative(res, audience)
        sec_note = section_commentaries.get(res["analysis_id"], "").strip()
        sp.text = f"{narrative}  Note: {sec_note}" if sec_note else narrative
        sp.font.size = Pt(11.5)
        sp.font.color.rgb = navy

        # KPI Strip (exact numeric parity)
        kpis = res.get("headline_metrics", [])[:4]
        for idx, k in enumerate(kpis):
            left = Inches(0.55 + idx * 3.08)
            card = slide.shapes.add_shape(1, left, Inches(1.98), Inches(2.92), Inches(0.92))
            card.fill.solid()
            card.fill.fore_color.rgb = light_bg
            card.line.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)
            kt = slide.shapes.add_textbox(left + Inches(0.12), Inches(2.04), Inches(2.68), Inches(0.8))
            ktf = kt.text_frame
            ktf.word_wrap = True
            kp1 = ktf.paragraphs[0]
            kp1.text = str(k["label"])[:34]
            kp1.font.size = Pt(9.5)
            kp1.font.color.rgb = slate
            kp2 = ktf.add_paragraph()
            kp2.text = str(k["formatted"])
            kp2.font.size = Pt(16)
            kp2.font.bold = True
            kp2.font.color.rgb = blue

        # Middle Body: Embed native editable PowerPoint Chart (left) + Native editable Table (right or full-width)
        chart_parsed = None
        for c_spec in res.get("charts", []):
            chart_parsed = _extract_chart_series_for_pptx(c_spec)
            if chart_parsed:
                break

        tables = res.get("tables", [])
        has_table = bool(tables and tables[0].get("columns") and tables[0].get("rows"))

        if chart_parsed:
            cats, series_list, xl_type = chart_parsed
            chart_data = CategoryChartData()
            chart_data.categories = cats
            for s_name, s_vals in series_list:
                chart_data.add_series(s_name, s_vals)
            chart_width = Inches(6.2) if has_table else Inches(12.2)
            graphic_frame = slide.shapes.add_chart(
                xl_type, Inches(0.55), Inches(3.05), chart_width, Inches(3.35), chart_data
            )
            chart_obj = graphic_frame.chart
            chart_obj.has_legend = len(series_list) > 1

        if has_table:
            tbl = tables[0]
            max_cols = 4 if chart_parsed else 6
            cols = tbl.get("columns", [])[:max_cols]
            rows_data = tbl.get("rows", [])[:7]
            tbl_left = Inches(6.95) if chart_parsed else Inches(0.55)
            tbl_width = Inches(5.85) if chart_parsed else Inches(12.2)
            shape_tbl = slide.shapes.add_table(len(rows_data) + 1, len(cols), tbl_left, Inches(3.05), tbl_width, Inches(3.35)).table
            for c_i, c_name in enumerate(cols):
                cell = shape_tbl.cell(0, c_i)
                cell.text = str(c_name)[:20]
                cell.fill.solid()
                cell.fill.fore_color.rgb = navy
                cell.text_frame.paragraphs[0].font.size = Pt(9)
                cell.text_frame.paragraphs[0].font.bold = True
                cell.text_frame.paragraphs[0].font.color.rgb = white
            for r_i, r_obj in enumerate(rows_data, start=1):
                for c_i, c_name in enumerate(cols):
                    cell = shape_tbl.cell(r_i, c_i)
                    val = r_obj.get(c_name)
                    cell.text = "" if val is None else str(val)[:28]
                    cell.text_frame.paragraphs[0].font.size = Pt(8.5)
                    cell.text_frame.paragraphs[0].font.color.rgb = navy

        # Footer: Applied filters + Recommendations or Technical provenance
        foot = slide.shapes.add_textbox(Inches(0.55), Inches(6.52), Inches(12.2), Inches(0.82))
        ftf = foot.text_frame
        ftf.word_wrap = True
        fp = ftf.paragraphs[0]
        filter_sum = (res.get("applied_context") or {}).get("filter_summary", "All rows")
        if audience == "Technical":
            meth = res["methodology"]
            fp.text = f"Scope: {filter_sum} | Method: {meth['method_name']} ({meth['library']}) | Rows: {meth['row_count_used']:,} | Hash: {meth.get('provenance_hash', '')}"
        else:
            acts = [a.get("action", "") for a in res.get("recommended_actions", [])[:2]]
            fp.text = f"Scope: {filter_sum}  |  Recommended Actions: " + (" ; ".join(acts) if acts else "Review methodology and run Scenario Lab.")
        fp.font.size = Pt(9.5)
        fp.font.color.rgb = slate

    # Optional Methodology & Assumption Disclosures Appendix Slide
    if include_methodology_appendix and analyses:
        app_slide = prs.slides.add_slide(blank_layout)
        bar = app_slide.shapes.add_shape(1, Inches(0), Inches(0), Inches(13.333), Inches(0.82))
        bar.fill.solid()
        bar.fill.fore_color.rgb = navy
        bar.line.fill.background()

        ahdr = app_slide.shapes.add_textbox(Inches(0.55), Inches(0.18), Inches(12.0), Inches(0.5))
        ahp = ahdr.text_frame.paragraphs[0]
        ahp.text = "Appendix — Methodology, Evidence Classifications & Disclosed Assumptions"
        ahp.font.size = Pt(18)
        ahp.font.bold = True
        ahp.font.color.rgb = white

        app_rows = []
        for res in analyses[:8]:
            meth = res["methodology"]
            assumps = res.get("assumptions") or []
            assump_txt = "; ".join(f"{a.get('name')}={a.get('value')}" for a in assumps[:3]) if assumps else "Observed / estimated from data"
            app_rows.append((
                res["title"][:32],
                meth["method_name"][:28],
                res["classification"],
                f"{meth['row_count_used']:,}",
                assump_txt[:48],
            ))
        atbl = app_slide.shapes.add_table(len(app_rows) + 1, 5, Inches(0.55), Inches(1.1), Inches(12.2), Inches(5.6)).table
        for c_i, h in enumerate(["Analysis", "Methodology", "Evidence Class", "Rows", "Disclosed Assumptions"]):
            cell = atbl.cell(0, c_i)
            cell.text = h
            cell.fill.solid()
            cell.fill.fore_color.rgb = navy
            cell.text_frame.paragraphs[0].font.size = Pt(10)
            cell.text_frame.paragraphs[0].font.bold = True
            cell.text_frame.paragraphs[0].font.color.rgb = white
        for r_i, r_tup in enumerate(app_rows, start=1):
            for c_i, val in enumerate(r_tup):
                cell = atbl.cell(r_i, c_i)
                cell.text = str(val)
                cell.text_frame.paragraphs[0].font.size = Pt(9)
                cell.text_frame.paragraphs[0].font.color.rgb = navy

    buf = io.BytesIO()
    prs.save(buf)
    return buf.getvalue()


def export_analysis_csv(analysis_id: str, active_project_id: str | None = None) -> bytes:
    res = get_analysis_by_id(analysis_id, active_project_id=active_project_id)
    tables = res.get("tables", [])
    buf = io.StringIO()
    writer = csv.writer(buf)
    if tables:
        tbl = tables[0]
        cols = tbl.get("columns", [])
        writer.writerow(cols)
        for r in tbl.get("rows", []):
            writer.writerow([r.get(c) for c in cols])
    else:
        writer.writerow(["metric", "value", "classification"])
        for m in res.get("headline_metrics", []):
            writer.writerow([m["label"], m["formatted"], m["classification"]])
    return buf.getvalue().encode("utf-8")
