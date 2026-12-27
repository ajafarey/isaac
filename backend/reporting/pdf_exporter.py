"""Priority 5 — Pure-Python Direct Native PDF 1.4 Report Exporter (Zero OS Binary Dependencies).
Produces multi-page, corporate-styled executive PDF deliverables (Isaac Navy/Blue/White palette)
with verified KPI metrics, audience-specific narratives, data tables, evidentiary classifications,
disclosed assumptions, and methodology provenance—compatible with both Windows and Cloud Run Linux."""
from __future__ import annotations

import textwrap
from typing import Any

from backend.core.models import utc_now_iso
from backend.reporting.exporter import _audience_narrative, get_analysis_by_id


PAGE_W = 612.0  # US Letter width (pt)
PAGE_H = 792.0  # US Letter height (pt)
MARGIN_X = 44.0
MARGIN_BOTTOM = 48.0
CONTENT_W = PAGE_W - 2.0 * MARGIN_X


def _pdf_escape(text: str) -> str:
    """Escape text for PDF WinAnsiEncoding string literals."""
    s = (
        str(text or "")
        .replace("\u2014", "--")
        .replace("\u2013", "-")
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2192", "->")
        .replace("\u00b2", "^2")
        .replace("\u2265", ">=")
        .replace("\u2264", "<=")
        .replace("\u2022", "*")
        .replace("\u00d7", "x")
    )
    cleaned = "".join(ch if 32 <= ord(ch) <= 126 else " " for ch in s)
    return cleaned.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _hex_to_rgb01(hex_str: str, default: tuple[float, float, float]) -> tuple[float, float, float]:
    h = (hex_str or "").strip().lstrip("#")
    if len(h) == 6:
        try:
            return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)
        except ValueError:
            pass
    return default


class _PdfDocBuilder:
    def __init__(self, primary_hex: str = "0F2942", accent_hex: str = "1D4ED8") -> None:
        self.pages: list[list[str]] = []
        self.y = PAGE_H - 44.0
        self.navy = _hex_to_rgb01(primary_hex, (0.059, 0.161, 0.259))
        self.blue = _hex_to_rgb01(accent_hex, (0.114, 0.306, 0.847))
        self.slate = (0.28, 0.33, 0.41)
        self.light_bg = (0.945, 0.961, 0.976)
        self.border = (0.82, 0.86, 0.90)
        self.new_page()

    @property
    def cur(self) -> list[str]:
        return self.pages[-1]

    def new_page(self) -> None:
        self.pages.append([])
        self.y = PAGE_H - 46.0

    def ensure_space(self, needed_pt: float) -> None:
        if self.y - needed_pt < MARGIN_BOTTOM:
            self.new_page()

    def rect(self, x: float, y_bottom: float, w: float, h: float, fill: tuple[float, float, float] | None = None, stroke: tuple[float, float, float] | None = None) -> None:
        ops: list[str] = ["q"]
        if fill is not None:
            ops.append(f"{fill[0]:.3f} {fill[1]:.3f} {fill[2]:.3f} rg")
        if stroke is not None:
            ops.append(f"{stroke[0]:.3f} {stroke[1]:.3f} {stroke[2]:.3f} RG 0.6 w")
        ops.append(f"{x:.2f} {y_bottom:.2f} {w:.2f} {h:.2f} re")
        if fill is not None and stroke is not None:
            ops.append("B")
        elif fill is not None:
            ops.append("f")
        else:
            ops.append("S")
        ops.append("Q")
        self.cur.append(" ".join(ops))

    def text_line(self, x: float, y: float, text: str, font: str = "F1", size: float = 10.0, color: tuple[float, float, float] = (0.06, 0.16, 0.26)) -> None:
        esc = _pdf_escape(text)
        self.cur.append(
            f"BT /{font} {size:.1f} Tf {color[0]:.3f} {color[1]:.3f} {color[2]:.3f} rg 1 0 0 1 {x:.2f} {y:.2f} Tm ({esc}) Tj ET"
        )

    def add_header_banner(self, title: str, subtitle: str) -> None:
        h = 64.0
        self.rect(0.0, PAGE_H - h, PAGE_W, h, fill=self.navy)
        self.text_line(MARGIN_X, PAGE_H - 28.0, title[:72], font="F2", size=16.0, color=(1.0, 1.0, 1.0))
        self.text_line(MARGIN_X, PAGE_H - 46.0, subtitle[:96], font="F1", size=9.5, color=(0.78, 0.87, 0.96))
        self.y = PAGE_H - h - 22.0

    def add_section_heading(self, title: str, badge: str = "") -> None:
        self.ensure_space(34.0)
        self.rect(MARGIN_X, self.y - 4.0, CONTENT_W, 20.0, fill=self.light_bg, stroke=self.border)
        self.text_line(MARGIN_X + 8.0, self.y + 2.0, title[:78], font="F2", size=11.0, color=self.navy)
        if badge:
            self.text_line(PAGE_W - MARGIN_X - 135.0, self.y + 2.5, badge[:26], font="F2", size=8.5, color=self.blue)
        self.y -= 24.0

    def add_paragraph(self, text: str, size: float = 9.5, bold: bool = False, color: tuple[float, float, float] | None = None, indent: float = 0.0) -> None:
        font = "F2" if bold else "F1"
        col = color or self.slate
        chars_per_line = max(45, int((CONTENT_W - indent) / (size * 0.52)))
        lines = textwrap.wrap(str(text or ""), width=chars_per_line) or [""]
        leading = size + 3.5
        for ln in lines:
            self.ensure_space(leading + 4.0)
            self.text_line(MARGIN_X + indent, self.y, ln, font=font, size=size, color=col)
            self.y -= leading
        self.y -= 4.0

    def add_kpi_strip(self, metrics: list[dict[str, Any]]) -> None:
        if not metrics:
            return
        items = metrics[:4]
        self.ensure_space(52.0)
        gap = 8.0
        box_w = (CONTENT_W - gap * (len(items) - 1)) / len(items)
        box_h = 42.0
        y_bot = self.y - box_h + 10.0
        for i, m in enumerate(items):
            bx = MARGIN_X + i * (box_w + gap)
            self.rect(bx, y_bot, box_w, box_h, fill=self.light_bg, stroke=self.border)
            self.text_line(bx + 7.0, y_bot + 28.0, str(m.get("label", ""))[:22], font="F1", size=7.8, color=self.slate)
            self.text_line(bx + 7.0, y_bot + 11.0, str(m.get("formatted", m.get("value", "")))[:20], font="F2", size=11.5, color=self.navy)
        self.y = y_bot - 14.0

    def add_table(self, title: str, columns: list[str], rows: list[dict[str, Any]], max_rows: int = 12) -> None:
        if not columns or not rows:
            return
        cols = columns[:6]
        self.ensure_space(54.0)
        self.text_line(MARGIN_X, self.y, title[:86], font="F2", size=9.5, color=self.navy)
        self.y -= 14.0

        col_w = CONTENT_W / len(cols)
        row_h = 15.0
        # Header row
        self.rect(MARGIN_X, self.y - 3.0, CONTENT_W, row_h, fill=self.navy)
        for ci, c in enumerate(cols):
            self.text_line(MARGIN_X + ci * col_w + 4.0, self.y + 1.0, str(c)[:16], font="F2", size=7.8, color=(1.0, 1.0, 1.0))
        self.y -= row_h

        for ri, row in enumerate(rows[:max_rows]):
            if self.y - row_h < MARGIN_BOTTOM:
                self.new_page()
            fill = self.light_bg if ri % 2 == 1 else (1.0, 1.0, 1.0)
            self.rect(MARGIN_X, self.y - 3.0, CONTENT_W, row_h, fill=fill, stroke=self.border)
            for ci, c in enumerate(cols):
                val = row.get(c, "")
                s_val = f"{val:,.2f}" if isinstance(val, float) else str(val if val is not None else "")
                self.text_line(MARGIN_X + ci * col_w + 4.0, self.y + 1.0, s_val[:17], font="F1", size=7.5, color=self.navy)
            self.y -= row_h
        self.y -= 10.0

    def build_bytes(self) -> bytes:
        # Stamp page footers
        total_pages = len(self.pages)
        ts = utc_now_iso()[:19].replace("T", " ") + " UTC"
        for idx, p_ops in enumerate(self.pages, start=1):
            p_ops.append(
                f"BT /F1 7.8 Tf 0.45 0.50 0.58 rg 1 0 0 1 {MARGIN_X:.2f} 24.00 Tm "
                f"({_pdf_escape(f'Isaac -- Always On Analytics | Generated {ts} | Page {idx} of {total_pages}')}) Tj ET"
            )

        # Assemble valid PDF 1.4 object graph
        objects: list[bytes] = []
        # 1: Catalog, 2: Pages, 3: F1 Helvetica, 4: F2 Helvetica-Bold
        objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
        page_obj_ids = [5 + 2 * i for i in range(total_pages)]
        kids_str = " ".join(f"{pid} 0 R" for pid in page_obj_ids)
        objects.append(f"<< /Type /Pages /Count {total_pages} /Kids [ {kids_str} ] >>".encode("ascii"))
        objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
        objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>")

        for idx, p_ops in enumerate(self.pages):
            page_id = 5 + 2 * idx
            content_id = page_id + 1
            stream_bytes = ("\n".join(p_ops)).encode("latin-1", errors="replace")
            page_dict = (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {PAGE_W:.0f} {PAGE_H:.0f}] "
                f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents {content_id} 0 R >>"
            ).encode("ascii")
            content_obj = f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii") + stream_bytes + b"\nendstream"
            objects.append(page_dict)
            objects.append(content_obj)

        out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets: list[int] = [0]
        for obj_num, obj_bytes in enumerate(objects, start=1):
            offsets.append(len(out))
            out.extend(f"{obj_num} 0 obj\n".encode("ascii"))
            out.extend(obj_bytes)
            out.extend(b"\nendobj\n")

        xref_offset = len(out)
        out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
        out.extend(b"0000000000 65535 f \n")
        for off in offsets[1:]:
            out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
        out.extend(
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n".encode("ascii")
        )
        return bytes(out)


def export_analysis_pdf(
    analysis_ids: list[str],
    title: str = "Isaac Executive Analytical Deliverable",
    audience: str = "Executive",
    commentary: str = "",
    active_project_id: str | None = None,
    primary_hex: str = "0F2942",
    accent_hex: str = "1D4ED8",
) -> bytes:
    """Compile a native multi-page PDF report matching exact computed metrics, assumptions & methodology."""
    analyses = [get_analysis_by_id(aid, active_project_id=active_project_id) for aid in analysis_ids]
    pdf = _PdfDocBuilder(primary_hex=primary_hex, accent_hex=accent_hex)
    pdf.add_header_banner(
        title or "Isaac Executive Analytical Deliverable",
        f"Isaac -- Always On Analytics  |  Audience: {audience}  |  Analyses Included: {len(analyses)}",
    )
    if commentary:
        pdf.add_paragraph(f"Director / Analyst Commentary: {commentary}", size=9.5, bold=True, color=pdf.navy)

    for idx, res in enumerate(analyses, start=1):
        meth = res.get("methodology") or {}
        pdf.add_section_heading(f"{idx}. {res.get('title', 'Analysis')}", badge=f"Evidence: {res.get('classification', 'Observed')}")
        pdf.add_kpi_strip(res.get("headline_metrics") or [])
        pdf.add_paragraph(_audience_narrative(res, audience), size=9.3, color=pdf.navy)

        implications = res.get("business_implications") or []
        if implications:
            pdf.add_paragraph("Business Implications:", size=9.0, bold=True, color=pdf.navy)
            for imp in implications[:3]:
                pdf.add_paragraph(f"* {imp}", size=8.6, indent=10.0)

        actions = res.get("recommended_actions") or []
        if actions:
            pdf.add_paragraph("Recommended Actions:", size=9.0, bold=True, color=pdf.navy)
            for act in actions[:3]:
                pdf.add_paragraph(f"* [{act.get('priority', 'Medium')}] {act.get('action', '')}", size=8.6, indent=10.0)

        tables = res.get("tables") or []
        if tables:
            t0 = tables[0]
            pdf.add_table(t0.get("title", "Supporting Data Table"), t0.get("columns") or [], t0.get("rows") or [], max_rows=10)

        assumps = res.get("assumptions") or []
        if assumps:
            a_str = "; ".join(f"{a.get('name')}={a.get('value')} ({a.get('source', '')})" for a in assumps[:4])
            pdf.add_paragraph(f"Disclosed Assumptions: {a_str}", size=8.2, color=pdf.slate)

        pdf.add_paragraph(
            f"Methodology: {meth.get('method_name', '')} | Library: {meth.get('library', '')} | "
            f"Rows: {meth.get('row_count_used', 0):,} | Provenance: {str(meth.get('provenance_hash', ''))[:16]}",
            size=7.8,
            color=pdf.slate,
        )

    return pdf.build_bytes()
