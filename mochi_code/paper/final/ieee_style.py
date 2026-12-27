#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""IEEE Transactions / JBHI 이단 양식 헬퍼 (python-docx)."""
from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn, nsmap
from docx.shared import Inches, Pt, RGBColor, Twips, Emu, Cm


IEEE_BLUE = RGBColor(0x00, 0x00, 0x00)
CAPTION_BLUE = RGBColor(0x00, 0x33, 0x66)


def _set_run_font(run, name="Times New Roman", east="Times New Roman", size=10, italic=False, bold=False, color=None):
    run.font.name = name
    run.font.size = Pt(size)
    run.italic = italic
    run.bold = bold
    if color is not None:
        run.font.color.rgb = color
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.get_or_add_rFonts()
    rFonts.set(qn("w:ascii"), name)
    rFonts.set(qn("w:hAnsi"), name)
    rFonts.set(qn("w:cs"), name)
    rFonts.set(qn("w:eastAsia"), east)


def _set_para_spacing(p, before=0, after=6, line=12, exact=True):
    pf = p.paragraph_format
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing_rule = WD_LINE_SPACING.EXACTLY if exact else WD_LINE_SPACING.SINGLE
    if exact:
        pf.line_spacing = Pt(line)


def _shade_cell(cell, hex_color="D9E2F3"):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), hex_color)
    shd.set(qn("w:val"), "clear")
    tcPr.append(shd)


def _set_cell_border(cell, **kwargs):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    tcBorders = OxmlElement("w:tcBorders")
    for edge in ("top", "left", "bottom", "right"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), kwargs.get("val", "single"))
        el.set(qn("w:sz"), kwargs.get("sz", "4"))
        el.set(qn("w:color"), kwargs.get("color", "000000"))
        tcBorders.append(el)
    tcPr.append(tcBorders)


def new_document(east_font="Times New Roman"):
    doc = Document()
    sect = doc.sections[0]
    sect.page_width = Inches(8.5)
    sect.page_height = Inches(11)
    sect.left_margin = Inches(0.625)
    sect.right_margin = Inches(0.625)
    sect.top_margin = Inches(0.75)
    sect.bottom_margin = Inches(1.0)
    sect.header_distance = Inches(0.4)
    sect.footer_distance = Inches(0.4)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10)
    rPr = normal.element.get_or_add_rPr()
    rFonts = rPr.get_or_add_rFonts()
    rFonts.set(qn("w:ascii"), "Times New Roman")
    rFonts.set(qn("w:hAnsi"), "Times New Roman")
    rFonts.set(qn("w:eastAsia"), east_font)

    # header
    header = sect.header
    header.is_linked_to_previous = False
    hp = header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = hp.add_run("IEEE JOURNAL OF BIOMEDICAL AND HEALTH INFORMATICS")
    _set_run_font(r, size=8, italic=True, color=RGBColor(0x55, 0x55, 0x55))
    _set_para_spacing(hp, before=0, after=0, line=10)

    footer = sect.footer
    footer.is_linked_to_previous = False
    fp = footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = fp.add_run("Regular paper draft  ·  not a camera-ready IEEE Xplore PDF")
    _set_run_font(r, size=8, italic=True, color=RGBColor(0x66, 0x66, 0x66))
    return doc


def add_continuous_section_twocol(doc):
    """제목/초록(대단) 뒤에 이단 본문 섹션을 연다."""
    new_sect = doc.add_section()
    # python-docx adds a next-page section by default; make it continuous
    new_sect.start_type = 0  # WD_SECTION.CONTINUOUS is 0? actually CONTINUOUS=0 in enum... 
    from docx.enum.section import WD_SECTION
    new_sect.start_type = WD_SECTION.CONTINUOUS
    new_sect.page_width = Inches(8.5)
    new_sect.page_height = Inches(11)
    new_sect.left_margin = Inches(0.625)
    new_sect.right_margin = Inches(0.625)
    new_sect.top_margin = Inches(0.75)
    new_sect.bottom_margin = Inches(1.0)
    sectPr = new_sect._sectPr
    # remove existing cols if any
    for child in list(sectPr):
        if child.tag == qn("w:cols"):
            sectPr.remove(child)
    cols = OxmlElement("w:cols")
    cols.set(qn("w:num"), "2")
    cols.set(qn("w:space"), "360")  # 0.25"
    cols.set(qn("w:equalWidth"), "1")
    sectPr.append(cols)
    return new_sect


def add_title(doc, text, east="Times New Roman"):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text)
    _set_run_font(r, size=16, bold=True, east=east)
    _set_para_spacing(p, before=6, after=8, line=20)
    return p


def add_authors(doc, names, east="Times New Roman"):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(names)
    _set_run_font(r, size=11, east=east)
    _set_para_spacing(p, before=0, after=2, line=14)
    return p


def add_affiliation(doc, text, east="Times New Roman"):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text)
    _set_run_font(r, size=9, italic=True, east=east)
    _set_para_spacing(p, before=0, after=8, line=12)
    return p


def add_abstract_block(doc, label, text, east="Times New Roman"):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    r = p.add_run(label)
    _set_run_font(r, size=9, bold=True, italic=True, east=east)
    r = p.add_run(text)
    _set_run_font(r, size=9, italic=True, east=east)
    _set_para_spacing(p, before=4, after=6, line=11)
    return p


def add_keywords(doc, label, text, east="Times New Roman"):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    r = p.add_run(label)
    _set_run_font(r, size=9, bold=True, italic=True, east=east)
    r = p.add_run(text)
    _set_run_font(r, size=9, italic=True, east=east)
    _set_para_spacing(p, before=0, after=8, line=11)
    return p


def add_heading_ieee(doc, text, level=1, east="Times New Roman"):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r = p.add_run(text)
    if level == 1:
        _set_run_font(r, size=10, bold=True, east=east)
        _set_para_spacing(p, before=10, after=4, line=13)
    else:
        _set_run_font(r, size=10, bold=True, italic=True, east=east)
        _set_para_spacing(p, before=8, after=3, line=12)
    return p


def add_body(doc, text, east="Times New Roman", first_indent=True):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if first_indent:
        p.paragraph_format.first_line_indent = Inches(0.2)
    r = p.add_run(text)
    _set_run_font(r, size=10, east=east)
    _set_para_spacing(p, before=0, after=4, line=12)
    return p


def add_equation(doc, text, number, east="Times New Roman"):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text)
    _set_run_font(r, size=10, italic=True, east=east)
    r = p.add_run(f"     ({number})")
    _set_run_font(r, size=10, east=east)
    _set_para_spacing(p, before=4, after=4, line=14)
    return p


def add_caption(doc, text, east="Times New Roman"):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text)
    _set_run_font(r, size=8, east=east, color=CAPTION_BLUE)
    _set_para_spacing(p, before=2, after=6, line=10)
    return p


def add_figure(doc, path, width_in=3.3):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _set_para_spacing(p, before=4, after=2, line=12)
    if Path(path).exists():
        run = p.add_run()
        run.add_picture(str(path), width=Inches(width_in))
    else:
        r = p.add_run(f"[figure missing: {path}]")
        _set_run_font(r, size=8, italic=True)
    return p


def add_table(doc, headers, rows, col_widths=None, east="Times New Roman"):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(h)
        _set_run_font(r, size=7, bold=True, east=east)
        _set_para_spacing(p, before=1, after=1, line=9)
        _shade_cell(cell, "D6DCE4")
        _set_cell_border(cell, sz="4")
    for ri, row in enumerate(rows):
        for i, val in enumerate(row):
            cell = table.rows[ri + 1].cells[i]
            cell.text = ""
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(str(val))
            _set_run_font(r, size=7, east=east)
            _set_para_spacing(p, before=1, after=1, line=9)
            _set_cell_border(cell, sz="4")
            if ri % 2 == 1:
                _shade_cell(cell, "F2F2F2")
    if col_widths:
        for row in table.rows:
            for i, w in enumerate(col_widths):
                row.cells[i].width = Inches(w)
    # keep table together-ish
    tbl = table._tbl
    tblPr = tbl.tblPr if tbl.tblPr is not None else OxmlElement("w:tblPr")
    jc = OxmlElement("w:jc")
    jc.set(qn("w:val"), "center")
    tblPr.append(jc)
    return table


def add_ref(doc, text, east="Times New Roman"):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.left_indent = Inches(0.2)
    p.paragraph_format.first_line_indent = Inches(-0.2)
    r = p.add_run(text)
    _set_run_font(r, size=8, east=east)
    _set_para_spacing(p, before=0, after=2, line=10)
    return p
