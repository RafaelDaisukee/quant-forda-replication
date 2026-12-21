import json
import re
from pathlib import Path

import docx
import numpy as np
import pandas as pd
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

RES_DIR = Path("q3_experiments/results_v2")
OUT_DIR = Path("overleaf_q3_en")
DOCX_PATH = OUT_DIR / "Manuscript_Q2_Q3_Welch48_QUANT_FordA_FordB_CWRU.docx"
PRINT_WIDTH_IN = 6.27  # A4 (8.27 in) minus 1.0 in left/right margins


def fmt_p_markup(p):
    if p < 1e-4:
        exp = int(np.floor(np.log10(p)))
        mant = p / (10 ** exp)
        return f"{mant:.1f}×10^{{{exp}}}"
    if p < 0.001:
        return f"{p:.4f}"
    return f"{p:.3f}"


TOKEN_RE = re.compile(
    r"(\*\*[^*]+\*\*|\*[^*]+\*|_[a-zA-Z0-9,]+|\_\{[^}]+\}|\^[a-zA-Z0-9−\-+]+|\^\{[^}]+\})"
)


def add_rich_runs(paragraph, text, font_name="Times New Roman", font_size=10.5, base_bold=False, base_italic=False, color=None):
    pos = 0
    for m in TOKEN_RE.finditer(text):
        if m.start() > pos:
            r = paragraph.add_run(text[pos : m.start()])
            r.font.name = font_name
            r.font.size = Pt(font_size)
            r.bold = base_bold
            r.italic = base_italic
            if color:
                r.font.color.rgb = color
        tok = m.group(0)
        if tok.startswith("**"):
            inner = tok[2:-2]
            add_rich_runs(paragraph, inner, font_name, font_size, base_bold=True, base_italic=base_italic, color=color)
        elif tok.startswith("*"):
            inner = tok[1:-1]
            add_rich_runs(paragraph, inner, font_name, font_size, base_bold=base_bold, base_italic=True, color=color)
        elif tok.startswith("_{"):
            r = paragraph.add_run(tok[2:-1])
            r.font.name = font_name
            r.font.size = Pt(font_size)
            r.font.subscript = True
            r.bold = base_bold
            r.italic = base_italic
            if color:
                r.font.color.rgb = color
        elif tok.startswith("_"):
            r = paragraph.add_run(tok[1:])
            r.font.name = font_name
            r.font.size = Pt(font_size)
            r.font.subscript = True
            r.bold = base_bold
            r.italic = base_italic
            if color:
                r.font.color.rgb = color
        elif tok.startswith("^{"):
            r = paragraph.add_run(tok[2:-1])
            r.font.name = font_name
            r.font.size = Pt(font_size)
            r.font.superscript = True
            r.bold = base_bold
            r.italic = base_italic
            if color:
                r.font.color.rgb = color
        elif tok.startswith("^"):
            r = paragraph.add_run(tok[1:])
            r.font.name = font_name
            r.font.size = Pt(font_size)
            r.font.superscript = True
            r.bold = base_bold
            r.italic = base_italic
            if color:
                r.font.color.rgb = color
        pos = m.end()
    if pos < len(text):
        r = paragraph.add_run(text[pos:])
        r.font.name = font_name
        r.font.size = Pt(font_size)
        r.bold = base_bold
        r.italic = base_italic
        if color:
            r.font.color.rgb = color


def add_page_number_footer(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    r = p.add_run()
    r.font.name = "Times New Roman"
    r.font.size = Pt(9.5)
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    r._r.extend([fld_begin, instr, fld_sep, fld_end])


def set_three_line_borders(table):
    tbl_pr = table._tbl.tblPr
    for old in tbl_pr.findall(qn("w:tblBorders")):
        tbl_pr.remove(old)
    tbl_pr.append(parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '  <w:top w:val="single" w:sz="10" w:space="0" w:color="111111"/>'
        '  <w:bottom w:val="single" w:sz="10" w:space="0" w:color="111111"/>'
        '  <w:left w:val="none"/>'
        '  <w:right w:val="none"/>'
        '  <w:insideH w:val="none"/>'
        '  <w:insideV w:val="none"/>'
        '</w:tblBorders>'
    ))


def set_cell_border_bottom(cell, sz=6, color="222222"):
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = tc_pr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    bottom = parse_xml(f'<w:bottom {nsdecls("w")} w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>')
    for old in borders.findall(qn("w:bottom")):
        borders.remove(old)
    borders.append(bottom)


def set_cell_margins(cell, top=55, bottom=55, left=70, right=70):
    tc_pr = cell._tc.get_or_add_tcPr()
    for old in tc_pr.findall(qn("w:tcMar")):
        tc_pr.remove(old)
    tc_pr.append(parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        f'  <w:top w:w="{top}" w:type="dxa"/>'
        f'  <w:bottom w:w="{bottom}" w:type="dxa"/>'
        f'  <w:left w:w="{left}" w:type="dxa"/>'
        f'  <w:right w:w="{right}" w:type="dxa"/>'
        '</w:tcMar>'
    ))


def mark_header_row(row):
    tr_pr = row._tr.get_or_add_trPr()
    tr_pr.append(OxmlElement("w:tblHeader"))
    tr_pr.append(OxmlElement("w:cantSplit"))


def mark_cant_split(row):
    tr_pr = row._tr.get_or_add_trPr()
    tr_pr.append(OxmlElement("w:cantSplit"))


def add_table_styled(doc, caption, headers, rows, col_widths_in, font_size=8.5, numeric_from_col=1, group_breaks=None):
    assert abs(sum(col_widths_in) - PRINT_WIDTH_IN) < 0.05, f"Widths sum {sum(col_widths_in)} != {PRINT_WIDTH_IN}"
    group_breaks = set(group_breaks or [])

    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.paragraph_format.space_before = Pt(10)
    cp.paragraph_format.space_after = Pt(4)
    cp.paragraph_format.keep_with_next = True
    add_rich_runs(cp, caption, font_size=9.5, base_bold=True)

    t = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    set_three_line_borders(t)

    tbl_pr = t._tbl.tblPr
    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is not None:
        tbl_pr.remove(tbl_w)
    total_dxa = int(round(sum(col_widths_in) * 1440))
    tbl_pr.append(parse_xml(f'<w:tblW {nsdecls("w")} w:w="{total_dxa}" w:type="dxa"/>'))
    tbl_layout = tbl_pr.find(qn("w:tblLayout"))
    if tbl_layout is not None:
        tbl_pr.remove(tbl_layout)
    tbl_pr.append(parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>'))

    tbl_grid = t._tbl.find(qn("w:tblGrid"))
    if tbl_grid is not None:
        for old in list(tbl_grid):
            tbl_grid.remove(old)
        for w in col_widths_in:
            tbl_grid.append(parse_xml(f'<w:gridCol {nsdecls("w")} w:w="{int(round(w * 1440))}"/>'))

    mark_header_row(t.rows[0])
    for ci, (h, w) in enumerate(zip(headers, col_widths_in)):
        cell = t.cell(0, ci)
        cell.width = Inches(w)
        tc_pr = cell._tc.get_or_add_tcPr()
        for old in tc_pr.findall(qn("w:tcW")):
            tc_pr.remove(old)
        tc_pr.append(parse_xml(f'<w:tcW {nsdecls("w")} w:w="{int(round(w * 1440))}" w:type="dxa"/>'))
        set_cell_margins(cell, top=60, bottom=60, left=60, right=60)
        set_cell_border_bottom(cell, sz=6, color="222222")
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if ci >= numeric_from_col else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.05
        add_rich_runs(p, h, font_size=font_size, base_bold=True)

    for ri, rdata in enumerate(rows):
        row = t.rows[ri + 1]
        mark_cant_split(row)
        for ci, (val, w) in enumerate(zip(rdata, col_widths_in)):
            cell = row.cells[ci]
            cell.width = Inches(w)
            tc_pr = cell._tc.get_or_add_tcPr()
            for old in tc_pr.findall(qn("w:tcW")):
                tc_pr.remove(old)
            tc_pr.append(parse_xml(f'<w:tcW {nsdecls("w")} w:w="{int(round(w * 1440))}" w:type="dxa"/>'))
            set_cell_margins(cell, top=42, bottom=42, left=60, right=60)
            if ri in group_breaks:
                set_cell_border_bottom(cell, sz=4, color="BBBBBB")
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if ci >= numeric_from_col else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.05
            add_rich_runs(p, str(val), font_size=font_size)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(6)
    return t


def add_heading(doc, text, level=1):
    p = doc.add_paragraph()
    p.paragraph_format.keep_with_next = True
    if level == 1:
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(14)
        p.paragraph_format.space_after = Pt(4)
        add_rich_runs(p, text, font_size=11.5, base_bold=True)
    else:
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(3)
        add_rich_runs(p, text, font_size=10.5, base_bold=True, base_italic=True)
    return p


def add_body(doc, text, space_after=6, font_size=10.5, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    add_rich_runs(p, text, font_size=font_size)
    return p


def add_figure(doc, img_path, caption, width_in=6.15):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(img_path), width=Inches(width_in))

    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.paragraph_format.space_before = Pt(0)
    cp.paragraph_format.space_after = Pt(10)
    cp.paragraph_format.line_spacing = 1.08
    add_rich_runs(cp, caption, font_size=9.0, base_italic=False, color=RGBColor(0x22, 0x22, 0x22))


def main():
    env = json.loads((RES_DIR / "environment_v2.json").read_text(encoding="utf-8"))
    m2 = pd.read_csv(RES_DIR / "m2_official_splits.csv")
    cv = pd.read_csv(RES_DIR / "cv_all_summary.csv")
    tests = pd.read_csv(RES_DIR / "paired_tests_all.csv")
    sens = pd.read_csv(RES_DIR / "welch_sensitivity_all.csv", dtype={"max_features": str})
    abl = pd.read_csv(RES_DIR / "ablation_all.csv", dtype={"max_features": str})
    lat = json.loads((RES_DIR / "latency_v2.json").read_text(encoding="utf-8"))
    cms = json.loads((RES_DIR / "oof_confusion_matrices.json").read_text(encoding="utf-8"))
    imp = json.loads((RES_DIR / "forda_fn_impulse_stats.json").read_text(encoding="utf-8"))

    def gcv(ev, m):
        return cv[(cv["evaluation"] == ev) & (cv["method"] == m)].iloc[0]

    def gm2(ds, m):
        return m2[(m2["dataset"] == ds) & (m2["method"] == m)].iloc[0]

    def gt(ev, comp):
        return tests[(tests["evaluation"] == ev) & (tests["comparator"] == comp)].iloc[0]

    def gsens(ev, npg, mf):
        return sens[(sens["evaluation"] == ev) & (sens["nperseg"] == npg) & (sens["max_features"] == mf)].iloc[0]

    def gabl(ev, npg, mf, sub):
        return abl[(abl["evaluation"] == ev) & (abl["nperseg"] == npg) & (abl["max_features"] == mf) & (abl["subset"] == sub)].iloc[0]

    def gstream(ds, m):
        return [s for s in lat["streaming"] if s["dataset"] == ds and s["method"] == m][0]

    doc = docx.Document()
    sec = doc.sections[0]
    sec.page_width = Inches(8.27)
    sec.page_height = Inches(11.69)
    sec.top_margin = Inches(1.0)
    sec.bottom_margin = Inches(1.0)
    sec.left_margin = Inches(1.0)
    sec.right_margin = Inches(1.0)
    add_page_number_footer(sec)

    # Normal style baseline
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Times New Roman"
    normal_style.font.size = Pt(10.5)

    # Title block
    tp = doc.add_paragraph()
    tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tp.paragraph_format.space_before = Pt(0)
    tp.paragraph_format.space_after = Pt(10)
    tp.paragraph_format.line_spacing = 1.15
    add_rich_runs(
        tp,
        "Compact Spectral-Statistical Features vs. Interval Quantiles for Machine-Sound and Bearing-Vibration Classification on FordA, FordB, and CWRU",
        font_size=15.0,
        base_bold=True,
    )

    ap = doc.add_paragraph()
    ap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    ap.paragraph_format.space_after = Pt(3)
    add_rich_runs(
        ap,
        "Muhammad Irfan, Muhammad Rafael Al Fahrizal Daisuke, Naufal Ahmad Fakhriza, and Hasan Dwi Cahyono",
        font_size=11.0,
    )

    afp = doc.add_paragraph()
    afp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    afp.paragraph_format.space_after = Pt(14)
    add_rich_runs(
        afp,
        "Department of Informatics, Faculty of Information Technology and Data Science (FATISDA)\nUniversitas Sebelas Maret (UNS), Surakarta, Indonesia",
        font_size=9.5,
        base_italic=True,
        color=RGBColor(0x33, 0x33, 0x33),
    )

    fa_q, fa_wd, fa_wt = gcv("FordA_5Fold", "QUANT_ET"), gcv("FordA_5Fold", "Welch48_Default_ET"), gcv("FordA_5Fold", "Welch48_Tuned_ET")
    fa_c22d, fa_c22t = gcv("FordA_5Fold", "Catch22_ET"), gcv("FordA_5Fold", "Catch22_Tuned_ET")
    fb_q, fb_wd, fb_wt = gcv("FordB_5Fold", "QUANT_ET"), gcv("FordB_5Fold", "Welch48_Default_ET"), gcv("FordB_5Fold", "Welch48_Tuned_ET")
    cw5_wt, cw5_c22d, cw5_c22t, cw5_r = (
        gcv("CWRU10_5Fold", "Welch48_Tuned_ET"),
        gcv("CWRU10_5Fold", "Catch22_ET"),
        gcv("CWRU10_5Fold", "Catch22_Tuned_ET"),
        gcv("CWRU10_5Fold", "QUANT_Ridge"),
    )
    cwl_q, cwl_wd, cwl_wt, cwl_c22d, cwl_c22t, cwl_r = (
        gcv("CWRU10_LOLO", "QUANT_ET"),
        gcv("CWRU10_LOLO", "Welch48_Default_ET"),
        gcv("CWRU10_LOLO", "Welch48_Tuned_ET"),
        gcv("CWRU10_LOLO", "Catch22_ET"),
        gcv("CWRU10_LOLO", "Catch22_Tuned_ET"),
        gcv("CWRU10_LOLO", "QUANT_Ridge"),
    )
    cwl_best_sens = gsens("CWRU10_LOLO", 128, "sqrt")

    m2_fa_q, m2_fa_wt, m2_fa_c22t = gm2("FordA", "QUANT_ET"), gm2("FordA", "Welch48_Tuned_ET"), gm2("FordA", "Catch22_Tuned_ET")
    m2_fb_q, m2_fb_wt, m2_fb_c22, m2_fb_c22t = gm2("FordB", "QUANT_ET"), gm2("FordB", "Welch48_Tuned_ET"), gm2("FordB", "Catch22_ET"), gm2("FordB", "Catch22_Tuned_ET")

    t_fa_def, t_fa_tun = gt("FordA_5Fold", "Welch48_Default_ET"), gt("FordA_5Fold", "Welch48_Tuned_ET")
    t_fa_c22, t_fa_c22t = gt("FordA_5Fold", "Catch22_ET"), gt("FordA_5Fold", "Catch22_Tuned_ET")
    t_fb_def, t_fb_tun = gt("FordB_5Fold", "Welch48_Default_ET"), gt("FordB_5Fold", "Welch48_Tuned_ET")
    t_fb_c22, t_fb_c22t = gt("FordB_5Fold", "Catch22_ET"), gt("FordB_5Fold", "Catch22_Tuned_ET")
    t_cw5_c22, t_cw5_c22t = gt("CWRU10_5Fold", "Catch22_ET"), gt("CWRU10_5Fold", "Catch22_Tuned_ET")
    t_cwl_def, t_cwl_tun = gt("CWRU10_LOLO", "Welch48_Default_ET"), gt("CWRU10_LOLO", "Welch48_Tuned_ET")

    fa_cm_q, fa_cm_wd, fa_cm_wt = cms["cms"]["FordA_5Fold"]["QUANT_ET"], cms["cms"]["FordA_5Fold"]["Welch48_Default_ET"], cms["cms"]["FordA_5Fold"]["Welch48_Tuned_ET"]
    fb_cm_q, fb_cm_wt = cms["cms"]["FordB_5Fold"]["QUANT_ET"], cms["cms"]["FordB_5Fold"]["Welch48_Tuned_ET"]
    cw5_err_wt = int(np.array(cms["cms"]["CWRU10_5Fold"]["Welch48_Tuned_ET"]).sum() - np.trace(cms["cms"]["CWRU10_5Fold"]["Welch48_Tuned_ET"]))
    cwl_err_q = int(np.array(cms["cms"]["CWRU10_LOLO"]["QUANT_ET"]).sum() - np.trace(cms["cms"]["CWRU10_LOLO"]["QUANT_ET"]))
    cwl_err_wt = int(np.array(cms["cms"]["CWRU10_LOLO"]["Welch48_Tuned_ET"]).sum() - np.trace(cms["cms"]["CWRU10_LOLO"]["Welch48_Tuned_ET"]))
    cwl_err_c22 = int(np.array(cms["cms"]["CWRU10_LOLO"]["Catch22_ET"]).sum() - np.trace(cms["cms"]["CWRU10_LOLO"]["Catch22_ET"]))
    cwl_err_c22t = int(np.array(cms["cms"]["CWRU10_LOLO"]["Catch22_Tuned_ET"]).sum() - np.trace(cms["cms"]["CWRU10_LOLO"]["Catch22_Tuned_ET"]))
    cwl_err_r = int(np.array(cms["cms"]["CWRU10_LOLO"]["QUANT_Ridge"]).sum() - np.trace(cms["cms"]["CWRU10_LOLO"]["QUANT_Ridge"]))

    ev_keys = ["FordA_5Fold", "FordB_5Fold", "CWRU10_5Fold", "CWRU10_LOLO"]
    fit_ratios = [gcv(ev, "QUANT_ET")["fit_mean"] / gcv(ev, "Welch48_Tuned_ET")["fit_mean"] for ev in ev_keys]
    fit_sp_min, fit_sp_max = min(fit_ratios), max(fit_ratios)
    fit_wt_vals = [gcv(ev, "Welch48_Tuned_ET")["fit_mean"] for ev in ev_keys]
    fit_q_vals = [gcv(ev, "QUANT_ET")["fit_mean"] for ev in ev_keys]
    m2_fa_fit_sp = m2_fa_q["fit_seconds"] / m2_fa_wt["fit_seconds"]
    imp_t = imp["Welch48_Tuned_ET"]

    batch = lat["batch"]
    b_w128_ms = [batch[d]["Welch48_n128"]["per_sample_ms"] for d in ["FordA", "FordB", "CWRU10"]]
    b_w128_sps = [batch[d]["Welch48_n128"]["throughput_sps"] for d in ["FordA", "FordB", "CWRU10"]]
    b_q_ratios = [batch[d]["QUANT_4469D"]["per_sample_ms"] / batch[d]["Welch48_n128"]["per_sample_ms"] for d in ["FordA", "FordB", "CWRU10"]]
    b_c_ratios = [batch[d]["Catch22_22D"]["per_sample_ms"] / batch[d]["Welch48_n128"]["per_sample_ms"] for d in ["FordA", "FordB", "CWRU10"]]

    st_fa_wt, st_fa_wd, st_fa_q = gstream("FordA", "Welch48_Tuned_ET"), gstream("FordA", "Welch48_Default_ET"), gstream("FordA", "QUANT_ET")
    st_fa_c22, st_fa_c22t = gstream("FordA", "Catch22_ET"), gstream("FordA", "Catch22_Tuned_ET")
    st_cw_wt, st_cw_wd, st_cw_q = gstream("CWRU10", "Welch48_Tuned_ET"), gstream("CWRU10", "Welch48_Default_ET"), gstream("CWRU10", "QUANT_ET")
    st_cw_c22, st_cw_c22t = gstream("CWRU10", "Catch22_ET"), gstream("CWRU10", "Catch22_Tuned_ET")
    st_ext_w_min = min(st_fa_wt["extract_ms_mean"], st_fa_wd["extract_ms_mean"], st_cw_wt["extract_ms_mean"], st_cw_wd["extract_ms_mean"])
    st_ext_w_max = max(st_fa_wt["extract_ms_mean"], st_fa_wd["extract_ms_mean"], st_cw_wt["extract_ms_mean"], st_cw_wd["extract_ms_mean"])
    st_ext_q_min = min(st_fa_q["extract_ms_mean"], st_cw_q["extract_ms_mean"])
    st_ext_q_max = max(st_fa_q["extract_ms_mean"], st_cw_q["extract_ms_mean"])
    st_ext_sp = (st_fa_q["extract_ms_mean"] / st_fa_wt["extract_ms_mean"] + st_cw_q["extract_ms_mean"] / st_cw_wt["extract_ms_mean"]) / 2.0
    st_tot_q_min, st_tot_q_max = min(st_fa_q["total_ms_mean"], st_cw_q["total_ms_mean"]), max(st_fa_q["total_ms_mean"], st_cw_q["total_ms_mean"])
    st_tot_w_min = min(st_fa_wt["total_ms_mean"], st_fa_wd["total_ms_mean"], st_cw_wt["total_ms_mean"], st_cw_wd["total_ms_mean"])
    st_tot_w_max = max(st_fa_wt["total_ms_mean"], st_fa_wd["total_ms_mean"], st_cw_wt["total_ms_mean"], st_cw_wd["total_ms_mean"])
    st_mb_w_min, st_mb_w_max = min(st_fa_wt["model_size_mb"], st_cw_wt["model_size_mb"]), max(st_fa_wt["model_size_mb"], st_cw_wt["model_size_mb"])
    mb_red_fa = st_fa_wd["model_size_mb"] / st_fa_wt["model_size_mb"]
    mb_red_cw = st_cw_wd["model_size_mb"] / st_cw_wt["model_size_mb"]

    ab_deltas = [gsens(ev, 128, mf)["macro_f1_mean"] - gsens(ev, 256, mf)["macro_f1_mean"] for ev in ["FordA_5Fold", "FordB_5Fold"] for mf in ["0.1", "sqrt", "0.5"]]
    cwl_deltas = [gsens("CWRU10_LOLO", 128, mf)["macro_f1_mean"] - gsens("CWRU10_LOLO", 256, mf)["macro_f1_mean"] for mf in ["0.1", "sqrt", "0.5"]]
    fa_abl_d = [gabl("FordA_5Fold", npg, mf, "Full_48D")["macro_f1_mean"] - gabl("FordA_5Fold", npg, mf, "Spectral_40D")["macro_f1_mean"] for npg, mf in [(256, "0.1"), (128, "0.5")]]
    fb_abl_d = [gabl("FordB_5Fold", npg, mf, "Full_48D")["macro_f1_mean"] - gabl("FordB_5Fold", npg, mf, "Spectral_40D")["macro_f1_mean"] for npg, mf in [(256, "0.1"), (128, "0.5")]]
    max_catch_5f_p = max(t_fa_c22["p_holm"], t_fb_c22["p_holm"], t_cw5_c22["p_holm"], t_fa_c22t["p_holm"], t_fb_c22t["p_holm"], t_cw5_c22t["p_holm"])

    # Abstract
    add_body(
        doc,
        f"**Abstract.** Machinery monitoring from acoustic and vibration signals requires features that preserve discriminative power without "
        f"excessive CPU cost. QUANT extracts 4,469 hierarchical interval quantiles, raising extraction and tree-fitting overhead on limited "
        f"hardware. This paper compares a 48-dimensional Welch spectral-statistical set (Welch48) against QUANT, Catch22 (22 features, "
        f"evaluated under both default 0.1 and tuned 0.5 ExtraTrees subsampling), and *L*_2-regularized Ridge classification on three "
        f"benchmarks: FordA (*N* = 4,921) and FordB (*N* = 4,446, shifted noisy test split) automotive engine acoustics, and CWRU-10 "
        f"(*N* = 4,000, 10-class bearing vibration across 0 to 3 HP motor loads using non-overlapping 500-sample windows). Alongside 5-fold "
        f"stratified cross-validation (CV), CWRU-10 uses Leave-One-Load-Out (LOLO) 4-fold group-CV on unseen loads. All models run under "
        f"an identical 2-thread CPU cap. At baseline defaults (*N*_s = 256, subsampling 0.1), Welch48 matches QUANT within statistical "
        f"uncertainty on FordA ({fa_wd['macro_f1_mean']:.2f}% vs. {fa_q['macro_f1_mean']:.2f}%, *p*_Holm = {t_fa_def['p_holm']:.3f}) "
        f"and FordB ({fb_wd['macro_f1_mean']:.2f}% vs. {fb_q['macro_f1_mean']:.2f}%, *p*_Holm = {t_fb_def['p_holm']:.3f}). Shortening the Welch "
        f"segment length to *N*_s = 128 (six overlapping segments) and raising ExtraTrees subsampling to 0.5 yields "
        f"{fa_wt['macro_f1_mean']:.2f}% ± {fa_wt['macro_f1_std']:.2f}% Macro-F1 on FordA (*p*_Holm = {t_fa_tun['p_holm']:.3f} vs. QUANT), "
        f"{fb_wt['macro_f1_mean']:.2f}% ± {fb_wt['macro_f1_std']:.2f}% on FordB ({m2_fb_wt['macro_f1']:.2f}% on the official shifted split), "
        f"{cw5_wt['macro_f1_mean']:.2f}% ± {cw5_wt['macro_f1_std']:.2f}% on CWRU-10 5-fold CV, and "
        f"{cwl_wt['macro_f1_mean']:.2f}% ± {cwl_wt['macro_f1_std']:.2f}% on CWRU-10 LOLO ({cwl_err_wt} errors out of 4,000, vs. {cwl_err_q} for "
        f"QUANT, {cwl_err_c22t} for Catch22 tuned, and {cwl_err_r} for Ridge). Batch extraction runs {min(b_q_ratios):.1f} to {max(b_q_ratios):.1f} "
        f"times faster than QUANT, ExtraTrees fitting runs {fit_sp_min:.0f} to {fit_sp_max:.0f} times faster, and serialized models occupy "
        f"{st_mb_w_min:.2f} to {st_mb_w_max:.2f} MB.",
        font_size=9.5,
        space_after=4,
    )
    add_body(
        doc,
        "*Keywords:* time-series classification, machine sound, bearing fault diagnosis, QUANT, Welch PSD, Catch22, ExtraTrees, FordA, FordB, CWRU.",
        font_size=9.5,
        space_after=10,
    )

    # I. Introduction
    add_heading(doc, "I. INTRODUCTION")
    add_body(
        doc,
        "Acoustic and vibration recordings from automotive subsystems and rotating machinery can be treated as univariate time series for "
        "fault classification [1], [2], [3]. When a diagnostic pipeline is intended to run on limited CPU resources, the choice of signal "
        "representation directly affects accuracy, stability under operating shifts, extraction latency, and model size."
    )
    add_body(
        doc,
        "QUANT [4] extracts quantiles over hierarchical dyadic intervals from four signal representations and feeds the resulting vector "
        "into Extremely Randomized Trees (ExtraTrees) [5]. On 500-sample signals, QUANT produces 4,469 features per instance. Although "
        "accurate on the UCR archive, that dimensionality increases both feature-extraction cost and tree-fitting time. Compact alternatives "
        "include Welch power spectral density (PSD) statistics [6] and Catch22 [7], which reduce dimensionality by 98.9% to 99.5%."
    )
    add_body(
        doc,
        "In broader time-series classification (TSC), fast deterministic convolutional transforms such as MiniROCKET [8], MultiROCKET [9], "
        "and HYDRA [10] trade domain interpretability for high-dimensional random or competing kernel projections, as reviewed in the UCR "
        "Bake-off Redux [11]. QUANT [4] achieves competitive accuracy without convolutions by summarizing interval distributions directly. "
        "In bearing diagnostics, surveys of CWRU fault classification highlight the prevalence of spectral and time-frequency pipelines "
        "[12], while benchmark audits caution that overlapping sliding windows and random splits cause severe data leakage across recordings "
        "[13]. Evaluating compact spectral features alongside interval quantiles under strict non-overlapping windowing and cross-load "
        "splits therefore clarifies whether low-dimensional signal descriptors remain viable against modern minimalist TSC baselines."
    )
    add_body(
        doc,
        "Prior single-dataset evaluation on FordA left two questions open. First, FordA contains minimal noise and matches train and test "
        "operating conditions, so it does not test whether compact spectral features hold up under noisy shifts or on multi-class vibration "
        "data from a different physical test rig. Second, pairing a 48-dimensional representation with the baseline ExtraTrees setting "
        "(subsampling fraction 0.1) evaluates only 4 candidate features per node split, while a 256-point Welch window on a 500-point signal "
        "averages only two segments. Both choices may have inflated cross-fold variance in the earlier FordA study."
    )
    add_body(
        doc,
        "This paper extends that work with a controlled comparison across three public benchmarks: FordA (nominal automotive acoustics), "
        "FordB (automotive acoustics with a noisy, shifted test split), and CWRU-10 (10-class bearing vibration across four motor loads) "
        "[1], [2], [3], [14]. Feature representation changes are separated from classifier changes: QUANT+ExtraTrees serves as the baseline, "
        "Welch48+ExtraTrees and Catch22+ExtraTrees (evaluated at both 0.1 and 0.5 subsampling for a fair comparison) vary the feature set "
        "under the same ExtraTrees classifier, and QUANT+RidgeClassifierCV varies the classifier on the same QUANT features. Alongside "
        "replicating QUANT over 30 FordA resamples, all pipelines run on one unified 2-thread CPU environment with 5-fold stratified "
        "cross-validation (CV), Leave-One-Load-Out (LOLO) 4-fold group-CV on CWRU-10, paired and sample-level statistical tests, a 2×3 "
        "sweep of Welch segment length and tree subsampling, feature-group ablations, and batch/streaming latency profiling."
    )

    # II. Methods
    add_heading(doc, "II. METHODS")
    add_heading(doc, "A. Datasets and Evaluation Protocols", level=2)
    add_body(
        doc,
        "All three benchmarks are evaluated at a common window length of *L* = 500 samples stored as single-precision floating point without "
        "per-sample rescaling. FordA originates from the IEEE WCCI 2008 automotive subsystem acoustic challenge [1], [2] and contains 3,601 "
        "training and 1,320 test series (*N* = 4,921) with labels −1 (normal) and +1 (symptom present). FordB comes from the same challenge "
        "and contains 3,636 training and 810 test series (*N* = 4,446), where the official test split was recorded under altered operating "
        "conditions and higher background noise. Because physical sampling rates and recording durations are absent from the UCR headers for "
        "FordA and FordB, spectral frequencies are expressed in normalized cycles per sample (*f*_s = 1.0)."
    )
    add_body(
        doc,
        "CWRU-10 is constructed from the 12 kHz drive-end accelerometer recordings of the Case Western Reserve University Bearing Data Center "
        "[3], [14]. Forty MATLAB archives cover 10 classes: Normal, Ball fault (B), Inner Race fault (IR), and Outer Race fault centered at "
        "6:00 (OR) at fault diameters of 0.007, 0.014, and 0.021 in., each recorded at motor loads of 0, 1, 2, and 3 HP. File 99_Normal_2.mat "
        "bundles two drive-end variables (X098_DE_time and X099_DE_time), so the channel matching the file record ID (X099_DE_time) is selected. "
        "Every archive is checked by SHA-256 hash and confirmed to contain at least 121,265 finite samples. The first 50,000 samples of each "
        "recording are partitioned into 100 non-overlapping 500-sample windows, giving *N* = 4,000 instances (400 per class, 1,000 per load) "
        "with zero sliding-window overlap."
    )
    add_body(
        doc,
        "Four protocols are used. Protocol M1 replicates QUANT on FordA over 30 stratified benchmark resamples (resample 0 is the official "
        "split) to check consistency with the published reference [4]; this reference run was executed on Google Colab (2 threads, Python "
        "3.13.18, scikit-learn 1.6.1). Protocol M2 evaluates all six pipelines on the official train and test splits of FordA (3,601/1,320) "
        "and FordB (3,636/810). Protocol M3 pools the official sets and applies 5-fold stratified CV (shuffled, random seed 42) to produce "
        "out-of-fold (OOF) predictions for FordA, FordB, and CWRU-10. Because random CV splits mix windows drawn from the same CWRU "
        "recording across train and test folds, CWRU-10 is also evaluated with LOLO 4-fold group-CV, in which each fold trains on three "
        "motor loads (3,000 windows) and tests only on the held-out fourth load (1,000 windows)."
    )

    add_heading(doc, "B. Feature Representations and Classifiers", level=2)
    add_body(
        doc,
        f"Table 1 lists the hyperparameters used across pipelines. To remove discrepancies across software versions, all M2, M3, LOLO, "
        f"sensitivity, ablation, and latency measurements were executed in one unified runtime on {env['platform'].split('-')[0]} 11 powered "
        f"by an {env['cpu_model']} CPU (8 cores / 16 logical threads, capped to 2 threads via environment variables and "
        f"torch.set_num_threads(2); Python {env['python']}, NumPy {env['numpy']}, SciPy {env['scipy']}, scikit-learn {env['sklearn']}, "
        f"PyTorch {env['torch']})."
    )

    add_table_styled(
        doc,
        "Table 1. Experimental Configurations and Hyperparameters",
        ["Component", "Parameter", "Configuration"],
        [
            ["QUANT extractor", "Hierarchy", "Depth 6, divisor 4; 4 representations (raw, smoothed 1st diff., 2nd diff., |rFFT|); 4,469 features"],
            ["Welch48 extractor", "PSD estimation", "*f*_s = 1.0 cycles/sample, Hann window, 50% overlap, constant detrending; *N*_s = 256 (2 seg.) or 128 (6 seg.)"],
            ["", "Feature groups", "8 time-domain shape + 8 PSD statistics + 32 uniform Nyquist bandpowers (48 features; −98.93%)"],
            ["Catch22 extractor", "Feature set", "22 canonical features via pycatch22 (22D); ExtraTrees subsampling 0.1 (def.) and 0.5 (tuned)"],
            ["ExtraTrees", "Ensemble", "200 trees, entropy criterion, bootstrap disabled, 2 threads, seed 0; subsampling 0.1 (def.) or 0.5 (tuned)"],
            ["RidgeClassifierCV", "Regularization", "StandardScaler fitted on training split only; 10 log-spaced *α* ∈ [10^{−3}, 10^{3}]; efficient LOOCV (neg. MSE)"],
        ],
        col_widths_in=[1.35, 1.15, 3.77],
        font_size=8.4,
        numeric_from_col=3,
    )

    add_body(
        doc,
        "QUANT uses the upstream implementation from [4] (commit 5956b72). The transformation is deterministic and accesses no class labels; "
        "supervised learning takes place entirely in the downstream classifier."
    )
    add_body(
        doc,
        "Welch48 combines eight time-domain shape statistics, eight PSD descriptors, and 32 relative bandpowers. The time-domain group "
        "consists of skewness, excess kurtosis, crest factor, impulse factor, shape factor, clearance factor, zero-crossing rate, and the "
        "RMS of the first difference. Using the Welch periodogram estimate *P*_k at *K* discrete bins *f*_k ∈ [0, 0.5] cycles/sample [6], "
        "the scale-invariant normalized PSD is defined as *q*_k = *P*_k / max(∑_j *P*_j, *ε*) with *ε* = 10^{−12}, and the 32 relative "
        "bandpowers sum *q*_k over uniform partitions *I*_m of [0, 0.5] (*B*_m = ∑_{f_k ∈ I_m} *q*_k, with the final interval closed). "
        "Expressing frequency in normalized cycles/sample (*f̃*_k = *f*_k / 0.5 ∈ [0, 1]) keeps the descriptor pipeline identical across "
        "FordA, FordB, and CWRU-10 despite missing physical sampling rates in the Ford archives. The eight PSD descriptors comprise the "
        "centroid, bandwidth, skewness, and kurtosis of *q*_k over *f̃*_k, plus the 85% cumulative roll-off, peak frequency, normalized "
        "Shannon entropy *H* = −(∑_k *q*_k ln max(*q*_k, *ε*)) / ln *K*, and spectral flatness *F* = exp((1/*K*) ∑_k ln max(*P*_k, *ε*)) "
        "/ max((1/*K*) ∑_k *P*_k, *ε*). On a 500-point signal with 50% overlap, segment length *N*_s = 256 averages only two periodogram "
        "segments (Δ*f* = 1/256, *K* = 129), favoring frequency resolution over variance reduction. Shortening *N*_s to 128 averages six "
        "segments (Δ*f* = 1/128, *K* = 65), lowering estimation variance."
    )
    add_body(
        doc,
        "Catch22 extracts 22 canonical features spanning distribution, autocorrelation, entropy, and fluctuation scaling via C-compiled "
        "routines in pycatch22 [7]. It provides an external compact baseline unrelated to Welch bandpowers."
    )
    add_body(
        doc,
        "ExtraTrees [5] fits 200 unpruned randomized trees using entropy splitting. At the default subsampling fraction of 0.1, each split "
        "considers 447 candidate features for QUANT, ⌊0.1 × 48⌋ = 4 for Welch48, and ⌊0.1 × 22⌋ = 2 for Catch22. To ensure a fair comparison "
        "with Welch48 Tuned (0.5, 24 candidates/split), Catch22 is also evaluated with subsampling 0.5 (11 candidates/split). The linear "
        "comparator applies RidgeClassifierCV [15], [16] with *L*_2 regularization on standardized QUANT features, fitting the scaler strictly "
        "on training data. For binary tasks, ROC-AUC uses positive-class probabilities (ExtraTrees) or decision scores (Ridge). For 10-class "
        "CWRU-10, macro One-vs-Rest ROC-AUC uses predicted class probabilities (ExtraTrees) or row-wise softmax of decision scores (Ridge)."
    )

    add_heading(doc, "C. Statistical Evaluation", level=2)
    add_body(
        doc,
        "Macro-F1 is the primary metric across M2, M3, and LOLO, reported alongside balanced accuracy, ROC-AUC, and fitting time. Means and "
        "sample standard deviations (ddof = 1) are computed over *k* folds (*k* = 5 for stratified CV; *k* = 4 for LOLO). Two-sided paired "
        "*t*-tests compare each of the five comparators against QUANT+ExtraTrees (df = *k* − 1), with Holm-Bonferroni correction across the "
        "five comparisons per evaluation at *α* = 0.05 [17], [18]. To account for overlapping training sets across folds "
        "(*n*_test/*n*_train = 0.25 for 5-fold; 1/3 for LOLO), Nadeau-Bengio corrected statistics [19] are computed from the fold-wise "
        "Macro-F1 differences *d*_i with mean *d̄* and variance *s*_d^{2} as *t*_NB = *d̄* / √((1/*k* + *n*_test/*n*_train) *s*_d^{2}), "
        "evaluated against a two-sided *t*-distribution with df = *k* − 1. Sample-level differences in discordant errors across all OOF "
        "predictions are evaluated with continuity-corrected McNemar tests. Because hypothesis tests with *p* > 0.05 cannot prove "
        "equivalence, non-significant results are interpreted as absence of detected difference rather than equality."
    )

    # III. Results
    add_heading(doc, "III. RESULTS")
    add_heading(doc, "A. M1: QUANT Replication on FordA", level=2)
    add_body(
        doc,
        "Table 2 compares the 30-resample Google Colab replication against the published FordA accuracy figures [4]. The mean accuracy "
        "across 30 resamples is 96.81% (SD = 0.46 pp), within −0.09 pp of the reference value (96.90%, SD = 0.53 pp). On the official split, "
        "the replicated score differs by −0.38 pp (96.74% vs. 97.12%), compatible with library-level pseudo-random number generator differences."
    )
    add_table_styled(
        doc,
        "Table 2. M1 Replication Accuracy vs. Reference on FordA (30 Resamples, Colab)",
        ["Evaluation", "Reference [4]", "Replicated", "Delta (pp)"],
        [
            ["Official split", "97.12%", "96.74%", "−0.38"],
            ["Mean of 30 resamples", "96.90%", "96.81%", "−0.09"],
            ["SD of 30 resamples", "0.53 pp", "0.46 pp", "—"],
        ],
        col_widths_in=[2.37, 1.30, 1.30, 1.30],
        font_size=8.6,
    )

    add_heading(doc, "B. M2: Official Splits on FordA and FordB", level=2)
    add_body(
        doc,
        f"Table 3 reports performance on the official holdout splits of FordA and FordB under the unified 2-thread runtime. Note that the "
        f"+0.08 pp (1-sample) difference for QUANT+ET on FordA relative to Table 2 reflects running scikit-learn {env['sklearn']} locally "
        f"rather than 1.6.1 on Colab. On FordA, Welch48 Tuned (*N*_s = 128, subsampling 0.5) reaches {m2_fa_wt['macro_f1']:.2f}% Macro-F1 "
        f"and {m2_fa_wt['roc_auc']:.4f} ROC-AUC, ahead of QUANT+ExtraTrees ({m2_fa_q['macro_f1']:.2f}%) by "
        f"+{m2_fa_wt['macro_f1']-m2_fa_q['macro_f1']:.2f} pp with {m2_fa_fit_sp:.1f} times faster fitting, and ahead of Catch22 Tuned "
        f"({m2_fa_c22t['macro_f1']:.2f}%) by +{m2_fa_wt['macro_f1']-m2_fa_c22t['macro_f1']:.2f} pp. On FordB, where the official test split "
        f"contains added noise and shifted operating conditions, all pipelines decline relative to pooled CV. Welch48 Tuned attains "
        f"{m2_fb_wt['macro_f1']:.2f}% Macro-F1 (ROC-AUC {m2_fb_wt['roc_auc']:.4f}), ahead of QUANT+ExtraTrees ({m2_fb_q['macro_f1']:.2f}%, "
        f"AUC {m2_fb_q['roc_auc']:.4f}) by +{m2_fb_wt['macro_f1']-m2_fb_q['macro_f1']:.2f} pp, Catch22 Default ({m2_fb_c22['macro_f1']:.2f}%) "
        f"by +{m2_fb_wt['macro_f1']-m2_fb_c22['macro_f1']:.2f} pp, and Catch22 Tuned ({m2_fb_c22t['macro_f1']:.2f}%) by "
        f"+{m2_fb_wt['macro_f1']-m2_fb_c22t['macro_f1']:.2f} pp."
    )

    m_labels = {
        "QUANT_ET": "QUANT + ExtraTrees",
        "Welch48_Default_ET": "Welch48 Default (256, 0.1)",
        "Welch48_Tuned_ET": "Welch48 Tuned (128, 0.5)",
        "Catch22_ET": "Catch22 Default (0.1)",
        "Catch22_Tuned_ET": "Catch22 Tuned (0.5)",
        "QUANT_Ridge": "QUANT + Ridge",
    }
    m_order = ["QUANT_ET", "Welch48_Default_ET", "Welch48_Tuned_ET", "Catch22_ET", "Catch22_Tuned_ET", "QUANT_Ridge"]

    m2_rows = []
    for ds in ["FordA", "FordB"]:
        ba, bf, bau, bfit = (
            m2[m2["dataset"] == ds]["accuracy"].max(),
            m2[m2["dataset"] == ds]["macro_f1"].max(),
            m2[m2["dataset"] == ds]["roc_auc"].max(),
            m2[m2["dataset"] == ds]["fit_seconds"].min(),
        )
        for mi, m in enumerate(m_order):
            r = gm2(ds, m)
            a_s = f"**{r['accuracy']:.2f}**" if abs(r["accuracy"] - ba) < 1e-6 else f"{r['accuracy']:.2f}"
            f_s = f"**{r['macro_f1']:.2f}**" if abs(r["macro_f1"] - bf) < 1e-6 else f"{r['macro_f1']:.2f}"
            u_s = f"**{r['roc_auc']:.4f}**" if abs(r["roc_auc"] - bau) < 1e-6 else f"{r['roc_auc']:.4f}"
            t_s = f"**{r['fit_seconds']:.2f}**" if abs(r["fit_seconds"] - bfit) < 1e-6 else f"{r['fit_seconds']:.2f}"
            m2_rows.append([ds if mi == 0 else "", m_labels[m], f"{int(r['dim']):,}", a_s, f_s, u_s, t_s])
    add_table_styled(
        doc,
        "Table 3. M2 Official Split Results on FordA (3,601/1,320) and FordB (3,636/810)",
        ["Dataset", "Method", "Dim.", "Acc. (%)", "Macro-F1 (%)", "ROC-AUC", "Fit (s)"],
        m2_rows,
        col_widths_in=[0.70, 1.85, 0.58, 0.78, 0.90, 0.80, 0.66],
        font_size=8.4,
        numeric_from_col=2,
        group_breaks=[5],
    )

    add_heading(doc, "C. M3 and LOLO: Cross-Domain Results and Statistical Tests", level=2)
    add_body(
        doc,
        f"Table 4 and Figure 1 summarize 5-fold stratified CV on all three datasets plus LOLO 4-fold cross-load validation on CWRU-10. "
        f"Welch48 Tuned achieves the highest mean Macro-F1, balanced accuracy, and ROC-AUC on all four evaluations: "
        f"{fa_wt['macro_f1_mean']:.2f}% ± {fa_wt['macro_f1_std']:.2f}% on FordA, "
        f"{fb_wt['macro_f1_mean']:.2f}% ± {fb_wt['macro_f1_std']:.2f}% on FordB, "
        f"{cw5_wt['macro_f1_mean']:.2f}% ± {cw5_wt['macro_f1_std']:.2f}% on CWRU-10 5-fold CV ({cw5_err_wt} errors out of 4,000), and "
        f"{cwl_wt['macro_f1_mean']:.2f}% ± {cwl_wt['macro_f1_std']:.2f}% on CWRU-10 LOLO. Raising Catch22 subsampling from 0.1 to 0.5 "
        f"improves its Macro-F1 on FordA ({fa_c22d['macro_f1_mean']:.2f}% to {fa_c22t['macro_f1_mean']:.2f}%), CWRU-10 5-fold "
        f"({cw5_c22d['macro_f1_mean']:.2f}% to {cw5_c22t['macro_f1_mean']:.2f}%), and CWRU-10 LOLO ({cwl_c22d['macro_f1_mean']:.2f}% to "
        f"{cwl_c22t['macro_f1_mean']:.2f}%), yet Catch22 Tuned still trails Welch48 Tuned by 3.08 to 6.35 pp across all four evaluations. "
        f"Fitting time for Welch48 Tuned ranges from {min(fit_wt_vals):.2f} s to {max(fit_wt_vals):.2f} s, which is {fit_sp_min:.0f} to "
        f"{fit_sp_max:.0f} times faster than QUANT+ExtraTrees ({min(fit_q_vals):.2f} s to {max(fit_q_vals):.2f} s)."
    )
    add_body(
        doc,
        f"CWRU-10 exposes a sharp gap between random CV and cross-load validation for linear classification. QUANT+Ridge reaches "
        f"{cw5_r['macro_f1_mean']:.2f}% ± {cw5_r['macro_f1_std']:.2f}% when windows from the same load appear in both training and test "
        f"folds, but drops to {cwl_r['macro_f1_mean']:.2f}% ± {cwl_r['macro_f1_std']:.2f}% under LOLO, indicating sensitivity of linear "
        f"hyperplanes on QUANT features to load-dependent amplitude shifts. ExtraTrees on normalized Welch48 features remains above 99.1% "
        f"under the same cross-load split."
    )

    ev_meta = [
        ("FordA_5Fold", "FordA (5-Fold)"),
        ("FordB_5Fold", "FordB (5-Fold)"),
        ("CWRU10_5Fold", "CWRU-10 (5-Fold)"),
        ("CWRU10_LOLO", "CWRU-10 (LOLO)"),
    ]
    cv_rows = []
    for ev, elbl in ev_meta:
        bb, bf, bau, bfit = (
            cv[cv["evaluation"] == ev]["bal_acc_mean"].max(),
            cv[cv["evaluation"] == ev]["macro_f1_mean"].max(),
            cv[cv["evaluation"] == ev]["roc_auc_mean"].max(),
            cv[cv["evaluation"] == ev]["fit_mean"].min(),
        )
        for mi, m in enumerate(m_order):
            r = gcv(ev, m)
            bs = f"{r['bal_acc_mean']:.2f} ± {r['bal_acc_std']:.2f}"
            fs = f"{r['macro_f1_mean']:.2f} ± {r['macro_f1_std']:.2f}"
            us = f"{r['roc_auc_mean']:.4f}"
            ts = f"{r['fit_mean']:.2f}"
            cv_rows.append([
                elbl if mi == 0 else "",
                m_labels[m],
                f"**{bs}**" if abs(r["bal_acc_mean"] - bb) < 1e-6 else bs,
                f"**{fs}**" if abs(r["macro_f1_mean"] - bf) < 1e-6 else fs,
                f"**{us}**" if abs(r["roc_auc_mean"] - bau) < 1e-6 else us,
                f"**{ts}**" if abs(r["fit_mean"] - bfit) < 1e-6 else ts,
            ])
    add_table_styled(
        doc,
        "Table 4. Unified Cross-Validation Results (Mean ± SD) Across FordA, FordB, CWRU-10 (5-Fold), and CWRU-10 LOLO (4-Fold)",
        ["Evaluation", "Method", "Bal. Acc. (%)", "Macro-F1 (%)", "ROC-AUC", "Fit (s)"],
        cv_rows,
        col_widths_in=[1.10, 1.77, 1.05, 1.05, 0.72, 0.58],
        font_size=8.1,
        numeric_from_col=2,
        group_breaks=[5, 11, 17],
    )
    add_figure(
        doc,
        OUT_DIR / "fig1_cv_f1.png",
        "Figure 1. Macro-F1 (mean ± SD across folds) on FordA, FordB, CWRU-10 (5-fold CV), and CWRU-10 (LOLO cross-load). Dotted line marks 100%.",
        width_in=4.35,
    )

    add_body(
        doc,
        f"Table 5 lists the paired and sample-level tests against QUANT+ExtraTrees (Holm-adjusted across five comparators per evaluation). "
        f"At the default setting (*N*_s = 256, subsampling 0.1), Welch48 shows no statistically significant Macro-F1 difference on FordA "
        f"(*p*_Holm = {t_fa_def['p_holm']:.3f}) or FordB (*p*_Holm = {t_fb_def['p_holm']:.3f}), and fewer discordant OOF errors on CWRU-10 "
        f"LOLO (*b*/*c* = {int(t_cwl_def['mcnemar_b'])}/{int(t_cwl_def['mcnemar_c'])}, *p*_McNemar = {t_cwl_def['mcnemar_p']:.4f}). With the "
        f"tuned setting (*N*_s = 128, subsampling 0.5), Welch48 scores higher than QUANT+ExtraTrees on FordA under all three criteria "
        f"(+{t_fa_tun['delta_pp']:.2f} pp, *p*_Holm = {t_fa_tun['p_holm']:.3f}, *p*_NB = {t_fa_tun['p_nb']:.3f}, McNemar "
        f"*b*/*c* = {int(t_fa_tun['mcnemar_b'])}/{int(t_fa_tun['mcnemar_c'])}, *p* = {t_fa_tun['mcnemar_p']:.3f}). On FordB, the "
        f"+{t_fb_tun['delta_pp']:.2f} pp Macro-F1 gain reaches *p*_Holm = {t_fb_tun['p_holm']:.3f} (*p*_raw = {t_fb_tun['p_raw']:.3f}) at "
        f"fold level and *b*/*c* = {int(t_fb_tun['mcnemar_b'])}/{int(t_fb_tun['mcnemar_c'])} (*p*_McNemar = {t_fb_tun['mcnemar_p']:.4f}) at "
        f"sample level. On CWRU-10 LOLO, the fold-level test has low power (df = 3, *p*_Holm = {t_cwl_tun['p_holm']:.3f}), while McNemar finds "
        f"{int(t_cwl_tun['mcnemar_b'])} vs. {int(t_cwl_tun['mcnemar_c'])} discordant errors "
        f"(*p*_McNemar = {fmt_p_markup(t_cwl_tun['mcnemar_p'])}). Both Catch22 Default and Catch22 Tuned score significantly below "
        f"QUANT+ExtraTrees on all three 5-fold benchmarks (*p*_Holm ≤ {max_catch_5f_p:.4f})."
    )

    comp_short = {
        "Welch48_Default_ET": "Welch48 Default",
        "Welch48_Tuned_ET": "Welch48 Tuned",
        "Catch22_ET": "Catch22 (0.1)",
        "Catch22_Tuned_ET": "Catch22 (0.5)",
        "QUANT_Ridge": "QUANT + Ridge",
    }
    comp_order = ["Welch48_Default_ET", "Welch48_Tuned_ET", "Catch22_ET", "Catch22_Tuned_ET", "QUANT_Ridge"]
    test_rows = []
    for ev, elbl in ev_meta:
        for ci, comp in enumerate(comp_order):
            r = gt(ev, comp)
            sgn = "+" if r["delta_pp"] >= 0 else ""
            ph = f"**{fmt_p_markup(r['p_holm'])}**" if r["p_holm"] < 0.05 else fmt_p_markup(r["p_holm"])
            pm = f"**{fmt_p_markup(r['mcnemar_p'])}**" if r["mcnemar_p"] < 0.05 else fmt_p_markup(r["mcnemar_p"])
            test_rows.append([
                elbl if ci == 0 else "",
                comp_short[comp],
                f"{sgn}{r['delta_pp']:.2f}",
                f"{r['t_stat']:.2f} ({int(r['df'])})",
                ph,
                f"{r['t_nb']:.2f} ({fmt_p_markup(r['p_nb'])})",
                f"{int(r['mcnemar_b'])}/{int(r['mcnemar_c'])}",
                pm,
            ])
    add_table_styled(
        doc,
        "Table 5. Statistical Tests Against QUANT+ExtraTrees (Holm-Adjusted Across Five Comparators per Evaluation)",
        ["Evaluation", "Comparator", "Δ (pp)", "*t* (df)", "*p*_Holm", "*t*_NB (*p*_NB)", "*b*/*c*", "*p*_McNemar"],
        test_rows,
        col_widths_in=[1.02, 1.05, 0.56, 0.72, 0.66, 0.90, 0.62, 0.74],
        font_size=7.7,
        numeric_from_col=2,
        group_breaks=[4, 9, 14],
    )

    add_heading(doc, "D. Welch Segment Length and Subsampling Sensitivity", level=2)
    add_body(
        doc,
        f"Table 6 and Figure 2 report the 2×3 grid over *N*_s ∈ {{128, 256}} and ExtraTrees subsampling ∈ {{0.1, sqrt, 0.5}} "
        f"(corresponding to 4, 6, and 24 candidate features per split for Welch48). The (256, 0.1) and (128, 0.5) rows match Table 4 identically."
    )
    add_figure(
        doc,
        OUT_DIR / "fig2_sensitivity.png",
        "Figure 2. Effect of Welch segment length (*N*_s = 128 vs. 256) and ExtraTrees subsampling fraction (candidate features/split in parentheses) on (a) FordA (5-fold), (b) FordB (5-fold), and (c) CWRU-10 (LOLO). Dashed lines and shaded bands show QUANT+ET mean ± SD; dotted line in (c) marks 100%.",
        width_in=6.15,
    )
    add_body(
        doc,
        f"At each fixed subsampling fraction, shortening *N*_s from 256 to 128 raises mean Macro-F1 in all 12 paired settings across the "
        f"four evaluations (gains of +{min(ab_deltas):.2f} to +{max(ab_deltas):.2f} pp on FordA and FordB, and +{min(cwl_deltas):.2f} to "
        f"+{max(cwl_deltas):.2f} pp on CWRU-10 LOLO). Cross-fold SD also drops across the board: from 0.74 to 0.24 pp on FordA (at 0.5), "
        f"from 0.87 to 0.41 pp on FordB (at 0.1), and from 1.21 to 0.50 pp on CWRU-10 LOLO (at sqrt). Increasing subsampling from 0.1 to "
        f"sqrt or 0.5 provides additional stability with modest fitting overhead. On CWRU-10 LOLO, (128, sqrt) reaches the highest observed "
        f"score ({cwl_best_sens['macro_f1_mean']:.2f}% ± {cwl_best_sens['macro_f1_std']:.2f}%), within 0.10 pp of the uniform tuned "
        f"configuration (128, 0.5)."
    )

    sens_rows = []
    for nperseg in [256, 128]:
        for mf in ["0.1", "sqrt", "0.5"]:
            tag = " (def.)" if (nperseg == 256 and mf == "0.1") else (" (tuned)" if (nperseg == 128 and mf == "0.5") else "")
            cells = []
            for ev, _ in ev_meta:
                r = gsens(ev, nperseg, mf)
                best = sens[sens["evaluation"] == ev]["macro_f1_mean"].max()
                s = f"{r['macro_f1_mean']:.2f} ± {r['macro_f1_std']:.2f}"
                cells.append(f"**{s}**" if abs(r["macro_f1_mean"] - best) < 1e-6 else s)
            sens_rows.append([f"({nperseg}, {mf}){tag}"] + cells)
    add_table_styled(
        doc,
        "Table 6. Welch48 Sensitivity Grid (Macro-F1 % Mean ± SD) Over Segment Length *N*_s and ExtraTrees Subsampling",
        ["(*N*_s, subsampling)", "FordA (5-Fold)", "FordB (5-Fold)", "CWRU-10 (5-Fold)", "CWRU-10 (LOLO)"],
        sens_rows,
        col_widths_in=[1.47, 1.20, 1.20, 1.20, 1.20],
        font_size=8.4,
        group_breaks=[2],
    )

    # IV. Discussion
    add_heading(doc, "IV. DISCUSSION")
    add_heading(doc, "A. Computational Cost and Model Size", level=2)
    add_body(
        doc,
        f"Tables 7 and 8 and Figure 3 report cold-start batch extraction and single-sample streaming timings on the same 2-thread CPU runtime. "
        f"In batch mode, Welch48 (*N*_s = 128) runs in {min(b_w128_ms):.3f} to {max(b_w128_ms):.3f} ms/sample "
        f"({min(b_w128_sps):,.0f} to {max(b_w128_sps):,.0f} samples/s), which is {min(b_q_ratios):.1f} to {max(b_q_ratios):.1f} times faster "
        f"than QUANT and {min(b_c_ratios):.1f} to {max(b_c_ratios):.1f} times faster than Catch22. Vectorized NumPy/SciPy FFT computation "
        f"across the full batch accounts for this gap."
    )
    add_body(
        doc,
        f"In unbatched single-sample streaming (Table 8), Welch48 extraction takes {st_ext_w_min:.2f} to {st_ext_w_max:.2f} ms per sample "
        f"compared with {st_ext_q_min:.2f} to {st_ext_q_max:.2f} ms for QUANT (about {st_ext_sp:.0f} times faster), lowering total end-to-end "
        f"latency from {st_tot_q_min:.2f}–{st_tot_q_max:.2f} ms to {st_tot_w_min:.2f}–{st_tot_w_max:.2f} ms. Catch22 achieves lower "
        f"single-sample extraction time ({st_fa_c22['extract_ms_mean']:.2f}–{st_cw_c22t['extract_ms_mean']:.2f} ms) because its C extension "
        f"avoids Python-level per-call SciPy setup, but it yields lower accuracy and produces larger serialized forests "
        f"({st_fa_c22['model_size_mb']:.2f} MB at 0.1 and {st_fa_c22t['model_size_mb']:.2f} MB at 0.5 on FordA, vs. "
        f"{st_fa_wt['model_size_mb']:.2f} MB for Welch48 Tuned). Moving Welch48 from (256, 0.1) to (128, 0.5) reduces serialized model size "
        f"by a factor of {mb_red_fa:.1f} on FordA ({st_fa_wd['model_size_mb']:.2f} to {st_fa_wt['model_size_mb']:.2f} MB) and "
        f"{mb_red_cw:.1f} on CWRU-10 ({st_cw_wd['model_size_mb']:.2f} to {st_cw_wt['model_size_mb']:.2f} MB), because allowing 24 candidate "
        f"features per split leads to shallower trees."
    )

    lat_rows = []
    for key, lbl, dim in [("Welch48_n128", "Welch48 (*N*_s = 128)", 48), ("Welch48_n256", "Welch48 (*N*_s = 256)", 48), ("QUANT_4469D", "QUANT", 4469), ("Catch22_22D", "Catch22", 22)]:
        fa, fb, cw = batch["FordA"][key], batch["FordB"][key], batch["CWRU10"][key]
        sps = [batch[d]["QUANT_4469D"]["per_sample_ms"] / batch[d][key]["per_sample_ms"] for d in ["FordA", "FordB", "CWRU10"]]
        sp_s = "1.0×" if key == "QUANT_4469D" else f"{min(sps):.1f}–{max(sps):.1f}×"
        lat_rows.append([lbl, f"{dim:,}", f"{fa['per_sample_ms']:.3f}", f"{fa['throughput_sps']:,.0f}", f"{fb['per_sample_ms']:.3f}", f"{cw['per_sample_ms']:.3f}", sp_s])
    add_table_styled(
        doc,
        "Table 7. Cold-Start Batch Feature Extraction Latency on 2-Thread CPU",
        ["Extractor", "Dim.", "FordA ms", "FordA samp/s", "FordB ms", "CWRU ms", "vs. QUANT"],
        lat_rows,
        col_widths_in=[1.42, 0.60, 0.80, 0.95, 0.80, 0.80, 0.90],
        font_size=8.3,
    )
    add_figure(
        doc,
        OUT_DIR / "fig3_latency.png",
        "Figure 3. Cold-start batch feature extraction latency (log scale, ms/sample) across FordA (*N* = 1,320), FordB (*N* = 810), and CWRU-10 (*N* = 1,000) on 2 CPU threads.",
        width_in=4.35,
    )

    stream_rows = []
    for si, ds in enumerate(["FordA", "CWRU10"]):
        dl = "FordA" if ds == "FordA" else "CWRU-10"
        items = [s for s in lat["streaming"] if s["dataset"] == ds]
        for ii, s in enumerate(items):
            stream_rows.append([
                dl if ii == 0 else "",
                m_labels[s["method"]],
                f"{s['extract_ms_mean']:.2f}",
                f"{s['predict_ms_mean']:.2f}",
                f"{s['total_ms_mean']:.2f}",
                f"{s['throughput_sps']:.1f}",
                f"{s['model_size_mb']:.2f}",
            ])
    add_table_styled(
        doc,
        "Table 8. Single-Sample Streaming Latency (Mean Over 200 Samples) and Serialized Model Size",
        ["Dataset", "Method", "Extract (ms)", "Predict (ms)", "Total (ms)", "samp/s", "Model (MB)"],
        stream_rows,
        col_widths_in=[0.70, 1.77, 0.80, 0.80, 0.76, 0.68, 0.76],
        font_size=8.1,
        numeric_from_col=2,
        group_breaks=[4],
    )

    add_heading(doc, "B. Feature Ablation and Error Analysis", level=2)
    add_body(
        doc,
        f"Table 9 and Figure 4 break down Welch48 into its three feature groups across both physical domains. On FordA and FordB, the eight "
        f"time-domain shape statistics alone achieve 68.26% to 73.17% Macro-F1, whereas the 40 spectral features achieve 96.81% to 97.46% "
        f"on FordA and 92.17% to 93.03% on FordB. Adding the eight time-domain features gives small gains on FordB "
        f"(+{min(fb_abl_d):.2f} to +{max(fb_abl_d):.2f} pp) and leaves FordA nearly unchanged ({min(fa_abl_d):.2f} to {max(fa_abl_d):.2f} pp)."
    )
    add_body(
        doc,
        "On CWRU-10 LOLO, the pattern differs. Because localized bearing faults generate repeated impulsive impacts, the eight time-domain "
        "features reach 85.75% to 87.83% on their own. At the same time, the 32 relative bandpowers alone reach 99.60% to 99.65% under "
        "unseen motor loads. Normalizing each band by total PSD power reduces sensitivity to load-driven amplitude changes."
    )

    abl_rows = []
    for skey, slbl, dim in [("Time_8D", "Time-domain shape", 8), ("PSD_8D", "Welch PSD stats", 8), ("Bandpower_32D", "Relative bandpowers", 32), ("Spectral_40D", "Spectral (PSD + bands)", 40), ("Full_48D", "Full Welch48", 48)]:
        cells = []
        for ev in ["FordA_5Fold", "FordB_5Fold", "CWRU10_LOLO"]:
            for npg, mf in [(256, "0.1"), (128, "0.5")]:
                r = gabl(ev, npg, mf, skey)
                cells.append(f"{r['macro_f1_mean']:.2f}±{r['macro_f1_std']:.2f}")
        abl_rows.append([slbl, str(dim)] + cells)
    add_table_styled(
        doc,
        "Table 9. Feature-Group Ablation (Macro-F1 % Mean ± SD) Under Default (256, 0.1) and Tuned (128, 0.5) Settings",
        ["Feature subset", "Dim.", "FordA Def.", "FordA Tun.", "FordB Def.", "FordB Tun.", "LOLO Def.", "LOLO Tun."],
        abl_rows,
        col_widths_in=[1.35, 0.42, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75],
        font_size=7.6,
    )
    add_figure(
        doc,
        OUT_DIR / "fig4_ablation.png",
        "Figure 4. Feature-group ablation under tuned settings (*N*_s = 128, subsampling 0.5) across FordA, FordB, and CWRU-10 LOLO. Dotted line marks 100%.",
        width_in=4.35,
    )

    add_body(
        doc,
        f"Figures 5 and 6 show the OOF confusion matrices for QUANT+ExtraTrees and Welch48 Tuned. On FordA (*N* = 4,921), total errors fall from "
        f"{fa_cm_q[0][1]+fa_cm_q[1][0]} for QUANT ({fa_cm_q[0][1]} FP, {fa_cm_q[1][0]} FN) and {fa_cm_wd[0][1]+fa_cm_wd[1][0]} for "
        f"Welch48 Default ({fa_cm_wd[0][1]} FP, {fa_cm_wd[1][0]} FN) to {fa_cm_wt[0][1]+fa_cm_wt[1][0]} for Welch48 Tuned "
        f"({fa_cm_wt[0][1]} FP, {fa_cm_wt[1][0]} FN). Comparing impulse statistics on FordA's {imp_t['fn_count']} tuned FN cases against "
        f"the {imp_t['tp_count']:,} TP cases shows similar distributions: excess kurtosis is {imp_t['fn_kurt_mean']:.3f} ± {imp_t['fn_kurt_std']:.2f} "
        f"versus {imp_t['tp_kurt_mean']:.3f} ± {imp_t['tp_kurt_std']:.2f}, and crest factor is {imp_t['fn_crest_mean']:.2f} ± {imp_t['fn_crest_std']:.2f} "
        f"versus {imp_t['tp_crest_mean']:.2f} ± {imp_t['tp_crest_std']:.2f}. Residual false negatives therefore do not appear tied to "
        f"suppressed high-amplitude transients."
    )
    add_figure(
        doc,
        OUT_DIR / "fig5_cm_binary.png",
        "Figure 5. Out-of-fold binary confusion matrices on FordA (*N* = 4,921) and FordB (*N* = 4,446) comparing QUANT+ET and Welch48 Tuned (*N*_s = 128, subsampling 0.5).",
        width_in=4.15,
    )
    add_body(
        doc,
        f"On FordB (*N* = 4,446), Welch48 Tuned lowers total errors from {fb_cm_q[0][1]+fb_cm_q[1][0]} (QUANT: {fb_cm_q[0][1]} FP, "
        f"{fb_cm_q[1][0]} FN) to {fb_cm_wt[0][1]+fb_cm_wt[1][0]} ({fb_cm_wt[0][1]} FP, {fb_cm_wt[1][0]} FN), a reduction of 54 missed "
        f"faults. On CWRU-10 LOLO (*N* = 4,000), Figure 6 reports exact sample counts per cell: QUANT commits {cwl_err_q} errors "
        f"(concentrated in IR014 predicted as B014, 18 cases, and B021 predicted as IR014, 15 cases), whereas Welch48 Tuned commits "
        f"{cwl_err_wt} errors (largest off-diagonal cell: 9 IR014 cases predicted as B014, with single-sample errors in B021, OR014, and "
        f"OR021). By comparison, Catch22 Default commits {cwl_err_c22} errors, Catch22 Tuned commits {cwl_err_c22t} errors, and QUANT+Ridge "
        f"commits {cwl_err_r} errors (including 71 IR014 windows predicted as Normal)."
    )
    add_figure(
        doc,
        OUT_DIR / "fig6_cm_cwru_lolo.png",
        f"Figure 6. Out-of-fold confusion matrices on CWRU-10 LOLO (*N* = 4,000, 400 windows/class) with row-normalized shading and exact integer sample counts: (a) QUANT+ExtraTrees ({cwl_err_q} errors) and (b) Welch48 Tuned ({cwl_err_wt} errors).",
        width_in=6.15,
    )

    add_heading(doc, "C. Limitations", level=2)
    add_body(
        doc,
        "Four limitations apply to these results. First, FordA and FordB lack vehicle or recording-session identifiers, so group-CV by "
        "physical source could only be carried out on CWRU-10. Second, as noted by Hendriks *et al.* [13], CWRU LOLO separates motor loads "
        "yet still shares the same physical test-rig bearings across folds under relatively clean, constant-load laboratory conditions; "
        "evaluation on lower-SNR industrial audio such as MIMII [20] and cross-bearing variable-speed vibration benchmarks such as Paderborn "
        "[21] remains future work. Third, the tuned Welch48 configuration (*N*_s = 128, subsampling 0.5) was evaluated on the same CV folds "
        "used in the 2×3 sensitivity sweep rather than via nested CV, which may introduce slight selection optimism; however, *N*_s = 128 "
        "improves Macro-F1 across all 12 paired grid cells and on both independent official holdout splits (Table 3). Fourth, feature-group "
        "ablations vary feature dimension alongside ExtraTrees candidate counts, and non-significant Holm *p*-values cannot establish formal "
        "equivalence without pre-specified equivalence margins (e.g., TOST)."
    )

    # V. Conclusion
    add_heading(doc, "V. CONCLUSION")
    add_body(
        doc,
        f"This study compared Welch48 (48 features) against QUANT (4,469 features), Catch22 (22 features at 0.1 and 0.5 subsampling), and "
        f"Ridge classification on FordA, FordB, and CWRU-10 under a unified 2-thread CPU runtime. At baseline defaults (*N*_s = 256, "
        f"subsampling 0.1), Welch48 matches QUANT within statistical uncertainty on FordA and FordB while reducing fitting time. Shortening "
        f"the Welch segment length to *N*_s = 128 (six overlapping segments) and raising ExtraTrees subsampling to 0.5 produces the highest "
        f"Macro-F1 and ROC-AUC on all four evaluations: {fa_wt['macro_f1_mean']:.2f}% on FordA (*p*_Holm = {t_fa_tun['p_holm']:.3f} vs. QUANT), "
        f"{fb_wt['macro_f1_mean']:.2f}% on FordB ({m2_fb_wt['macro_f1']:.2f}% on the official shifted split), "
        f"{cw5_wt['macro_f1_mean']:.2f}% on CWRU-10 5-fold CV, and {cwl_wt['macro_f1_mean']:.2f}% on CWRU-10 LOLO ({cwl_err_wt} errors "
        f"out of 4,000). Catch22 Tuned still trails Welch48 Tuned by 3.08 to 6.35 pp. Alongside those scores, Welch48 executes batch "
        f"extraction {min(b_q_ratios):.1f} to {max(b_q_ratios):.1f} times faster than QUANT, trains ExtraTrees {fit_sp_min:.0f} to "
        f"{fit_sp_max:.0f} times faster, and stores forests in {st_mb_w_min:.2f} to {st_mb_w_max:.2f} MB. Within these three benchmarks, "
        f"normalized Welch spectral features with balanced tree subsampling offer an accurate and low-cost alternative to high-dimensional "
        f"interval quantiles."
    )

    # Data Availability
    add_heading(doc, "DATA AVAILABILITY AND REPRODUCIBILITY")
    add_body(
        doc,
        "FordA and FordB are available from the UEA/UCR Time Series Archive [1], and CWRU-10 from the Case Western Reserve University "
        "Bearing Data Center [14]. Source code, notebooks (M1 to M3), CWRU SHA-256 manifests, experiment scripts, and logs are available at "
        "https://github.com/RafaelDaisukee/quant-forda-replication and "
        "https://drive.google.com/drive/folders/1-11ILfh0fZx3R7f3XLLw6wMtvwK02qR-.",
        align=WD_ALIGN_PARAGRAPH.LEFT,
    )

    # References
    add_heading(doc, "REFERENCES")
    refs = [
        "[1] H. A. Dau *et al.*, \"The UCR time series archive,\" *IEEE/CAA J. Autom. Sinica*, vol. 6, no. 6, pp. 1293–1305, 2019. [Online]. Available: https://www.timeseriesclassification.com/.",
        "[2] IEEE World Congress on Computational Intelligence (WCCI), \"Competition on Performance Challenge: Classifying Automotive Subsystem Symptoms from Acoustic Data,\" Hong Kong, 2008.",
        "[3] W. A. Smith and R. B. Randall, \"Rolling element bearing diagnostics using the Case Western Reserve University data: A benchmark study,\" *Mech. Syst. Signal Process.*, vol. 64–65, pp. 100–131, 2015, doi: 10.1016/j.ymssp.2015.04.021.",
        "[4] A. Dempster, D. F. Schmidt, and G. I. Webb, \"QUANT: a minimalist interval method for time series classification,\" *Data Min. Knowl. Discov.*, vol. 38, pp. 2377–2402, 2024, doi: 10.1007/s10618-024-01036-9.",
        "[5] P. Geurts, D. Ernst, and L. Wehenkel, \"Extremely randomized trees,\" *Mach. Learn.*, vol. 63, pp. 3–42, 2006, doi: 10.1007/s10994-006-6226-1.",
        "[6] P. D. Welch, \"The use of fast Fourier transform for the estimation of power spectra: A method based on time averaging over short, modified periodograms,\" *IEEE Trans. Audio Electroacoust.*, vol. 15, no. 2, pp. 70–73, 1967, doi: 10.1109/TAU.1967.1161901.",
        "[7] C. H. Lubba, S. S. Sethi, P. Knaute, S. R. Schultz, B. D. Fulcher, and N. S. Jones, \"catch22: CAnonical Time-series CHaracteristics,\" *Data Min. Knowl. Discov.*, vol. 33, pp. 1821–1852, 2019, doi: 10.1007/s10618-019-00647-x.",
        "[8] A. Dempster, D. F. Schmidt, and G. I. Webb, \"MiniRocket: A very fast (almost) deterministic transform for time series classification,\" in *Proc. 27th ACM SIGKDD Conf. Knowledge Discovery and Data Mining*, 2021, pp. 248–257, doi: 10.1145/3447548.3467231.",
        "[9] C. W. Tan, A. Dempster, C. Bergmeir, and G. I. Webb, \"MultiRocket: multiple pooling operators and transformations for fast and effective time series classification,\" *Data Min. Knowl. Discov.*, vol. 36, pp. 1623–1646, 2022, doi: 10.1007/s10618-022-00844-1.",
        "[10] A. Dempster, D. F. Schmidt, and G. I. Webb, \"Hydra: competing convolutional kernels for fast and accurate time series classification,\" *Data Min. Knowl. Discov.*, vol. 37, no. 5, pp. 1779–1805, 2023, doi: 10.1007/s10618-023-00939-3.",
        "[11] M. Middlehurst, P. Schäfer, and A. Bagnall, \"Bake off redux: a review and experimental evaluation of recent time series classification algorithms,\" *Data Min. Knowl. Discov.*, vol. 38, no. 4, pp. 1958–2031, 2024, doi: 10.1007/s10618-024-01022-1.",
        "[12] D. Neupane and J. Seok, \"Bearing fault detection and diagnosis using Case Western Reserve University dataset with deep learning approaches: A review,\" *IEEE Access*, vol. 8, pp. 93155–93178, 2020, doi: 10.1109/ACCESS.2020.2990528.",
        "[13] J. Hendriks, P. Dumond, and D. Knox, \"Towards better benchmarking using the CWRU bearing fault dataset,\" *Mech. Syst. Signal Process.*, vol. 169, art. 108732, 2022, doi: 10.1016/j.ymssp.2021.108732.",
        "[14] Case Western Reserve University Bearing Data Center, \"12k Drive End Bearing Fault Data.\" [Online]. Available: https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data.",
        "[15] A. E. Hoerl and R. W. Kennard, \"Ridge regression: Biased estimation for nonorthogonal problems,\" *Technometrics*, vol. 12, no. 1, pp. 55–67, 1970, doi: 10.1080/00401706.1970.10488634.",
        "[16] F. Pedregosa *et al.*, \"Scikit-learn: Machine learning in Python,\" *J. Mach. Learn. Res.*, vol. 12, pp. 2825–2830, 2011.",
        "[17] S. Holm, \"A simple sequentially rejective multiple test procedure,\" *Scand. J. Stat.*, vol. 6, no. 2, pp. 65–70, 1979.",
        "[18] P. Virtanen *et al.*, \"SciPy 1.0: Fundamental algorithms for scientific computing in Python,\" *Nature Methods*, vol. 17, pp. 261–272, 2020, doi: 10.1038/s41592-019-0686-2.",
        "[19] C. Nadeau and Y. Bengio, \"Inference for the generalization error,\" *Mach. Learn.*, vol. 52, no. 3, pp. 239–281, 2003, doi: 10.1023/A:1024068612665.",
        "[20] H. Purohit *et al.*, \"MIMII Dataset: Sound dataset for malfunctioning industrial machine investigation and inspection,\" in *Proc. DCASE Workshop*, 2019, pp. 209–213.",
        "[21] C. Lessmeier, J. K. Kimotho, D. Zimmer, and W. Sextro, \"Condition monitoring of bearing damage in electromechanical drive systems by using motor current signals of electric motors,\" in *Proc. PHM Soc. Eur. Conf.*, vol. 3, no. 1, 2016.",
    ]
    for rf in refs:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.28)
        p.paragraph_format.first_line_indent = Inches(-0.28)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.line_spacing = 1.08
        add_rich_runs(p, rf, font_size=9.0)

    doc.save(DOCX_PATH)
    print(f"Saved {DOCX_PATH} ({DOCX_PATH.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
