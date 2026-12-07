import os, io, time, logging
from PIL import Image
from config import (
    ABOUT_NUMBERS, ABOUT_TASKS, active_metrics, BACKBONE_NAME, CLINICAL_DISPLAY, CONTRIB_CAPTION, her2_caution,
    LOW_TISSUE_WARNING, N_CLIN_WORD, SUBTYPE_NOT_IMAGE_ONLY, TEMPLATE_SOURCE
)
from preprocessing import receptor_surrogate_subtype
from llm import (
    _clinical_values, _ranked_subtypes, AI_EXTRA_LABELS, AI_LABELS, AI_PATCH_DISCLAIMER, AI_PATCHES_FOR_GEMINI,
    AI_TEXT_ONLY_DISCLAIMER, attention_share_note, clinical_consistency_flags, marker_reliability, marker_status,
    overall_confidence, OVERALL_CONFIDENCE_RULE, parse_interpretation, PROBABILITY_NOTE, RELIABILITY_RULE,
    report_facts, template_interpretation, TEXT_ONLY_SOURCE_NOTE, validation_note
)

# ── PDF ────────────────────────────────────────────────────────────────────────
PDF_NAVY, PDF_GREY, PDF_LIGHT = (31, 56, 100), (90, 90, 90), (232, 238, 247)
REPORT_DISCLAIMER = ("AI-assisted preliminary diagnostic support only. All findings require confirmation by IHC "
                     "and verification by a qualified pathologist.")
CONFIRMATION_ITEMS = ("ER and PR by immunohistochemistry (IHC).",
                      "HER2 by IHC, with in situ hybridisation (ISH) if IHC is equivocal (2+).",
                      "Ki-67 scoring.",
                      "Management is decided by the multidisciplinary team.")

# Section 5: fixed text per subtype (never written by Gemini). Only subtypes listed in
# PATHOLOGIST_CHECKLIST_REVIEWED are printed; the others are drafts awaiting review.
PATHOLOGIST_CHECKLIST = {
    "Luminal A":       ["Usually low to intermediate histological grade",
                        "Well-formed tubules",
                        "Low mitotic count",
                        "Low nuclear pleomorphism"],
    # DRAFT - awaiting review
    "Luminal B":       ["Usually intermediate to high histological grade",
                        "Less tubule formation than Luminal A",
                        "Higher mitotic count than Luminal A",
                        "Moderate to marked nuclear pleomorphism"],
    # DRAFT - awaiting review
    "HER2(+)":         ["Usually high histological grade",
                        "Marked nuclear pleomorphism, often with prominent nucleoli",
                        "High mitotic count",
                        "Little tubule formation; necrosis may be present"],
    # DRAFT - awaiting review
    "Triple Negative": ["Usually high histological grade, often in solid sheets",
                        "Little or no tubule formation",
                        "High mitotic count and marked nuclear pleomorphism",
                        "Necrosis, pushing borders or a prominent lymphocytic infiltrate may be present"],
}
PATHOLOGIST_CHECKLIST_REVIEWED = {"Luminal A"}   # add a subtype here once its text has been reviewed

PDF_FOOTER = "Research prototype for clinician review. Not a medical device. Not a diagnosis."

class _ReportPDF:
    """Shared layout for the simple and the detailed report (A4, Helvetica, Latin-1 text)."""
    M = 12

    def __init__(self, subtitle, compact=False):
        from fpdf import FPDF, FontFace   # imported on first use (keeps start-up fast)
        self.compact = compact            # simple report: tighter spacing so it fits on one page
        self.M = 10 if compact else 12

        class _FooterPDF(FPDF):
            def footer(self):             # every page, inside the bottom margin (below the text area)
                self.set_y(-7)
                self.set_font("Helvetica", "I", 7); self.set_text_color(*PDF_GREY)
                self.cell(0, 4, PDF_FOOTER, align="C")
                self.set_text_color(0, 0, 0)
        self.pdf = pdf = _FooterPDF(format="A4")
        pdf.set_margins(self.M, self.M, self.M)
        pdf.set_auto_page_break(True, margin=self.M)
        pdf.add_page()
        self.W = pdf.w - 2 * self.M
        self.bold = FontFace(emphasis="BOLD")
        self.hdr  = FontFace(emphasis="BOLD", fill_color=PDF_LIGHT, color=PDF_NAVY)
        self.n = 0
        if os.path.exists("UM_Logo.png"):
            pdf.image("UM_Logo.png", x=self.M, y=self.M, w=22)
        pdf.set_xy(self.M, self.M + 1)
        pdf.set_font("Helvetica", "B", 14); pdf.set_text_color(*PDF_NAVY)
        pdf.cell(0, 7, "AI ASSISTED BREAST CANCER CLASSIFICATION REPORT", align="C", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 9); pdf.set_text_color(*PDF_GREY)
        pdf.cell(0, 5, f"{subtitle} | Biomarker Prediction Support System | UMMC", align="C",
                 new_x="LMARGIN", new_y="NEXT")
        pdf.set_text_color(0, 0, 0)
        pdf.set_y(self.M + 19)

    # ── building blocks ──
    def heading(self, text, space=20):
        pdf = self.pdf
        if pdf.get_y() + space > pdf.h - self.M:      # keep a heading with the start of its content
            pdf.add_page()
        self.n += 1
        gap = 0.8 if self.compact else 1.5
        pdf.ln(gap)
        pdf.set_font("Helvetica", "B", 10.5); pdf.set_text_color(*PDF_NAVY)
        pdf.cell(0, 5.5 if self.compact else 6, _latin1(f"{self.n}. {text}"), new_x="LMARGIN", new_y="NEXT")
        pdf.set_draw_color(*PDF_NAVY); pdf.line(self.M, pdf.get_y(), self.M + self.W, pdf.get_y())
        pdf.set_text_color(0, 0, 0); pdf.ln(gap)

    def para(self, text, size=9, style="", h=4.4, color=None):
        pdf = self.pdf
        pdf.set_font("Helvetica", style, size)
        if color:
            pdf.set_text_color(*color)
        pdf.multi_cell(0, h, _latin1(text), align="L", new_x="LMARGIN", new_y="NEXT")
        pdf.set_text_color(0, 0, 0)

    def note(self, text, size=7.5):
        self.para(text, size=size, style="I", h=3.6, color=PDF_GREY)

    def bullets(self, items, size=9, h=4.4):
        pdf = self.pdf
        pdf.set_font("Helvetica", "", size)
        for b in items:
            pdf.set_x(self.M + 2); pdf.cell(4, h, "-")
            pdf.multi_cell(self.W - 6, h, _latin1(b), align="L", new_x="LMARGIN", new_y="NEXT")

    def callout(self, title, lines, fill=(253, 243, 220), edge=(214, 158, 46), ink=(140, 85, 0)):
        pdf = self.pdf
        pdf.set_fill_color(*fill); pdf.set_draw_color(*edge)
        pdf.set_font("Helvetica", "B", 8.5); pdf.set_text_color(*ink)
        pdf.cell(0, 5, _latin1(f"  {title}"), border="LTR", fill=True, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 8.5); pdf.set_text_color(0, 0, 0)
        pdf.multi_cell(0, 4.1, _latin1("\n".join(f"- {x}" for x in lines)), border="LBR", fill=True, align="L",
                       padding=(0.5, 2, 1.5, 2), new_x="LMARGIN", new_y="NEXT")

    # ── 1. Header, patient and case details ──
    def case_details(self, d, clinician):
        self.heading("Case and patient details")
        grade, fh = d.get("hist_grade"), d.get("family_history")
        dens = d.get("density")
        fields = [
            ("Case ID", d.get("case_id") or d.get("file") or "N/A"), ("Patient ID", d.get("patient_id") or "N/A"),
            ("Date", time.strftime("%Y-%m-%d %H:%M")), ("Reviewing clinician", clinician or "______________"),
            ("Age", f"{int(d['age'])} years" if d.get("age") else "Not provided"),
            ("Tumour size", f"{int(d['tumour_size'])} mm" if d.get("tumour_size") else "Not provided"),
            ("Histological grade", {1: "Grade 1 (well diff.)", 2: "Grade 2 (moderately diff.)",
                                    3: "Grade 3 (poorly diff.)"}.get(grade, str(grade)) if grade else "Not provided"),
            ("Lymph nodes", d.get("lymph_nodes") if d.get("lymph_nodes") not in (None, "", "Unknown") else "Not provided"),
            ("BRCA family history", "Not recorded" if fh is None else ("Yes" if fh else "No")),
            ("Slide file", d.get("file") or "N/A"),
            ("Tissue coverage*", "N/A" if dens in (None, "") else f"{str(dens).rstrip('%')}% of image"),
        ]
        self.pdf.set_font("Helvetica", "", 8.8)
        with self.pdf.table(col_widths=(24, 26, 24, 26), line_height=4.6 if self.compact else 5.2,
                            first_row_as_headings=False,
                            borders_layout="HORIZONTAL_LINES", padding=(0.6, 1.5)) as t:
            for i in range(0, len(fields), 2):
                row = t.row()
                for lbl, val in fields[i:i + 2]:
                    row.cell(_latin1(lbl), style=self.bold); row.cell(_latin1(str(val)))
        self.note("* Tissue coverage = share of the slide image detected as tissue; an image-quality check only. "
                  "BRCA family history is context only and is not a model input.")

    # ── 2. Summary box ──
    def summary_box(self, d, flags):
        pdf = self.pdf
        self.heading("Summary", space=58)
        ranked = _ranked_subtypes(d["subtype"], d.get("conf"), d.get("subtype_probs"))
        (top_n, top_p), run = ranked[0], (ranked[1] if len(ranked) > 1 else None)
        pdf.set_fill_color(*PDF_LIGHT)
        pdf.set_font("Helvetica", "B", 12); pdf.set_text_color(*PDF_NAVY)
        pdf.cell(0, 7.5, _latin1(f"  Predicted subtype: {top_n}  {top_p:.1f}%"), fill=True,
                 new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 9); pdf.set_text_color(0, 0, 0)
        others = "   |   ".join(f"{k} {v:.1f}%" for k, v in ranked[2:])
        pdf.cell(0, 5.5, _latin1(f"  Runner-up: {run[0]} {run[1]:.1f}%" if run else "  Runner-up: not available")
                 + (_latin1(f"      Others: {others}") if others else ""), fill=True,
                 new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1.5)
        with pdf.table(col_widths=(40, 26, 30, 30), line_height=4.7 if self.compact else 5.2,
                       text_align=("LEFT", "LEFT", "RIGHT", "LEFT"),
                       headings_style=self.hdr, borders_layout="HORIZONTAL_LINES", padding=(0.6, 1.5)) as t:
            row = t.row()
            for h in ("Receptor", "Result", "Probability", "Reliability"):
                row.cell(h)
            for key, name in (("er", "Estrogen receptor (ER)"), ("pr", "Progesterone receptor (PR)"),
                              ("her2", "HER2")):
                p = d.get(f"{key}_c")
                row = t.row()
                row.cell(_latin1(name))
                row.cell(_latin1(marker_status(d[key], p)), style=self.bold)
                row.cell("-" if p is None else f"{float(p):.1f}%")
                row.cell(marker_reliability(key.upper(), p))
        pdf.ln(1.5)
        _, line = overall_confidence(d["subtype"], d.get("conf"), d.get("subtype_probs"))
        self.para(line, size=9.5, style="B", h=5)
        if flags:
            pdf.ln(1)
            self.callout("Flags to review", flags)
        self.note(f"{RELIABILITY_RULE} {OVERALL_CONFIDENCE_RULE} {PROBABILITY_NOTE}")

    # ── 3. Interpretation ──
    def interpretation(self, items, source):
        self.heading("Interpretation", space=40)
        self.note(f"Source: {source}. {interpretation_basis(items, source)}")
        disclaimer = ai_disclaimer(items, source)
        if disclaimer:
            self.para("Note: " + disclaimer, size=8, style="B", h=3.9, color=PDF_GREY)
        self.pdf.ln(0.5)
        size, h = (8.6, 4.0) if self.compact else (9, 4.4)
        for label, body in items:
            if self.pdf.get_y() + 12 > self.pdf.h - self.M:
                self.pdf.add_page()
            self.para(label, size=size, style="B", h=h + 0.2, color=PDF_NAVY)
            self.para(body, size=size, h=h)
            self.pdf.ln(0.5 if self.compact else 0.8)

    # ── 4. What the model looked at ──
    def patches(self, d):
        pdf, top = self.pdf, (d.get("gallery") or [])[:5]
        gap = 3
        tw = (self.W - gap * (max(len(top), 1) - 1)) / max(len(top), 1)
        self.heading("What the model looked at", space=26 + (2 * tw + 12 if top else 0))
        if not top:
            self.para("No patch images are available for this report.")
            return
        self.para(f"The {len(top)} patches with the highest attention. Upper row: H&E patch. Lower row: Grad-CAM for "
                  f"{d['subtype']} (red = regions that pushed the prediction towards it).", size=8.5, h=4.1)
        self.para("These are areas the model relied on. They are not tumour boundaries and not a morphological "
                  "diagnosis.", size=8.5, style="B", h=4.1)
        pdf.ln(1)
        y = pdf.get_y()
        for i, g in enumerate(top):
            x = self.M + i * (tw + gap)
            pdf.image(_pdf_jpeg(g["patch"], tw),   x=x, y=y,          w=tw, h=tw)
            pdf.image(_pdf_jpeg(g["overlay"], tw), x=x, y=y + tw + 1, w=tw, h=tw)
            pdf.set_xy(x, y + 2 * tw + 2)
            pdf.set_font("Helvetica", "B", 8)
            pdf.cell(tw, 4, f"#{g['rank']}  attention {g['attn']:.4f}", align="C")
        pdf.set_y(y + 2 * tw + 7)
        if d.get("attn_vals"):
            self.para(attention_share_note(d["attn_vals"]), size=8.5, h=4.2)

    # ── 5. Pathologist review checklist (static text) ──
    def checklist(self, subtype):
        self.heading("Pathologist review checklist", space=34)
        items = PATHOLOGIST_CHECKLIST.get(subtype)
        if not items or subtype not in PATHOLOGIST_CHECKLIST_REVIEWED:
            self.para(f"The checklist for {subtype} is awaiting review and is not shown yet.", size=9)
            return
        self.para(f"Features generally associated with {subtype} that a pathologist may check in the highlighted "
                  "patches:", size=9)
        self.bullets(items, size=9)
        self.note("Fixed reference text, not generated by AI. The model does not detect or measure these features; "
                  "it only shows which patches it relied on. Their presence or absence does not confirm or exclude "
                  "the subtype.")

    # ── 6. Input contributions ──
    def contributions(self, d):
        sc = (d.get("contributions") or {}).get("subtype")
        self.heading(f"Input contributions to {d['subtype']} (model reliance)", space=48)
        try:
            vals = _clinical_values(d)
            rows = [(CLINICAL_DISPLAY[k], vals.get(k) or "Not provided (average used)", f"{v:+.1f}")
                    for k, v in sorted(sc["contrib"].items(), key=lambda kv: -abs(kv[1]))]
        except Exception as e:
            if sc:
                logging.getLogger("ummc.xai").warning("Contribution table skipped in PDF: %s", e)
            self.para("Input contributions are not available for this case.")
            return
        self.pdf.set_font("Helvetica", "", 8.8)
        with self.pdf.table(col_widths=(40, 50, 36), width=126, align="LEFT", line_height=4.8,
                            text_align=("LEFT", "LEFT", "RIGHT"), headings_style=self.hdr,
                            borders_layout="HORIZONTAL_LINES", padding=(0.5, 1.5)) as t:
            row = t.row()
            for h in ("Clinical feature", "Value", "Change (points)"):
                row.cell(h)
            for r in rows:
                row = t.row()
                for c in r:
                    row.cell(_latin1(str(c)))
        self.pdf.ln(1)
        self.para(f"Image alone (all {N_CLIN_WORD} clinical features at the training average): {sc['reference']:.1f}% "
                  f"{d['subtype']}. With this patient's inputs: {sc['full']:.1f}%.", size=9)
        self.note(CONTRIB_CAPTION + " The values sum to the difference between these two figures.")

    # ── 7. Recommended confirmation ──
    def confirmation(self):
        self.heading("Recommended confirmation", space=26)
        self.bullets(CONFIRMATION_ITEMS, size=8.8 if self.compact else 9, h=4.0 if self.compact else 4.4)
        self.note("No patient-specific treatment advice is given.")

    # ── 8. Model performance and limitations (results/about_numbers.json only) ──
    def performance(self, compact=False):
        # detailed: keep the heading, table and notes together on one page
        self.heading("Model performance and limitations", space=72 if not compact else 26)
        m, A = active_metrics(), ABOUT_NUMBERS
        if not m:
            self.para("Test-set performance is not available (results/about_numbers.json missing).")
        elif compact:
            self.para(validation_note(), size=8.8)
        else:
            ds = A["dataset"]
            self.para(f"Test set: {ds['test']} {ds['name']} patients, never used for training or model selection; "
                      f"{BACKBONE_NAME}, single run. Source: results/about_numbers.json.", size=8.5, h=4.2)
            self.pdf.ln(0.5)
            self.pdf.set_font("Helvetica", "", 8.8)
            with self.pdf.table(col_widths=(30, 32, 28, 28), width=118, align="LEFT", line_height=4.8,
                                text_align=("LEFT", "RIGHT", "RIGHT", "RIGHT"), headings_style=self.hdr,
                                borders_layout="HORIZONTAL_LINES", padding=(0.5, 1.5)) as t:
                row = t.row()
                for h in ("Task", "Test accuracy", "Macro F1", "AUC"):
                    row.cell(h)
                for task in ABOUT_TASKS:
                    row = t.row()
                    row.cell(task); row.cell(f"{100 * m[task]['acc']:.1f}%")
                    row.cell(f"{m[task]['f1_macro']:.3f}"); row.cell(f"{m[task]['auc']:.3f}")
            self.pdf.ln(1)
        notes = [her2_caution() + " Confirm HER2 with IHC (ISH if 2+).", SUBTYPE_NOT_IMAGE_ONLY]
        if not compact:   # the simple report already states the probability note and has no heatmaps
            notes += [PROBABILITY_NOTE, "Heatmaps show where the model looked; they are not tumour boundaries."]
        self.bullets(notes, size=8.5 if compact else 8.8, h=3.9 if compact else 4.1)

    # ── 9. Signature, date, disclaimer ──
    def signoff(self, extra=""):
        pdf = self.pdf
        if pdf.get_y() + 20 > pdf.h - self.M:
            pdf.add_page()
        pdf.ln(2 if self.compact else 3)
        pdf.set_draw_color(180, 180, 180); pdf.line(self.M, pdf.get_y(), self.M + self.W, pdf.get_y()); pdf.ln(1.5)
        pdf.set_font("Helvetica", "", 9)
        pdf.cell(self.W / 2, 5, "Signature / date: ______________")
        pdf.cell(self.W / 2, 5, f"Report Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}", align="R",
                 new_x="LMARGIN", new_y="NEXT")
        self.note(REPORT_DISCLAIMER + (" " + extra if extra else ""))
        pdf.set_font("Helvetica", "I", 7.5); pdf.set_text_color(*PDF_GREY)
        pdf.cell(0, 3.8, f"Model: {BACKBONE_NAME}"); pdf.set_text_color(0, 0, 0)

    def output(self):
        return bytes(self.pdf.output())

def interpretation_items(d, summary, summary_source):
    """(items, source) for section 3: the AI text if it has the labelled structure, otherwise the
    template built from the same facts (e.g. a summary written by an older prompt version)."""
    items = None
    if summary_source != TEMPLATE_SOURCE:
        items = parse_interpretation(summary, AI_LABELS) or parse_interpretation(summary)
    if items:
        return items, summary_source
    return parse_interpretation(template_interpretation(report_facts(d))), "fixed template (AI text not used)"

def ai_disclaimer(items, source):
    """The labelled caution shown next to AI-written patch description / management context, or None."""
    if not any(lbl in AI_EXTRA_LABELS for lbl, _ in items or []):
        return None
    return AI_TEXT_ONLY_DISCLAIMER if TEXT_ONLY_SOURCE_NOTE in (source or "") else AI_PATCH_DISCLAIMER

def interpretation_basis(items, source):
    """Second half of the Source line: what the interpretation was written from."""
    if not any(lbl in AI_EXTRA_LABELS for lbl, _ in items or []):
        return "Written only from facts computed by the software; no images were used."
    if TEXT_ONLY_SOURCE_NOTE in (source or ""):
        return "Written from facts computed by the software; no patch images were sent."
    return (f"Written from facts computed by the software and the {AI_PATCHES_FOR_GEMINI} top-attention patches "
            "(not the whole slide).")

def _report_flags(d):
    flags = clinical_consistency_flags(d["subtype"], receptor_surrogate_subtype(d["er"], d["pr"], d["her2"], d.get("ki67")),
                                       d.get("ki67"), d.get("hist_grade"), d.get("er_c"), d.get("pr_c"),
                                       d.get("subtype_probs"))
    return flags + ([LOW_TISSUE_WARNING] if d.get("low_tissue") else [])

def create_pdf_report(case_id, er, pr, her2, subtype, confidence, density,
                      clinician, summary, gallery=None,
                      age=None, tumour_size=None, hist_grade=None, ki67=None,
                      patient_id=None, menopausal=None, lymph_nodes=None,
                      laterality=None, family_history=False, summary_source="Gemini API",
                      er_c=None, pr_c=None, her2_c=None, subtype_probs=None, slide_file=None,
                      low_tissue=False, attn_vals=None, contributions=None):
    """Detailed A4 report, sections 1-9. `menopausal` and `laterality` are accepted for old callers
    and not printed (no longer collected)."""
    d = dict(case_id=case_id, er=er, pr=pr, her2=her2, subtype=subtype, conf=confidence, density=density,
             gallery=gallery, age=age, tumour_size=tumour_size, hist_grade=hist_grade, ki67=ki67,
             patient_id=patient_id, lymph_nodes=lymph_nodes, family_history=family_history, er_c=er_c,
             pr_c=pr_c, her2_c=her2_c, subtype_probs=subtype_probs, file=slide_file, low_tissue=low_tissue,
             attn_vals=attn_vals, contributions=contributions)
    r = _ReportPDF("Detailed report")
    r.case_details(d, clinician)                                     # 1
    r.summary_box(d, _report_flags(d))                               # 2
    r.interpretation(*interpretation_items(d, summary, summary_source))   # 3
    r.patches(d)                                                     # 4
    r.checklist(subtype)                                             # 5
    r.contributions(d)                                               # 6
    r.confirmation()                                                 # 7
    r.performance()                                                  # 8
    r.signoff()                                                      # 9
    return r.output()

def _pdf_jpeg(arr, width_mm, dpi=150, quality=80):
    """Downsize an RGB array to `dpi` at its printed width and encode as JPEG (keeps the PDF small)."""
    img = Image.fromarray(arr).convert("RGB")
    px  = max(1, round(width_mm / 25.4 * dpi))
    if img.width > px:
        img = img.resize((px, round(img.height * px / img.width)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    buf.seek(0)
    return buf

def _latin1(text):
    """Core PDF fonts are latin-1 only; LLM text often contains dashes/symbols."""
    for a, b in {"—": "-", "–": "-", "≥": ">=", "≤": "<=", "→": "->", "•": "-",
                 "“": '"', "”": '"', "‘": "'", "’": "'", "…": "...", "×": "x", "≈": "~"}.items():
        text = text.replace(a, b)
    return text.encode("latin-1", "replace").decode("latin-1")
