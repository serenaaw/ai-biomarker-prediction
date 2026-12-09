import os, io, time, logging
from PIL import Image
from config import (
    local_time, ABOUT_NUMBERS, ABOUT_TASKS, active_metrics, BACKBONE_NAME, CLINICAL_DISPLAY, CONTRIB_CAPTION, her2_caution,
    AI_SERVICE_NOTE, LOW_TISSUE_WARNING, N_CLIN_WORD, SUBTYPE_NOT_IMAGE_ONLY, TEMPLATE_SOURCE
)
from preprocessing import receptor_surrogate_subtype
from llm import (
    _clinical_values, _ranked_subtypes, AI_EXTRA_LABELS, AI_LABELS, AI_PATCH_DISCLAIMER, AI_PATCHES_FOR_GEMINI, MDT_SENTENCE,
    AI_TEXT_ONLY_DISCLAIMER, attention_share_note, clinical_consistency_flags, conditional_workup, discordance,
    high_risk_features, marker_reliability, marker_status, needs_reliability_explainer, nodes_line,
    overall_confidence, OVERALL_CONFIDENCE_RULE, parse_interpretation, PROBABILITY_NOTE, provisional_impression,
    PROVISIONAL_LABEL, RELIABILITY_EXPLAINER, RELIABILITY_RULE, report_facts, size_band_line, template_interpretation,
    TEXT_ONLY_SOURCE_NOTE, validation_note, confidence_vs_accuracy_sentence, CAUSATION_SENTENCE,
    larger_or_node_positive, larger_or_node_positive_lead, patch_quality
)
from llm import (confidence_very_low, coverage_flag, receptor_probability_label, TABLE_PROBABILITY_NOTE,
                 WITHHELD_DESCRIPTION, WITHHELD_MANAGEMENT, withhold_subtype_specific)
from llm import patch_quality_flag, size_band, subtype_class_metrics
from report_content import COMMON_BRCA_TESTING, COMMON_LOCAL_TREATMENT, SUBTYPE_CONTENT
from ai_report import AI_SOURCE_LINE, ai_section, FIXED_LINE, parse_ai_summary, REJECTED_LINE, service_note_text
# Interpretation lines (fixed template order) and the AI sections that replace them
INTERP_KEYS = ("what_was_predicted", "confidence_reasoning", "image_vs_clinical", "clinical_inputs", "receptor_subtype_agreement")
INTERP_GROUP = ("narrative",) + INTERP_KEYS + ("patch_description", "patient_risk_features", "discordance_explanation")

def management_items(d):
    """Management lines for the MDT. If the AI result cannot be relied on (very low confidence, or a discordance
    other than low confidence alone), only the subtype-independent lines are shown (report-fixes)."""
    if withhold_subtype_specific(d):
        return list(COMMON_LOCAL_TREATMENT) + [WITHHELD_MANAGEMENT]
    c = SUBTYPE_CONTENT.get(d["subtype"], {})
    items = list(COMMON_LOCAL_TREATMENT) + list(c.get("management_considerations", [])) + [COMMON_BRCA_TESTING]
    extra = c.get("larger_or_node_positive", [])
    if extra and larger_or_node_positive(d):    # tonight-ready: never for a tumour of 20 mm or less with N0
        lead = larger_or_node_positive_lead(d)
        items += [f"{lead}: {extra[0][0].lower()}{extra[0][1:]}"] + list(extra[1:])
    return items

PATCH_PLAIN_CLEAR = "The top patches look clear and contain tissue; they show where the model looked, not a diagnosis."
PATCH_PLAIN_POOR = ("Most top patches are dark, blurred or low in tissue, so the highlighted areas may reflect image "
                    "artefacts.")

def patch_plain_sentence(gallery):
    """One plain sentence about the top patches (no measurements), or None without patches."""
    q = patch_quality(gallery)
    if not q:
        return None
    return PATCH_PLAIN_POOR if len(q) >= 2 and sum(x["poor"] for x in q) >= 2 else PATCH_PLAIN_CLEAR

def with_causation(text):
    """The AI "clinical inputs" text keeps the fixed not-causation sentence."""
    return text if "causation" in (text or "").lower() else f"{text.rstrip()} {CAUSATION_SENTENCE}"

# ── PDF ────────────────────────────────────────────────────────────────────────
PDF_NAVY, PDF_GREY, PDF_LIGHT = (31, 56, 100), (90, 90, 90), (232, 238, 247)
REPORT_DISCLAIMER = ("AI-assisted preliminary diagnostic support only. All findings require confirmation by IHC "
                     "and verification by a qualified pathologist.")
REPORT_STATUS = "Report status: PRELIMINARY - pending IHC confirmation and pathologist verification"
MANAGEMENT_LABEL = ("General, guideline-informed, conditional on confirmation. Not a prescription. Final decisions "
                    "by the multidisciplinary team.")
NO_ORDERS_NOTE = "Management considerations are general and conditional; no patient-specific orders are given."
PDF_FOOTER = "Research prototype for clinician review. Not a medical device. Not a diagnosis."

def pathologist_checklist(d):
    """Items the pathologist ticks for this case (detailed report). Fixed text per subtype, not written by AI."""
    sub = d["subtype"]
    grade = d.get("hist_grade")
    pattern = {"Luminal A": "Hormone-receptor positive, HER2-negative pattern confirmed on IHC",
               "Luminal B": "Hormone-receptor positive, HER2-negative pattern confirmed on IHC",
               "HER2(+)": "HER2 positive confirmed (IHC 3+, or ISH amplified if IHC 2+)",
               "Triple Negative": "ER, PR and HER2 all negative confirmed on IHC (with ISH if HER2 is 2+)"}.get(sub)
    rows = [("Invasive breast carcinoma confirmed on the slide", "[ ] Yes   [ ] No"),
            (f"Histological grade agrees with the grade entered ({int(float(grade))})" if grade not in (None, "")
             else "Histological grade agrees with the grade entered (not provided; record it from the pathology "
                  "report)", "[ ] Yes   [ ] No"),
            ("ER and PR IHC concordant with the AI receptor prediction", "[ ] Yes   [ ] No"),
            ("HER2 IHC (with ISH if 2+) concordant with the AI prediction", "[ ] Yes   [ ] No")]
    if pattern:
        rows.append((pattern, "[ ] Yes   [ ] No"))
    rows += [("Ki-67 result recorded" + (" (separates Luminal A from Luminal B)" if sub.startswith("Luminal") else ""),
              "[ ] Yes   [ ] No"),
             ("Highlighted patch regions are plausible tumour areas", "[ ] Yes   [ ] No"),
             (f"AI result ({sub})", "[ ] Accepted   [ ] Rejected"),
             ("Comment", "")]
    return rows

def workup_rows(d):
    """(item, why) rows for the confirmation and work-up checklist: fixed per subtype + patient-specific rules."""
    content = SUBTYPE_CONTENT.get(d["subtype"], SUBTYPE_CONTENT["Luminal A"])
    return list(content["confirmation_workup"]) + conditional_workup(d)

WHY_UNCERTAIN_LABEL = "Why the AI result is uncertain"
SMALL_TEST_GROUP_N = 30

def workup_patient_lines(d):
    """K2: "For this patient" under the work-up table, rule-generated: one line per work-up row (all rows, including
    BRCA testing and staging imaging), each from its own template with this patient's facts. Near-duplicate lines
    are dropped."""
    import difflib
    sub = d["subtype"]
    level, _ = overall_confidence(sub, d.get("conf"), d.get("subtype_probs"))
    g = d.get("hist_grade")
    grade = f"grade {int(float(g))}" if g not in (None, "") else "grade not provided"
    size = f"{float(d['tumour_size']):g} mm" if d.get("tumour_size") not in (None, "") else None
    band = size_band(d.get("tumour_size"))
    nodes = d.get("lymph_nodes") or "not provided"
    age = f"{float(d['age']):g}" if d.get("age") not in (None, "") else None
    def rec(key, name):
        p = d.get(f"{key}_c")
        # tonight-ready: no percentages here (they are in sections 2-3)
        return f"{name} {marker_status(d[key], p)} (reliability {marker_reliability(name, p)})"
    tumour = f"this {size} tumour ({band})" if size else "this tumour (size not provided)"
    out = []
    for item, _ in workup_rows(d):
        if item.startswith("ER and PR"):
            t = f"{rec('er', 'ER')} and {rec('pr', 'PR')} are model estimates; IHC sets the status."
        elif item.startswith("HER2"):
            t = f"{rec('her2', 'HER2')}: IHC, with ISH if 2+, decides whether HER2-directed options apply."
        elif item.startswith("Ki-67"):
            t = (f"Predicted {sub}: Ki-67 decides between Luminal A and Luminal B." if sub in ("Luminal A", "Luminal B")
                 else f"Predicted {sub}, {grade}: optional for the subtype.")
        elif item.startswith("Histopathology"):
            t = f"Confirms invasive carcinoma, the {grade} entered and the size of {tumour}."
        elif item.startswith("Germline BRCA"):
            t = f"Age {age or 'not provided'}: usually considered at 60 or under for a triple-negative result."
        elif item.startswith("Systemic staging"):
            t = f"Lymph nodes {nodes}: may be considered per local protocol."
        else:
            t = f"Relevant to {tumour}, {grade}, lymph nodes {nodes}."
        if any(difflib.SequenceMatcher(None, t.lower(), o.lower()).ratio() > 0.85 for _, o in out):
            continue
        out.append((item, t))
    return out

class _ReportPDF:
    """Shared layout for the simple and the detailed report (A4, Helvetica, Latin-1 text)."""
    M = 12

    def __init__(self, subtitle, compact=False):
        from fpdf import FPDF, FontFace   # imported on first use (keeps start-up fast)
        self.compact = compact            # simple report: tighter spacing, short bullets
        self.style = "simple" if compact else "detailed"
        self.ai_report = None             # AI report dict (ai_report.py) or None = fixed text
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
    def room(self, need):
        """Start a new page unless `need` mm fit on this one (keeps a block together)."""
        if self.pdf.get_y() + need > self.pdf.h - self.M:
            self.pdf.add_page()

    def heading(self, text, space=20):
        pdf = self.pdf
        self.room(space)                                 # keep a heading with the start of its content
        pdf.set_fill_color(*PDF_LIGHT)                   # default row fill for each section's tables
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
        self.room(6 + 4.6 * max(1, len(lines)))
        pdf.set_fill_color(*fill); pdf.set_draw_color(*edge)
        pdf.set_font("Helvetica", "B", 8.5); pdf.set_text_color(*ink)
        pdf.cell(0, 5, _latin1(f"  {title}"), border="LTR", fill=True, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 8.5); pdf.set_text_color(0, 0, 0)
        pdf.multi_cell(0, 4.1, _latin1("\n".join(f"- {x}" for x in lines)), border="LBR", fill=True, align="L",
                       padding=(0.5, 2, 1.5, 2), new_x="LMARGIN", new_y="NEXT")
        pdf.set_fill_color(*PDF_LIGHT)     # tables after a callout keep the usual light row fill

    def white_rows(self):
        """Checklist-style tables (work-up, pathologist checklist, sign-off): white rows to write in."""
        self.pdf.set_fill_color(255, 255, 255)

    def _sizes(self):
        return (8.4, 3.9) if self.compact else (9, 4.4)

    # ── 1. Case and patient details ──
    def case_details(self, d, clinician):
        self.heading("Case and patient details")
        self.para(REPORT_STATUS, size=8.8, style="B", h=4.4, color=(140, 85, 0))
        self.pdf.ln(0.5)
        grade, fh = d.get("hist_grade"), d.get("family_history")
        dens = d.get("density")
        fields = [
            ("Case ID", d.get("case_id") or d.get("file") or "N/A"), ("Patient ID", d.get("patient_id") or "N/A"),
            ("Date", local_time() + " (MYT)"), ("Reviewing clinician", clinician or "______________"),
            ("Age", f"{int(d['age'])} years" if d.get("age") else "Not provided"),
            ("Tumour size", f"{int(d['tumour_size'])} mm" if d.get("tumour_size") else "Not provided"),
            ("Histological grade", {1: "Grade 1 (well diff.)", 2: "Grade 2 (moderately diff.)",
                                    3: "Grade 3 (poorly diff.)"}.get(grade, str(grade)) if grade else "Not provided"),
            ("Lymph nodes", d.get("lymph_nodes") if d.get("lymph_nodes") not in (None, "", "Unknown") else "Not provided"),
            ("BRCA family history", "Not recorded" if fh is None else ("Yes" if fh else "No")),
            ("Slide file", d.get("file") or "N/A"),
            ("Tissue coverage", "N/A" if dens in (None, "") else f"{str(dens).rstrip('%')}% of image"),
        ]
        self.white_rows()                  # as before: white rows
        self.pdf.set_font("Helvetica", "", 8.8)
        with self.pdf.table(col_widths=(24, 26, 24, 26), line_height=4.6 if self.compact else 5.2,
                            first_row_as_headings=False,
                            borders_layout="HORIZONTAL_LINES", padding=(0.6, 1.5)) as t:
            for i in range(0, len(fields), 2):
                row = t.row()
                for lbl, val in fields[i:i + 2]:
                    row.cell(_latin1(lbl), style=self.bold); row.cell(_latin1(str(val)))

    # ── AI-written sections (ai_report.py): text + a small source line per section ──
    def ai(self, key):
        """(text, status) of one narrative section for this report style; (None, None) = fixed text, no marker."""
        return ai_section(self.ai_report, self.style, key)

    def banner(self, keys):
        """Task 7: the small 'AI-written ...' source line per section group is no longer printed."""
        return

    def mark(self, status):
        """Task 7: the small 'fixed template' / 'AI text rejected' line under a section is no longer printed."""
        return

    # ── 2. Provisional AI-assisted impression (+ MDT summary when AI-written) ──
    def impression(self, d):
        pdf = self.pdf
        self.heading(PROVISIONAL_LABEL, space=30)
        self.banner(("impression", "mdt_summary"))
        text, status = self.ai("impression")
        pdf.set_fill_color(*PDF_LIGHT); pdf.set_draw_color(*PDF_NAVY)
        pdf.set_font("Helvetica", "", 9 if not self.compact else 8.6)
        pdf.multi_cell(0, 4.6 if not self.compact else 4.2, _latin1(text or "\n".join(provisional_impression(d))),
                       border=1, fill=True, align="L", padding=(1.2, 2, 1.2, 2), new_x="LMARGIN", new_y="NEXT")
        self.mark(status)
        mdt, mstatus = self.ai("mdt_summary")
        if mdt:                                   # AI only: there is no fixed MDT summary
            size, h = self._sizes()
            self.room(14)
            self.para("MDT summary", size=size, style="B", h=h + 0.2, color=PDF_NAVY)
            self.para(mdt, size=size, h=h)

    # ── 3. Summary table ──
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
                row.cell(receptor_probability_label(d[key], p))     # e.g. "94.1% (negative)"
                row.cell(marker_reliability(key.upper(), p))
        pdf.ln(1)
        self.para(RELIABILITY_EXPLAINER, size=self._sizes()[0], h=self._sizes()[1])   # normal body size
        pdf.ln(1)
        _, line = overall_confidence(d["subtype"], d.get("conf"), d.get("subtype_probs"))
        self.para(line, size=9.5, style="B", h=5)
        if flags:
            pdf.ln(1)
            self.callout("Flags to review", flags)

    # ── 4. Interpretation ──
    def interpretation(self, items, source, d):
        self.heading("Interpretation", space=40)
        note = service_note_text(self.ai_report, self.style) if d.get("service_note") else None
        if note:                                  # only when a fallback was used, naming the sections that fell back
            self.para(note, size=self._sizes()[0], style="B", h=4.4, color=(140, 85, 0))
        self.banner(INTERP_GROUP)
        self.pdf.ln(0.5)
        size, h = self._sizes()
        narrative, _ = self.ai("narrative")
        if narrative:                             # AI only (K2)
            self.room(14)
            self.para("Narrative", size=size, style="B", h=h + 0.2, color=PDF_NAVY)
            self.para(narrative, size=size, h=h)
            self.pdf.ln(0.5 if self.compact else 0.8)
        typical = SUBTYPE_CONTENT.get(d["subtype"], {}).get("typical_features", [])
        if typical:
            self.room(12)
            self.para(f"{d['subtype']} in clinical terms", size=size, style="B", h=h + 0.2, color=PDF_NAVY)
            if confidence_very_low(d):          # report-fixes: no subtype description for an indeterminate result
                self.para(WITHHELD_DESCRIPTION, size=size, h=h)
            else:
                self.bullets(typical if not self.compact else typical[:2], size=size, h=h)
            self.mark(None)
            self.pdf.ln(0.5 if self.compact else 0.8)
        for (label, body), key in zip(items, INTERP_KEYS):
            text, status = self.ai(key)
            if text and key == "clinical_inputs":
                text = with_causation(text)
            if key == "confidence_reasoning":     # tonight-ready: confidence is not accuracy
                text = f"{(text or body).rstrip()} {confidence_vs_accuracy_sentence()}"
            self.room(12)
            self.para(label, size=size, style="B", h=h + 0.2, color=PDF_NAVY)
            self.para(text or body, size=size, h=h)
            self.mark(status)
            self.pdf.ln(0.5 if self.compact else 0.8)
        if self.style == "detailed":
            patch, pstatus = self.ai("patch_description")
            patch = patch or patch_plain_sentence(d.get("gallery"))   # no measurements in the report
            if patch:
                self.room(12)
                self.para("Patch description", size=size, style="B", h=h + 0.2, color=PDF_NAVY)
                self.para(patch, size=size, h=h)
                self.mark(pstatus)
                self.pdf.ln(0.8)
        # Patient-specific features: AI text, or the rules computed by the software
        text, status = self.ai("patient_risk_features")
        self.room(12)
        self.para("Patient-specific features", size=size, style="B", h=h + 0.2, color=PDF_NAVY)
        if text:
            self.para(text, size=size, h=h)
        else:
            lines = [x for x in (size_band_line(d.get("tumour_size")), nodes_line(d.get("lymph_nodes"))) if x]
            hr = high_risk_features(d)
            if hr:
                lines.append("High-risk features present: " + "; ".join(hr) + ".")
            self.bullets(lines, size=size, h=h)
        self.mark(status)
        dis = discordance(d)
        if dis:
            text, status = self.ai("discordance_explanation")
            if text:                              # AI explanation above the fixed box
                self.pdf.ln(0.5)
                self.room(12)
                self.para(WHY_UNCERTAIN_LABEL, size=size, style="B", h=h + 0.2, color=PDF_NAVY)
                self.para(text, size=size, h=h)
            self.pdf.ln(1)
            self.callout("Discordance / uncertainty", dis["reasons"] + [dis["text"]],
                         fill=(253, 232, 232), edge=(198, 40, 40), ink=(150, 20, 20))
            self.mark(None)

    # ── 5. Recommended confirmation and work-up (checklist) ──
    def workup(self, d):
        rows = workup_rows(d)
        self.heading("Recommended confirmation and work-up", space=30)
        fs = 7.8 if self.compact else 8.4
        self.pdf.set_font("Helvetica", "", fs)
        self.white_rows()
        with self.pdf.table(col_widths=(58, 72, 22, 34), line_height=3.8 if self.compact else 4.2,
                            text_align=("LEFT", "LEFT", "LEFT", "LEFT"), headings_style=self.hdr,
                            borders_layout="ALL", padding=(0.6, 1.2)) as t:
            row = t.row()
            for hd in ("Item", "Why", "Status", "Result"):
                row.cell(hd)
            for item, why in rows:
                row = t.row()
                row.cell(_latin1(item), style=self.bold); row.cell(_latin1(why))
                row.cell("[ ] pending"); row.cell("")
        if self.style == "detailed":              # K2: rule-generated, one line per row
            size, h = self._sizes()
            self.pdf.ln(1)
            self.room(14)
            self.para("For this patient", size=size, style="B", h=h + 0.2, color=PDF_NAVY)
            self.bullets([f"{item}: {line}" for item, line in workup_patient_lines(d)], size=8.6, h=4.1)
            self.mark(None)

    # ── 6. Management considerations for the MDT ──
    def management(self, d):
        items = management_items(d)
        size, h = self._sizes()
        self.heading("Management considerations for the MDT", space=34)
        self.para(MANAGEMENT_LABEL, size=8.4, style="B", h=4.0, color=(140, 85, 0))
        self.banner(("management_discussion",))
        text, status = self.ai("management_discussion")
        if text:
            self.para(text, size=size, h=h)
        else:
            self.bullets(items, size=size, h=h)
        self.mark(status)

    # ── 7. Follow-up ──
    def follow_up(self, d):
        items = SUBTYPE_CONTENT.get(d["subtype"], {}).get("follow_up", [])
        size, h = self._sizes()
        self.heading("Follow-up", space=26)
        self.banner(("follow_up_plan",))
        text, status = self.ai("follow_up_plan")
        if text:
            self.para(text, size=size, h=h)
        else:
            self.bullets(items, size=size, h=h)
        self.mark(status)

    # ── 8a. What the model looked at (detailed only) ──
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

    # ── 8b. Pathologist review checklist (detailed only; fixed text, ticked by the pathologist) ──
    def checklist(self, d):
        rows = pathologist_checklist(d)
        self.heading("Pathologist review checklist", space=20 + 5.2 * len(rows))
        self.pdf.set_font("Helvetica", "", 8.6)
        self.white_rows()
        with self.pdf.table(col_widths=(118, 68), line_height=5.0, text_align=("LEFT", "LEFT"),
                            headings_style=self.hdr, borders_layout="ALL", padding=(0.6, 1.5)) as t:
            row = t.row()
            for hd in ("Check", "Pathologist"):
                row.cell(hd)
            for check, opts in rows:
                row = t.row()
                row.cell(_latin1(check)); row.cell(_latin1(opts))

    # ── 8c. Input contributions ──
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

    # ── 8d. Model performance and limitations (results/about_numbers.json only; detailed only) ──
    def performance(self, compact=False, subtype=None):
        # keep the heading, table and notes together on one page
        self.heading("Model performance and limitations", space=72 if not compact else 26)
        m, A = active_metrics(), ABOUT_NUMBERS
        if not m:
            self.para("Test-set performance is not available (results/about_numbers.json missing).")
        elif compact:
            self.para(validation_note(), size=8.8)
        else:
            ds = A["dataset"]
            self.para(f"Test set: {ds['test']} {ds['name']} patients, not used for training or checkpoint selection; "
                      f"also used for the final backbone comparison. {BACKBONE_NAME}, single run.", size=8.5, h=4.2)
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
            cm = subtype_class_metrics(subtype) if subtype else None
            if cm:                                 # K2: the predicted subtype on the test set
                self.pdf.ln(1)
                with self.pdf.table(col_widths=(40, 26, 26, 26), width=118, align="LEFT", line_height=4.8,
                                    text_align=("LEFT", "RIGHT", "RIGHT", "RIGHT"), headings_style=self.hdr,
                                    borders_layout="HORIZONTAL_LINES", padding=(0.5, 1.5)) as t:
                    row = t.row()
                    for h in ("Predicted subtype", "Precision", "Recall", "Test n"):
                        row.cell(h)
                    row = t.row()
                    row.cell(_latin1(subtype))
                    row.cell("n/a" if cm["precision"] is None else f"{100 * cm['precision']:.1f}%")
                    row.cell("n/a" if cm["recall"] is None else f"{100 * cm['recall']:.1f}%")
                    row.cell(str(cm["n"]))
            self.pdf.ln(1)
        notes = [her2_caution() + " Confirm HER2 with IHC (ISH if 2+).", SUBTYPE_NOT_IMAGE_ONLY]
        if not compact:   # the simple report has no heatmaps
            notes += [PROBABILITY_NOTE, "Heatmaps show where the model looked; they are not tumour boundaries."]
        self.bullets(notes, size=8.5 if compact else 8.8, h=3.9 if compact else 4.1)

    # ── 9. Sign-off (kept on one page) ──
    def signoff(self, clinician=None, extra=""):
        pdf = self.pdf
        self.heading("Sign-off", space=62)
        pdf.set_font("Helvetica", "", 8.8)
        self.white_rows()
        with pdf.table(col_widths=(46, 56, 50, 34), line_height=7.5, text_align=("LEFT", "LEFT", "LEFT", "LEFT"),
                       headings_style=self.hdr, borders_layout="ALL", padding=(0.6, 1.5)) as t:
            row = t.row()
            for hd in ("Role", "Name", "Signature", "Date"):
                row.cell(hd)
            for role, name in (("Reviewing clinician", clinician or ""), ("Pathologist verification", ""),
                               ("MDT discussion", "")):
                row = t.row()
                row.cell(role, style=self.bold); row.cell(_latin1(name)); row.cell(""); row.cell("")
        pdf.ln(1.5)
        pdf.set_font("Helvetica", "", 8.5)
        pdf.cell(0, 4.5, f"Report generated: {local_time('%Y-%m-%d %H:%M:%S')} (Malaysian time, UTC+8)",
                 new_x="LMARGIN", new_y="NEXT")
        self.note(REPORT_DISCLAIMER + (" " + extra if extra else ""))

    def output(self):
        return bytes(self.pdf.output())

def interpretation_items(d, summary=None, summary_source=None):
    """(items, source) for the Interpretation section: the five fixed lines computed by the software. AI text, when
    there is an AI report, replaces each line section by section at print time (_ReportPDF.interpretation)."""
    fixed = parse_interpretation(template_interpretation(report_facts(d)))
    ai = parse_ai_summary(summary, summary_source)
    return fixed, (summary_source if ai else "fixed template (AI text not used)")

def narrative_sections(d, summary, summary_source, style):
    """[(title, text, marker)] for the on-screen preview: the same narrative text the PDF of `style` prints (AI or
    fixed) with the same source marker ('' when there is no AI report)."""
    ai = parse_ai_summary(summary, summary_source)
    mark = lambda status: ({"ai": AI_SOURCE_LINE, "rejected": REJECTED_LINE}.get(status, FIXED_LINE) if ai else "")
    out = []
    def add(title, key, fixed):
        text, status = ai_section(ai, style, key)
        if text or fixed:
            out.append((title, text or fixed, mark(status)))
    add(PROVISIONAL_LABEL, "impression", " ".join(provisional_impression(d)))
    add("MDT summary", "mdt_summary", "")
    add("Narrative", "narrative", "")
    for (label, body), key in zip(parse_interpretation(template_interpretation(report_facts(d))), INTERP_KEYS):
        text, status = ai_section(ai, style, key)
        if text and key == "clinical_inputs":
            text = with_causation(text)
        if key == "confidence_reasoning":
            text = f"{(text or body).rstrip()} {confidence_vs_accuracy_sentence()}"
        out.append((label, text or body, mark(status)))
    if style == "detailed":
        add("Patch description", "patch_description", patch_plain_sentence(d.get("gallery")) or "")
    lines = [x for x in (size_band_line(d.get("tumour_size")), nodes_line(d.get("lymph_nodes"))) if x]
    hr = high_risk_features(d)
    if hr:
        lines.append("High-risk features present: " + "; ".join(hr) + ".")
    add("Patient-specific features", "patient_risk_features", " ".join(lines))
    if discordance(d):
        add(WHY_UNCERTAIN_LABEL, "discordance_explanation", discordance(d)["text"])
    if style == "detailed":
        out.append(("For this patient (work-up)", " ".join(f"{i}: {t}" for i, t in workup_patient_lines(d)),
                    FIXED_LINE if ai else ""))
    add("Management considerations for the MDT", "management_discussion", " ".join(management_items(d)))
    add("Follow-up", "follow_up_plan", " ".join(SUBTYPE_CONTENT.get(d["subtype"], {}).get("follow_up", [])))
    return out

def ai_disclaimer(items, source):
    """Kept for old callers: the per-section source lines replace the old AI disclaimer."""
    return None

def interpretation_basis(items, source):
    """Second half of the Source line (kept for old callers)."""
    return "Written only from facts computed by the software; no images were used."

def _report_flags(d):
    flags = clinical_consistency_flags(d["subtype"], receptor_surrogate_subtype(d["er"], d["pr"], d["her2"], d.get("ki67")),
                                       d.get("ki67"), d.get("hist_grade"), d.get("er_c"), d.get("pr_c"),
                                       d.get("subtype_probs"))
    cov = coverage_flag(d.get("density"))       # report-fixes: optional low-coverage quality flag
    pq = patch_quality_flag(d.get("gallery"))   # K2: top attention patches dark, blurred or low in tissue
    return (flags + ([LOW_TISSUE_WARNING] if d.get("low_tissue") else []) + ([cov] if cov else [])
            + ([pq] if pq else []))

def create_pdf_report(case_id, er, pr, her2, subtype, confidence, density,
                      clinician, summary, gallery=None,
                      age=None, tumour_size=None, hist_grade=None, ki67=None,
                      patient_id=None, menopausal=None, lymph_nodes=None,
                      laterality=None, family_history=False, summary_source="Gemini API",
                      er_c=None, pr_c=None, her2_c=None, subtype_probs=None, slide_file=None,
                      low_tissue=False, attn_vals=None, contributions=None, service_note=False):
    """Detailed A4 report. `menopausal` and `laterality` are accepted for old callers and not printed.
    `service_note`: print AI_SERVICE_NOTE (some sections use fixed text because the AI service was unavailable)."""
    d = dict(case_id=case_id, er=er, pr=pr, her2=her2, subtype=subtype, conf=confidence, density=density,
             gallery=gallery, age=age, tumour_size=tumour_size, hist_grade=hist_grade, ki67=ki67,
             patient_id=patient_id, lymph_nodes=lymph_nodes, family_history=family_history, er_c=er_c,
             pr_c=pr_c, her2_c=her2_c, subtype_probs=subtype_probs, file=slide_file, low_tissue=low_tissue,
             attn_vals=attn_vals, contributions=contributions, service_note=service_note)
    r = _ReportPDF("Detailed report")
    r.ai_report = parse_ai_summary(summary, summary_source)               # None -> fixed text everywhere
    r.case_details(d, clinician)                                          # 1
    r.impression(d)                                                       # 2 (+ MDT summary)
    r.summary_box(d, _report_flags(d))                                    # 3
    r.interpretation(*interpretation_items(d, summary, summary_source), d)   # 4
    r.workup(d)                                                           # 5
    r.management(d)                                                       # 6
    r.follow_up(d)                                                        # 7
    r.pdf.add_page()                       # 8 (detailed only): the technical evidence starts on its own page
    r.patches(d)
    r.checklist(d)
    r.contributions(d)
    r.performance(subtype=d["subtype"])
    r.signoff(clinician)                                                  # 9
    return r.output()

def create_simple_report(d, clinician):
    """Short 'simple' report (2 pages at most): the same sections 1-7 and 9 in short form. Uses the AI-written
    simple sections when the case has an AI report (d['summary']), otherwise the fixed text. Heatmaps, the checklist,
    contributions and performance are detailed-only."""
    r = _ReportPDF("Simple report", compact=True)
    r.ai_report = parse_ai_summary(d.get("summary"), d.get("summary_source"))
    r.case_details(d, clinician)
    r.impression(d)
    r.summary_box(d, _report_flags(d))
    r.interpretation(parse_interpretation(template_interpretation(report_facts(d))),
                     d.get("summary_source") if r.ai_report else "fixed template (no AI text in the simple report)", d)
    r.workup(d)
    r.management(d)
    r.follow_up(d)
    r.signoff(clinician, "Heatmaps, the pathologist review checklist, the input contributions and the model "
                         "performance are in the detailed report.")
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
