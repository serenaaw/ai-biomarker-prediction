import streamlit as st
import os, base64, html
from config import (
    CLINICAL_DISPLAY, CLINICAL_FEATURES, her2_caution, LOW_TISSUE_WARNING, SUBTYPE_CONFIRM_LINE,
    SUBTYPE_NOT_IMAGE_ONLY, SUBTYPE_REFERENCE, UI_LOGO
)
from llm import (
    clinical_consistency_flags, marker_status, overall_confidence, parse_interpretation, PROBABILITY_NOTE,
    report_facts, template_interpretation, validation_note
)
from pdf_report import (_report_flags, create_simple_report, management_items, MANAGEMENT_LABEL, NO_ORDERS_NOTE,
                        REPORT_STATUS, workup_rows)
from llm import coverage_flag, patch_quality_flag, receptor_probability_label
from llm import (discordance, high_risk_features, needs_reliability_explainer, nodes_line, provisional_impression,
                 PROVISIONAL_LABEL, RELIABILITY_EXPLAINER, size_band_line, confidence_vs_accuracy_sentence)
from report_content import SUBTYPE_CONTENT

# ── Helpers ────────────────────────────────────────────────────────────────────
# Case images are embedded as base64 data URIs in HTML instead of st.image: on Streamlit Cloud (Starlette server)
# the media route fails (gzip middleware "Expected ASGI message 'http.response.start'") and every picture breaks.
IMG_MAX_SIDE, THUMB_MAX_SIDE, IMG_JPEG_QUALITY = 1600, 400, 85
IMG_MISSING_TEXT = "Image not available for this case."

def image_data_uri(img, max_side=IMG_MAX_SIDE, quality=IMG_JPEG_QUALITY):
    """JPEG data URI of an RGB image array (or PIL image), long side scaled down to max_side; None if there is none."""
    if img is None:
        return None
    import io, base64
    import numpy as np
    from PIL import Image
    try:
        im = img if isinstance(img, Image.Image) else Image.fromarray(np.asarray(img).astype("uint8"))
        im = im.convert("RGB")
        w, h = im.size
        s = min(1.0, max_side / max(w, h))
        if s < 1.0:
            im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=quality, optimize=True)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:                      # a broken image must never break the page
        return None

def case_image_uri(data, key, max_side=IMG_MAX_SIDE):
    """Data URI of data[key], encoded once per case and kept in the case's session data (reruns do not re-encode)."""
    cache = data.setdefault("_img_uris", {})
    if key not in cache or cache[key] is None:
        cache[key] = image_data_uri(data.get(key), max_side)
    return cache[key]

def gallery_uris(data):
    """[(patch URI, Grad-CAM overlay URI)] for the top-attention patches, encoded once per case."""
    cache = data.setdefault("_img_uris", {})
    if not cache.get("gallery"):
        cache["gallery"] = [(image_data_uri(g.get("patch"), THUMB_MAX_SIDE), image_data_uri(g.get("overlay"), THUMB_MAX_SIDE))
                            for g in (data.get("gallery") or [])]
    return cache["gallery"]

def encode_case_images(data):
    """Encode every case picture now and release the display arrays (the PDF and Gemini only need the gallery)."""
    for key in ("img", "attn_map", "heatmap"):
        case_image_uri(data, key)
        data[key] = None
    gallery_uris(data)

def html_image(uri, caption="", alt="", wrap_class=""):
    """An <img> with its caption, or a short message if the picture is not available (never a broken icon)."""
    if not uri:
        return f'<div class="img-missing">{IMG_MISSING_TEXT}</div>'
    img = f'<img src="{uri}" alt="{html.escape(alt or caption)}" style="width:100%;height:auto;display:block;">'
    if wrap_class:
        img = f'<div class="{wrap_class}">{img}</div>'
    cap = f'<figcaption class="case-fig-cap">{html.escape(caption)}</figcaption>' if caption else ""
    return f'<figure class="case-fig">{img}{cap}</figure>'

@st.cache_data
def get_base64(path):
    if os.path.exists(path):
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    return ""

def render_logo(width, context, after_html=""):
    """The one place the UI logo (logo_transparent.png) is drawn, so login and sidebar match.
    context: 'login' or 'sidebar' (both on light backgrounds, no container). `after_html`
    is rendered in the same block so the spacing below the logo is exact."""
    logo = ""
    if os.path.exists(UI_LOGO):
        logo = (f'<div class="logo-wrap logo-{context}"><img src="data:image/png;base64,'
                f'{get_base64(UI_LOGO)}" style="width:{width};height:auto;" alt="Universiti Malaya"></div>')
    st.markdown(logo + after_html, unsafe_allow_html=True)

# Small outline icons (inline SVG, not emoji) for HTML cards
_SVG = ('<svg viewBox="0 0 24 24" width="{s}" height="{s}" fill="none" stroke="currentColor" '
        'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">{d}</svg>')
ICONS = {
    "person": '<circle cx="12" cy="8" r="4"/><path d="M4 20c0-4 4-6 8-6s8 2 8 6"/>',
    "upload": '<path d="M12 15V4M7 9l5-5 5 5"/><path d="M4 15v4a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-4"/>',
    "report": '<path d="M7 3h7l5 5v13H7z"/><path d="M14 3v5h5M10 13h6M10 17h6"/>',
    "slide":  '<rect x="3" y="6" width="18" height="12" rx="2"/><circle cx="9" cy="12" r="2.2"/><path d="M14 10h4M14 14h3"/>',
    "grid":   '<rect x="4" y="4" width="7" height="7" rx="1"/><rect x="13" y="4" width="7" height="7" rx="1"/><rect x="4" y="13" width="7" height="7" rx="1"/><rect x="13" y="13" width="7" height="7" rx="1"/>',
    "filter": '<path d="M4 5h16l-6 7v6l-4 2v-8z"/>',
    "bag":    '<path d="M6 8h12l-1 12H7z"/><path d="M9 8a3 3 0 0 1 6 0"/>',
    "cpu":    '<rect x="7" y="7" width="10" height="10" rx="1.5"/><path d="M10 3v4M14 3v4M10 17v4M14 17v4M3 10h4M3 14h4M17 10h4M17 14h4"/>',
    "merge":  '<path d="M6 4v5a6 6 0 0 0 6 6h0a6 6 0 0 0 6-6V4"/><path d="M12 15v5"/>',
    "target": '<circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="4"/><circle cx="12" cy="12" r=".8"/>',
    "chart":  '<path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/>',
    "eye":    '<path d="M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/>',
    "info":   '<circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7.5v.5"/>',
    "check":  '<circle cx="12" cy="12" r="9"/><path d="M8 12.5l3 3 5-6"/>',
    "cross":  '<circle cx="12" cy="12" r="9"/><path d="M9 9l6 6M15 9l-6 6"/>',
    "alert":  '<path d="M12 3 2 20h20z"/><path d="M12 10v4M12 17v.5"/>',
    "ruler":  '<path d="M3 17 17 3l4 4L7 21z"/><path d="M7 13l2 2M10 10l2 2M13 7l2 2"/>',
    "heart":  '<path d="M12 20s-7-4.5-7-10a4 4 0 0 1 7-2.5A4 4 0 0 1 19 10c0 5.5-7 10-7 10z"/>',
    "layers": '<path d="M12 3 2 8l10 5 10-5z"/><path d="M2 13l10 5 10-5"/>',
}
def svg_icon(name, size=22):
    return _SVG.format(s=size, d=ICONS[name])

# Existing number-input limits, shared by the widget and the hint under it
AGE_RANGE, TUMOUR_RANGE, NODES_RANGE = (20, 90), (1, 200), (0, 60)

def render_flow(current):
    """Workflow progress: 1 Clinical data > 2 Upload slide > 3 Results > 4 Explanation > 5 Report
    (current step in the gradient, earlier steps ticked). The row wraps on a narrow window (.flow flex-wrap)."""
    parts = []
    for i, label in enumerate(("Clinical data", "Upload slide", "Results", "Explanation", "Report"), 1):
        cls = "now" if i == current else "done" if i < current else ""
        num = svg_icon("check", 16) if i < current else str(i)
        parts.append(f'<div class="flow-step {cls}"><span class="flow-num">{num}</span>{label}</div>')
    st.markdown('<div class="flow" role="list" aria-label="Workflow progress">'
                + '<span class="flow-sep">&rsaquo;</span>'.join(parts) + '</div>', unsafe_allow_html=True)

def section_title(text, icon=None, top=6):
    """Section header: gradient accent bar (CSS) + optional icon in a tinted square."""
    ico = f'<span class="sec-ico">{svg_icon(icon, 18)}</span>' if icon else ""
    return f'<div class="section-title" style="margin-top:{top}px;">{ico}{text}</div>'

def clinical_input_names():
    """Display names of the model's clinical inputs, read from CLINICAL_FEATURES (never typed as a count)."""
    return [CLINICAL_DISPLAY.get(k, k) for k in CLINICAL_FEATURES]

def case_flags(data):
    """On-screen flags: the same consistency flags that the PDF and the AI summary use, plus the
    low-tissue flag (5 to TILE_MIN_TILES-1 tissue tiles), so it is counted in "Flags to review"."""
    flags = clinical_consistency_flags(data["subtype"], data.get("surrogate"), data.get("ki67"),
                                       data.get("hist_grade"), data.get("er_c"), data.get("pr_c"),
                                       data.get("subtype_probs"))
    if data.get("low_tissue"):
        flags = flags + [LOW_TISSUE_WARNING]
    cov = coverage_flag(data.get("density"))     # report-fixes: optional low-coverage quality flag
    if cov:
        flags = flags + [cov]
    pq = patch_quality_flag(data.get("gallery"))  # K2: top attention patches dark, blurred or low in tissue
    if pq:
        flags = flags + [pq]
    return flags

def render_summary_strip(data, flags):
    item = lambda lbl, val, cls="": (f'<div class="strip-item {cls}"><div class="metric-label">{lbl}</div>'
                                    f'<div class="metric-value">{val}</div></div>')
    st.markdown('<div class="summary-strip">'
                + item("Predicted subtype", html.escape(data["subtype"]), "primary")
                + item("Model probability", f'{data["conf"]:g}<span class="metric-unit">%</span>')
                + '</div>', unsafe_allow_html=True)
    if flags:   # only when there is something to review
        items = "".join(f"<li>{html.escape(f)}</li>" for f in flags)
        st.markdown(f'<div class="flags-warn"><b>Flags to review ({len(flags)})</b><ul>{items}</ul></div>',
                    unsafe_allow_html=True)

def render_receptor_cards(data):
    colours = {"Positive": ("chip-pos", "#16A34A"), "Negative": ("chip-neg", "#3B7DD8"),
               "Indeterminate": ("chip-ind", "#D97706")}
    cards = ""
    for key, name, full in (("er", "ER", "Estrogen receptor"), ("pr", "PR", "Progesterone receptor"),
                            ("her2", "HER2", "HER2 receptor")):
        prob   = data.get(f"{key}_c")
        status = marker_status(data[key], prob)
        chip, colour = colours[status]
        note = ('<div class="rc-note"><span class="chip chip-low" title="HER2 is the weakest task on the test '
                'set; confirm with IHC.">Low confidence</span></div>' if key == "her2" else "")
        cards += (f'<div class="rc-card"><div class="rc-head"><div><div class="rc-name">{name}</div>'
                  f'<div class="rc-full">{full}</div></div><span class="chip {chip}">{status}</span></div>'
                  f'<div class="bar"><span style="width:{min(prob or 0, 100)}%;background:{colour};"></span></div>'
                  f'<div class="rc-prob"><span>Predicted {data[key]}</span><span>{prob:g}% model probability</span></div>'
                  f'{note}</div>')
    st.markdown(f'<div class="rc-grid">{cards}</div>', unsafe_allow_html=True)

def render_subtype_bars(data):
    rows = ""
    for k, v in (data.get("subtype_probs") or {data["subtype"]: data["conf"]}).items():
        pred = k == data["subtype"]
        rows += (f'<div class="sbar-row{" pred" if pred else ""}"><span>{html.escape(k)}</span>'
                 f'<div class="bar"><span style="width:{min(v, 100)}%;background:{"#5B2A4A" if pred else "#F2B8CE"};">'
                 f'</span></div><span class="sbar-val">{v:g}%</span></div>')
    st.markdown(f'<div class="card"><h4>Subtype probabilities</h4>{rows}</div>', unsafe_allow_html=True)

def render_subtype_reference(subtype):
    """Collapsed expander with the fixed SUBTYPE_REFERENCE text (on screen only)."""
    ref = SUBTYPE_REFERENCE.get(subtype)
    if not ref:
        return
    with st.expander("About this subtype", icon=":material/menu_book:", expanded=False):
        st.markdown(f"**{subtype}**")
        st.markdown(f"**Definition:** {ref['definition']}  \n"
                    f"**General features:** {ref['general features']}  \n"
                    f"{SUBTYPE_CONFIRM_LINE}")

def simple_report_sections(data):
    """On-screen preview of the simple report: [(title, [lines])], same content as its PDF.
    Computed in Python only (no LLM text)."""
    facts = report_facts(data)
    rp = facts["receptor_predictions"]
    _, conf_line = overall_confidence(data["subtype"], data.get("conf"), data.get("subtype_probs"))
    summary = [f"Predicted subtype: {facts['predicted_subtype']}; runner-up {facts['runner_up_subtype']}.",
               *[f"{m}: {r['result']} {receptor_probability_label(data[m.lower()], data.get(m.lower() + '_c'))}, "
                 f"reliability {r['reliability']}." for m, r in rp.items()],
               RELIABILITY_EXPLAINER, conf_line]
    content = SUBTYPE_CONTENT.get(data["subtype"], {})
    sections = [("Report status", [REPORT_STATUS.replace("Report status: ", "")]),
                (PROVISIONAL_LABEL, provisional_impression(data)),
                ("Summary", summary)]
    flags = _report_flags(data)
    if flags:
        sections.append(("Flags to review", flags))
    patient = [x for x in (size_band_line(data.get("tumour_size")), nodes_line(data.get("lymph_nodes"))) if x]
    hr = high_risk_features(data)
    if hr:
        patient.append("High-risk features present: " + "; ".join(hr) + ".")
    sections += [
        ("Interpretation", [f"{lbl}: {txt}" + (f" {confidence_vs_accuracy_sentence()}" if lbl == "How sure the model is"
                                                else "")
                            for lbl, txt in parse_interpretation(template_interpretation(facts))] + patient),
    ]
    dis = discordance(data)
    if dis:
        sections.append(("Discordance / uncertainty", dis["reasons"] + [dis["text"]]))
    sections += [
        ("Recommended confirmation and work-up", [f"{item}: {why} [ ] pending" for item, why in workup_rows(data)]),
        ("Management considerations for the MDT", [MANAGEMENT_LABEL] + management_items(data)
         + [NO_ORDERS_NOTE]),
        ("Follow-up", content.get("follow_up", [])),
    ]
    return sections

def create_simple_pdf_report(data, clinician):
    """Simple report (2 pages at most): sections 1-7 and the sign-off, fixed text only (no LLM text).
    Heatmaps, the pathologist checklist, contributions and performance are in the detailed report."""
    return create_simple_report(data, clinician)
