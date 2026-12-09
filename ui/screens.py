import streamlit as st
import os, io, base64, html
import numpy as np
from PIL import Image
from config import (
    ABOUT_ACTIVE_BACKBONE, ABOUT_NUMBERS, ABOUT_TASKS, ATTN_SHARE_TOP_K, MAX_PATCHES, PATCH_SIZE, signup_enabled
)
from db import authenticate, create_account, get_db, hash_password, SIGNUP_ROLES
from perf import once, timed
# model.py / xai.py (PyTorch) are imported where they are used, so the login page is shown without waiting for them
from llm import marker_reliability, RELIABILITY_RULE
from ui.components import clinical_input_names, render_logo, section_title, svg_icon
from ui.styles import inject_theme_css, LOGIN_TITLE_CSS

# ── SCREENS ────────────────────────────────────────────────────────────────────
def login_screen():
    inject_theme_css("login")
    # Newline after <style>: "<style>@import ..." on one line is shown as text, not parsed as CSS
    st.markdown("<style>\n" + LOGIN_TITLE_CSS + "\n</style>", unsafe_allow_html=True)
    st.markdown(
        '<div class="hero"><h1 class="hero-title">AI Assisted Breast Cancer<br>Classification</h1>'
        '<p class="hero-sub">Biomarker prediction support system &nbsp;|&nbsp; UMMC</p><div class="rule"></div></div>',
        unsafe_allow_html=True)
    login_card()
    once("first page shown (login)")
    from model import start_model_preload   # imported after the page is drawn: PyTorch loads while the user signs in
    start_model_preload()   # model loads in the background while the user signs in

def login_card():
    # One centred glass card; sign-up replaces the sign-in contents inside the same card
    with st.container(key="login_card"):
        render_logo("210px", "login")
        signup_open = signup_enabled()
        if st.session_state.get("auth_view") == "signup" and signup_open:
            signup_form()
            return
        st.markdown('<div class="login-card-title">Sign in</div>'
                    '<div class="login-card-sub">Use your staff ID or username.</div>', unsafe_allow_html=True)
        if st.session_state.get("signup_msg"):
            st.toast(st.session_state.pop("signup_msg"), icon=":material/check_circle:")
        uid = st.text_input("Staff ID / Username")
        pwd = st.text_input("Password", type="password")
        bc = st.container()
        with bc:
            if st.button("Login", type="primary", icon=":material/login:", width="stretch"):
                if not uid or not pwd:
                    st.error("Please enter your Staff ID and Password.")
                    return
                with timed("login (password check)"):
                    user = authenticate(uid, pwd)
                if user:
                    st.session_state.update(auth=True, user=user, page="Home")
                    st.rerun()
                else:
                    st.error("Invalid Staff ID or Password. Please try again.")
            if signup_open:
                if st.button("Create account", type="secondary", width="stretch"):
                    st.session_state["auth_view"] = "signup"
                    st.rerun()
            else:   # SIGNUP_ENABLED=false: no sign-up option at all
                st.caption("Registration is closed.")

def change_password_screen():
    """Shown instead of the portal while users.must_change_password is set (e.g. default accounts).
    Every portal page is blocked until the password is changed; logging out is still possible."""
    u = st.session_state["user"]
    inject_theme_css("login")
    with st.container(key="login_card"):
        render_logo("210px", "login")
        st.markdown('<div class="login-card-title">Change your password</div>'
                    '<div class="login-card-sub">This account uses a default password. Choose a new one to '
                    'continue.</div>', unsafe_allow_html=True)
        with st.form("force_pw", border=False):
            old = st.text_input("Current password", type="password")
            new = st.text_input("New password (at least 8 characters)", type="password")
            rep = st.text_input("Confirm new password", type="password")
            ok = st.form_submit_button("Change password", type="primary", width="stretch")
        if ok:
            if not authenticate(u["staff_id"], old):
                st.error("Current password is incorrect.")
            elif len(new) < 8:
                st.error("Password must be at least 8 characters.")
            elif new == old:
                st.error("The new password must be different from the current one.")
            elif new != rep:
                st.error("The two passwords do not match.")
            else:
                conn = get_db()
                conn.execute("UPDATE users SET password=?, must_change_password=0 WHERE id=?",
                             (hash_password(new), u["id"]))
                conn.commit(); conn.close()
                st.session_state["user"]["must_change_password"] = 0
                st.toast("Password changed.", icon=":material/check_circle:")
                st.rerun()
        if st.button("Log out", width="stretch", key="force_pw_logout"):
            for k in list(st.session_state.keys()):
                del st.session_state[k]
            st.rerun()

def signup_form():
    st.markdown('<div class="login-card-title">Create account</div>'
                '<div class="login-card-sub">All fields are required. Please use Latin letters for names.</div>',
                unsafe_allow_html=True)
    with st.form("signup", border=False):
        full_name = st.text_input("Full name")
        username  = st.text_input("Username")
        password  = st.text_input("Password (at least 8 characters)", type="password")
        confirm   = st.text_input("Confirm password", type="password")
        role      = st.selectbox("Role", list(SIGNUP_ROLES))
        st.caption("Role is self-declared.")
        submitted = st.form_submit_button("Create account", type="primary", width="stretch")
    if submitted:
        ok, msg = create_account(full_name, username, password, confirm, role)
        if ok:
            st.session_state.update(auth_view="login", signup_msg=msg)
            st.rerun()
        st.error(msg)
    if st.button("Back to login", width="stretch"):
        st.session_state["auth_view"] = "login"
        st.rerun()

def _thumb_b64(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).convert("RGB").save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()

def render_about_page():
    """'About the Model' page. Every number comes from results/about_numbers.json
    (written by results/make_about_numbers.py from saved test-set predictions)."""
    A, act = ABOUT_NUMBERS, ABOUT_ACTIVE_BACKBONE
    st.markdown('<div class="page-banner"><div class="page-header">About the Model</div>'
                '<div class="page-sub">How the system works, how well it performs, and how to read its '
                'output.</div></div>', unsafe_allow_html=True)
    if A:
        ds = A["dataset"]
        st.markdown(
            '<div class="about-chips">'
            f'<span class="about-chip">Dataset: <b>{ds["name"]}</b>, {ds["patients"]:,} patients</span>'
            f'<span class="about-chip">Split by patient: <b>{ds["train"]} train / {ds["val"]} val / {ds["test"]} test</b></span>'
            f'<span class="about-chip">Results: <b>test set, {ds["test"]} patients</b></span>'
            '</div>', unsafe_allow_html=True)
    else:
        st.warning("Performance numbers are not available: results/about_numbers.json is missing. "
                   "Run results/make_about_numbers.py to create it.")
    tab_how, tab_perf, tab_heat = st.tabs(["How it works", "Performance", "Reading the heatmaps"])
    with tab_how:
        _about_how_it_works()
    with tab_perf:
        _about_performance(A, act)
    with tab_heat:
        _about_heatmaps(A)

# Short hover definitions (replace the old glossary tab). Shown with a dotted underline where the
# term first appears on the About page.
GLOSSARY = {
    "ER": "Estrogen receptor: shows whether the cancer responds to oestrogen signals.",
    "PR": "Progesterone receptor: shows whether the cancer responds to progesterone signals.",
    "HER2": "A growth-signal protein; tumours with too much of it are HER2-positive.",
    "Ki-67": "A marker of dividing cells; a higher percentage means faster-dividing tumour cells.",
    "subtype": "Molecular subtype: Luminal A, Luminal B, HER2(+) or Triple Negative, from receptor status and Ki-67.",
    "MIL": "Multiple instance learning: learns from a bag of tiles with one label per patient.",
    "attention": "The weight the model gives each tile when it combines the bag into one prediction.",
    "Grad-CAM": "Highlights the regions inside a tile that pushed the prediction towards the predicted class.",
    "IHC": "Immunohistochemistry: the laboratory staining test for ER, PR, HER2 and Ki-67.",
    "AUC": "Area under the ROC curve: how well two classes are separated (0.5 = chance, 1.0 = perfect).",
    "F1": "Balance of precision and recall for one class (0 = none right, 1 = perfect).",
}
def term(label, key=None):
    tip = GLOSSARY.get(key or label, "")
    return f'<abbr class="term" title="{html.escape(tip)}">{label}</abbr>' if tip else label

def _bag_diagram_svg():
    """Slide -> grid of tiles (background tiles dropped) -> bag of selected tiles -> one patient label."""
    tissue = {(0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (2, 3), (3, 2)}
    tiles = ""
    for r in range(4):
        for c in range(4):
            x, y = 214 + c * 30, 22 + r * 30
            if (r, c) in tissue:
                tiles += f'<rect x="{x}" y="{y}" width="26" height="26" rx="4" fill="#E7A3C0" stroke="#C2185B" stroke-width="1.2"/>'
            else:
                tiles += (f'<rect x="{x}" y="{y}" width="26" height="26" rx="4" fill="#F4EEF1" stroke="#D9C9D1"/>'
                          f'<path d="M{x + 7} {y + 7}l12 12M{x + 19} {y + 7}l-12 12" stroke="#B9A6B0" stroke-width="1.4"/>')
    bag = "".join(f'<rect x="{416 + (i % 3) * 26}" y="{60 + (i // 3) * 26}" width="22" height="22" rx="4" '
                  f'fill="#E7A3C0" stroke="#C2185B" stroke-width="1.2"/>' for i in range(6))
    arrow = lambda x: (f'<path d="M{x} 82h34" stroke="#C2185B" stroke-width="2.4"/>'
                       f'<path d="M{x + 34} 76l9 6-9 6z" fill="#C2185B"/>')
    t = lambda x, s, b=False: (f'<text x="{x}" y="164" text-anchor="middle" font-size="12.5" '
                               f'font-weight="{700 if b else 500}" fill="#5B2A4A">{s}</text>')
    return (
        '<svg viewBox="0 0 700 176" role="img" aria-label="Slide split into tiles, tissue tiles form a bag, '
        'one label per patient" font-family="Inter,Segoe UI,Arial,sans-serif">'
        # slide thumbnail
        '<rect x="20" y="26" width="140" height="112" rx="10" fill="#FFF8FB" stroke="#E8B9CD" stroke-width="1.5"/>'
        '<path d="M52 104c-10-26 8-56 38-58 30-2 52 18 46 42-6 24-34 34-54 32-14-1-25-6-30-16z" fill="#E7A3C0" stroke="#C2185B" stroke-width="1.4"/>'
        '<circle cx="82" cy="78" r="4" fill="#A31D5A"/><circle cx="104" cy="92" r="3" fill="#A31D5A"/><circle cx="96" cy="66" r="3" fill="#A31D5A"/>'
        + arrow(166) + tiles + arrow(352) +
        # bag
        '<path d="M404 52h92l-8 92h-76z" fill="#FFFFFF" stroke="#A31D5A" stroke-width="2"/>'
        '<path d="M430 52c0-16 40-16 40 0" fill="none" stroke="#A31D5A" stroke-width="2"/>' + bag + arrow(506) +
        # patient label
        '<rect x="556" y="50" width="128" height="64" rx="12" fill="url(#lg)"/>'
        '<defs><linearGradient id="lg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#C8306A"/>'
        '<stop offset="1" stop-color="#A31D5A"/></linearGradient></defs>'
        '<text x="620" y="78" text-anchor="middle" font-size="13" font-weight="800" fill="#FFFFFF">1 patient</text>'
        '<text x="620" y="97" text-anchor="middle" font-size="11.5" font-weight="500" fill="#FFFFFF">1 label</text>'
        + t(90, "Slide image", True) + t(272, "Tiles (background removed)", True) + t(450, "Bag of tissue tiles", True)
        + t(620, "Patient-level label", True) + '</svg>')

def _about_how_it_works():
    feat = "ViT"
    names = clinical_input_names()
    steps = [
        ("slide",  "Slide image", "H&amp;E slide uploaded"),
        ("grid",   "Tiles", f"Cut into {PATCH_SIZE} px tiles"),
        ("filter", "Tissue filter", "Background tiles removed"),
        ("bag",    "Bag", f"Up to {MAX_PATCHES} tissue tiles"),
        ("cpu",    f"{feat} features", "One vector per tile"),
        ("merge",  f"{term('Attention', 'attention')} + clinical",
                   f'<abbr class="term" title="{html.escape(", ".join(names))}">{len(names)} clinical inputs</abbr> added'),
        ("target", "Four outputs", f"{term('ER')}, {term('PR')}, {term('HER2')}, {term('subtype')}"),
        ("report", "Report", "For clinician review"),
    ]
    cards = "".join(f'<div class="stp"><div class="stp-num">{i}</div><div class="stp-ico">{svg_icon(ic, 22)}</div>'
                    f'<div class="stp-title">{t}</div><div class="stp-text">{d}</div></div>'
                    for i, (ic, t, d) in enumerate(steps, 1))
    st.markdown(section_title("How it works", "layers") + f'<div class="stepper">{cards}</div>',
                unsafe_allow_html=True)
    st.markdown(section_title(f"What is a bag? ({term('MIL')})", "bag", 22)
                + f'<div class="bag-diagram">{_bag_diagram_svg()}</div>', unsafe_allow_html=True)

def _ring(value, colour, size=118, lo=0.0, hi=1.0):
    """Progress ring (inline SVG): fill = (value - lo) / (hi - lo)."""
    r, sw = 46, 11
    c = 2 * np.pi * r
    f = max(0.0, min(1.0, (value - lo) / (hi - lo)))
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 120 120" role="img" aria-label="AUC {value:.3f}">'
            f'<circle cx="60" cy="60" r="{r}" fill="none" stroke="#F6E9EF" stroke-width="{sw}"/>'
            f'<circle cx="60" cy="60" r="{r}" fill="none" stroke="{colour}" stroke-width="{sw}" stroke-linecap="round" '
            f'stroke-dasharray="{c * f:.1f} {c:.1f}" transform="rotate(-90 60 60)"/>'
            f'<text x="60" y="58" text-anchor="middle" font-size="22" font-weight="800" fill="#5B2A4A">{value:.3f}</text>'
            f'<text x="60" y="77" text-anchor="middle" font-size="11" font-weight="600" fill="#6B5566">AUC</text></svg>')

REL_COLOURS = {"High": "#2E9E6B", "Moderate": "#E8A23A", "Low": "#C62828"}

def _about_performance(A, act):
    st.markdown('<div class="care-chip">' + svg_icon("alert", 16) + '<span><b>Read with care.</b> Research decision '
                f'support. {term("HER2")} is the least reliable output; confirm with {term("IHC")}.</span></div>',
                unsafe_allow_html=True)
    if not A:
        st.info("No saved test-set results are available.")
        return
    tasks = ABOUT_TASKS
    bbs = [b for b in ("ResNet-18", "ResNet-50", "ViT-S/16") if b in A["backbones"]]
    met = {b: A["backbones"][b]["metrics"] for b in bbs}
    det = A["backbones"].get(act, {}).get("detail")

    # 1. Metric tiles for the deployed model
    st.markdown(section_title(f"Deployed model ({act}): test-set {term('AUC')}", "target"), unsafe_allow_html=True)
    tiles = ""
    for t in tasks:
        auc = met[act][t]["auc"]
        rel = marker_reliability(t, None)
        ci = (det or {}).get("tasks", {}).get(t, {}).get("auc_ci")
        ci_txt = f"95% CI {ci[0]:.3f} to {ci[1]:.3f}" if ci else "95% CI not available"
        tiles += (f'<div class="tile"><div class="tile-name">{term(t) if t != "Subtype" else term("Subtype", "subtype")}</div>'
                  f'{_ring(auc, REL_COLOURS[rel])}<div class="tile-ci">{ci_txt}</div>'
                  f'<span class="rel rel-{rel.lower()}">Reliability: {rel}</span></div>')
    st.markdown(f'<div class="tiles">{tiles}</div>', unsafe_allow_html=True)
    if det:
        b = det["bootstrap"]
        st.caption(f"{RELIABILITY_RULE.split(', or a probability')[0]}. Intervals: {b['interval']} bootstrap, "
                   f"{b['resamples']:,} resamples of the {A['dataset']['test']} test patients.")

    # 4. Full numbers for every backbone
    with st.expander("All backbones: full test-set numbers"):
        head = "".join(f'<th class="{"active-col" if b == act else ""}">{b}'
                       + ('<br><span class="th-sub">active</span>' if b == act else "") + "</th>" for b in bbs)
        fmts = (("Accuracy", "acc", lambda v: f"{100 * v:.1f}%"), ("Macro F1", "f1_macro", lambda v: f"{v:.3f}"),
                ("AUC", "auc", lambda v: f"{v:.3f}"))
        body = ""
        for t in tasks:
            body += (f'<tr><td colspan="{len(bbs) + 1}" style="text-align:left;color:#5B2A4A;font-weight:700;">'
                     f'{t}</td></tr>')
            for lbl, key, fmt in fmts:
                body += (f"<tr><td>{lbl}</td>" + "".join(
                    f'<td class="{"active-col" if b == act else ""}">{fmt(met[b][t][key])}</td>' for b in bbs) + "</tr>")
        params = " &middot; ".join(f"{b}: {A['params'][b] / 1e6:.1f}M backbone parameters"
                                   for b in bbs if b in A.get("params", {}))
        st.markdown(f'<div class="about-table-wrap"><table class="about-table"><tr><th>Task</th>{head}</tr>{body}'
                    f'</table></div><p style="margin-top:8px;font-size:.8rem;color:#6B5566;">{params}</p>',
                    unsafe_allow_html=True)
        srcs = "; ".join(f"{b}: {A['backbones'][b]['source']}" for b in bbs)
        st.caption(f"Sources: {srcs}. Binary tasks use a 0.5 threshold. Produced by results/make_about_numbers.py "
                   f"on {A['generated']}.")

def _jet_gradient_css(stops=11):
    """CSS gradient sampled from the same OpenCV JET colormap the app's heatmaps use (_overlay)."""
    import cv2
    ramp = cv2.cvtColor(cv2.applyColorMap(np.linspace(0, 255, stops).astype(np.uint8).reshape(-1, 1),
                                          cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB).reshape(-1, 3)
    return "linear-gradient(90deg," + ",".join(f"rgb({r},{g},{b}) {100 * i / (stops - 1):.0f}%"
                                              for i, (r, g, b) in enumerate(ramp)) + ")"

HEATMAP_EXAMPLE = ("assets/heatmap_example_original.png", "assets/heatmap_example_gradcam.png")

@st.cache_data(show_spinner=False)
def _heatmap_example_b64():
    """Real example tile (BCNB patient 68, a training-set slide, one of its top-5 attention tiles, saved ViT Grad-CAM output):
    original, attention overlay (one weight per tile, so the whole tile is shaded; shown at the top of the
    scale) and Grad-CAM overlay. None if the files are missing."""
    if not all(os.path.exists(p) for p in HEATMAP_EXAMPLE):
        return None
    orig = np.asarray(Image.open(HEATMAP_EXAMPLE[0]).convert("RGB"))
    cam = np.asarray(Image.open(HEATMAP_EXAMPLE[1]).convert("RGB"))
    from xai import _overlay
    attn = _overlay(orig, np.full(orig.shape[:2], 1.0, dtype=np.float32))
    return [_thumb_b64(a) for a in (orig, attn, cam)]

def _about_heatmaps(A):
    st.markdown(section_title("Colour scale", "eye") +
                f'<div class="card"><div class="cmap" style="background:{_jet_gradient_css()}"></div>'
                '<div class="cmap-lbl"><span>Low attention / evidence</span><span>High attention / evidence</span></div>'
                '</div>', unsafe_allow_html=True)

    imgs = _heatmap_example_b64()
    caps = [("Original tile", "The H&amp;E tissue as the model sees it."),
            (f"{term('Attention', 'attention')} overlay", "One weight per tile: the whole tile is shaded. This one is a top-attention tile."),
            (f"{term('Grad-CAM')} overlay", "Where inside the tile the evidence for the predicted class was.")]
    if imgs:
        panels = "".join(f'<div class="pnl"><div class="pnl-img"><img src="data:image/jpeg;base64,{b}" alt="{i}">'
                         f'<span class="pnl-badge">{i}</span></div><div class="pnl-cap"><b>{t}.</b> {c}</div></div>'
                         for i, (b, (t, c)) in enumerate(zip(imgs, caps), 1))
        note = "Example: one real tile from BCNB patient 68 (a training-set slide), from the saved ViT output."
    else:
        panels = "".join(f'<div class="pnl"><div class="pnl-img"><div class="bag-ph" style="aspect-ratio:1">'
                         f'Schematic</div><span class="pnl-badge">{i}</span></div><div class="pnl-cap"><b>{t}.</b> {c}'
                         '</div></div>' for i, (t, c) in enumerate(caps, 1))
        note = "Schematic only: the example tile files are missing."
    st.markdown(section_title("One tile, three views", "grid", 10) + f'<div class="panels">{panels}</div>',
                unsafe_allow_html=True)
    st.caption(note)

    st.markdown(section_title("How to read it", "info", 10) + '<div class="howrow">'
                '<div class="how"><span class="how-num">1</span><span><b>Bright = weighed more.</b> The model relied '
                'more on this area.</span></div>'
                '<div class="how"><span class="how-num">2</span><span><b>Check it yourself.</b> Compare the bright '
                'areas with the tissue.</span></div>'
                '<div class="how"><span class="how-num">3</span><span><b>Reliance, not boundaries.</b> It does not '
                'outline the tumour.</span></div></div>'
                '<div class="dodont">'
                f'<div class="dd dd-do"><h5>{svg_icon("check", 20)} Do</h5><ul><li>See what the model relied on.</li>'
                '<li>Sanity-check the prediction against the tissue.</li></ul></div>'
                f'<div class="dd dd-dont"><h5>{svg_icon("cross", 20)} Don\'t</h5><ul><li>Use it to outline the tumour.</li>'
                '<li>Use it to decide malignancy.</li></ul></div></div>', unsafe_allow_html=True)

    # This case's bag, sorted by attention (existing slider)
    st.markdown(section_title("This case's bag, by attention", "bag", 10), unsafe_allow_html=True)
    data   = st.session_state.get("data")
    thumbs = (data or {}).get("bag_thumbs")
    if data and thumbs and data.get("attn_vals"):
        attn  = np.asarray(data["attn_vals"], dtype=float)
        n_max = len(thumbs)
        n = st.slider("Show top N patches", min_value=min(5, n_max), max_value=n_max,
                      value=min(20, n_max), key="about_top_n") if n_max > 5 else n_max
        order = np.argsort(-attn)[:n]
        lo, hi = float(attn.min()), float(attn.max())
        cells = ""
        for rank, i in enumerate(order, 1):
            w = 0.15 + 0.85 * ((attn[i] - lo) / (hi - lo) if hi > lo else 1.0)
            cells += (f'<div class="bag-cell" style="border:3px solid rgba(194,24,91,{w:.2f});">'
                      f'<img src="data:image/jpeg;base64,{_thumb_b64(thumbs[i])}" alt="patch {rank}">'
                      f'#{rank} &middot; {attn[i]:.3f}</div>')
        st.markdown(f'<div class="card"><div class="bag-grid">{cells}</div></div>', unsafe_allow_html=True)
        st.caption(f"Bag for case {data.get('case_id', '')}: {n} of {n_max} patches, sorted by attention. "
                   f"Stronger border = higher attention. Only the top {ATTN_SHARE_TOP_K} are shown with "
                   "heatmaps in the report.")
    else:
        n = st.slider("Show top N patches", min_value=5, max_value=40, value=20, key="about_top_n")
        cells = "".join(f'<div class="bag-cell"><div class="bag-ph">Patch {i}</div></div>' for i in range(1, n + 1))
        st.markdown(f'<div class="card"><div class="bag-grid">{cells}</div></div>', unsafe_allow_html=True)
        st.caption("Run a slide diagnosis to see its bag.")

