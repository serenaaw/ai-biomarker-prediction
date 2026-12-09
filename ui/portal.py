import streamlit as st
import gc, json, time, logging, html
import numpy as np
import hashlib
from config import (
    AI_SERVICE_NOTE, BACKBONE_NAME, GRADCAM_LAYER, GRADE_NOT_PROVIDED, GRADE_REQUIRED_MSG, LOW_TISSUE_WARNING, PATCH_SIZE, SUBTYPE_COLOURS, SUBTYPE_TEXT, TEMPLATE_SOURCE,
    TILE_REFUSE_BELOW, get_setting, local_time
)
from db import (
    _csv_safe, admin_cases_df, admin_users_df, get_cached_summary, get_history, get_report_pdf, is_admin,
    next_patient_id, patient_id_exists, patient_id_owners, reviewing_clinician, save_patient, save_prediction,
    save_report_pdf, update_summary
)
from model import clinical_stats_or_error, load_model, preload_error, start_model_preload, wait_for_warm_up
from perf import record as perf_record, timed
from preprocessing import (extract_tissue_patches, load_slide, lymph_display, lymph_status, receptor_surrogate_subtype,
                           SlideError)
from inference import compute_input_contributions, extract_features, run_inference
from xai import build_explanations, vit_gradcam_patches
from llm import _strip_emoji, attention_share_note, generate_ai_summary, review_priority
from pdf_report import ai_disclaimer, create_pdf_report, interpretation_basis, interpretation_items, narrative_sections
from ai_report import parse_ai_summary, service_note_needed, service_note_text
from ui.components import (
    AGE_RANGE, case_flags, case_image_uri, create_simple_pdf_report, encode_case_images, gallery_uris, get_base64,
    html_image, NODES_RANGE, render_flow, render_logo,
    render_receptor_cards, render_subtype_bars, render_subtype_reference, render_summary_strip,
    simple_report_sections, svg_icon, TUMOUR_RANGE
)
from ui.styles import inject_theme_css, LOGIN_IMAGE
from ui.screens import render_about_page

def render_admin_page(user):
    # Guard here as well as in the sidebar: the page never renders for a non-admin,
    # whatever st.session_state["page"] says.
    if not is_admin(user):
        st.error("You do not have access to this page.")
        st.stop()
    st.markdown('<div class="page-banner"><div class="page-header">Admin</div>'
                '<div class="page-sub">Export cases and user accounts. Exports are generated on '
                'request and are not logged.</div></div>', unsafe_allow_html=True)
    cases, users = admin_cases_df(), admin_users_df()
    stamp = local_time("%Y%m%d_%H%M")

    if len(cases) and "created_at" in cases:
        dates = cases["created_at"].dropna()
        rng = f"{dates.min()[:10]} to {dates.max()[:10]}" if len(dates) else "not recorded"
    else:
        rng = "no cases"
    c1, c2, c3 = st.columns(3)
    for col, label, value in [(c1, "Cases", f"{len(cases)}"), (c2, "Users", f"{len(users)}"),
                              (c3, "Case date range", rng)]:
        col.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div>'
                     f'<div class="metric-value" style="font-size:1.3rem;">{html.escape(value)}</div></div>',
                     unsafe_allow_html=True)

    st.markdown('<div class="section-title" style="margin-top:18px;">Export cases (CSV)</div>',
                unsafe_allow_html=True)
    if cases.empty:
        st.info("There are no cases in the database yet, so there is nothing to export.")
    else:
        st.download_button("Export cases (CSV)", _csv_safe(cases).to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"ummc_cases_{stamp}.csv", mime="text/csv",
                           icon=":material/download:", type="primary", key="admin_cases_csv")
        st.caption(f"{len(cases.columns)} columns: {', '.join(cases.columns)}. ER/PR/HER2 probabilities "
                   "and the model backbone are blank for cases saved before they were recorded.")

    st.markdown('<div class="section-title" style="margin-top:18px;">Export users (CSV)</div>',
                unsafe_allow_html=True)
    if users.empty:
        st.info("There are no user accounts in the database yet, so there is nothing to export.")
    else:
        st.download_button("Export users (CSV)", _csv_safe(users).to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"ummc_users_{stamp}.csv", mime="text/csv",
                           icon=":material/download:", key="admin_users_csv")
        st.caption("Username, full name, role, case-history access and created_at. Password hashes "
                   "are never included. created_at is blank for accounts made before it was recorded.")

def _go_to_page(page):
    """Button callback: switch page before the script runs, so one click is one rerun (no st.rerun())."""
    st.session_state["page"] = page

def _clear_case_state():
    """Reset the current case (used by "New Case" and by a successful Save Patient Data).
    Login/user state and the page key are not touched."""
    for k in ["data","run_key","clinical",
              "ki67_saved","patient_id_saved",
              "age_saved","tumour_saved","grade_saved","lymph_count_saved",
              "menopausal_saved","lymph_saved","lateral_saved","fhx_saved"]:
        st.session_state.pop(k, None)
    st.session_state["uploader_key"] += 1

def _new_case():
    """"New Case" (sidebar) and "Start a new case" (Medical Report): clear the case, open Patient Data."""
    _clear_case_state()
    st.session_state["page"] = "Patient Data"   # start the new case at step 1

def main_portal():
    import cv2
    import pandas as pd
    import plotly.express as px
    import plotly.graph_objects as go
    inject_theme_css("main")
    start_model_preload()            # once per server process (normally already started by the login page)
    if st.session_state.get("page", "Home") == "Slide Diagnosis":
        model, model_err = load_model()   # only the analysis page waits for the model (loaded once per process)
    else:
        model, model_err = None, preload_error()   # never waits; shows a load failure already found
    stats, stats_err = clinical_stats_or_error()
    user  = st.session_state.get("user", {})

    for key, default in [("page","Home"), ("uploader_key",0)]:
        if key not in st.session_state:
            st.session_state[key] = default

    # ── Sidebar ──
    with st.sidebar:
        name       = user.get("name", "User")
        initial    = (name.removeprefix("Dr.").strip() or "U")[0]
        role_label = "Clinician" if user.get("report_role") == "clinician" else "Staff"
        user_is_admin = is_admin(user)
        if user_is_admin:
            role_label += " · Admin"
        render_logo("75%", "sidebar", after_html=(
            f'<div class="user-card"><div class="user-avatar">{html.escape(initial.upper())}</div>'
            f'<div><div class="user-name">{html.escape(name)}</div>'
            f'<div class="user-role">{role_label}</div></div></div>'))
        st.markdown('<div class="side-section">Workflow</div>',
                    unsafe_allow_html=True)

        # Material icons are an icon font, not emoji
        for pg_name, pg_key, icon in [
            ("Home",               "Home",              ":material/dashboard:"),
            ("About the Model",    "About the Model",   ":material/info:"),
            ("Patient Data",       "Patient Data",      ":material/person:"),
            ("Slide Diagnosis",    "Slide Diagnosis",   ":material/biotech:"),
            ("XAI Visualization",  "XAI Visualization", ":material/insights:"),
            ("Medical Report",     "Medical Report",    ":material/description:"),
            *([("Admin", "Admin", ":material/admin_panel_settings:")] if user_is_admin else []),
        ]:
            is_active = st.session_state["page"] == pg_key
            st.button(pg_name, key=f"nav_{pg_key}", icon=icon, width="stretch",
                      type="primary" if is_active else "secondary", on_click=_go_to_page, args=(pg_key,))

        st.markdown("---")
        if model_err:                 # only a failure is shown (no status card when the model is fine)
            st.markdown(f'<div class="status-pill status-err"><span class="status-dot"></span>'
                        f'<div>Model not loaded<div class="status-sub">{html.escape(str(model_err))}'
                        f'</div></div></div>', unsafe_allow_html=True)
        if stats_err:
            st.markdown(f'<div class="status-pill status-err"><span class="status-dot"></span>'
                        f'<div>Clinical stats not loaded<div class="status-sub">{html.escape(stats_err)}'
                        f'</div></div></div>', unsafe_allow_html=True)

        if st.button("New Case", icon=":material/add_circle:", width="stretch"):
            _new_case()
            st.rerun()

        if st.button("Log Out", icon=":material/logout:", width="stretch"):
            for k in list(st.session_state.keys()):
                del st.session_state[k]
            st.rerun()

    pg = st.session_state["page"]

    # Shown on every page (same style as the missing-checkpoint message); other pages still work
    if stats_err:
        st.error(f"Clinical normalisation data is not loaded, so no new prediction can be made. ({stats_err} "
                 "Restore the file in the project folder.)")

    # ── HOME ──
    if pg == "Home":
        st.markdown(
            f'<div class="welcome-banner"><img src="data:image/jpeg;base64,{get_base64(LOGIN_IMAGE)}" alt="">'
            '<div class="wb-fade"></div><div class="wb-text">'
            f'<div class="wb-title">Welcome back, {html.escape(user.get("name", "Doctor"))}</div>'
            '<div class="wb-sub">AI-assisted ER, PR, HER2 and molecular subtype prediction from H&amp;E '
            'slides, for clinician review.</div></div></div>', unsafe_allow_html=True)
        steps = [("1", "person", "Add patient data", "Enter age, tumour size, grade and nodal status.",
                  "Patient Data"),
                 ("2", "upload", "Upload slide", "Upload an H&amp;E image to predict ER, PR, HER2 and subtype.",
                  "Slide Diagnosis"),
                 ("3", "report", "Review report", "Check flags and heatmaps, then download the PDF.",
                  "Medical Report")]
        for col, (num, ic, title, text, target) in zip(st.columns(3), steps):
            with col:
                st.markdown(f'<div class="step-card"><div class="step-top"><span class="step-num">{num}</span>'
                            f'<span class="step-icon">{svg_icon(ic)}</span><span class="step-title">{title}</span>'
                            f'</div><div class="step-text">{text}</div></div>', unsafe_allow_html=True)
                st.button(f"Open {target}", key=f"step_{num}", icon=":material/arrow_forward:",
                          width="stretch", on_click=_go_to_page, args=(target,))
        st.markdown('<div style="height:14px"></div><div class="page-banner"><div class="page-header">Institutional Case History</div>'
                    '<div class="page-sub">Overview of analysed cases and saved reports.</div></div>',
                    unsafe_allow_html=True)
        # ADMIN_USERS see every user's cases; everyone else (incl. old "specialist" rows) only their own
        history_admin = is_admin(user)
        with timed("DB Case History query"):
            rows = get_history("all" if history_admin else "own", user.get("staff_id",""))

        if rows:
            df        = pd.DataFrame(rows)
            total     = len(df)
            high_conf = len(df[df["confidence"] >= 80]) if "confidence" in df else 0
            rate      = round(high_conf / total * 100, 1) if total > 0 else 0
            n_reports = int(df["has_report"].sum()) if "has_report" in df else 0
            top_sub   = df["molecular_subtype"].mode().iat[0] if "molecular_subtype" in df else "-"

            def kpi(label, value, hint, unit=""):
                return (f'<div class="metric-card"><div class="metric-label">{label}</div>'
                        f'<div class="metric-value">{value}<span class="metric-unit">{unit}</span></div>'
                        f'<div class="metric-hint">{hint}</div></div>')
            k1, k2, k3, k4 = st.columns(4)
            k1.markdown(kpi("Total cases", total, "Slides analysed"), unsafe_allow_html=True)
            k2.markdown(kpi("High model probability", high_conf, "Subtype probability &ge; 80%"),
                        unsafe_allow_html=True)
            k3.markdown(kpi("High probability rate", rate, "Share of all cases", "%"), unsafe_allow_html=True)
            k4.markdown(kpi("Saved reports", n_reports, f"Most frequent: {top_sub}"), unsafe_allow_html=True)
            st.markdown('<div style="height:10px"></div>', unsafe_allow_html=True)

            c1, c2 = st.columns([1.1, 1])
            with c1:
                st.markdown('<div class="section-title">Predicted subtype distribution</div>',
                            unsafe_allow_html=True)
                if "molecular_subtype" in df.columns:
                    counts = df["molecular_subtype"].value_counts().reset_index()
                    counts.columns = ["Subtype","Count"]
                    fig = px.pie(counts, values="Count", names="Subtype", hole=0.62,
                                 color="Subtype", color_discrete_map=SUBTYPE_COLOURS)
                    fig.update_traces(textinfo="value", textfont=dict(color="#FFFFFF", size=13),
                                      marker=dict(line=dict(color="#FFFFFF", width=3)),
                                      hovertemplate="%{label}: %{value} case(s)<extra></extra>")
                    fig.update_layout(height=290, paper_bgcolor="rgba(0,0,0,0)",
                                      font=dict(color="#2B2233", family="Inter"), showlegend=True,
                                      legend=dict(orientation="v", x=1.02, y=0.5),
                                      annotations=[dict(text=f"<b>{total}</b><br>cases", x=0.5, y=0.5,
                                                        showarrow=False, font=dict(size=18, color="#5B2A4A"))],
                                      margin=dict(t=10,b=10,l=10,r=10))
                    st.plotly_chart(fig, width="stretch")
            with c2:
                st.markdown('<div class="section-title">Recent cases</div>', unsafe_allow_html=True)
                recent = "".join(
                    f'<div class="recent-row"><div><b>{html.escape(str(r.patient_id))}</b>'
                    f'<div class="recent-meta">{html.escape(str(r.created_at))} &middot; '
                    f'{html.escape(str(r.uploaded_by))}</div></div>'
                    f'<span class="pill" style="background:{SUBTYPE_COLOURS.get(r.molecular_subtype, "#7A6873")}26;'
                    f'color:{SUBTYPE_TEXT.get(r.molecular_subtype, "#4A3645")};border:1px solid '
                    f'{SUBTYPE_COLOURS.get(r.molecular_subtype, "#7A6873")}66;">{html.escape(str(r.molecular_subtype))}'
                    f'</span></div>'
                    for r in df.head(5).itertuples())
                st.markdown(f'<div class="panel">{recent}</div>', unsafe_allow_html=True)

            # ── Review priority (latest case per patient) + receptor profile ──
            latest = df.drop_duplicates(subset=["patient_id", "uploaded_by"], keep="first")
            ranked = []
            for case in latest.to_dict("records"):
                level, score, reasons = review_priority(case)
                ranked.append((score, str(case.get("created_at")), level, reasons, case))
            ranked.sort(key=lambda r: (r[0], r[1]), reverse=True)
            counts_lv = {lv: sum(r[2] == lv for r in ranked) for lv in ("High", "Medium", "Routine")}
            LV_COL  = {"High": "#B91C1C", "Medium": "#B45309", "Routine": "#15803D"}
            KIND_COL = {"risk": "#B91C1C", "check": "#B45309", "todo": "#6B5566"}

            st.markdown('<div style="height:8px"></div>', unsafe_allow_html=True)
            r1, r2 = st.columns([1.6, 1])
            with r1:
                summary_pills = " ".join(
                    f'<span class="pill" style="background:{LV_COL[lv]}1F;color:{LV_COL[lv]};'
                    f'border:1px solid {LV_COL[lv]}55;">{lv}: {n}</span>' for lv, n in counts_lv.items())
                st.markdown(f'<div class="section-title" style="display:flex;justify-content:space-between;'
                            f'align-items:center;">Review priority<span>{summary_pills}</span></div>',
                            unsafe_allow_html=True)
                show_all = st.toggle("Show routine cases", value=False, key="show_routine")
                shown = [r for r in ranked if show_all or r[2] != "Routine"][:10]
                if not shown:
                    st.markdown('<div class="panel"><div class="recent-row">No cases currently '
                                'flagged for priority review.</div></div>', unsafe_allow_html=True)
                else:
                    rows_html = ""
                    for score, _, level, reasons, case in shown:
                        chips = " ".join(
                            f'<span class="pill" style="background:{KIND_COL[k]}14;color:{KIND_COL[k]};'
                            f'border:1px solid {KIND_COL[k]}40;font-weight:500;">{html.escape(t)}</span>'
                            for t, k in reasons) or '<span class="recent-meta">No flags</span>'
                        rows_html += (
                            f'<div class="recent-row" style="align-items:flex-start;gap:12px;">'
                            f'<div style="min-width:120px;"><b>{html.escape(str(case["patient_id"]))}</b>'
                            f'<div class="recent-meta">{html.escape(str(case["molecular_subtype"]))}<br>'
                            f'{html.escape(str(case["created_at"]))}</div></div>'
                            f'<div style="flex:1;display:flex;flex-wrap:wrap;gap:5px;">{chips}</div>'
                            f'<span class="pill" style="background:{LV_COL[level]}22;color:{LV_COL[level]};'
                            f'border:1px solid {LV_COL[level]}66;">{level}</span></div>')
                    st.markdown(f'<div class="panel">{rows_html}</div>', unsafe_allow_html=True)
                st.markdown(
                    '<div class="recent-meta" style="line-height:1.6;">'
                    '<span style="color:#B91C1C;font-weight:600;">Red</span> = high-risk features entered by the clinician '
                    '(node positive, tumour &gt; 50 mm, grade 3; Ki-67 &gt; 20% on older cases only); '
                    '<span style="color:#B45309;font-weight:600;">amber</span> = model results to verify; '
                    'grey = workflow. This ranks cases for clinician review only. It is not a '
                    'treatment-urgency assessment; management is decided by the multidisciplinary team.'
                    '</div>', unsafe_allow_html=True)
            with r2:
                st.markdown('<div class="section-title">Predicted receptor profile</div>',
                            unsafe_allow_html=True)
                rec = pd.DataFrame({
                    "Marker": ["ER", "PR", "HER2"],
                    "Positive": [100 * (latest[c] == "Positive").mean()
                                 for c in ("er_status", "pr_status", "her2_status")],
                })
                rec["Negative"] = 100 - rec["Positive"]
                fig = go.Figure()
                for col_name, colour in (("Positive", "#16A34A"), ("Negative", "#3B7DD8")):
                    fig.add_trace(go.Bar(y=rec["Marker"], x=rec[col_name], name=col_name,
                                         orientation="h", marker_color=colour,
                                         text=[f"{v:.0f}%" if v >= 12 else "" for v in rec[col_name]],
                                         textposition="inside", insidetextfont=dict(color="#FFFFFF"),
                                         hovertemplate="%{y} " + col_name.lower() + ": %{x:.0f}%<extra></extra>"))
                fig.update_layout(barmode="stack", height=230, paper_bgcolor="rgba(0,0,0,0)",
                                  plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#2B2233", family="Inter"),
                                  xaxis=dict(range=[0, 100], showgrid=False, ticksuffix="%"),
                                  yaxis=dict(autorange="reversed"),
                                  legend=dict(orientation="h", y=-0.2),
                                  margin=dict(t=5, b=10, l=10, r=10), bargap=0.35)
                st.plotly_chart(fig, width="stretch")
                st.caption(f"Model-predicted status across {len(latest)} patients "
                           "(latest case each). Not IHC results.")

            st.markdown('<div class="section-title" style="margin-top:18px;">All cases</div>',
                        unsafe_allow_html=True)
            subtypes = ["All"] + list(df["molecular_subtype"].unique()) if "molecular_subtype" in df else ["All"]
            flt      = st.selectbox("Filter by Subtype:", subtypes)
            disp     = df if flt == "All" else df[df["molecular_subtype"] == flt]
            if history_admin:                 # admins: filter by the user who uploaded the case
                who  = st.selectbox("Filter by user:", ["All users"] + sorted(df["uploaded_by"].dropna().unique()))
                disp = disp if who == "All users" else disp[disp["uploaded_by"] == who]

            display_cols = {
                "patient_id":"Patient ID","age":"Age","tumour_size":"Tumour (mm)",
                "hist_grade":"Grade","menopausal":"Menopausal",
                "lymph_nodes":"Lymph Nodes","er_status":"ER","er_prob":"ER Prob.(%)",
                "pr_status":"PR","pr_prob":"PR Prob.(%)",
                "her2_status":"HER2","her2_prob":"HER2 Prob.(%)","molecular_subtype":"Subtype",
                "confidence":"Model Prob.(%)","model_backbone":"Model",
                "tissue_density":"Tissue Coverage","uploaded_by":"Uploaded by" if history_admin else "Doctor",
                "created_at":"Date",
                "laterality":"Laterality","family_history":"Family Hx","case_id":"Case ID"
            }
            reports = disp[disp["has_report"] == 1]
            disp = disp.rename(columns=display_cols)
            disp["Report"] = disp["has_report"].map({1: "PDF", 0: "—"})
            disp["Family Hx"] = disp["Family Hx"].map({1: "Yes", 0: "No"}).fillna("No")
            if "Grade" in disp:         # NULL = "Not provided" at entry; shown as in the PDF, never blank or "None"
                disp["Grade"] = disp["Grade"].map(
                    lambda g: GRADE_NOT_PROVIDED if g is None or (isinstance(g, float) and np.isnan(g)) else f"{int(g)}")
            if "Lymph Nodes" in disp:   # stored as "Unknown" when not entered; shown as in the PDF
                disp["Lymph Nodes"] = disp["Lymph Nodes"].map(lymph_display)
            # Menopausal status, laterality and Ki-67 are no longer collected: kept in the DB (Ki-67 still feeds the
            # review priority of older cases), not shown here
            disp = disp.drop(columns=["prediction_id", "has_report", "Menopausal", "Laterality", "ki67"], errors="ignore")
            # Each probability next to its prediction; cases saved before they were recorded stay blank
            cols = [c for c in disp.columns if c not in ("ER Prob.(%)", "PR Prob.(%)", "HER2 Prob.(%)", "Model")]
            for after, col in (("ER", "ER Prob.(%)"), ("PR", "PR Prob.(%)"), ("HER2", "HER2 Prob.(%)"),
                               ("Model Prob.(%)", "Model")):
                if col in disp.columns and after in cols:
                    cols.insert(cols.index(after) + 1, col)
                    # blank, not "None"; all text, so the column serialises cleanly (no Arrow warning)
                    disp[col] = disp[col].map(lambda v: "" if v is None or (isinstance(v, float) and np.isnan(v))
                                              else (f"{v:g}" if isinstance(v, (int, float)) else str(v)))
            st.dataframe(disp[cols], width="stretch", hide_index=True)

            st.markdown("#### Re-download Case Report")
            if reports.empty:
                st.caption("No saved PDF reports yet. Reports are saved once generated on the Medical Report page.")
            else:
                options = {
                    f'{r.patient_id} | {r.case_id} | {r.molecular_subtype} | {r.created_at}': r
                    for r in reports.itertuples()
                }
                choice = st.selectbox("Select case:", list(options))
                sel    = options[choice]
                pdf    = get_report_pdf(int(sel.prediction_id))
                if pdf:
                    st.download_button(
                        "Download PDF Report", data=pdf,
                        file_name=f"UMMC_Report_{sel.patient_id}_{sel.case_id}.pdf",
                        mime="application/pdf", key=f"hist_pdf_{sel.prediction_id}",
                    )
        else:
            st.markdown(
                '<div class="custom-info"><strong>No cases logged yet</strong>'
                '<br>Start by entering patient data and uploading a slide.</div>',
                unsafe_allow_html=True
            )

    # ── PATIENT DATA ──
    elif pg == "Patient Data":
        st.markdown('<div class="page-banner"><div class="page-header">Patient Clinical Data</div>'
                    '<div class="page-sub">Enter the clinical information below before uploading the '
                    'histopathology slide.</div></div>', unsafe_allow_html=True)
        flow_ph = st.empty()                 # progress indicator, filled in after the Save button runs

        default_id = next_patient_id()       # unique across all users
        st.caption("Please use Latin letters for names.")
        hint = lambda unit, lo, hi: st.markdown(f'<div class="field-hint">{unit}, {lo} to {hi}</div>',
                                                unsafe_allow_html=True)
        head = lambda icon, title, sub="": st.markdown(
            f'<div class="fs-head"><span class="sec-ico">{svg_icon(icon, 18)}</span>{title}'
            + (f'<span class="fs-sub">&nbsp;{sub}</span>' if sub else "") + '</div>', unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            with st.container(key="pd_patient"):
                head("person", "Patient")
                patient_id  = st.text_input("Patient ID", value=default_id,
                                            help="Must be unique. A suggested ID that no user has used yet is filled in.")
                age         = st.number_input("Patient Age (years)", min_value=AGE_RANGE[0], max_value=AGE_RANGE[1],
                                              value=55, step=1)
                hint("years", *AGE_RANGE)
            with st.container(key="pd_context"):
                head("heart", "Optional context", "(not a model input)")
                family_history = st.checkbox("Family history of breast/ovarian cancer (BRCA)? (optional context, "
                                             "not a model input)", value=False)
        with col2:
            with st.container(key="pd_tumour"):
                head("ruler", "Tumour")
                tumour_size = st.number_input("Tumour Size (mm)", min_value=TUMOUR_RANGE[0], max_value=TUMOUR_RANGE[1],
                                              value=25, step=1)
                hint("mm", *TUMOUR_RANGE)
                # No default: the user must pick a grade or "Not provided" (sent to the model as missing, i.e. the
                # training mean, the same path as a missing grade in the data)
                hist_grade  = st.selectbox("Histological Grade (Nottingham)", [1, 2, 3, GRADE_NOT_PROVIDED],
                                            index=None, placeholder="Select grade...", key="pd_grade",
                                            format_func=lambda x:{
                                                1:"Grade 1 — Well differentiated",
                                                2:"Grade 2 — Moderately differentiated",
                                                3:"Grade 3 — Poorly differentiated",
                                                GRADE_NOT_PROVIDED: GRADE_NOT_PROVIDED,
                                            }[x])
                # Menopausal status and laterality are no longer asked (not model inputs). The DB columns
                # stay; new records store NULL there and older records keep their values.
                # The model was trained on the NUMBER of metastatic nodes, not a category
                lymph_known    = st.checkbox("Lymph node count available?", value=True)
                lymph_count    = st.number_input("Number of metastatic lymph nodes", min_value=NODES_RANGE[0],
                                                 max_value=NODES_RANGE[1], value=0, step=1) if lymph_known else None
                if lymph_known:
                    hint("nodes", *NODES_RANGE)

        # Ki-67 is not collected and is not a model input. The DB column stays; new cases store NULL.
        ki67 = None
        if not lymph_known:
            st.info("Missing values are imputed with the training-set mean, as during training.")

        st.markdown("")
        patient_id = (patient_id or "").strip()
        if st.button("Save Patient Data", width="stretch", type="primary"):
            if not patient_id:
                st.error("Please enter a Patient ID. It cannot be blank.")
                st.stop()
            if patient_id_exists(patient_id):
                st.error(f"Patient ID {patient_id} is already in use. Please enter a different, unique Patient ID.")
                st.stop()
            if hist_grade is None:
                st.error(GRADE_REQUIRED_MSG)
                st.stop()
            grade_value = None if hist_grade == GRADE_NOT_PROVIDED else int(hist_grade)
            _clear_case_state()   # same reset as "New Case": no results from the previous patient survive
            st.session_state.update({
                "clinical": {
                    "age": float(age), "tumour_size_mm": float(tumour_size),
                    "hist_grade": None if grade_value is None else float(grade_value),
                    "lymph_nodes": None if lymph_count is None else float(lymph_count),
                    "ki67": None if ki67 is None else float(ki67),
                },
                "ki67_saved":        None if ki67 is None else float(ki67),
                "patient_id_saved":  patient_id,
                "age_saved":         age,
                "tumour_saved":      tumour_size,
                "grade_saved":       grade_value,      # None = "Not provided"
                "menopausal_saved":  None,     # no longer collected
                "lymph_count_saved": lymph_count,
                "lymph_saved":       lymph_status(lymph_count),
                "lateral_saved":     None,     # no longer collected
                "fhx_saved":         family_history,
            })
            # Go straight to step 2; the confirmation is shown there (a toast before st.rerun() may never appear)
            st.session_state["flash_saved_id"] = patient_id
            st.session_state["page"] = "Slide Diagnosis"
            st.rerun()

        saved_id = st.session_state.get("patient_id_saved") if st.session_state.get("clinical") else None
        with flow_ph:
            render_flow(2 if saved_id else 1)
        if saved_id:
            st.markdown(f'<div class="next-ready">{svg_icon("check", 20)}<span>Clinical data saved for '
                        f'{html.escape(str(saved_id))}. Step 2 is ready.</span></div>', unsafe_allow_html=True)
            st.button("Continue to Slide Diagnosis", key="pd_next", icon=":material/arrow_forward:",
                      width="stretch", on_click=_go_to_page, args=("Slide Diagnosis",))

    # ── SLIDE DIAGNOSIS ──
    elif pg == "Slide Diagnosis":
        st.markdown('<div class="page-banner"><div class="page-header">Slide Diagnosis</div>'
                    '<div class="page-sub">Upload an H&amp;E slide to predict ER, PR, HER2 and the '
                    'molecular subtype.</div></div>', unsafe_allow_html=True)
        flow_ph = st.empty()                 # progress indicator: step 3 once results exist (updated below)
        with flow_ph:
            render_flow(3 if "data" in st.session_state else 2)
        flash_id = st.session_state.pop("flash_saved_id", None)   # set by Save Patient Data, shown once
        if flash_id:
            st.markdown(f'<div class="next-ready">{svg_icon("check", 20)}<span>Clinical data saved for '
                        f'{html.escape(str(flash_id))}. Now upload the slide.</span></div>', unsafe_allow_html=True)

        clin = st.session_state.get("clinical")
        ki67 = st.session_state.get("ki67_saved")

        if model is None:
            st.error(f"AI model is not loaded, so no prediction can be made. ({model_err})")
            st.stop()
        if stats is None:            # message already shown at the top of the page
            st.stop()
        if clin is None:
            st.warning("No patient data found. The model uses clinical features as input — "
                       "please complete **Patient Data** first.")
            st.stop()

        file = st.file_uploader(
            "Upload Histopathology Slide",
            type=["jpg","png","jpeg"],
            key=f"uploader_{st.session_state['uploader_key']}"
        )
        st.markdown(
            '<p class="upload-note">'
            '<b>Supported:</b> JPG, PNG, JPEG &nbsp;|&nbsp; '
            f'Tiled into {PATCH_SIZE}×{PATCH_SIZE} px patches at native resolution (as in training) '
            '&nbsp;|&nbsp; Best results with H&amp;E at the same magnification as the training data</p>',
            unsafe_allow_html=True
        )

        if file:
            file_bytes = file.getvalue()
            run_key    = (hashlib.sha256(file_bytes).hexdigest(), json.dumps(clin, sort_keys=True))
            if st.session_state.get("run_key") != run_key:
                with st.spinner("Analysing the slide. This can take about 1 to 4 minutes for a large slide. Please do not refresh or leave this page."):
                    try:
                        # A form opened at the same time by another user may have suggested the same
                        # ID; re-check before any work. The same user adding another slide is allowed.
                        pid_now = (st.session_state.get("patient_id_saved") or "").strip()
                        if not pid_now:
                            raise SlideError("No Patient ID saved. Go back to Patient Data and save the patient first.")
                        if patient_id_owners(pid_now) - {user.get("staff_id", "")}:
                            raise SlideError(f"Patient ID {pid_now} is already used by another user. "
                                             "Go back to Patient Data and enter a unique ID.")
                        wait_for_warm_up()          # never overlaps the background warm-up pass
                        t0               = time.perf_counter()
                        with timed("slide decode"):
                            slide        = load_slide(file_bytes)
                        with timed("tissue patches (crop)"):
                            patches      = extract_tissue_patches(slide)
                        slide.pop("full").close()   # free the full-res image early
                        density          = slide["density"]
                        with timed("inference (ViT features + heads)"):
                            feats        = extract_features(model, patches)
                            res          = run_inference(model, feats, clin, stats)
                        with timed("input contributions"):
                            contributions = compute_input_contributions(model, feats, res)   # None on error
                        with timed("Grad-CAM + attention map"):
                            top, cams, masks = vit_gradcam_patches(model, patches, res["clin_t"],
                                                                   res["attn"], res["subtype_idx"], feats=feats)
                            disp, scale  = slide["thumb"], slide["scale"]
                            attn_map, heatmap, gallery = build_explanations(
                                disp, scale, patches, res["attn"], top, cams, masks)
                        elapsed          = time.perf_counter() - t0

                        _t_db = time.perf_counter()
                        pid = save_patient(
                            st.session_state["patient_id_saved"],
                            st.session_state["age_saved"],
                            st.session_state["tumour_saved"],
                            st.session_state["grade_saved"],
                            ki67,
                            st.session_state["menopausal_saved"],
                            st.session_state["lymph_saved"],
                            st.session_state["lateral_saved"],
                            st.session_state["fhx_saved"],
                            user.get("staff_id","")
                        )
                        case_id = f'{st.session_state["patient_id_saved"]}-{local_time("%Y%m%d-%H%M%S")}'
                        save_prediction(pid, case_id, res["er"], res["pr"], res["her2"],
                                        res["subtype"], res["conf"], f"{density}%",
                                        er_prob=res["er_c"], pr_prob=res["pr_c"],
                                        her2_prob=res["her2_c"], model_backbone=BACKBONE_NAME)
                        perf_record("DB save patient + prediction", time.perf_counter() - _t_db)

                        st.session_state["data"] = {
                            "img": disp, "heatmap": heatmap, "attn_map": attn_map,
                            "gallery": gallery, "cam_empty": bool(cams.max() == 0),
                            "er": res["er"], "pr": res["pr"], "her2": res["her2"],
                            "er_c": res["er_c"], "pr_c": res["pr_c"], "her2_c": res["her2_c"],
                            "subtype": res["subtype"], "conf": res["conf"],
                            "subtype_probs": res["subtype_probs"],
                            "contributions": contributions,
                            "surrogate": receptor_surrogate_subtype(res["er"], res["pr"], res["her2"], ki67),
                            "density": density,
                            "summary": None, "file": file.name, "case_id": case_id, "ki67": ki67,
                            "age":            st.session_state["age_saved"],
                            "tumour_size":    st.session_state["tumour_saved"],
                            "hist_grade":     st.session_state["grade_saved"],
                            "patient_id":     st.session_state["patient_id_saved"],
                            "menopausal":     st.session_state["menopausal_saved"],
                            "lymph_nodes":    st.session_state["lymph_saved"],
                            "laterality":     st.session_state["lateral_saved"],
                            "family_history": st.session_state["fhx_saved"],
                            "patient_db_id":  pid,
                            "attn_vals":      res["attn"].tolist(),
                            "n_patches":      len(patches),
                            "elapsed":        round(elapsed, 1),
                            "downscale":      slide["downscale"],
                            "orig_size":      slide["orig_size"],
                            "low_tissue":     slide["low_tissue"],
                            # small thumbnails of every bag patch (About the Model page only)
                            "bag_thumbs":     [cv2.resize(p, (72, 72), interpolation=cv2.INTER_AREA)
                                               for p, _, _ in patches],
                        }
                        # Pictures become data URIs now (no media route on Streamlit Cloud); the display arrays
                        # are released, so only the small encoded strings stay in the session
                        with timed("image encoding (data URIs)"):
                            encode_case_images(st.session_state["data"])
                        st.session_state["run_key"] = run_key
                        perf_record("analysis total", elapsed)
                        st.toast(f"Analysis complete ({len(patches)} patches, {elapsed:.1f}s)",
                                 icon=":material/check_circle:")
                        # free the large arrays (patches, features, Grad-CAM maps, thumbnail) before the page is drawn
                        del slide, patches, feats, top, cams, masks, disp, attn_map, heatmap
                        gc.collect()

                    except SlideError as e:          # problem with the image: message is user-facing
                        st.error(f"Analysis failed: {e}")
                        st.stop()
                    except Exception:                # anything else: details to the log only
                        logging.getLogger("ummc.slide").exception("Slide analysis failed")
                        st.error("Analysis failed because of an unexpected error. No result was saved. "
                                 "Please try again; details were written to the app log.")
                        st.stop()

        # Show results — persists across navigation even when no file is in uploader
        if "data" in st.session_state:
            with flow_ph:
                render_flow(3)
            data = st.session_state["data"]
            flags = case_flags(data)
            render_summary_strip(data, flags)
            if data.get("downscale", 1) > 1:
                w0, h0 = data["orig_size"]
                st.warning(f"This slide is {w0:,}×{h0:,} px — too large to load at full resolution "
                           f"on this machine, so it was analysed at 1/{data['downscale']} scale. "
                           "Patches are therefore at a lower magnification than the training data; "
                           "for reliable results, crop the tumour region at full resolution.")
            if data.get("low_tissue"):
                st.warning(LOW_TISSUE_WARNING)
            render_receptor_cards(data)
            col_img, col_res = st.columns([1.1, 1])
            with col_img:
                st.markdown(html_image(case_image_uri(data, "img"), f"Specimen: {data['file']} (Hover to magnify)",
                                       alt="Specimen", wrap_class="magnifier-container"), unsafe_allow_html=True)
                st.markdown(
                    f'<div class="heatmap-legend">'
                    f'Patient: <b>{html.escape(str(data["patient_id"]))}</b> &nbsp;|&nbsp; '
                    f'Lymph Nodes: <b>{html.escape(lymph_display(data.get("lymph_nodes")))}</b> &nbsp;|&nbsp; '
                    f'BRCA family history: <b>{"Yes" if data.get("family_history") else "No"}</b>'
                    f'</div>',
                    unsafe_allow_html=True
                )
                # Input contributions (Shapley) are no longer shown on screen; they are still
                # computed and used in the PDF report.

            with col_res:
                render_subtype_bars(data)
                render_subtype_reference(data["subtype"])   # flags are listed under the summary strip
                st.markdown(
                    f'<div style="display:flex;gap:12px;">'
                    f'<div class="metric-card" style="flex:1;"><div class="metric-label">Tissue coverage</div>'
                    f'<div class="metric-value">{data["density"]}<span class="metric-unit">%</span></div></div>'
                    f'</div>',
                    unsafe_allow_html=True
                )
                with st.container(key="cta_xai_bottom"):     # directly under the tissue coverage card
                    st.button("Continue to Explanation (XAI)", key="sd_next_xai_bottom", icon=":material/arrow_forward:",
                              type="primary", width="stretch", on_click=_go_to_page, args=("XAI Visualization",))

        elif not file:
            st.markdown(
                '<div class="custom-info"><strong>Awaiting Slide Ingestion</strong>'
                '<br>Upload a histopathology image above to begin AI-assisted biomarker classification.'
                f'<br><small>Patches are extracted automatically. The image needs at least '
                f'{TILE_REFUSE_BELOW} tissue tiles of {PATCH_SIZE}×{PATCH_SIZE} px.</small></div>',
                unsafe_allow_html=True
            )

    # ── XAI VISUALIZATION ──
    elif pg == "XAI Visualization":
        st.markdown('<div class="page-banner"><div class="page-header">Explainability (XAI)</div>'
                    '<div class="page-sub">MIL attention and Grad-CAM show which regions the model '
                    'relied on.</div></div>', unsafe_allow_html=True)
        render_flow(4 if "data" in st.session_state else 2)

        if "data" in st.session_state:
            data = st.session_state["data"]
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown(html_image(case_image_uri(data, "img"), "Input slide"), unsafe_allow_html=True)
                st.markdown(
                    '<div class="heatmap-legend"><b>Original specimen</b> as uploaded.</div>',
                    unsafe_allow_html=True
                )
            with c2:
                st.markdown(html_image(case_image_uri(data, "attn_map"), "MIL attention map (all patches)"),
                            unsafe_allow_html=True)
                st.markdown(
                    '<div class="heatmap-legend"><b>Attention</b> — each analysed patch coloured by '
                    'its MIL attention weight (min–max scaled): '
                    '<span style="color:#DC2626;font-weight:600;">red</span> = weighted most in the '
                    'patient-level prediction, <span style="color:#C2185B;font-weight:600;">blue</span> '
                    '= least. Uncoloured areas were background and not analysed. '
                    '<b>Attention and heatmaps show model evidence, not tumour boundaries.</b></div>',
                    unsafe_allow_html=True
                )
            with c3:
                st.markdown(html_image(case_image_uri(data, "heatmap"), f"Grad-CAM for '{data['subtype']}' (top patches)"),
                            unsafe_allow_html=True)
                st.markdown(
                    f'<div class="heatmap-legend"><b>Grad-CAM</b> — gradient of the predicted '
                    f'<b>{data["subtype"]}</b> logit w.r.t. {GRADCAM_LAYER}, on the top '
                    f'{len(data["gallery"])} attention patches. Red = regions that pushed the '
                    f'prediction towards this subtype. Highlighted regions show evidence the '
                    f'model relied on; they are not tumour boundaries.</div>',
                    unsafe_allow_html=True
                )

            if data["cam_empty"]:
                st.info("Grad-CAM found no region with positive evidence for the predicted "
                        "subtype in the top patches (all gradient-weighted activations ≤ 0). "
                        "The attention map above is still valid.")

            st.markdown("---")
            st.subheader("Top-attention patches with Grad-CAM")
            cols = st.columns(len(data["gallery"]))
            for col, g, (u_patch, u_cam) in zip(cols, data["gallery"], gallery_uris(data)):
                with col:
                    st.markdown(html_image(u_patch, f"#{g['rank']} attn {g['attn']:.3f}")
                                + html_image(u_cam, "Grad-CAM"), unsafe_allow_html=True)
            if data.get("attn_vals"):
                st.markdown(f"**{attention_share_note(data['attn_vals'])}**")

            # (Input contributions are in the PDF report only.)

            # ── Attention weight bar chart ──
            attn_vals = data.get("attn_vals", [])
            if attn_vals:
                st.markdown("---")
                st.subheader("Patch Attention Weights")
                st.markdown(
                    '<p style="color:#6B5566;font-size:.85rem;">'
                    'Higher attention weight = the MIL aggregator identified this patch '
                    'as more diagnostically relevant for the prediction.</p>',
                    unsafe_allow_html=True
                )
                n      = len(attn_vals)
                labels = [f"Patch {i+1}" for i in range(n)]
                max_v  = max(attn_vals)
                k      = len(data["gallery"])
                topk   = sorted(attn_vals)[-k] if n >= k else min(attn_vals)
                colors = ["#DC2626" if v == max_v
                          else "#D97706" if v >= topk
                          else "#C2185B"
                          for v in attn_vals]
                fig = go.Figure(go.Bar(
                    x=labels, y=attn_vals,
                    marker_color=colors,
                    hovertemplate="%{x}: %{y:.4f}<extra></extra>",
                ))
                fig.update_layout(
                    height=280,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#2B2233", size=10),
                    xaxis=dict(showgrid=False, color="#4A3645"),
                    yaxis=dict(showgrid=True, gridcolor="#F3DCE6",
                               title="Attention Weight", color="#4A3645"),
                    margin=dict(t=20,b=10,l=10,r=10),
                    showlegend=False
                )
                st.plotly_chart(fig, width="stretch")
                st.markdown(
                    f'<div class="heatmap-legend">'
                    f'<span style="color:#DC2626;font-weight:600;">■</span> Highest attention (top patch) &nbsp;|&nbsp;'
                    f'<span style="color:#D97706;font-weight:600;">■</span> Top-{len(data["gallery"])} patches (Grad-CAM applied here) &nbsp;|&nbsp;'
                    f'<span style="color:#C2185B;font-weight:600;">■</span> Lower attention patches</div>',
                    unsafe_allow_html=True
                )
            with st.container(key="cta_report_bottom"):   # directly under the legend line
                st.button("Continue to Medical Report", key="xai_next_report_bottom", icon=":material/arrow_forward:",
                          type="primary", width="stretch", on_click=_go_to_page, args=("Medical Report",))
        else:
            st.markdown(
                '<div class="custom-info"><strong>No Analysis Available</strong>'
                '<br>Please upload and process a slide in Slide Diagnosis first.</div>',
                unsafe_allow_html=True
            )

    # ── ABOUT THE MODEL ──
    elif pg == "About the Model":
        render_about_page()

    # ── ADMIN (guarded inside render_admin_page) ──
    elif pg == "Admin":
        render_admin_page(user)

    # ── MEDICAL REPORT ──
    elif pg == "Medical Report":
        st.markdown('<div class="page-banner"><div class="page-header">Medical Report</div>'
                    '<div class="page-sub">AI-assisted narrative and downloadable PDF for clinician '
                    'review.</div></div>', unsafe_allow_html=True)
        render_flow(5 if "data" in st.session_state else 2)

        if "data" in st.session_state:
            data        = st.session_state["data"]
            doc_name    = reviewing_clinician(user)   # None -> blank line in the PDF
            display_sub = data["subtype"]   # the model's own subtype prediction

            # Reuse a summary already generated for this case instead of calling the API again
            case_key = data.get("case_id", data["file"])
            if data["summary"] is None and data.get("patient_db_id"):
                cached = get_cached_summary(data["patient_db_id"], case_key)
                if cached:
                    data["summary"], data["summary_source"] = _strip_emoji(cached[0]), cached[1]
                    data["summary_err"] = None
            is_template = data.get("summary_source") == TEMPLATE_SOURCE

            def run_summary():
                with st.spinner("Writing the report sections via AI (up to about 45 seconds)..."),                         timed("AI report (Gemini calls + checks)"):
                    summary, source, err = generate_ai_summary(
                        data["er"], data["pr"], data["her2"],
                        display_sub, data["conf"], data["density"],
                        data.get("ki67"),
                        er_c=data.get("er_c",0),
                        pr_c=data.get("pr_c",0),
                        her2_c=data.get("her2_c",0),
                        age=data.get("age"),
                        tumour_size=data.get("tumour_size"),
                        hist_grade=data.get("hist_grade"),
                        menopausal=data.get("menopausal"),
                        lymph_nodes=data.get("lymph_nodes"),
                        family_history=data.get("family_history",False),
                        subtype_probs=data.get("subtype_probs"),
                        n_patches=data.get("n_patches"),
                        attn_vals=data.get("attn_vals"),
                        contributions=data.get("contributions"),
                        gallery=data.get("gallery"),
                    )
                    data["summary"], data["summary_source"], data["summary_err"] = summary, source, err
                    st.session_state["data"] = data
                    if data.get("patient_db_id"):
                        update_summary(data["patient_db_id"], case_key, summary, source)
                    st.rerun()

            flags = case_flags(data)
            render_summary_strip(data, flags)
            # task 4: note when fixed text is shown because the AI service failed or ran out of time
            data["service_note"] = service_note_needed(data["summary"], data.get("summary_source"), data.get("summary_err"))

            st.markdown('<div class="section-title">Choose report style</div>', unsafe_allow_html=True)
            with st.container(key="report_style"):
                style = st.radio(
                    "Report style", ["simple", "detailed"], horizontal=True,
                    label_visibility="collapsed", key="report_style_choice",
                    format_func=lambda o: {"simple": ":material/checklist: Simple report",
                                           "detailed": ":material/article: Detailed report"}[o],
                    captions=["1 page, key findings in bullet points",
                              "Full explanation with reliability, clinical context and heatmaps"])

            # Detailed PDF (with AI summary) is still saved to the DB for Case History, as before
            # PDFs are built once per (clinician, summary) and reused on later reruns
            pdf_cache = data.setdefault("_pdf_cache", {})
            detailed_pdf = None
            detailed_key = ("detailed", doc_name, data["summary"], data.get("summary_source"), data.get("service_note"))
            if data["summary"] and detailed_key in pdf_cache:
                detailed_pdf = pdf_cache[detailed_key]
            elif data["summary"]:
                _t_pdf = time.perf_counter()
                detailed_pdf = pdf_cache[detailed_key] = create_pdf_report(
                    data.get("case_id", data["file"]), data["er"], data["pr"], data["her2"], display_sub,
                    data["conf"], data["density"], doc_name, data["summary"],
                    data.get("gallery"),
                    summary_source=data.get("summary_source", "Gemini API"),
                    er_c=data.get("er_c"), pr_c=data.get("pr_c"), her2_c=data.get("her2_c"),
                    subtype_probs=data.get("subtype_probs"), slide_file=data["file"],
                    age=data.get("age"), tumour_size=data.get("tumour_size"),
                    hist_grade=data.get("hist_grade"), ki67=data.get("ki67"),
                    patient_id=data.get("patient_id"),
                    menopausal=data.get("menopausal"),
                    lymph_nodes=data.get("lymph_nodes"),
                    laterality=data.get("laterality"),
                    family_history=data.get("family_history",False),
                    low_tissue=data.get("low_tissue", False),
                    attn_vals=data.get("attn_vals"),
                    contributions=data.get("contributions"),
                    service_note=data.get("service_note", False)
                )
                # Keep a copy in the DB so it can be re-downloaded from Case History
                # Hash the content, not the bytes (the PDF embeds a timestamp that changes every rerun)
                perf_record("PDF detailed", time.perf_counter() - _t_pdf)
                pdf_hash = hashlib.sha256(f'{doc_name}|{data["summary"]}'.encode()).hexdigest()
                if data.get("patient_db_id") and data.get("saved_pdf_hash") != pdf_hash:
                    with timed("DB save report PDF"):
                        save_report_pdf(data["patient_db_id"], detailed_pdf)
                    data["saved_pdf_hash"] = pdf_hash

            # One Gemini call per click: a click only queues a request when none is pending or
            # running, and both summary buttons are disabled while one is. The request is marked
            # as handled BEFORE the call, so a rerun during the call can never start a second one.
            def _request_summary():
                ss = st.session_state
                if ss.get("summary_req", 0) == ss.get("summary_done", 0) and not ss.get("summary_running"):
                    ss["summary_req"] = ss.get("summary_req", 0) + 1
            # The AI report starts by itself the first time the report stage opens for this case (the results and
            # explanation pages never wait for it). Once per case; Regenerate stays a click. AUTO_AI_REPORT=0 turns it off.
            if (data["summary"] is None and not data.get("_auto_ai_requested")
                    and (get_setting("AUTO_AI_REPORT", "1") or "1").strip().lower() not in ("0", "false", "no", "off")):
                data["_auto_ai_requested"] = True
                _request_summary()
            summary_busy = (st.session_state.get("summary_req", 0) != st.session_state.get("summary_done", 0)
                            or st.session_state.get("summary_running", False))

            # ── Buttons ──
            b1, b2 = st.columns(2)
            with b1:
                if style == "simple":
                    simple_key = ("simple", doc_name, data["summary"], data.get("summary_source"))
                    def _simple_pdf():
                        # Built on the first click (not when the page opens), then reused
                        if simple_key not in pdf_cache:
                            with timed("PDF simple"):
                                pdf_cache[simple_key] = create_simple_pdf_report(data, doc_name)
                        return pdf_cache[simple_key]
                    st.download_button(
                        "Download PDF", data=_simple_pdf,
                        file_name=f"UMMC_Report_{data.get('case_id', data['patient_id'])}_simple.pdf",
                        mime="application/pdf", type="primary", icon=":material/download:",
                        width="stretch", key="dl_simple")
                elif detailed_pdf:
                    st.download_button(
                        "Download PDF", data=detailed_pdf,
                        file_name=f"UMMC_Report_{data.get('case_id', data['patient_id'])}.pdf",
                        mime="application/pdf", type="primary", icon=":material/download:",
                        width="stretch", key="dl_detailed")
                else:
                    st.button("Generate AI summary", type="primary", icon=":material/auto_awesome:",
                              width="stretch", key="gen_summary",
                              on_click=_request_summary, disabled=summary_busy)
            with b2:
                regen_label = "Regenerate summary" if data["summary"] else "Generate summary"
                st.button(regen_label, icon=":material/refresh:", width="stretch",
                          key="regen_summary", on_click=_request_summary, disabled=summary_busy)

            # Run a queued request (buttons above are already drawn disabled)
            if st.session_state.get("summary_req", 0) != st.session_state.get("summary_done", 0):
                st.session_state["summary_done"] = st.session_state["summary_req"]   # claim it first
                st.session_state["summary_running"] = True
                try:
                    run_summary()            # ends with st.rerun()
                finally:
                    st.session_state["summary_running"] = False

            # ── Summary status ──
            if data["summary"]:
                _note = (service_note_text(parse_ai_summary(data["summary"], data.get("summary_source")), style)
                         if data.get("service_note") else None)
                if is_template and _note:
                    st.markdown(f'<div class="notice notice-warn">{html.escape(_note)} Click Regenerate '
                                'summary to try again.</div>', unsafe_allow_html=True)
                elif is_template:
                    st.markdown('<div class="notice notice-warn">AI summary unavailable: Gemini failed or its '
                                'text broke a report rule, so the Interpretation was written from a fixed '
                                'template using the same facts. Click Regenerate summary to try again (details '
                                'are in the app log).</div>', unsafe_allow_html=True)
                else:
                    _ai = parse_ai_summary(data["summary"], data.get("summary_source")) or {}
                    _kept = sum(len(v) for v in (_ai.get("rejected") or {}).values())
                    st.markdown(f'<div class="notice notice-ok">Report sections written by '
                                f'{html.escape(data.get("summary_source", "Gemini API"))}'
                                + (f'; {_kept} section(s) failed a check and use the fixed template' if _kept else '')
                                + '</div>', unsafe_allow_html=True)
                    if _note:
                        st.markdown(f'<div class="notice notice-warn">{html.escape(_note)}</div>',
                                    unsafe_allow_html=True)

            # ── Preview ──
            meta = (f'<div class="rp-meta"><span><b>Case ID:</b> {html.escape(str(case_key))}</span>'
                    f'<span><b>Patient ID:</b> {html.escape(str(data["patient_id"]))}</span>'
                    f'<span><b>Slide file:</b> {html.escape(str(data["file"]))}</span>'
                    f'<span><b>Reviewing clinician:</b> {html.escape(doc_name) if doc_name else "______________"}</span>'
                    f'</div>')
            def _narrative_html(style_):
                return "".join(f"<p><b>{html.escape(t)}:</b> {html.escape(x)}</p>"   # task 7: no small source line
                               for t, x, m in narrative_sections(data, data["summary"], data.get("summary_source"), style_))
            if style == "simple" and parse_ai_summary(data["summary"], data.get("summary_source")):
                st.markdown(f'<div class="report-preview">{meta}<h4>REPORT TEXT</h4>{_narrative_html("simple")}</div>',
                            unsafe_allow_html=True)
            elif style == "simple":
                body = "".join(
                    f'<h4>{html.escape(t.upper())}</h4><ul>'
                    + "".join(f"<li>{html.escape(x)}</li>" for x in bullets) + "</ul>"
                    for t, bullets in simple_report_sections(data))
                st.markdown(f'<div class="report-preview">{meta}{body}</div>', unsafe_allow_html=True)
            elif data["summary"]:
                items, src = interpretation_items(data, data["summary"], data.get("summary_source"))
                body = '<h4>REPORT TEXT</h4>' + _narrative_html("detailed")   # task 7: no "Source:" line
                st.markdown(f'<div class="report-preview">{meta}{body}'
                            f'<h4>ALSO IN THE PDF</h4><p>Report status, the provisional AI-assisted impression, the '
                            f'summary table with reliability labels, the confirmation and work-up checklist, '
                            f'management considerations for the MDT, follow-up, the top-attention patches with '
                            f'Grad-CAM (areas the model relied on, not tumour boundaries), the pathologist review '
                            f'checklist, input contributions, test-set performance and the sign-off block.</p></div>',
                            unsafe_allow_html=True)
                render_subtype_reference(display_sub)
            else:
                st.markdown('<div class="custom-info"><strong>No AI summary yet</strong><br>Click '
                            '<b>Generate AI summary</b> to create the detailed explanation. The simple '
                            'report is available without it.</div>', unsafe_allow_html=True)
        else:
            st.markdown(
                '<div class="custom-info"><strong>No Analysis Found</strong>'
                '<br>Please process a slide in Slide Diagnosis first.</div>',
                unsafe_allow_html=True
            )
