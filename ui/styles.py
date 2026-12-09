import streamlit as st
import os
from ui.components import get_base64

# ── Styles ─────────────────────────────────────────────────────────────────────
# Palette: background #FFF8FB -> #FCEEF4, cards white / #F3DCE6 border, text #2B2233,
# headings UM navy #5B2A4A, accent #C2185B. Muted text #6B5566 (7:1 on white).
_BASE_CSS = """
/* Design tokens (pink theme). --grad-from-text is a slightly deeper start colour used wherever white
   text sits on the gradient: white on #E0457B is 3.9:1 (fails AA for small text), on #C8306A 5.2:1. */
:root{--primary:#C2185B;--grad-from:#E0457B;--grad-to:#A31D5A;--grad-from-text:#C8306A;--heading:#5B2A4A;
  --bg-from:#FFF0F5;--bg-to:#FFF8FB;--card:#FFFFFF;--accent:#1FA39A;--success:#2E9E6B;--warning:#E8A23A;
  --error:#C62828;--text:#2B2233;--muted:#6B5566;--border:#F3DCE6;--tint:#FCE8F0;
  --shadow:0 4px 16px rgba(163,29,90,.08);--grad:linear-gradient(135deg,var(--grad-from),var(--grad-to));
  --grad-text:linear-gradient(135deg,var(--grad-from-text),var(--grad-to))}
[data-testid="stElementContainer"]:has(style){display:none!important}  /* no gap for the CSS block */
[data-testid="InputInstructions"]{display:none!important}
header[data-testid="stHeader"]{background:transparent!important}
.stAppDeployButton,[data-testid="stAppDeployButton"]{display:none!important}
:is(h1,h2,h3,h4,h5):not(.hero-title){color:var(--heading)!important}   /* login title colour comes from login_title*.css */
label,[data-testid="stWidgetLabel"] p{color:#4A3645!important}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] *,.stCaption,.stCaption *{color:#6B5566!important;opacity:1!important}
[data-testid="stAlert"]{border-radius:12px}
[data-baseweb="input"],[data-baseweb="select"]>div,[data-baseweb="textarea"]{border-color:#EBC6D6!important;background:#FFFFFF!important}
[data-testid="stExpander"] details{background:#FFFFFF;border:1px solid #F3DCE6!important;border-radius:14px}
/* Glass buttons */
[data-testid="stMain"] .stButton>button,[data-testid="stMain"] .stDownloadButton>button,
[data-testid="stMain"] .stFormSubmitButton>button{border-radius:12px!important;font-weight:600!important;min-height:2.65rem;
  backdrop-filter:blur(8px);-webkit-backdrop-filter:blur(8px);transition:transform .15s ease,box-shadow .15s ease,background .15s ease}
[data-testid="stMain"] button[kind="primary"],[data-testid="stMain"] button[kind="primaryFormSubmit"]{
  background:var(--grad-text)!important;border:1px solid rgba(255,255,255,.35)!important;
  box-shadow:0 6px 18px rgba(163,29,90,.25)}
[data-testid="stMain"] button[kind="primary"] *,[data-testid="stMain"] button[kind="primaryFormSubmit"] *{color:#FFFFFF!important}
[data-testid="stMain"] button[kind="secondary"],[data-testid="stMain"] button[kind="secondaryFormSubmit"]{
  background:rgba(255,255,255,.72)!important;border:1px solid #EBC6D6!important;box-shadow:0 2px 8px rgba(163,29,90,.08)}
[data-testid="stMain"] button[kind="secondary"] *,[data-testid="stMain"] button[kind="secondaryFormSubmit"] *{color:var(--heading)!important}
[data-testid="stMain"] .stButton>button:hover,[data-testid="stMain"] .stDownloadButton>button:hover,
[data-testid="stMain"] .stFormSubmitButton>button:hover{transform:translateY(-1px);box-shadow:0 10px 24px rgba(163,29,90,.22)}
[data-testid="stMain"] button:disabled{opacity:.55;transform:none!important}
[data-testid="stMain"] button:focus-visible,[data-testid="stSidebar"] button:focus-visible{outline:3px solid rgba(194,24,91,.6)!important;outline-offset:2px}
"""

_MAIN_CSS = """
.stApp{background:linear-gradient(180deg,#FFF0F5 0%,#FFF8FB 100%) fixed!important}
.block-container{padding-top:2rem!important;max-width:1320px}
""" + '    /* Sidebar */\n    /* Sidebar: light frosted glass */\n    [data-testid="stSidebar"]{background:linear-gradient(180deg,rgba(253,234,242,.95) 0%,rgba(248,214,229,.94) 100%)!important;backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);border-right:1px solid rgba(163,29,90,.18)!important;box-shadow:2px 0 18px rgba(163,29,90,.08);min-width:270px!important;max-width:270px!important}\n    [data-testid="stSidebar"] > div{background:transparent!important}\n    [data-testid="stSidebar"] *{color:var(--text)}\n    [data-testid="stSidebar"] [data-testid="stVerticalBlock"]{gap:.3rem!important}\n    [data-testid="stSidebarHeader"]{height:1.25rem!important;min-height:0!important;padding:0!important}\n    [data-testid="stSidebarUserContent"]{padding-top:0!important}\n    [data-testid="stSidebarCollapseButton"] *{color:var(--heading)!important}\n    .logo-sidebar{display:flex;justify-content:center;padding:0;margin:0 0 20px}\n    .logo-sidebar img{mix-blend-mode:multiply}\n    [data-testid="stSidebar"] hr{margin:14px 0!important;border-color:rgba(163,29,90,.12)!important}\n    .side-section{color:#6B3F5A!important;font-size:.68rem;font-weight:700;letter-spacing:1.6px;text-transform:uppercase;margin:18px 4px 10px}\n    .user-card{display:flex;align-items:center;gap:12px;padding:12px;border-radius:14px;background:rgba(255,255,255,.6);border:1px solid rgba(255,255,255,.8);box-shadow:0 4px 16px rgba(163,29,90,.10);backdrop-filter:blur(8px)}\n    .user-avatar{width:42px;height:42px;border-radius:12px;background:linear-gradient(135deg,var(--heading),#C8306A);display:flex;align-items:center;justify-content:center;font-size:1.1rem;font-weight:700;color:#fff!important;flex-shrink:0}\n    .user-name{color:var(--heading)!important;font-weight:700;font-size:.92rem;line-height:1.2}\n    .user-role{color:#6B3F5A!important;font-size:.74rem;margin-top:2px}\n    [data-testid="stSidebar"] .stButton>button{justify-content:flex-start!important;text-align:left!important;padding:.55rem .9rem!important;border-radius:12px!important;font-weight:500!important;min-height:2.6rem;transition:background .15s,box-shadow .15s}\n    [data-testid="stSidebar"] .stButton>button>div{justify-content:flex-start!important}\n    [data-testid="stSidebar"] .stButton>button[kind="secondary"],\n    [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]{background:rgba(255,255,255,.35)!important;border:1px solid rgba(255,255,255,.55)!important}\n    [data-testid="stSidebar"] .stButton>button[kind="secondary"] *,\n    [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] *{color:var(--heading)!important}\n    [data-testid="stSidebar"] .stButton>button[kind="secondary"]:hover,\n    [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover{background:rgba(255,255,255,.8)!important;box-shadow:0 2px 10px rgba(163,29,90,.10)}\n    [data-testid="stSidebar"] .stButton>button[kind="secondary"]:hover *{color:var(--heading)!important}\n    [data-testid="stSidebar"] .stButton>button[kind="primary"],\n    [data-testid="stSidebar"] [data-testid="stBaseButton-primary"]{background:linear-gradient(90deg,var(--heading),#C8306A)!important;border:1px solid var(--heading)!important;box-shadow:0 4px 14px rgba(163,29,90,.30)}\n    [data-testid="stSidebar"] .stButton>button[kind="primary"] *,\n    [data-testid="stSidebar"] [data-testid="stBaseButton-primary"] *{color:#FFFFFF!important;font-weight:600!important}\n    [data-testid="stSidebar"] .stButton>button:focus:not(:active){box-shadow:none!important}\n    .status-pill{display:flex;align-items:center;gap:8px;padding:9px 12px;border-radius:12px;font-size:.78rem;line-height:1.35;margin-bottom:10px}\n    .status-ok{background:rgba(34,197,94,.12);border:1px solid rgba(22,163,74,.30)}\n    .status-ok, .status-ok > div{color:#166534!important;font-weight:600}\n    .status-err{background:rgba(239,68,68,.10);border:1px solid rgba(220,38,38,.30)}\n    .status-err, .status-err > div{color:#991B1B!important;font-weight:600}\n    .status-dot{width:8px;height:8px;border-radius:50%;flex-shrink:0}\n    .status-ok .status-dot{background:#16A34A;box-shadow:0 0 6px rgba(22,163,74,.6)}\n    .status-err .status-dot{background:#DC2626}\n    .status-sub{color:#6B3F5A!important;font-size:.7rem;font-weight:400}\n\n' + """
/* Page header */
.page-header{color:var(--heading);font-size:1.7rem;font-weight:700;letter-spacing:-.3px;margin:0 0 4px}
.page-header::after{content:"";display:block;width:48px;height:3px;border-radius:3px;margin-top:10px;background:linear-gradient(90deg,var(--heading),var(--primary))}
.page-sub{color:#6B5566;font-size:.94rem;margin:0 0 22px}
.section-title{color:var(--heading);font-size:1.04rem;font-weight:700;margin:6px 0 12px}
/* Cards */
.card,.metric-card,.panel,.custom-info{background:#FFFFFF;border:1px solid #F3DCE6;border-radius:16px;box-shadow:0 4px 16px rgba(163,29,90,.06)}
.card{padding:18px 20px;margin-bottom:14px;color:var(--text)}
.card h4{margin:0 0 10px;font-size:1rem}
.metric-card{padding:16px 18px;margin:6px 0}
.metric-label{color:#6B5566;font-size:.72rem;font-weight:700;text-transform:uppercase;letter-spacing:1.1px;margin-bottom:6px}
.metric-value{color:var(--heading);font-size:1.65rem;font-weight:700;line-height:1.2}
.metric-unit{color:var(--primary);font-size:1rem;font-weight:700}
.metric-hint{color:#6B5566;font-size:.75rem;margin-top:4px}
.panel{padding:8px 18px;margin-bottom:14px}
.recent-row{display:flex;justify-content:space-between;align-items:center;padding:10px 2px;border-bottom:1px solid #F6E9EF;font-size:.87rem;color:var(--text)}
.recent-row:last-child{border-bottom:none}
.recent-meta{color:#6B5566;font-size:.75rem}
.pill{padding:3px 10px;border-radius:999px;font-size:.72rem;font-weight:600;white-space:nowrap}
.custom-info{padding:30px 24px;color:#6B5566;text-align:center;font-size:.93rem;line-height:1.8;margin:16px 0}
.custom-info strong{color:var(--heading)}
.heatmap-legend{background:#FFF8FB;border:1px solid #F3DCE6;border-radius:12px;padding:10px 14px;font-size:.82rem;color:#4A3645;margin-top:10px;line-height:1.6}
.upload-note{font-size:.82rem;color:#6B5566;margin:-6px 0 6px}
[data-testid="stFileUploaderDropzone"]{background:#FFFFFF!important;border:1.5px dashed #E8B9CD!important;border-radius:16px!important}
[data-testid="stDataFrame"]{background:#FFFFFF;border:1px solid #F3DCE6;border-radius:14px;overflow:hidden}
.magnifier-container{overflow:hidden;border-radius:14px;border:1px solid #F3DCE6;cursor:crosshair;background:#FFFFFF}
.magnifier-container img{transition:transform .5s ease}
.magnifier-container img:hover{transform:scale(2.2)}
.case-fig{margin:0 0 6px}
.case-fig-cap{font-size:.8rem;color:#6B5566;text-align:center;margin-top:4px}
.img-missing{padding:18px 12px;border:1px dashed #E7C3D3;border-radius:12px;color:#6B5566;font-size:.85rem;text-align:center;background:#FFFFFF}
/* Notices */
.notice{border-radius:12px;padding:11px 15px;font-size:.88rem;margin:4px 0 14px;display:flex;gap:10px;align-items:center}
.notice-ok{background:#ECFDF3;border:1px solid #BBF7D0;color:#14532D}
.notice-warn{background:#FFFBEB;border:1px solid #FDE68A;color:#78350F}
/* Summary strip */
.summary-strip{display:grid;grid-template-columns:1.4fr 1fr;gap:12px;margin:0 0 16px}
.flags-warn{background:#FFFBEB;border:1px solid #FDE68A;border-left:4px solid #D97706;border-radius:10px;padding:8px 12px;margin:-6px 0 14px;color:#78350F;font-size:.8rem}
.flags-warn b{color:#92400E}
.flags-warn ul{margin:4px 0 0 18px;padding:0}
.flags-warn li{margin:2px 0}
.strip-item{background:#FFFFFF;border:1px solid #F3DCE6;border-radius:16px;padding:12px 16px;box-shadow:0 4px 16px rgba(163,29,90,.06)}
.strip-item .metric-value{font-size:1.25rem}
.strip-item.primary{background:linear-gradient(135deg,var(--heading),var(--primary));border:none}
.strip-item.primary .metric-label{color:#FCE4EE}
.strip-item.primary .metric-value{color:#FFFFFF}
/* Receptor cards */
.rc-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin-bottom:16px}
.rc-card{background:#FFFFFF;border:1px solid #F3DCE6;border-radius:16px;padding:14px 16px;box-shadow:0 4px 16px rgba(163,29,90,.06)}
.rc-head{display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;gap:8px}
.rc-name{color:var(--heading);font-weight:700;font-size:.95rem}
.rc-full{color:#6B5566;font-size:.72rem}
.chip{padding:3px 10px;border-radius:999px;font-size:.72rem;font-weight:700;white-space:nowrap}
.chip-pos{background:#DCFCE7;color:#166534;border:1px solid #BBF7D0}
.chip-neg{background:#F3E8EE;color:var(--heading);border:1px solid #E3C9D6}
.chip-ind{background:#FEF3C7;color:#92400E;border:1px solid #FDE68A}
.chip-low{background:#FFF7ED;color:#9A3412;border:1px solid #FED7AA;font-size:.66rem;padding:2px 8px}
.bar{height:8px;background:#F6E9EF;border-radius:999px;overflow:hidden}
.bar>span{display:block;height:100%;border-radius:999px}
.rc-prob{color:#4A3645;font-size:.78rem;margin-top:6px;display:flex;justify-content:space-between}
.rc-note{color:#92400E;font-size:.72rem;margin-top:6px}
/* Subtype bars */
.sbar-row{display:grid;grid-template-columns:128px 1fr 58px;align-items:center;gap:10px;padding:7px 0;font-size:.86rem;color:#4A3645}
.sbar-row .bar{height:10px}
.sbar-row.pred{color:var(--heading);font-weight:700}
.sbar-val{text-align:right}
/* Please review */
.review-card{background:#FFFBEB;border:1px solid #FDE68A;border-left:5px solid #D97706;border-radius:12px;padding:12px 16px;margin-bottom:14px;color:#78350F;font-size:.86rem}
.review-card b{color:#92400E}
.review-card ul{margin:6px 0 0 18px;padding:0}
.review-card li{margin:3px 0}
/* Home */
.welcome-banner{position:relative;overflow:hidden;border-radius:18px;border:1px solid #F3DCE6;background:#FFFFFF;margin-bottom:18px;box-shadow:0 4px 16px rgba(163,29,90,.06)}
.welcome-banner img{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;opacity:.2}
.welcome-banner .wb-fade{position:absolute;inset:0;background:linear-gradient(90deg,#FFFFFF 30%,rgba(255,255,255,.55) 70%,rgba(255,255,255,.2))}
.welcome-banner .wb-text{position:relative;padding:26px 30px}
.wb-title{color:var(--heading);font-size:1.6rem;font-weight:700;letter-spacing:-.3px}
.wb-sub{color:#4A3645;font-size:.95rem;margin-top:6px}
.step-card{background:#FFFFFF;border:1px solid #F3DCE6;border-radius:16px;padding:16px 18px;box-shadow:0 4px 16px rgba(163,29,90,.06);min-height:128px}
.step-top{display:flex;align-items:center;gap:10px;margin-bottom:8px}
.step-num{width:26px;height:26px;border-radius:50%;background:var(--heading);color:#FFFFFF;font-size:.8rem;font-weight:700;display:flex;align-items:center;justify-content:center}
.step-icon{color:var(--primary);display:flex}
.step-title{color:var(--heading);font-weight:700;font-size:.98rem}
.step-text{color:#6B5566;font-size:.84rem;line-height:1.5}
/* Report style cards (radio styled as cards) */
.st-key-report_style [role="radiogroup"]{display:grid!important;grid-template-columns:1fr 1fr;gap:14px;width:100%}
.st-key-report_style [role="radiogroup"]>label{position:relative;background:#FFFFFF;border:1.5px solid #F3DCE6;border-radius:16px;
  padding:18px 52px 18px 20px!important;margin:0!important;box-shadow:0 4px 16px rgba(163,29,90,.06);cursor:pointer;min-height:92px;width:100%;
  transition:border-color .15s,background .15s}
.st-key-report_style [role="radiogroup"]>label:hover{border-color:#DE9DB9}
.st-key-report_style [role="radiogroup"]>label>div:first-child{display:none!important}
.st-key-report_style [role="radiogroup"]>label:has(input:checked){border:2px solid var(--heading);background:#FCE8F0}
.st-key-report_style [role="radiogroup"]>label:has(input:checked)::after{content:"";position:absolute;top:16px;right:16px;width:24px;height:24px;border-radius:50%;background:var(--heading)}
.st-key-report_style [role="radiogroup"]>label:has(input:checked)::before{content:"";position:absolute;top:21px;right:25px;width:6px;height:11px;border:solid #FFFFFF;border-width:0 2.5px 2.5px 0;transform:rotate(45deg);z-index:1}
.st-key-report_style [role="radiogroup"]>label p{color:var(--heading)!important;font-weight:700;font-size:1.02rem}
.st-key-report_style [role="radiogroup"]>label [data-testid="stCaptionContainer"] p{color:#6B5566!important;font-weight:400;font-size:.84rem}
/* Report preview */
.report-preview{background:#FFFFFF;border:1px solid #F3DCE6;border-radius:16px;padding:24px 28px;box-shadow:0 4px 16px rgba(163,29,90,.06);color:var(--text);font-size:.92rem;line-height:1.65}
.report-preview h4{color:var(--heading);font-size:.95rem;margin:16px 0 6px;letter-spacing:.3px}
.report-preview h4:first-child{margin-top:0}
.report-preview ul{margin:0 0 0 18px;padding:0}
.report-preview li{margin:4px 0}
.report-preview .rp-meta{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:4px 18px;font-size:.86rem;color:#4A3645;margin-bottom:6px}
.report-preview .rp-meta b{color:var(--heading)}
.report-preview p{margin:0 0 8px}
/* About the Model */
.st-key-report_style [data-testid="stRadio"],.st-key-report_style [data-testid="stRadio"]>div{width:100%!important}
.upload-note,.upload-note *{font-size:.82rem!important;color:#6B5566!important}
/* Continue buttons (Slide Diagnosis -> XAI, XAI -> Medical Report): larger, bold call to action */
[class*="st-key-cta_"] button{min-height:3.4rem!important;border-radius:14px!important}
[class*="st-key-cta_"] button,[class*="st-key-cta_"] button *{font-size:1.08rem!important;font-weight:700!important}
[class*="st-key-cta_"]{margin:2px 0 6px}
.about-chips{display:flex;flex-wrap:wrap;gap:8px;margin:0 0 18px}
.about-chip{background:#FFFFFF;border:1px solid #F3DCE6;border-radius:999px;padding:6px 14px;font-size:.82rem;color:#4A3645;box-shadow:0 2px 8px rgba(163,29,90,.05)}
.about-chip b{color:var(--heading)}
.about-chip.active{background:var(--heading);border-color:var(--heading);color:#FFFFFF}
.about-chip.active b{color:#FFFFFF}
.pipeline{display:grid;grid-template-columns:repeat(8,minmax(0,1fr));gap:16px;margin-bottom:6px}
.pipe-step{position:relative;background:#FFFFFF;border:1px solid #F3DCE6;border-radius:14px;padding:11px 10px 12px;box-shadow:0 4px 16px rgba(163,29,90,.06)}
.pipe-step:not(:last-child)::after{content:"";position:absolute;right:-12px;top:50%;width:7px;height:7px;border-top:2px solid var(--primary);border-right:2px solid var(--primary);transform:translateY(-50%) rotate(45deg)}
.pipe-num{width:22px;height:22px;border-radius:50%;background:#FCE8F0;color:var(--heading);font-size:.72rem;font-weight:700;display:flex;align-items:center;justify-content:center;margin-bottom:6px}
.pipe-title{color:var(--heading);font-weight:700;font-size:.84rem;line-height:1.25}
.pipe-text{color:#6B5566;font-size:.74rem;line-height:1.4;margin-top:5px}
.bag-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(76px,1fr));gap:8px}
.bag-cell{background:#FFFFFF;border-radius:10px;padding:3px;text-align:center;font-size:.66rem;color:#4A3645;line-height:1.5}
.bag-cell img{width:100%;display:block;border-radius:7px}
.bag-ph{aspect-ratio:1;border-radius:7px;background:repeating-linear-gradient(45deg,#FCEEF4,#FCEEF4 6px,#F3DCE6 6px,#F3DCE6 12px);display:flex;align-items:center;justify-content:center;color:#6B5566;font-size:.68rem;font-weight:600}
.about-table{width:100%;border-collapse:collapse;font-size:.86rem}
.about-table th{color:var(--heading);text-align:right;font-weight:700;border-bottom:2px solid #F3DCE6;padding:8px 10px}
.about-table th:first-child,.about-table td:first-child{text-align:left}
.about-table td{padding:8px 10px;border-bottom:1px solid #F6E9EF;color:var(--text);text-align:right}
.about-table .active-col{background:#FCE8F0}
.about-table tr:last-child td{border-bottom:none}
.card p{color:var(--text);margin:0 0 8px;font-size:.9rem;line-height:1.6}
.card ul{margin:4px 0 0 18px;padding:0;color:var(--text);font-size:.9rem;line-height:1.6}
.key-line{background:#FCE8F0;border-left:4px solid var(--heading);border-radius:10px;padding:10px 14px;color:var(--heading);font-size:.9rem;font-weight:600;margin:6px 0 16px}
.test-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
.test-num{color:var(--heading);font-size:1.35rem;font-weight:700;line-height:1.2}
@media (max-width:1300px){
  .pipeline{grid-template-columns:repeat(4,minmax(0,1fr))}
  .pipe-step:nth-child(4)::after{display:none}
}
@media (max-width:1100px){
  .test-grid{grid-template-columns:1fr}
}
@media (max-width:1100px){
  .summary-strip{grid-template-columns:repeat(2,minmax(0,1fr))}
  .rc-grid{grid-template-columns:1fr}
  .report-preview .rp-meta{grid-template-columns:1fr}
}
@media (max-width:800px){.st-key-report_style [role="radiogroup"]{grid-template-columns:1fr}}
/* Less white: 4px left accent on every white card (navy/blue palette) */
.card,.metric-card,.panel,.custom-info,.strip-item,.rc-card,.step-card,.pipe-step,.report-preview,
.welcome-banner,[data-testid="stExpander"] details{border-left:4px solid var(--primary)!important}
.card,.panel,.report-preview,.welcome-banner{border-left-color:var(--heading)!important}
.strip-item.primary{border-left:4px solid #F4A9C6!important}
.st-key-report_style [role="radiogroup"]>label{border-left:4px solid var(--primary)!important}
.st-key-report_style [role="radiogroup"]>label:has(input:checked){border-left:4px solid var(--heading)!important}
.page-header,.section-title,.wb-title,.rc-name,.step-title,.pipe-title{color:var(--heading)!important}
/* Home workflow cards: blue, teal, indigo */
[data-testid="stColumn"]:nth-child(1) .step-card{border-left-color:var(--primary)!important}
[data-testid="stColumn"]:nth-child(1) .step-card .step-num{background:var(--primary)}
[data-testid="stColumn"]:nth-child(1) .step-card .step-icon{color:var(--primary)}
[data-testid="stColumn"]:nth-child(2) .step-card{border-left-color:#167F78!important}
[data-testid="stColumn"]:nth-child(2) .step-card .step-num{background:#167F78}
[data-testid="stColumn"]:nth-child(2) .step-card .step-icon{color:#167F78}
[data-testid="stColumn"]:nth-child(3) .step-card{border-left-color:#A31D5A!important}
[data-testid="stColumn"]:nth-child(3) .step-card .step-num{background:#A31D5A}
[data-testid="stColumn"]:nth-child(3) .step-card .step-icon{color:#A31D5A}
/* Deeper sidebar: darker muted text keeps AA contrast on the blue tint */
.side-section,.user-role{color:#6B3F5A!important}
.status-sub{color:#6B3F5A!important}
/* About the Model: tabs and AUC table header (no broken words) */
.about-table-wrap .about-table th{white-space:nowrap}   /* AUC table only; other headers may wrap */
.about-table .th-sub{font-weight:500;font-size:.72rem;color:#6B5566}
.about-table-wrap{overflow-x:auto}
.stTabs [data-baseweb="tab-list"]{gap:22px}
.stTabs [data-baseweb="tab"] p{font-weight:600;color:#4A3645}
.stTabs [aria-selected="true"] p{color:var(--primary)!important}
.stTabs [data-baseweb="tab-highlight"]{background:var(--primary)!important}
a,a:visited{color:var(--primary)}
/* ── Polish layer (design system) ── */
.page-banner{background:var(--grad-text);border-radius:18px;padding:22px 26px 20px;margin:0 0 20px;
  box-shadow:0 10px 28px rgba(163,29,90,.22);border-left:none!important}
.page-banner .page-header{color:#FFFFFF!important;margin:0}
.page-banner .page-header::after{background:rgba(255,255,255,.85)}
.page-banner .page-sub{color:#FFFFFF;margin:10px 0 0}
.section-title{display:flex;align-items:center;gap:10px}
.section-title::before{content:"";flex:0 0 4px;height:20px;border-radius:4px;background:var(--grad)}
.sec-ico{display:inline-flex;width:30px;height:30px;border-radius:9px;align-items:center;justify-content:center;
  background:var(--tint);color:var(--primary);flex-shrink:0}
.card,.metric-card,.panel,.custom-info,.strip-item,.rc-card,.step-card,.pipe-step,.report-preview{box-shadow:var(--shadow)}
/* Inputs: blue -> primary focus glow; number inputs typed, no +/- steppers */
[data-baseweb="input"]:focus-within,[data-baseweb="select"]>div:focus-within,[data-baseweb="textarea"]:focus-within{
  border-color:var(--primary)!important;box-shadow:0 0 0 3px rgba(194,24,91,.18)!important}
[data-testid="stNumberInputStepUp"],[data-testid="stNumberInputStepDown"]{display:none!important}
[data-testid="stNumberInput"] input::-webkit-outer-spin-button,[data-testid="stNumberInput"] input::-webkit-inner-spin-button{-webkit-appearance:none;margin:0}
[data-testid="stNumberInput"] input{-moz-appearance:textfield}
.field-hint{color:var(--muted);font-size:.76rem;margin:-10px 0 12px 2px}
/* Out-of-range typed value: red border + icon + text label (the field has min/max, so :out-of-range applies) */
[data-testid="stNumberInput"]:has(input:out-of-range) [data-baseweb="input"]{border-color:var(--error)!important;box-shadow:0 0 0 3px rgba(198,40,40,.15)!important}
[data-testid="stNumberInput"]:has(input:out-of-range)::after{content:"Out of range: enter a value within the range shown below.";display:block;
  color:#B71C1C;font-size:.78rem;font-weight:600;margin-top:6px;padding-left:22px;background-repeat:no-repeat;background-size:16px 16px;background-position:left center;
  background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23B71C1C' stroke-width='2.2' stroke-linecap='round'%3E%3Ccircle cx='12' cy='12' r='9'/%3E%3Cpath d='M12 7v6M12 16.5v.5'/%3E%3C/svg%3E")}
.field-err{color:var(--error);font-size:.78rem;font-weight:600;margin:-6px 0 12px 2px;display:flex;gap:6px;align-items:center}
/* Keyboard focus ring everywhere */
:is(button,a,[role=tab],input,select,textarea,summary):focus-visible{outline:3px solid rgba(194,24,91,.55)!important;outline-offset:2px}
/* Alerts carry an icon and a text label, not colour alone (red and pink are close) */
[data-testid="stAlertContentError"]::before,[data-testid="stAlertContentWarning"]::before{
  display:inline-flex;align-items:center;gap:6px;font-weight:700;margin-right:6px;padding-left:22px;
  background-repeat:no-repeat;background-position:left center;background-size:18px 18px}
[data-testid="stAlertContentError"]::before{content:"Error:";color:#B71C1C;
  background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23B71C1C' stroke-width='2.2' stroke-linecap='round'%3E%3Ccircle cx='12' cy='12' r='9'/%3E%3Cpath d='M12 7v6M12 16.5v.5'/%3E%3C/svg%3E")}
[data-testid="stAlertContentWarning"]::before{content:"Warning:";color:#8A5300;
  background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%238A5300' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M12 3 2 20h20z'/%3E%3Cpath d='M12 10v4M12 17v.5'/%3E%3C/svg%3E")}
[data-testid="stAlertContentError"]>div,[data-testid="stAlertContentWarning"]>div{display:inline}
.warn-ico{display:inline-flex;vertical-align:-3px;margin-right:6px;color:#B45309}
/* Workflow progress: 1 Clinical data > 2 Upload slide > 3 Results */
.flow{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin:0 0 18px}
.flow-step{display:flex;align-items:center;gap:9px;padding:8px 16px 8px 8px;border-radius:999px;background:#FFFFFF;
  border:1px solid var(--border);color:var(--muted);font-weight:600;font-size:.88rem;box-shadow:var(--shadow)}
.flow-num{width:28px;height:28px;border-radius:50%;display:flex;align-items:center;justify-content:center;
  background:var(--tint);color:var(--heading);font-weight:800;font-size:.85rem}
.flow-step.now{background:var(--grad-text);color:#FFFFFF;border-color:transparent}
.flow-step.now .flow-num{background:#FFFFFF;color:var(--grad-to)}
.flow-step.done{color:var(--heading);border-color:#BFE6E1}
.flow-step.done .flow-num{background:#167F78;color:#FFFFFF}
.flow-sep{color:#C98AA6;font-weight:700}
/* Form section cards (Patient Data) */
.st-key-pd_patient,.st-key-pd_tumour,.st-key-pd_context{background:#FFFFFF;border:1px solid var(--border);
  border-radius:16px;padding:16px 18px 6px;box-shadow:var(--shadow);border-top:4px solid var(--primary)}
.st-key-pd_tumour{border-top-color:var(--grad-to)}
.st-key-pd_context{border-top-color:#167F78}
.fs-head{display:flex;align-items:center;gap:10px;color:var(--heading);font-weight:700;font-size:1.02rem;margin:0 0 10px}
.fs-sub{color:var(--muted);font-weight:500;font-size:.78rem}
.next-ready{display:flex;align-items:center;gap:10px;background:#E8F6F4;border:1px solid #BFE6E1;border-left:4px solid #167F78;
  border-radius:12px;padding:10px 14px;color:#0F5D57;font-weight:600;font-size:.9rem;margin:12px 0 4px}
/* About: stepper */
.stepper{display:grid;grid-template-columns:repeat(8,minmax(0,1fr));gap:22px;margin:8px 0 10px;align-items:stretch}
.stp{position:relative;background:#FFFFFF;border:1px solid var(--border);border-radius:16px;padding:16px 10px 14px;
  text-align:center;box-shadow:var(--shadow);display:flex;flex-direction:column;align-items:center;gap:8px}
.stp:not(:last-child)::after{content:"";position:absolute;right:-17px;top:38px;width:0;height:0;
  border-top:7px solid transparent;border-bottom:7px solid transparent;border-left:10px solid var(--primary)}
.stp-num{width:46px;height:46px;border-radius:50%;background:var(--grad-text);color:#FFFFFF;font-weight:800;font-size:1.15rem;
  display:flex;align-items:center;justify-content:center;box-shadow:0 6px 14px rgba(163,29,90,.28)}
.stp-ico{color:var(--primary);display:flex}
.stp-title{color:var(--heading);font-weight:700;font-size:.84rem;line-height:1.25}
.stp-text{color:var(--muted);font-size:.74rem;line-height:1.35}
abbr.term{text-decoration:underline dotted;text-underline-offset:3px;cursor:help}
.bag-diagram{background:#FFFFFF;border:1px solid var(--border);border-radius:16px;padding:12px 14px;box-shadow:var(--shadow)}
.bag-diagram svg{width:100%;height:auto;display:block}
/* About: metric tiles */
.tiles{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px;margin:4px 0 16px}
.tile{background:#FFFFFF;border:1px solid var(--border);border-radius:16px;padding:16px 14px;text-align:center;box-shadow:var(--shadow)}
.tile-name{color:var(--heading);font-weight:800;font-size:1rem;margin-bottom:4px}
.tile-ci{color:var(--muted);font-size:.76rem;margin-top:2px}
.tile svg{display:block;margin:0 auto}
.rel{display:inline-block;margin-top:8px;padding:3px 10px;border-radius:999px;font-size:.72rem;font-weight:700}
.rel-higher{background:#DCF3EA;color:#14593C;border:1px solid #A7DCC5}
.rel-moderate{background:#FDF0D9;color:#7A4A00;border:1px solid #F1CE8E}
.rel-low{background:#FDE7E7;color:#9B1C1C;border:1px solid #F5B7B7}
.care-chip{display:inline-flex;align-items:center;gap:8px;background:#FDF0D9;border:1px solid #F1CE8E;color:#6B4100;
  border-radius:999px;padding:6px 14px;font-size:.84rem;margin:0 0 14px}
.care-chip b{color:#6B4100}
/* About: heatmaps */
.cmap{height:14px;border-radius:999px;border:1px solid var(--border)}
.cmap-lbl{display:flex;justify-content:space-between;color:var(--muted);font-size:.78rem;margin-top:4px}
.panels{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}
.pnl{background:#FFFFFF;border:1px solid var(--border);border-radius:16px;padding:10px;box-shadow:var(--shadow)}
.pnl-img{position:relative}
.pnl-img img{width:100%;display:block;border-radius:10px}
.pnl-badge{position:absolute;top:8px;left:8px;width:30px;height:30px;border-radius:50%;background:var(--grad-text);color:#FFF;
  font-weight:800;display:flex;align-items:center;justify-content:center;box-shadow:0 2px 8px rgba(0,0,0,.25)}
.pnl-cap{color:var(--text);font-size:.84rem;margin:8px 2px 2px}
.pnl-cap b{color:var(--heading)}
.howrow{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;margin:6px 0 14px}
.how{background:#FFFFFF;border:1px solid var(--border);border-radius:16px;padding:14px 16px;box-shadow:var(--shadow);
  display:flex;gap:12px;align-items:flex-start;color:var(--text);font-size:.9rem}
.how-num{flex:0 0 30px;height:30px;border-radius:50%;background:var(--grad-text);color:#FFF;font-weight:800;display:flex;align-items:center;justify-content:center}
.dodont{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:6px 0 14px}
.dd{border-radius:16px;padding:14px 18px;box-shadow:var(--shadow);font-size:.9rem}
.dd h5{display:flex;align-items:center;gap:8px;margin:0 0 8px;font-size:1rem}
.dd ul{margin:0 0 0 18px;padding:0;line-height:1.6}
.dd-do{background:#EEF9F4;border:1px solid #A7DCC5;color:#14432F}
.dd-do h5{color:#14593C!important}
.dd-dont{background:#FDEDED;border:1px solid #F5B7B7;color:#5E1414}
.dd-dont h5{color:#9B1C1C!important}
/* Narrow windows: stack columns and grids under 900px */
@media (max-width:1300px){
  .stepper{grid-template-columns:repeat(4,minmax(0,1fr))}
  .stp:nth-child(4)::after{display:none}
}
@media (max-width:900px){
  [data-testid="stMain"] [data-testid="stHorizontalBlock"]{flex-wrap:wrap!important}
  [data-testid="stMain"] [data-testid="stHorizontalBlock"]>[data-testid="stColumn"]{width:100%!important;flex:1 1 100%!important;min-width:100%!important}
  .tiles{grid-template-columns:repeat(2,minmax(0,1fr))}
  .panels,.howrow,.dodont,.test-grid{grid-template-columns:1fr}
  .stepper{grid-template-columns:repeat(2,minmax(0,1fr))}
  .stp::after{display:none!important}
  .page-banner{padding:18px 18px 16px}
}
"""

_LOGIN_CSS = """
header,[data-testid="stHeader"]{display:none!important}
[data-testid="stAppViewContainer"],[data-testid="stMain"]{background:transparent!important}
[data-testid="stMain"],[data-testid="stAppViewContainer"]>section{padding-top:0!important}
[data-testid="stMain"] .block-container{padding:7vh 18px 40px!important;max-width:100%!important}
/* Login title/subtitle styles live only in login_title.css + login_title_v2.css (no rules here) */
.logo-login{display:flex;justify-content:center;margin:0 0 18px}
.logo-login img{mix-blend-mode:multiply}
.st-key-login_card{max-width:440px;width:100%;margin:0 auto;background:rgba(255,255,255,.90);border:1px solid rgba(255,255,255,.7);
  border-radius:18px;padding:26px 24px 20px;box-shadow:0 18px 48px rgba(60,12,36,.35);
  backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px)}
.login-card-title{color:var(--heading);font-size:1.2rem;font-weight:700;margin:0 0 2px}
.login-card-sub{color:#6B5566;font-size:.84rem;margin-bottom:8px}
@media (max-width:640px){
  [data-testid="stMain"] .block-container{padding:28px 16px 30px!important}
  .st-key-login_card{padding:20px 18px 16px}
}
"""

def inject_theme_css(context="main"):
    """All app CSS lives here. context: 'main' (portal) or 'login'."""
    if context == "login":
        # Full-viewport fixed photo with a ~45% dark-blue overlay
        css = _BASE_CSS + _LOGIN_CSS + (
            ".stApp{background:linear-gradient(rgba(91,42,74,.45),rgba(91,42,74,.45)),"
            f"url(data:image/jpeg;base64,{get_base64(LOGIN_IMAGE)}) center/cover no-repeat fixed!important}}")
    else:
        css = _BASE_CSS + _MAIN_CSS
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

LOGIN_IMAGE = "login_bg_new.jpg" if os.path.exists("login_bg_new.jpg") else "login_bg.jpg"

# Login header style: font import first (an @import must open its <style> block), then login_title.css
_LOGIN_TITLE_FONT = "@import url('https://fonts.googleapis.com/css2?family=Sora:wght@500;800&display=swap');\n"
LOGIN_TITLE_CSS = _LOGIN_TITLE_FONT
for _f in ("login_title.css", "login_title_v2.css"):    # v2 last, so its title rules win
    try:
        LOGIN_TITLE_CSS += "\n" + open(_f, encoding="utf-8").read()
    except OSError:
        pass
