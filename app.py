import streamlit as st
import os
from PIL import Image
from dotenv import load_dotenv
import time   # re-exported: the QA tests patch time.sleep through app
# Imported where they are used, to keep start-up fast:
# pandas (tables and charts), timm (ViT model), google.genai (AI summary), fpdf (PDF reports), cv2 (slide processing and
# heatmaps), plotly and altair (charts).

load_dotenv(override=True)   # Streamlit reuses the process, so re-read .env on every rerun

st.set_page_config(
    page_title="Breast Cancer Classification Portal",
    layout="wide",
    initial_sidebar_state="expanded"
)
Image.MAX_IMAGE_PIXELS = None

from config import (
    ABOUT_ACTIVE_BACKBONE, BACKBONE_NAME, CLINICAL_FEATURES, CONTRIB_CAPTION, DB_PATH, FALLBACK_LLM_MODELS,
    GRADCAM_TOP_K, LLM_MODEL, MAX_PATCHES, N_CLIN_WORD, NUM_CLINICAL_FEATURES, SUBTYPE_COLOURS, SUBTYPE_TEXT,
    SUMMARY_PROMPT_VERSION, TEMPLATE_SOURCE
)
from db import (
    _csv_safe, admin_cases_df, admin_users_df, authenticate, create_account, get_cached_summary, get_history,
    get_report_pdf, init_db, init_db_once, next_patient_id, patient_id_exists, save_patient, save_prediction,
    SIGNUP_ROLES, update_summary
)
from ui.screens import change_password_screen, login_screen

# ── Run ──
# The login page is drawn first; the heavy modules (PyTorch model, slide processing, reports) are imported after it,
# so a new visitor sees the page while they load. Every name stays defined here, as before.
init_db_once(os.path.abspath(DB_PATH))
if "auth" not in st.session_state:
    st.session_state["auth"] = False
_portal = False
if not st.session_state["auth"]:
    login_screen()
elif (st.session_state.get("user") or {}).get("must_change_password"):
    change_password_screen()          # blocks every portal page until the password is changed
else:
    _portal = True

from model import _ANALYSIS_STARTED, _warm_up_model, load_clinical_stats, load_model, VIT_DIM, wait_for_warm_up
from preprocessing import build_clinical_tensor, extract_tissue_patches, load_slide
from inference import compute_input_contributions, extract_features, run_inference
from xai import build_explanations, vit_gradcam_patches
from llm import (
    _interpretation_prompt, AI_LABELS, AI_PATCH_DISCLAIMER, generate_ai_summary, INTERP_LABELS, marker_status,
    MDT_SENTENCE, NO_IMAGES_PATCH_TEXT, parse_interpretation, report_facts, subtype_tie_flag,
    template_interpretation, TEXT_ONLY_SOURCE_NOTE
)
from pdf_report import create_pdf_report
from ui.components import case_flags, create_simple_pdf_report
from ui.portal import main_portal

if _portal:
    main_portal()
