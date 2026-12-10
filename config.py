import os, json, logging
from datetime import datetime, timedelta, timezone

def get_setting(name, default=None):
    """Environment variable (from .env or the host) if it is set, exactly as os.getenv returns it;
    only if it is not set at all, the Streamlit secret of the same name (e.g. .streamlit/secrets.toml
    or a cloud host's secrets). Never raises: no secrets file -> `default`."""
    value = os.getenv(name)
    if value is not None:
        return value
    try:
        import streamlit as st
        value = st.secrets.get(name)
    except Exception:
        value = None
    return default if value is None else str(value)

def signup_enabled():
    """SIGNUP_ENABLED setting (environment, then st.secrets). Default true: registration stays open unless the
    value is explicitly false / 0 / no / off. Read on every call, so a change applies on the next rerun."""
    return str(get_setting("SIGNUP_ENABLED", "true")).strip().lower() not in ("false", "0", "no", "off")

# ── Constants ──────────────────────────────────────────────────────────────────
# Must match the training notebook exactly: 4 clinical features (Ki-67 is not used)
# (old app.py had 7 features including HER2_expression and luminal_b_signal — those
#  were from a leaked-label model and caused a shape mismatch on model load)
CLINICAL_FEATURES     = ["age", "tumour_size", "hist_grade", "lymph_nodes"]
NUM_CLINICAL_FEATURES = 4
CLINICAL_EMBED_DIM    = 64
SUBTYPE_LABELS        = {0: "Luminal A", 1: "Luminal B", 2: "HER2(+)", 3: "Triple Negative"}
# Subtype implied by ER+/PR+ with HER2-: Luminal A vs B needs Ki-67, which this system does not use
LUMINAL_UNDETERMINED  = "Luminal (A/B undetermined)"
SUBTYPE_COLOURS       = {"Luminal A": "#60A5FA", "Luminal B": "#A78BFA",
                         "HER2(+)": "#FBBF24", "Triple Negative": "#F472B6"}   # UI only (fills)
SUBTYPE_TEXT          = {"Luminal A": "#1D4ED8", "Luminal B": "#6D28D9",
                         "HER2(+)": "#92400E", "Triple Negative": "#BE185D"}   # text on white
DB_PATH               = "hospital.db"
# Logo shown in the app UI (transparent background); the PDF keeps UM_Logo.png
UI_LOGO               = "logo_transparent.png" if os.path.exists("logo_transparent.png") else "UM_Logo.png"
VIT_CKPT_PATH         = os.getenv("VIT_CKPT_PATH", "best_mil_vit_model.pth")

# The deployed model: ViT-S/16 attention-MIL (the only backbone the app loads)
BACKBONE_NAME         = "ViT-S/16 attention-MIL"
GRADCAM_LAYER         = "the last ViT block (norm1)"

# Training patches were 256x256 tiles (filenames {pid}_{n}_{x}_{y}, coords step 256)
# resized to 224 by patch_transforms — extract the same way at inference.
PATCH_SIZE            = 256
# Training bag size of the ViT model (max 40); also bounds CPU time/memory
MAX_PATCHES           = 40
# Tissue test per tile: keep it if >= TILE_TISSUE_FRAC of its pixels have HSV saturation
# > TILE_SAT_THRESHOLD (drops pale/empty glass that the white test misses). If fewer than
# TILE_MIN_TILES pass, the fraction is relaxed and the case is flagged as low tissue content.
TILE_SAT_THRESHOLD    = 30
TILE_TISSUE_FRAC      = 0.5
TILE_TISSUE_FRAC_RELAXED = 0.3
TILE_MIN_TILES        = 20
TILE_REFUSE_BELOW     = 5     # fewer tissue tiles than this: no prediction at all
LOW_TISSUE_WARNING    = "Low tissue content - results may be unreliable."
# Optional quality flag (report-fixes): tissue coverage below this share of the image (%) is flagged in "Flags to review"
LOW_COVERAGE_PCT      = 2.0   # whole slides sit at 2.5-9.2%; only blank or near-empty images trigger it
TOO_LITTLE_TISSUE_MSG = "Too little tissue found in this image to give a reliable result."
NO_TISSUE_MSG         = "No tissue detected — every tile is mostly background."
# Subtype is flagged as indeterminate if the top probability is below this (%)...
SUBTYPE_TIE_MAX_PROB  = 40
# ...or the top two probabilities are within this many percentage points
SUBTYPE_TIE_MIN_GAP   = 10
ATTN_SHARE_TOP_K      = 5     # "Top-5 patches carry X% of total attention"
GRADCAM_TOP_K         = 6     # Grad-CAM is computed on the top-k attention patches
DISPLAY_MAX_W         = 2000
MAX_DECODE_PIXELS     = 1.5e9 # ~4.5 GB RGB; bigger JPEGs are decoded at reduced scale
MARKER_INDETERMINATE_BAND = 10   # ER/PR/HER2 probability within 50 +/- this is indeterminate

# Test-set performance and every other number on the About page / PDF reliability line come from
# results/about_numbers.json, written by results/make_about_numbers.py from saved predictions
# (TEST split only). No performance number is typed into this file.
ABOUT_NUMBERS_PATH    = os.path.join("results", "about_numbers.json")
ABOUT_ACTIVE_BACKBONE = "ViT-S/16"   # deployed model's key in about_numbers.json
ABOUT_TASKS           = ["ER", "PR", "HER2", "Subtype"]

def load_about_numbers():
    """Contents of results/about_numbers.json, or None if it is missing or unreadable."""
    try:
        with open(ABOUT_NUMBERS_PATH, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None

ABOUT_NUMBERS = load_about_numbers()

# K2: quality of the top-3 attention patches (software measures, passed to Gemini as facts).
# Calibrated on 5 real BCNB-format slides (196 tiles): normal tiles have mean grey 105-160, Laplacian
# variance 18-240 and tissue fraction 0.5-1.0 (the app keeps tiles with >= 0.5).
PATCH_DARK_BELOW       = 90     # mean grey level (0-255) below this = dark
PATCH_BLUR_BELOW       = 20.0   # variance of the Laplacian below this = blurred
PATCH_LOW_TISSUE_BELOW = 0.60   # tissue fraction (HSV saturation test) below this = low tissue
PATCH_QUALITY_FLAG     = ("Highest-attention patches are mostly low in tissue, dark or blurred ({n} of 3); "
                          "the explanation may reflect image artefacts.")

def active_metrics():
    """{task: {acc, f1_macro, auc, ...}} for the deployed backbone, or None if unavailable."""
    try:
        return ABOUT_NUMBERS["backbones"][ABOUT_ACTIVE_BACKBONE]["metrics"]
    except (TypeError, KeyError):
        return None

def _active_performance():
    m = active_metrics()
    if not m:
        return None
    return {"ER AUC": m["ER"]["auc"], "PR AUC": m["PR"]["auc"], "HER2 AUC": m["HER2"]["auc"],
            "subtype accuracy": round(100 * m["Subtype"]["acc"], 1), "subtype AUC": m["Subtype"]["auc"]}

ACTIVE_PERFORMANCE = _active_performance()   # None if results/about_numbers.json is missing

def her2_caution():
    """HER2 wording shared by the app and both PDFs; the AUC comes from about_numbers.json."""
    p = ACTIVE_PERFORMANCE
    if not p:
        return "HER2 is the weakest task; treat its prediction as low confidence."
    if p["HER2 AUC"] <= min(p["ER AUC"], p["PR AUC"]):
        return f"HER2 is the weakest task (AUC about {p['HER2 AUC']:.3f}); treat its prediction as low confidence."
    return f"HER2 AUC is about {p['HER2 AUC']:.3f}; treat its prediction as low confidence."

SUBTYPE_NOT_IMAGE_ONLY = ("Ki-67 is not used. Luminal A and Luminal B differ mainly by Ki-67, so they are the "
                          "pair most easily confused.")

# Fixed subtype reference text (written here, never by Gemini). Shown in the detailed PDF and on screen.
SUBTYPE_REFERENCE = {
    "Luminal A": {
        "definition":       "ER+ and/or PR+, HER2-, Ki-67 <= 20% (definition used in this study).",
        "general features": "Lower proliferation; the most common group in this dataset.",
    },
    "Luminal B": {
        "definition":       "ER+ and/or PR+, HER2-, Ki-67 > 20% (definition used in this study).",
        "general features": "Higher proliferation than Luminal A.",
    },
    "HER2(+)": {
        "definition":       "HER2-positive, regardless of ER/PR status.",
        "general features": "Defined by HER2 overexpression or gene amplification.",
    },
    "Triple Negative": {
        "definition":       "ER-, PR- and HER2-.",
        "general features": "Lacks all three receptors; often high grade with high Ki-67.",
    },
}
SUBTYPE_CONFIRM_LINE = "Confirmation requires ER, PR and HER2 by IHC (ISH if HER2 is 2+)."

# Input contributions (exact Shapley values over the 4 clinical inputs; image evidence held fixed)
CLINICAL_DISPLAY = {"age": "Age", "tumour_size": "Tumour size", "hist_grade": "Histological grade",
                    "lymph_nodes": "Lymph nodes"}
CONTRIB_TASKS    = ("subtype", "ER", "PR", "HER2")
# Number of clinical inputs in words, read from the config (never typed into text)
N_CLIN_WORD = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}.get(
    len(CLINICAL_FEATURES), str(len(CLINICAL_FEATURES)))
CONTRIB_CAPTION  = (f"Exact Shapley values for the {N_CLIN_WORD} clinical features (age, tumour size, grade, lymph "
                    "nodes), given the patient's own image, which is held fixed. Each value is the "
                    f"change in predicted-class probability compared with all {N_CLIN_WORD} at the training average. "
                    "Shows reliance, not causation.")

# Bump when the summary prompt changes: cached summaries from older versions are regenerated
SUMMARY_PROMPT_VERSION = 12  # v12 report-interp: one call per report style, on demand; "What this means" from computed signals; v11 K2: narrative, no repetition, patch measures, rule-made work-up lines; v10 ai-report: Gemini writes the report's narrative sections as JSON; v9 report-richer: Narrative + Patch description
                             # section 3; v7 redesigned report: Gemini writes only the five-line Interpretation;
                             # v8 Gemini also sees the top 3 attention patches and adds a patch description
                             # and a general management context (word filter removed)
LLM_MODEL             = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
# Comma-separated backups tried in order if the main model is overloaded/unavailable
FALLBACK_LLM_MODELS   = [m.strip() for m in os.getenv(
    "GEMINI_FALLBACK_MODEL", "gemini-3.1-flash-lite,gemini-flash-lite-latest").split(",") if m.strip()]
GEMINI_TIMEOUT_MS     = 40_000        # per call
GEMINI_RETRY_WAITS    = (2, 5, 10)    # seconds between retries of the same model (per-minute 429 rate limits only)
GEMINI_RETRYABLE      = {429, 503}    # rate limit / overloaded; 400/403/404 are not retried
# Retry policy (overnight task 4): a 429 for a daily / free-tier quota (or a retry delay over 60 s) is never retried on
# the same model; 503/504 get at most GEMINI_5XX_ATTEMPTS attempts per model with a short wait; all Gemini calls for one
# report share a GEMINI_TIME_BUDGET_S budget, after which the fixed text is used and AI_SERVICE_NOTE is shown.
GEMINI_5XX            = {503, 504}
GEMINI_5XX_ATTEMPTS   = 2
GEMINI_5XX_WAIT_S     = 2
GEMINI_DAILY_QUOTA_DELAY_S = 60
GEMINI_TIME_BUDGET_S  = 45
GEMINI_MIN_CALL_S     = 10            # no new call is started with less time than this left in the budget (the API
                                      # refuses a request with a shorter deadline: 400 seen with ~5 s left)
# report-interp: one report style per call. The first request may take at most GEMINI_FIRST_TIMEOUT_S and the retry (only the
# sections that failed a check) at most GEMINI_RETRY_TIMEOUT_S, and the retry starts only with GEMINI_RETRY_MIN_LEFT_S or more
# left in the GEMINI_TIME_BUDGET_S budget, so one slow request (a 504 after 35 s was seen) cannot use up the whole budget.
GEMINI_FIRST_TIMEOUT_S = 25
GEMINI_RETRY_TIMEOUT_S = 20
GEMINI_RETRY_MIN_LEFT_S = 20
# Thinking effort for the gemini-3 models ("low" keeps one report call well inside the time budget; measured
# ~40 s with the default effort). Other models keep their own default. Set GEMINI_THINKING_LEVEL to change it.
GEMINI_THINKING_LEVEL = os.getenv("GEMINI_THINKING_LEVEL", "low").strip().lower()
AI_SERVICE_NOTE       = "Some sections use fixed text because the AI service was unavailable."   # old wording (kept for old callers)
# report-interp: the fallback note gives the true reason for each section that uses fixed text
AI_NOTE_CHECKS        = "Fixed text is used for {sections} because the AI-written text did not pass the automatic checks."
AI_NOTE_SERVICE       = "Fixed text is used for {sections} because the AI service {reason}."
AI_NOTE_RETRY_BLOCKED = "A second attempt was not possible because the AI service {reason}."
AI_REPORT_SOURCE      = "AI report (per style)"   # summary_source of the per-style AI report (version 12)
# Report and Case History times are Malaysian time (Asia/Kuala_Lumpur, UTC+8, no daylight saving), also on a cloud
# server that runs on UTC. A fixed offset needs no time-zone database (Windows has none without tzdata).
APP_TZ = timezone(timedelta(hours=8), "MYT")

def local_time(fmt="%Y-%m-%d %H:%M"):
    """The current Malaysian time (UTC+8) formatted with `fmt`, whatever the server time zone."""
    return datetime.now(APP_TZ).strftime(fmt)
# Narrative wording (overnight task 5): an input may be called "strong" only if its contribution is at least this
# many percentage points of the predicted-subtype probability
STRONG_INPUT_MIN_POINTS = 1.0
# If Gemini is unavailable or its text breaks a rule, template_interpretation() writes the same
# five-line Interpretation from the same facts; this label marks it as such.
# Patient Data: grade dropdown has no default; "Not provided" is sent to the model as a missing grade (training mean)
GRADE_NOT_PROVIDED    = "Not provided"
GRADE_REQUIRED_MSG    = "Choose a grade, or Not provided if it was not recorded."
TEMPLATE_SOURCE       = "template (AI summary unavailable)"

log = logging.getLogger("ummc.gemini")
if not log.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    log.addHandler(_h)
    log.setLevel(logging.INFO)

# Specific drug names the AI-written report text must never contain (drug CLASSES are allowed). Add names here.
AI_FORBIDDEN_DRUGS = ("tamoxifen", "letrozole", "anastrozole", "exemestane", "fulvestrant", "trastuzumab", "pertuzumab",
                      "paclitaxel", "docetaxel", "doxorubicin", "cyclophosphamide", "capecitabine", "olaparib",
                      "pembrolizumab", "palbociclib", "ribociclib", "abemaciclib", "carboplatin", "epirubicin",
                      "trastuzumab deruxtecan", "neratinib", "lapatinib", "goserelin", "talazoparib", "atezolizumab")
