import streamlit as st
import os, io, re, base64, json, time, logging, html, math, hmac
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import importlib.util, threading
# Imported where they are used, to keep start-up fast: torchvision (ResNet only, ~6 s),
# timm (ViT only), google.genai (AI summary), fpdf (PDF reports), cv2 (slide processing and
# heatmaps), plotly and altair (charts).
from dotenv import load_dotenv
import sqlite3
import hashlib

load_dotenv(override=True)   # Streamlit reuses the process, so re-read .env on every rerun

st.set_page_config(
    page_title="Breast Cancer Classification Portal",
    layout="wide",
    initial_sidebar_state="expanded"
)
Image.MAX_IMAGE_PIXELS = None

# ── Constants ──────────────────────────────────────────────────────────────────
# FIX 1: Must match 02_train_unfreeze_4_1.ipynb exactly — 5 clinical features only
# (old app.py had 7 features including HER2_expression and luminal_b_signal — those
#  were from a leaked-label model and caused a shape mismatch on model load)
CLINICAL_FEATURES     = ["age", "tumour_size", "hist_grade", "lymph_nodes", "ki67_numeric"]
NUM_CLINICAL_FEATURES = 5
CLINICAL_EMBED_DIM    = 64
SUBTYPE_LABELS        = {0: "Luminal A", 1: "Luminal B", 2: "HER2(+)", 3: "Triple Negative"}
SUBTYPE_COLOURS       = {"Luminal A": "#60A5FA", "Luminal B": "#A78BFA",
                         "HER2(+)": "#FBBF24", "Triple Negative": "#F472B6"}   # UI only (fills)
SUBTYPE_TEXT          = {"Luminal A": "#1D4ED8", "Luminal B": "#6D28D9",
                         "HER2(+)": "#92400E", "Triple Negative": "#BE185D"}   # text on white
DB_PATH               = "hospital.db"
# Logo shown in the app UI (transparent background); the PDF keeps UM_Logo.png
UI_LOGO               = "logo_transparent.png" if os.path.exists("logo_transparent.png") else "UM_Logo.png"
MODEL_PATH            = "best_mil_breast_cancer_model.pth"
VIT_CKPT_PATH         = os.getenv("VIT_CKPT_PATH", "best_mil_vit_model.pth")

# Active backbone, chosen at startup: "vit" (default) or "resnet18". Only this one is loaded.
MODEL_BACKBONE        = os.getenv("MODEL_BACKBONE", "vit").strip().lower()
if MODEL_BACKBONE not in ("resnet18", "vit"):
    raise ValueError(f"MODEL_BACKBONE must be 'resnet18' or 'vit', got {MODEL_BACKBONE!r}")
BACKBONE_NAME         = {"resnet18": "ResNet-18 attention-MIL", "vit": "ViT-S/16 attention-MIL"}[MODEL_BACKBONE]
GRADCAM_LAYER         = {"resnet18": "ResNet layer4", "vit": "the last ViT block (norm1)"}[MODEL_BACKBONE]

# Training patches were 256x256 tiles (filenames {pid}_{n}_{x}_{y}, coords step 256)
# resized to 224 by val_transforms — extract the same way at inference.
PATCH_SIZE            = 256
# Training bag sizes (ResNet-18 max 70, ViT max 40); also bounds CPU time/memory
MAX_PATCHES           = {"resnet18": 70, "vit": 40}[MODEL_BACKBONE]
# Tissue test per tile: keep it if >= TILE_TISSUE_FRAC of its pixels have HSV saturation
# > TILE_SAT_THRESHOLD (drops pale/empty glass that the white test misses). If fewer than
# TILE_MIN_TILES pass, the fraction is relaxed and the case is flagged as low tissue content.
TILE_SAT_THRESHOLD    = 30
TILE_TISSUE_FRAC      = 0.5
TILE_TISSUE_FRAC_RELAXED = 0.3
TILE_MIN_TILES        = 20
TILE_REFUSE_BELOW     = 5     # fewer tissue tiles than this: no prediction at all
LOW_TISSUE_WARNING    = "Low tissue content - results may be unreliable."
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
ABOUT_ACTIVE_BACKBONE = {"resnet18": "ResNet-18", "vit": "ViT-S/16"}[MODEL_BACKBONE]
ABOUT_TASKS           = ["ER", "PR", "HER2", "Subtype"]

def load_about_numbers():
    """Contents of results/about_numbers.json, or None if it is missing or unreadable."""
    try:
        with open(ABOUT_NUMBERS_PATH, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None

ABOUT_NUMBERS = load_about_numbers()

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
        return f"HER2 is the weakest task (AUC about {p['HER2 AUC']:.2f}); treat its prediction as low confidence."
    return f"HER2 AUC is about {p['HER2 AUC']:.2f}; treat its prediction as low confidence."

SUBTYPE_NOT_IMAGE_ONLY = ("Subtype labels are derived from ER, PR, HER2 and Ki-67, and Ki-67 is also a model "
                          "input, so subtype performance is not image-only.")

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

# Input contributions (exact Shapley values over the 5 clinical inputs; image evidence held fixed)
CLINICAL_DISPLAY = {"age": "Age", "tumour_size": "Tumour size", "hist_grade": "Histological grade",
                    "lymph_nodes": "Lymph nodes", "ki67_numeric": "Ki-67"}
CONTRIB_TASKS    = ("subtype", "ER", "PR", "HER2")
# Number of clinical inputs in words, read from the config (never typed into text)
N_CLIN_WORD = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}.get(
    len(CLINICAL_FEATURES), str(len(CLINICAL_FEATURES)))
CONTRIB_CAPTION  = (f"Exact Shapley values for the {N_CLIN_WORD} clinical features (age, tumour size, grade, lymph "
                    "nodes, Ki-67), given the patient's own image, which is held fixed. Each value is the "
                    f"change in predicted-class probability compared with all {N_CLIN_WORD} at the training average. "
                    "Shows reliance, not causation.")

# Bump when the summary prompt changes: cached summaries from older versions are regenerated
SUMMARY_PROMPT_VERSION = 8   # v3 contributions; v4 coverage/Ki-67/no-restating; v5 staging ban; v6 two-sentence
                             # section 3; v7 redesigned report: Gemini writes only the five-line Interpretation;
                             # v8 Gemini also sees the top 3 attention patches and adds a patch description
                             # and a general management context (word filter removed)
LLM_MODEL             = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
# Comma-separated backups tried in order if the main model is overloaded/unavailable
FALLBACK_LLM_MODELS   = [m.strip() for m in os.getenv(
    "GEMINI_FALLBACK_MODEL", "gemini-3.1-flash-lite,gemini-flash-lite-latest").split(",") if m.strip()]
GEMINI_TIMEOUT_MS     = 40_000        # per call
GEMINI_RETRY_WAITS    = (2, 5, 10)    # seconds between retries of the same model
GEMINI_RETRYABLE      = {429, 503}    # rate limit / overloaded; 400/403/404 are not retried
# If Gemini is unavailable or its text breaks a rule, template_interpretation() writes the same
# five-line Interpretation from the same facts; this label marks it as such.
TEMPLATE_SOURCE       = "template (AI summary unavailable)"

log = logging.getLogger("ummc.gemini")
if not log.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    log.addHandler(_h)
    log.setLevel(logging.INFO)

# ── Database ───────────────────────────────────────────────────────────────────
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            staff_id     TEXT UNIQUE NOT NULL,
            name         TEXT NOT NULL,
            password     TEXT NOT NULL,
            role         TEXT DEFAULT 'doctor'
        );
        CREATE TABLE IF NOT EXISTS patients (
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id     TEXT,
            age            REAL,
            tumour_size    REAL,
            hist_grade     INTEGER,
            ki67           REAL,
            menopausal     TEXT,
            lymph_nodes    TEXT,
            laterality     TEXT,
            family_history INTEGER DEFAULT 0,
            uploaded_by    TEXT,
            created_at     TEXT
        );
        CREATE TABLE IF NOT EXISTS predictions (
            id                INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_db_id     INTEGER,
            case_id           TEXT,
            er_status         TEXT,
            pr_status         TEXT,
            her2_status       TEXT,
            molecular_subtype TEXT,
            confidence        REAL,
            tissue_density    TEXT,
            summary           TEXT,
            created_at        TEXT,
            FOREIGN KEY (patient_db_id) REFERENCES patients(id)
        );
    """)
    # Add new columns if upgrading from old DB
    for col, defn in [
        ("menopausal",     "TEXT"),
        ("lymph_nodes",    "TEXT"),
        ("laterality",     "TEXT"),
        ("family_history", "INTEGER DEFAULT 0"),
    ]:
        try:
            conn.execute(f"ALTER TABLE patients ADD COLUMN {col} {defn}")
            conn.commit()
        except Exception:
            pass  # column already exists
    try:
        conn.execute("ALTER TABLE predictions ADD COLUMN summary_source TEXT")
        conn.commit()
    except Exception:
        pass  # column already exists; existing rows keep their summary with source NULL
    try:
        conn.execute("ALTER TABLE predictions ADD COLUMN report_pdf BLOB")
        conn.commit()
    except Exception:
        pass  # column already exists
    try:
        # Prompt version the cached summary was written with; older ones are not reused
        conn.execute("ALTER TABLE predictions ADD COLUMN summary_prompt_version INTEGER")
        conn.commit()
    except Exception:
        pass  # column already exists
    # Receptor probabilities (of the predicted class, as shown in the UI) and the backbone name.
    # Added only if missing; default NULL, so rows saved before this stay blank.
    pred_cols = {r["name"] for r in conn.execute("PRAGMA table_info(predictions)")}
    for col, defn in [("er_prob", "REAL"), ("pr_prob", "REAL"), ("her2_prob", "REAL"),
                      ("model_backbone", "TEXT")]:
        if col not in pred_cols:
            conn.execute(f"ALTER TABLE predictions ADD COLUMN {col} {defn} DEFAULT NULL")
    conn.commit()
    # report_role ('clinician' | 'other') decides how the PDF shows the reviewing clinician;
    # it is separate from `role`, which controls Case History access.
    user_cols    = {r["name"] for r in conn.execute("PRAGMA table_info(users)")}
    if "report_role" not in user_cols:
        conn.execute("ALTER TABLE users ADD COLUMN report_role TEXT DEFAULT 'other' "
                     "CHECK (report_role IN ('clinician', 'other'))")
    added_full_name = "full_name" not in user_cols
    if added_full_name:
        conn.execute("ALTER TABLE users ADD COLUMN full_name TEXT")
    if "created_at" not in user_cols:   # sign-up time; NULL for accounts created before this column
        conn.execute("ALTER TABLE users ADD COLUMN created_at TEXT")
    if "must_change_password" not in user_cols:   # 1 = user must choose a new password at next login
        conn.execute("ALTER TABLE users ADD COLUMN must_change_password INTEGER DEFAULT 0")
    conn.commit()

    # No default accounts are seeded: create accounts with create_user.py or the sign-up form.
    if added_full_name:   # one-off: copy the stored name as-is
        conn.execute("UPDATE users SET full_name = name WHERE full_name IS NULL")
    conn.commit()
    conn.close()

@st.cache_resource(show_spinner=False)
def init_db_once(db_path):
    """Runs init_db() once per server process for this database file, not on every rerun.
    A failure is not cached, so the next rerun tries again."""
    init_db()
    return True

def reviewing_clinician(user):
    """full_name exactly as stored for 'clinician' accounts, else None (blank line in the PDF)."""
    if (user or {}).get("report_role") == "clinician" and (user.get("full_name") or "").strip():
        return user["full_name"].strip()
    return None

# ── Passwords: PBKDF2-HMAC-SHA256, random 16-byte salt per user ──────────────────
# Stored as "pbkdf2$<iterations>$<salt hex>$<hash hex>". create_user.py uses the same format.
PBKDF2_ITERATIONS = 260_000

def hash_password(password):
    salt = os.urandom(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)
    return f"pbkdf2${PBKDF2_ITERATIONS}${salt.hex()}${dk.hex()}"

def verify_password(password, stored):
    """(ok, needs_upgrade). Accepts the new PBKDF2 format and the old unsalted SHA-256
    (64 hex chars); an old hash that verifies must be upgraded by the caller."""
    stored = stored or ""
    if stored.startswith("pbkdf2$"):
        try:
            _, iters, salt_hex, hash_hex = stored.split("$")
            dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), int(iters))
        except (ValueError, TypeError):
            return False, False
        ok = hmac.compare_digest(dk.hex(), hash_hex)
        return ok, ok and int(iters) < PBKDF2_ITERATIONS
    if re.fullmatch(r"[0-9a-f]{64}", stored):          # legacy unsalted SHA-256
        return hmac.compare_digest(hashlib.sha256(password.encode("utf-8")).hexdigest(), stored), True
    return False, False

def authenticate(staff_id, password):
    """Returns the user row (without the password field) or None. A legacy SHA-256 hash is
    upgraded to PBKDF2 on the first successful login."""
    conn = get_db()
    try:
        row = conn.execute("SELECT * FROM users WHERE staff_id=?", (staff_id,)).fetchone()
        if not row:
            hash_password(password)   # similar time whether or not the account exists
            return None
        ok, upgrade = verify_password(password, row["password"])
        if not ok:
            return None
        if upgrade:
            conn.execute("UPDATE users SET password=? WHERE id=?", (hash_password(password), row["id"]))
            conn.commit()
        user = dict(row)
    finally:
        conn.close()
    user.pop("password", None)   # never keep the hash in session state
    return user

SIGNUP_ROLES = {"Clinician": "clinician", "Other": "other"}   # stored in users.report_role; never "admin"

def admin_usernames():
    """Usernames (staff IDs) with the admin role, from ADMIN_USERS in .env (comma separated).
    Default: nobody. Re-read on every call so a .env change applies on the next rerun."""
    return {u.strip().lower() for u in os.getenv("ADMIN_USERS", "").split(",") if u.strip()}

def is_admin(user):
    """True only if the logged-in account exists in the DB and its username is in ADMIN_USERS.
    Admin is never stored in the DB and can't be chosen at sign-up."""
    staff_id = ((user or {}).get("staff_id") or "").strip()
    if not staff_id or staff_id.lower() not in admin_usernames():
        return False
    conn = get_db()
    try:
        row = conn.execute("SELECT 1 FROM users WHERE id=? AND staff_id=?",
                           ((user or {}).get("id"), staff_id)).fetchone()
    finally:
        conn.close()
    return row is not None

def create_account(full_name, username, password, confirm, role_label):
    """Self sign-up. Returns (ok, message); never raises. New accounts get access role
    'doctor' (own cases only) and the self-declared report_role."""
    full_name, username = (full_name or "").strip(), (username or "").strip()
    if not (full_name and username and password and confirm and role_label):
        return False, "Please fill in all fields."
    if len(full_name) < 2:
        return False, "Full name must be at least 2 characters."
    if len(password) < 8:
        return False, "Password must be at least 8 characters."
    if password != confirm:
        return False, "The two passwords do not match."
    if role_label not in SIGNUP_ROLES or str(role_label).strip().lower() == "admin":
        return False, "Please choose a role."
    if username.lower() in admin_usernames():
        # Otherwise anyone could register an ADMIN_USERS name that has no account yet
        return False, "That username is reserved. Please choose another."
    try:
        conn = get_db()
        try:
            if conn.execute("SELECT 1 FROM users WHERE LOWER(staff_id) = LOWER(?)", (username,)).fetchone():
                return False, "That username is already taken. Please choose another."
            conn.execute(
                "INSERT INTO users (staff_id, name, password, role, full_name, report_role, created_at) "
                "VALUES (?,?,?,?,?,?,?)",
                (username, full_name, hash_password(password), "doctor",
                 full_name, SIGNUP_ROLES[role_label], time.strftime("%Y-%m-%d %H:%M")))
            conn.commit()
        finally:
            conn.close()
    except sqlite3.IntegrityError:
        return False, "That username is already taken. Please choose another."
    except Exception:
        logging.getLogger("ummc.accounts").exception("Account creation failed for %r", username)
        return False, "The account could not be created. Please try again later."
    return True, f"Account created for {username}. You can now log in."

def patient_id_exists(patient_id):
    """True if this Patient ID (trimmed, case-insensitive) is already used by any user."""
    conn = get_db()
    try:
        return conn.execute("SELECT 1 FROM patients WHERE UPPER(TRIM(patient_id)) = UPPER(TRIM(?)) LIMIT 1",
                            (patient_id,)).fetchone() is not None
    finally:
        conn.close()

def patient_id_owners(patient_id):
    """Staff IDs that have already saved a case under this Patient ID (trimmed, case-insensitive)."""
    conn = get_db()
    try:
        return {r[0] for r in conn.execute(
            "SELECT DISTINCT uploaded_by FROM patients WHERE UPPER(TRIM(patient_id)) = UPPER(TRIM(?))",
            (patient_id,))}
    finally:
        conn.close()

def next_patient_id():
    """Default Patient ID, unique across ALL users: A001, A002, ... (first free number)."""
    conn = get_db()
    try:
        used = {(r[0] or "").strip().upper() for r in conn.execute("SELECT patient_id FROM patients")}
    finally:
        conn.close()
    n = len(used) + 1
    while f"A{n:03d}" in used:
        n += 1
    return f"A{n:03d}"

def save_patient(patient_id, age, tumour_size, hist_grade, ki67,
                 menopausal, lymph_nodes, laterality, family_history, uploaded_by):
    conn = get_db()
    cur  = conn.execute(
        """INSERT INTO patients
           (patient_id,age,tumour_size,hist_grade,ki67,
            menopausal,lymph_nodes,laterality,family_history,
            uploaded_by,created_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        (patient_id, age, tumour_size, hist_grade, ki67,
         menopausal, lymph_nodes, laterality, int(family_history),
         uploaded_by, time.strftime("%Y-%m-%d %H:%M"))
    )
    pid = cur.lastrowid
    conn.commit(); conn.close()
    return pid

def save_prediction(patient_db_id, case_id, er, pr, her2, subtype, conf, density,
                    er_prob=None, pr_prob=None, her2_prob=None, model_backbone=None):
    conn = get_db()
    conn.execute(
        """INSERT INTO predictions
           (patient_db_id,case_id,er_status,pr_status,her2_status,
            molecular_subtype,confidence,tissue_density,created_at,
            er_prob,pr_prob,her2_prob,model_backbone)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (patient_db_id, case_id, er, pr, her2, subtype, conf, density,
         time.strftime("%Y-%m-%d %H:%M"), er_prob, pr_prob, her2_prob, model_backbone)
    )
    conn.commit(); conn.close()

def update_summary(patient_db_id, case_id, summary, source):
    conn = get_db()
    conn.execute(
        "UPDATE predictions SET summary=?, summary_source=?, summary_prompt_version=? "
        "WHERE patient_db_id=? AND case_id=?",
        (summary, source, SUMMARY_PROMPT_VERSION, patient_db_id, case_id)
    )
    conn.commit(); conn.close()

def get_cached_summary(patient_db_id, case_id):
    """Previously generated AI summary for this case, so reopening doesn't call the API again.
    Template fallbacks and summaries written by an older prompt version are not returned."""
    conn = get_db()
    row  = conn.execute(
        "SELECT summary, summary_source FROM predictions "
        "WHERE patient_db_id=? AND case_id=? AND summary IS NOT NULL "
        "AND summary_source IS NOT NULL AND summary_source != ? "
        "AND summary_prompt_version = ?",
        (patient_db_id, case_id, TEMPLATE_SOURCE, SUMMARY_PROMPT_VERSION)
    ).fetchone()
    conn.close()
    return (row["summary"], row["summary_source"]) if row else None

def save_report_pdf(patient_db_id, pdf_bytes):
    conn = get_db()
    conn.execute(
        "UPDATE predictions SET report_pdf=? WHERE patient_db_id=?",
        (sqlite3.Binary(pdf_bytes), patient_db_id)
    )
    conn.commit(); conn.close()

def get_report_pdf(prediction_id):
    conn = get_db()
    row  = conn.execute("SELECT report_pdf FROM predictions WHERE id=?",
                        (prediction_id,)).fetchone()
    conn.close()
    return bytes(row["report_pdf"]) if row and row["report_pdf"] else None

def get_history(role, staff_id):
    conn = get_db()
    if role == "specialist":
        rows = conn.execute("""
            SELECT p.patient_id, p.age, p.tumour_size, p.hist_grade, p.ki67,
                   p.menopausal, p.lymph_nodes, p.laterality, p.family_history,
                   p.uploaded_by, p.created_at,
                   pr.case_id, pr.er_status, pr.pr_status, pr.her2_status,
                   pr.molecular_subtype, pr.confidence, pr.tissue_density,
                   pr.er_prob, pr.pr_prob, pr.her2_prob, pr.model_backbone,
                   pr.id AS prediction_id, (pr.report_pdf IS NOT NULL) AS has_report
            FROM patients p JOIN predictions pr ON p.id = pr.patient_db_id
            ORDER BY pr.created_at DESC
        """).fetchall()
    else:
        rows = conn.execute("""
            SELECT p.patient_id, p.age, p.tumour_size, p.hist_grade, p.ki67,
                   p.menopausal, p.lymph_nodes, p.laterality, p.family_history,
                   p.uploaded_by, p.created_at,
                   pr.case_id, pr.er_status, pr.pr_status, pr.her2_status,
                   pr.molecular_subtype, pr.confidence, pr.tissue_density,
                   pr.er_prob, pr.pr_prob, pr.her2_prob, pr.model_backbone,
                   pr.id AS prediction_id, (pr.report_pdf IS NOT NULL) AS has_report
            FROM patients p JOIN predictions pr ON p.id = pr.patient_db_id
            WHERE p.uploaded_by = ?
            ORDER BY pr.created_at DESC
        """, (staff_id,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]

# ── Admin exports ──────────────────────────────────────────────────────────────
# (export column, table alias, DB column). Only columns that exist in this DB are exported.
# er_prob/pr_prob/her2_prob/model_backbone are blank for cases saved before they were recorded.
ADMIN_CASE_COLUMNS = [
    ("case_id",             "pr", "case_id"),
    ("created_at",          "pr", "created_at"),
    ("patient_id",          "p",  "patient_id"),
    ("age",                 "p",  "age"),
    ("tumour_size",         "p",  "tumour_size"),
    ("hist_grade",          "p",  "hist_grade"),
    ("lymph_nodes",         "p",  "lymph_nodes"),
    ("ki67",                "p",  "ki67"),
    ("er_prediction",       "pr", "er_status"),
    ("er_probability",      "pr", "er_prob"),
    ("pr_prediction",       "pr", "pr_status"),
    ("pr_probability",      "pr", "pr_prob"),
    ("her2_prediction",     "pr", "her2_status"),
    ("her2_probability",    "pr", "her2_prob"),
    ("subtype_prediction",  "pr", "molecular_subtype"),
    ("subtype_probability", "pr", "confidence"),
    ("model_backbone",      "pr", "model_backbone"),
    ("tissue_coverage",     "pr", "tissue_density"),
    ("summary_source",      "pr", "summary_source"),
    ("run_by",              "p",  "uploaded_by"),
]

def _csv_safe(df):
    """Stop spreadsheet formula injection: text cells starting with = + - @ (or tab/CR) get a
    leading apostrophe. Numbers are left as they are."""
    def fix(v):
        return "'" + v if isinstance(v, str) and v[:1] in ("=", "+", "-", "@", "\t", "\r") else v
    # Any non-numeric column (object or pandas string dtype) is checked cell by cell
    return df.apply(lambda col: col if pd.api.types.is_numeric_dtype(col) else col.map(fix))

def admin_cases_df():
    conn = get_db()
    try:
        have = {"p":  {r["name"] for r in conn.execute("PRAGMA table_info(patients)")},
                "pr": {r["name"] for r in conn.execute("PRAGMA table_info(predictions)")}}
        cols = [(out, t, c) for out, t, c in ADMIN_CASE_COLUMNS if c in have[t]]
        sql = ("SELECT " + ", ".join(f"{t}.{c} AS {out}" for out, t, c in cols) +
               " FROM predictions pr LEFT JOIN patients p ON p.id = pr.patient_db_id"
               " ORDER BY pr.created_at")
        return pd.read_sql_query(sql, conn)
    finally:
        conn.close()

def admin_users_df():
    """username, full name, role, created_at. The password column is never selected."""
    conn = get_db()
    try:
        have = {r["name"] for r in conn.execute("PRAGMA table_info(users)")}
        rows = conn.execute(
            "SELECT staff_id, COALESCE(full_name, name) AS full_name, role, "
            + ("report_role, " if "report_role" in have else "'other' AS report_role, ")
            + ("created_at " if "created_at" in have else "NULL AS created_at ")
            + "FROM users ORDER BY id").fetchall()
    finally:
        conn.close()
    admins = admin_usernames()
    return pd.DataFrame([{
        "username":   r["staff_id"],
        "full_name":  r["full_name"],
        "role":       "admin" if r["staff_id"].lower() in admins
                      else ("clinician" if r["report_role"] == "clinician" else "other"),
        "case_history_access": "all cases" if r["role"] == "specialist" else "own cases",
        "created_at": r["created_at"],
    } for r in rows], columns=["username", "full_name", "role", "case_history_access", "created_at"])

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
    stamp = time.strftime("%Y%m%d_%H%M")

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

# ── Model Architecture ─────────────────────────────────────────────────────────
class BreastCancerMILModel(nn.Module):
    """Exact replica of ResNet18AttentionMIL from FYP Model/02_train_unfreeze_4_1.ipynb.
    Attribute names must match the checkpoint keys — it is loaded with strict=True,
    so any mismatch fails loudly instead of silently leaving layers random."""
    def __init__(self):
        super().__init__()
        import torchvision.models as models   # loaded only when the ResNet backbone is used
        resnet = models.resnet18(weights=None)
        self.feature_extractor = nn.Sequential(*list(resnet.children())[:-1])
        self.attention = nn.Sequential(
            nn.Linear(512, 128), nn.Tanh(), nn.Linear(128, 1)
        )
        self.clinical_encoder = nn.Sequential(
            nn.Linear(NUM_CLINICAL_FEATURES, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, CLINICAL_EMBED_DIM), nn.ReLU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(512 + CLINICAL_EMBED_DIM, 256), nn.ReLU(), nn.Dropout(0.3)
        )
        self.er_head      = nn.Linear(256, 2)
        self.pr_head      = nn.Linear(256, 2)
        self.her2_head    = nn.Linear(256, 2)
        self.subtype_head = nn.Linear(256, 4)

    def embed_patches(self, x):
        """(N,3,224,224) -> (N,512) patch features."""
        return self.feature_extractor(x).flatten(1)

    def predict_from_features(self, feats, clinical):
        """Attention pooling + clinical fusion + heads (same maths as training forward)."""
        attn  = torch.softmax(self.attention(feats).T, dim=1)    # (1, N)
        bag   = torch.mm(attn, feats)                            # (1, 512)
        clin  = self.clinical_encoder(clinical)                  # (1, 64)
        fused = self.fusion(torch.cat([bag, clin], dim=1))       # (1, 256)
        return {
            "ER":      self.er_head(fused),
            "PR":      self.pr_head(fused),
            "HER2":    self.her2_head(fused),
            "subtype": self.subtype_head(fused),
        }, attn

# ViT config (must match training) — from 04_gradcam_vit.ipynb
VIT_MODEL_NAME = 'vit_small_patch16_224.augreg_in21k_ft_in1k'; VIT_DIM = 384
VIT_MEAN, VIT_STD = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)   # timm pretrained_cfg for this model
VIT_GRID = 14   # 224 / 16

class ViTAttentionMIL(nn.Module):
    """ViT-S/16 + attention-MIL + clinical fusion + 4 task heads (same design as ResNet18/50 variants).
    Copied from 04_gradcam_vit.ipynb; embed_patches/predict_from_features split forward() for the app."""
    def __init__(self, num_classes_er=2, num_classes_pr=2, num_classes_her2=2,
                 num_classes_subtype=4, sub_batch_size=8, pretrained=True):
        super().__init__()
        import timm   # loaded only when the ViT backbone is used
        # 1. ViT feature extractor: num_classes=0 -> returns the pooled CLS embedding (384-d)
        self.feature_extractor = timm.create_model(VIT_MODEL_NAME, pretrained=pretrained, num_classes=0)
        # 2. Attention aggregator
        self.attention = nn.Sequential(nn.Linear(VIT_DIM, 128), nn.Tanh(), nn.Linear(128, 1))
        # 3. Clinical encoder
        self.clinical_encoder = nn.Sequential(
            nn.Linear(NUM_CLINICAL_FEATURES, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, CLINICAL_EMBED_DIM), nn.ReLU())
        # 4. Fusion
        fused_dim = VIT_DIM + CLINICAL_EMBED_DIM   # 448
        self.fusion = nn.Sequential(nn.Linear(fused_dim, 256), nn.ReLU(), nn.Dropout(0.3))
        # 5. Heads
        self.er_head      = nn.Linear(256, num_classes_er)
        self.pr_head      = nn.Linear(256, num_classes_pr)
        self.her2_head    = nn.Linear(256, num_classes_her2)
        self.subtype_head = nn.Linear(256, num_classes_subtype)
        self.sub_batch_size = sub_batch_size   # LayerNorm (no BatchNorm) -> sub-batch size does not change results

    def forward(self, x, clinical):
        # (1,N,3,224,224) or (N,3,224,224) -> (N,3,224,224). reshape keeps the patch dimension
        # when N == 1 (squeeze(0) dropped it and broke 1-patch bags).
        x = x.reshape(-1, *x.shape[-3:])
        feats = torch.cat([self.feature_extractor(x[i:i+self.sub_batch_size])
                           for i in range(0, x.size(0), self.sub_batch_size)], dim=0)   # (N, 384)
        attn = torch.softmax(self.attention(feats).T, dim=1)          # (1, N)
        patient_embedding = torch.mm(attn, feats)                      # (1, 384)
        if clinical.dim() == 1:
            clinical = clinical.unsqueeze(0)
        clin = self.clinical_encoder(clinical)                         # (1, 64)
        fused = self.fusion(torch.cat([patient_embedding, clin], dim=1))   # (1, 448) -> (1, 256)
        outputs = {'ER': self.er_head(fused), 'PR': self.pr_head(fused),
                   'HER2': self.her2_head(fused), 'subtype': self.subtype_head(fused)}
        return outputs, attn

    def embed_patches(self, x):
        """(N,3,224,224) -> (N,384): the feature half of forward()."""
        return torch.cat([self.feature_extractor(x[i:i+self.sub_batch_size])
                          for i in range(0, x.size(0), self.sub_batch_size)], dim=0)

    def predict_from_features(self, feats, clinical):
        """The pooling/fusion/heads half of forward()."""
        attn = torch.softmax(self.attention(feats).T, dim=1)
        patient_embedding = torch.mm(attn, feats)
        if clinical.dim() == 1:
            clinical = clinical.unsqueeze(0)
        clin = self.clinical_encoder(clinical)
        fused = self.fusion(torch.cat([patient_embedding, clin], dim=1))
        return {'ER': self.er_head(fused), 'PR': self.pr_head(fused),
                'HER2': self.her2_head(fused), 'subtype': self.subtype_head(fused)}, attn

# ── Load resources once ────────────────────────────────────────────────────────
@st.cache_resource
def load_model(backbone=MODEL_BACKBONE):
    """Returns (model, error_message). Never falls back to a fake model."""
    path = VIT_CKPT_PATH if backbone == "vit" else MODEL_PATH
    if not os.path.exists(path):
        return None, f"Checkpoint '{path}' not found."
    try:
        if backbone == "vit":
            if importlib.util.find_spec("timm") is None:
                return None, "The ViT backbone needs the 'timm' package (pip install timm)."
            model = ViTAttentionMIL(sub_batch_size=8, pretrained=False)
        else:
            model = BreastCancerMILModel()
        state = torch.load(path, map_location="cpu", weights_only=True)
        state = state.get("model_state_dict", state.get("state_dict", state))
        model.load_state_dict(state, strict=True)
        model.eval()
        model.requires_grad_(False)   # Grad-CAM only needs activation gradients
        return model, None
    except Exception as e:
        # Full detail to the log; a short reason to the user
        logging.getLogger("ummc.startup").error("Model load failed (%s): %s: %s", path, type(e).__name__, e)
        return None, f"Checkpoint '{path}' could not be loaded (damaged or does not match this model)."

# The warm-up pass must never run at the same time as a real analysis (Grad-CAM puts hooks on the
# shared model). An analysis sets _ANALYSIS_STARTED and waits for _WARM_UP_LOCK; the warm-up is skipped
# if an analysis has already started.
_WARM_UP_LOCK = threading.Lock()
_ANALYSIS_STARTED = threading.Event()

def _warm_up_model(model):
    """One dummy forward pass (zeros, output discarded) so the first real analysis does not pay the
    one-off PyTorch start-up cost. Changes no weights or results; never raises."""
    with _WARM_UP_LOCK:
        if _ANALYSIS_STARTED.is_set():
            return
        try:
            with torch.inference_mode():
                feats = model.embed_patches(torch.zeros(8, 3, 224, 224))
                model.predict_from_features(feats, torch.zeros(1, NUM_CLINICAL_FEATURES))
        except Exception as e:
            logging.getLogger("ummc.startup").warning("Model warm-up skipped: %s: %s", type(e).__name__, e)

def _preload_and_warm():
    """Preload thread: load the model (cached), then one warm-up pass. Errors only go to the log."""
    try:
        model, _ = load_model()
        if model is not None:
            _warm_up_model(model)
    except Exception as e:
        logging.getLogger("ummc.startup").warning("Model preload failed: %s: %s", type(e).__name__, e)

def wait_for_warm_up():
    """Called just before an analysis: stops a warm-up from starting, waits for one already running."""
    _ANALYSIS_STARTED.set()
    with _WARM_UP_LOCK:
        pass

@st.cache_resource
def start_model_preload():
    """Starts loading (and warming up) the active model in a background thread, once per server,
    while the login page is shown. load_model is cached and thread-safe, so the portal's own load_model() call
    simply waits for (or reuses) this result; nothing is loaded twice."""
    t = threading.Thread(target=_preload_and_warm, name="model-preload", daemon=True)
    t.start()
    return t

CLINICAL_STATS_PATH = "train_clinical_stats.json"

@st.cache_resource
def load_clinical_stats():
    """Training-set means/SDs. Raises if the file is missing or invalid (failures are not cached,
    so restoring the file works without a restart)."""
    with open(CLINICAL_STATS_PATH) as f:
        stats = json.load(f)
    missing = [k for k in CLINICAL_FEATURES if k not in stats]
    if missing:
        raise ValueError(f"missing entries {missing}")
    return stats

def clinical_stats_or_error():
    """(stats, None) or (None, short user-facing reason). Never raises."""
    try:
        return load_clinical_stats(), None
    except FileNotFoundError:
        return None, f"'{CLINICAL_STATS_PATH}' not found."
    except Exception as e:
        logging.getLogger("ummc.startup").warning("Clinical stats could not be loaded: %s: %s", type(e).__name__, e)
        return None, f"'{CLINICAL_STATS_PATH}' could not be read."

# ── Preprocessing ──────────────────────────────────────────────────────────────
def _make_patch_transform(mean, std):
    """Same as torchvision T.Compose([ToPILImage(), Resize((224, 224)), ToTensor(), Normalize(mean, std)])
    (bit-identical, checked on 60 patches), without importing torchvision at start-up."""
    m = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
    s = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
    def transform(arr):
        img = Image.fromarray(arr).resize((224, 224), Image.BILINEAR)
        t = torch.from_numpy(np.array(img, dtype=np.uint8)).permute(2, 0, 1).contiguous().float().div(255)
        return t.sub(m).div(s)
    return transform

val_transforms = _make_patch_transform([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])   # ResNet (ImageNet)
vit_transforms = _make_patch_transform(list(VIT_MEAN), list(VIT_STD))                  # ViT
patch_transforms = vit_transforms if MODEL_BACKBONE == "vit" else val_transforms

def receptor_surrogate_subtype(er, pr, her2, ki67=None):
    """Surrogate subtype from receptor status, using the SAME rule that produced the
    training labels (01_data_prep refine_subtype_with_ki67): any HER2+ -> HER2(+);
    ER-/PR-/HER2- -> Triple Negative; otherwise Ki-67 <= 20% -> Luminal A, else B.
    Used only as a consistency check against the model's own subtype head."""
    if her2 == "Positive":
        return "HER2(+)"
    if er != "Positive" and pr != "Positive":
        return "Triple Negative"
    if ki67 is None:
        return "Luminal (A/B undetermined — Ki-67 not provided)"
    return "Luminal B" if ki67 > 20 else "Luminal A"

def lymph_status(n_nodes):
    if n_nodes is None:
        return "Unknown"
    return "N0" if n_nodes == 0 else "N+(1-2)" if n_nodes <= 2 else "N+(>2)"

# FIX 2: Simplified to 5-feature clinical tensor — removes HER2_expression and
# luminal_b_signal which belonged to the old leaked-label model.
# Also removes the luminal_b_signal parameter (no longer a 2-pass approach).
def build_clinical_tensor(clin, stats):
    """Build the 5-d z-scored clinical vector exactly as 02_train_unfreeze_4_1.ipynb did.
    Units follow the training data: tumour size in cm, Ki-67 as a fraction (0-1),
    lymph nodes as the number of metastatic nodes. Unknown values are imputed
    with the training mean (z = 0)."""
    raw = {
        "age":          clin.get("age"),
        "tumour_size":  clin["tumour_size_mm"] / 10.0 if clin.get("tumour_size_mm") is not None else None,
        "hist_grade":   clin.get("hist_grade"),
        "lymph_nodes":  clin.get("lymph_nodes"),
        "ki67_numeric": clin["ki67"] / 100.0 if clin.get("ki67") is not None else None,
    }
    vec = []
    for k in CLINICAL_FEATURES:
        mean, std = stats[k]
        v = raw[k]
        vec.append(0.0 if v is None else (float(v) - mean) / (std + 1e-8))
    return torch.tensor([vec], dtype=torch.float32)

class SlideError(ValueError):
    """A problem with the uploaded image whose message is safe and meant to be shown to the user."""

def load_slide(file_bytes):
    """Decode with PIL (no OpenCV 2^30-pixel cap) at native resolution, so patches
    match the training scale. Tissue detection and display use a thumbnail, so the
    full-resolution image is never copied — only the chosen tiles are cropped.

    Images above MAX_DECODE_PIXELS (RAM safety) are JPEG-draft decoded at 1/2,
    1/4 or 1/8 scale; `downscale` records the factor so the UI can warn."""
    import cv2
    try:
        full = Image.open(io.BytesIO(file_bytes))
        w0, h0 = full.size
        downscale = 1
        while w0 * h0 / downscale ** 2 > MAX_DECODE_PIXELS and downscale < 8:
            downscale *= 2
        if downscale > 1:
            if full.format != "JPEG":
                raise SlideError(
                    f"Image is {w0:,}x{h0:,} px ({w0*h0/1e6:,.0f} megapixels) — too large to "
                    f"load. Crop the tumour region or save it as JPEG.")
            full.draft("RGB", (w0 // downscale, h0 // downscale))
        full = full.convert("RGB")
    except (OSError, Image.DecompressionBombError) as e:
        # Technical detail (e.g. "<_io.BytesIO object at 0x...>") goes to the log only
        logging.getLogger("ummc.slide").warning("Image decode failed: %s: %s", type(e).__name__, e)
        raise SlideError("This file could not be read as an image. Please upload a valid JPG or PNG file.")

    w, h   = full.size
    factor = max(1, int(np.ceil(w / DISPLAY_MAX_W)))
    thumb  = np.asarray(full.reduce(factor) if factor > 1 else full)
    if thumb.shape[1] > DISPLAY_MAX_W:
        thumb = cv2.resize(thumb, (DISPLAY_MAX_W, int(thumb.shape[0] * DISPLAY_MAX_W / thumb.shape[1])),
                           interpolation=cv2.INTER_AREA)
    gray      = cv2.cvtColor(thumb, cv2.COLOR_RGB2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    density   = round((cv2.countNonZero(thresh) / thresh.size) * 100, 2)
    return {"full": full, "thumb": np.ascontiguousarray(thumb), "scale": thumb.shape[1] / w,
            "density": density, "downscale": downscale, "orig_size": (w0, h0)}

def extract_tissue_patches(slide, size=PATCH_SIZE):
    """Non-overlapping size x size tiles at native resolution, mostly-white tiles
    dropped (white fraction estimated per tile on the thumbnail), then tiles without
    enough saturated (stained) pixels dropped (exact, per tile at full resolution).
    Returns [(patch_rgb, y, x)] in full-resolution coordinates. Records
    tiles_before / tiles_after / low_tissue in `slide`."""
    import cv2
    full, thumb, s = slide["full"], slide["thumb"], slide["scale"]
    w, h = full.size
    if h < size or w < size:   # small image: pad to one tile, then apply the SAME tissue checks
        padded = Image.new("RGB", (max(w, size), max(h, size)), (255, 255, 255))
        padded.paste(full)
        tile = np.asarray(padded)[:size, :size].copy()
        white_frac  = float(np.mean(cv2.cvtColor(tile, cv2.COLOR_RGB2GRAY) > 220))
        tissue_frac = float(np.mean(cv2.cvtColor(tile, cv2.COLOR_RGB2HSV)[..., 1] > TILE_SAT_THRESHOLD))
        is_tissue = white_frac <= 0.5 and tissue_frac >= TILE_TISSUE_FRAC_RELAXED   # 1 tile -> low-tissue rule
        slide.update(tiles_before=1, tiles_after=int(is_tissue), low_tissue=True)
        if not is_tissue:
            raise SlideError(NO_TISSUE_MSG)
        raise SlideError(TOO_LITTLE_TISSUE_MSG)   # one tile is always below TILE_REFUSE_BELOW

    n_rows, n_cols = h // size, w // size
    white = (cv2.cvtColor(thumb, cv2.COLOR_RGB2GRAY) > 220).astype(np.float32)
    white = white[:max(1, round(n_rows * size * s)), :max(1, round(n_cols * size * s))]
    tile_white = cv2.resize(white, (n_cols, n_rows), interpolation=cv2.INTER_AREA)
    candidates = tile_white <= 0.5

    # Saturated-pixel fraction per tile, one row of tiles at a time (HSV is per pixel,
    # so a strip gives the same result as converting each tile separately)
    tissue_frac = np.zeros((n_rows, n_cols), np.float32)
    for r in np.nonzero(candidates.any(axis=1))[0]:
        strip = np.asarray(full.crop((0, r * size, n_cols * size, (r + 1) * size)))
        sat   = cv2.cvtColor(strip, cv2.COLOR_RGB2HSV)[..., 1] > TILE_SAT_THRESHOLD
        tissue_frac[r] = sat.reshape(size, n_cols, size).mean(axis=(0, 2))
    keep_mask  = candidates & (tissue_frac >= TILE_TISSUE_FRAC)
    low_tissue = int(keep_mask.sum()) < TILE_MIN_TILES
    if low_tissue:
        keep_mask = candidates & (tissue_frac >= TILE_TISSUE_FRAC_RELAXED)
    slide.update(tiles_before=int(candidates.sum()), tiles_after=int(keep_mask.sum()),
                 low_tissue=low_tissue)

    coords = [(r * size, c * size) for r, c in zip(*np.nonzero(keep_mask))]
    if not coords:
        raise SlideError(NO_TISSUE_MSG)
    if len(coords) > MAX_PATCHES:   # deterministic, spatially even subsample
        keep   = np.linspace(0, len(coords) - 1, MAX_PATCHES).round().astype(int)
        coords = [coords[i] for i in keep]

    patches = []
    for y, x in coords:   # exact white check at full resolution on the chosen tiles
        patch = np.asarray(full.crop((x, y, x + size, y + size)))
        if np.mean(cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY) > 220) <= 0.5:
            patches.append((patch, y, x))
    if not patches:
        raise SlideError(NO_TISSUE_MSG)
    if len(patches) < TILE_REFUSE_BELOW:          # 1-4 tissue tiles: refuse, no prediction
        slide.update(tiles_after=len(patches), low_tissue=True)
        raise SlideError(TOO_LITTLE_TISSUE_MSG)
    if len(patches) < TILE_MIN_TILES:             # 5-19: predict, but warn and flag
        slide["low_tissue"] = True
    return patches

# ── Inference ──────────────────────────────────────────────────────────────────
@torch.no_grad()
def extract_features(model, patches, chunk=32):
    feats = []
    for i in range(0, len(patches), chunk):
        batch = torch.stack([patch_transforms(p) for p, _, _ in patches[i:i + chunk]])
        feats.append(model.embed_patches(batch))
    return torch.cat(feats)

@torch.no_grad()
def run_inference(model, feats, clin, stats):
    """Single-pass inference with 5-feature clinical vector.

    FIX 3: Removed the 2-pass luminal_b_signal approach — that feature belonged
    to the old leaked-label model and is NOT in the clean 5-feature model.

    Subtype logit scaling was removed: the multipliers were tuned on the test set
    and gave no gain, so predictions use the raw model outputs.
    """
    clin_t    = build_clinical_tensor(clin, stats)
    out, attn = model.predict_from_features(feats, clin_t)

    def binary(key):
        p   = torch.softmax(out[key], dim=1)[0]
        idx = int(p.argmax())
        return ("Positive" if idx == 1 else "Negative"), round(float(p[idx]) * 100, 2)

    er,   er_c   = binary("ER")
    pr,   pr_c   = binary("PR")
    her2, her2_c = binary("HER2")

    sub_logits = out["subtype"].clone()
    sub_p   = torch.softmax(sub_logits, dim=1)[0]
    sub_idx = int(sub_p.argmax())

    return {
        "er": er, "er_c": er_c, "pr": pr, "pr_c": pr_c, "her2": her2, "her2_c": her2_c,
        "subtype": SUBTYPE_LABELS[sub_idx], "subtype_idx": sub_idx,
        "conf": round(float(sub_p[sub_idx]) * 100, 2),
        "subtype_probs": {SUBTYPE_LABELS[i]: round(float(sub_p[i]) * 100, 2) for i in range(4)},
        "attn": attn[0].numpy(), "clin_t": clin_t,
    }

# ── Input contributions (exact Shapley values over the clinical inputs) ──────────
# Players: the 5 clinical inputs. An absent input is set to its training mean (z = 0 after
# normalisation). The pooled image embedding is kept fixed in every coalition, because there is
# no valid "no image" reference (a mean patch embedding is not one). The image is reported
# separately as the probability it gives with all clinical inputs at the training average.
@torch.no_grad()
def _heads_from_embedding(model, emb, clin):
    """Fusion + heads from a pooled patient embedding (same maths as predict_from_features)."""
    fused = model.fusion(torch.cat([emb, model.clinical_encoder(clin)], dim=1))
    return {"ER": model.er_head(fused), "PR": model.pr_head(fused),
            "HER2": model.her2_head(fused), "subtype": model.subtype_head(fused)}

@torch.no_grad()
def _coalition_probs(model, patient_embedding, clinical_vec):
    """Class probabilities for all 2^5 coalitions in one batch. Row m keeps clinical input j
    when bit j of m is set; the others are 0 (= training mean). Row 0 = reference, last row = full."""
    n = NUM_CLINICAL_FEATURES
    masks = torch.tensor([[(m >> j) & 1 for j in range(n)] for m in range(2 ** n)], dtype=torch.float32)
    clin  = masks * clinical_vec.reshape(1, n).float()
    emb   = patient_embedding.reshape(1, -1).float().expand(2 ** n, -1)
    return {k: torch.softmax(v, dim=1) for k, v in _heads_from_embedding(model, emb, clin).items()}

def clinical_contributions(model, patient_embedding, clinical_vec, class_idx, task="subtype", probs=None):
    """Exact Shapley value of each clinical input for one class, in percentage points.
    Returns {feature: delta}; the values sum to (full prob - reference prob), where reference =
    same image with all 5 clinical inputs at the training mean. Inputs that were not provided
    are already at the mean, so they get exactly 0."""
    if probs is None:
        probs = _coalition_probs(model, patient_embedding, clinical_vec)
    p = probs[task][:, class_idx].double()
    n = NUM_CLINICAL_FEATURES
    weight = [math.factorial(s) * math.factorial(n - s - 1) / math.factorial(n) for s in range(n)]
    out = {}
    for j, name in enumerate(CLINICAL_FEATURES):
        out[name] = 100 * sum(weight[bin(m).count("1")] * float(p[m | (1 << j)] - p[m])
                              for m in range(2 ** n) if not (m >> j) & 1)
    return out

def compute_input_contributions(model, feats, res):
    """Contributions for the predicted subtype and for ER/PR/HER2 (same 32-row batch, so cheap).
    Returns None on any error, so a failure here never blocks the results or the report."""
    try:
        attn = torch.as_tensor(np.asarray(res["attn"]), dtype=torch.float32).reshape(1, -1)
        patient_embedding = torch.mm(attn, feats.float())        # pooled bag embedding
        clin  = res["clin_t"]
        probs = _coalition_probs(model, patient_embedding, clin)
        full  = 2 ** NUM_CLINICAL_FEATURES - 1
        out = {}
        for task in CONTRIB_TASKS:
            if task == "subtype":
                idx, label = res["subtype_idx"], res["subtype"]
            else:
                label = res[task.lower()]
                idx   = 1 if label == "Positive" else 0
            p = probs[task][:, idx]
            out[task] = {"class": label, "full": 100 * float(p[full]), "reference": 100 * float(p[0]),
                         "contrib": clinical_contributions(model, patient_embedding, clin, idx, task, probs)}
        # Sanity check: the full coalition must reproduce the real model output
        if abs(out["subtype"]["full"] - res["conf"]) > 0.05:
            raise ValueError(f"full-coalition probability {out['subtype']['full']:.2f} != {res['conf']}")
        return out
    except Exception as e:
        logging.getLogger("ummc.xai").warning("Input contributions skipped: %s: %s", type(e).__name__, e)
        return None

def largest_contribution(contribs, task="subtype"):
    """(display name, points) of the input with the largest absolute contribution, or None."""
    try:
        c = (contribs or {}).get(task)
        if not c or not c.get("contrib"):
            return None
        k, v = max(c["contrib"].items(), key=lambda kv: abs(kv[1]))
        return CLINICAL_DISPLAY.get(k, k), float(v)
    except Exception:
        return None

# ── Explainability: attention map + Grad-CAM ──────────────────────────────────
def gradcam_patches(model, patches, feats, clin_t, attn, target_idx, k=GRADCAM_TOP_K):
    """Class-specific Grad-CAM on the top-k attention patches.

    The top-k patches are re-run through the backbone with gradients enabled and
    substituted into the bag, so the gradient is of the *bag-level* predicted
    subtype logit (through attention, clinical fusion and the subtype head)
    w.r.t. each patch's layer4 activations — not a proxy score."""
    top    = np.argsort(attn)[::-1][:min(k, len(patches))].copy()
    layer4 = model.feature_extractor[7]
    acts   = {}
    hook   = layer4.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    try:
        x = torch.stack([val_transforms(patches[i][0]) for i in top]).requires_grad_(True)
        with torch.enable_grad():
            f_top = model.embed_patches(x)
            acts["a"].retain_grad()
            bag_feats = feats.clone()
            bag_feats[torch.from_numpy(top)] = f_top
            out, _ = model.predict_from_features(bag_feats, clin_t)
            out["subtype"][0, target_idx].backward()
        A, G = acts["a"].detach(), acts["a"].grad
    finally:
        hook.remove()

    weights = G.mean(dim=(2, 3), keepdim=True)                  # (k,512,1,1)
    cams    = torch.relu((weights * A).sum(dim=1)).numpy()      # (k,7,7)
    peak    = cams.max()
    if peak > 0:
        cams = cams / peak   # shared scale so weaker patches look weaker
    return top, cams

def vit_gradcam_bag(model, bag, clinical, task='subtype', class_idx=None, layer='norm1'):
    """
    Class-specific Grad-CAM for the ViT-MIL model (copied from 04_gradcam_vit.ipynb).
    bag      : (N,3,224,224) normalised patches (or (1,N,3,224,224))
    clinical : (5,) or (1,5) normalised clinical vector
    task     : 'ER' | 'PR' | 'HER2' | 'subtype'
    class_idx: target class (None -> model's predicted class for that task)
    Returns: dict(cams=(N,14,14) numpy in [0,1], attn=(N,) numpy, probs=(C,) numpy, class_idx=int, outputs=dict)

    Target layer = blocks[-1].norm1 (the input to the last block's attention). Hooking the OUTPUT of the last
    block gives all-zero gradients on patch tokens, because the head reads only the CLS token after that block.
    """
    model.eval()
    blk = model.feature_extractor.blocks[-1]
    target = blk.norm1 if layer == 'norm1' else blk
    acts, grads = {}, {}
    counter = {'i': 0}

    def fwd_hook(mod, inp, out):
        i = counter['i']; counter['i'] += 1
        acts[i] = out.detach()
        out.register_hook(lambda g, i=i: grads.__setitem__(i, g.detach()))

    h = target.register_forward_hook(fwd_hook)
    try:
        bag = bag.to(next(model.parameters()).device)
        clinical = clinical.to(bag.device)
        if clinical.dim() == 1: clinical = clinical.unsqueeze(0)
        with torch.enable_grad():
            outputs, attn = model(bag, clinical)           # fp32, no autocast
            logits = outputs[task].float()
            if class_idx is None: class_idx = int(logits.argmax(1))
            model.zero_grad(set_to_none=True)
            logits[0, class_idx].backward()
    finally:
        h.remove()

    cams = []
    for i in range(counter['i']):                           # sub-batches in order
        a, g = acts[i], grads[i]                            # (B, 197, C)
        w = g[:, 1:, :].mean(dim=1, keepdim=True)           # channel weights from patch tokens
        cam = F.relu((w * a[:, 1:, :]).sum(-1))             # (B, 196)
        cams.append(cam)
    cams = torch.cat(cams, 0).reshape(-1, VIT_GRID, VIT_GRID).cpu().numpy()
    mx = cams.reshape(len(cams), -1).max(1)[:, None, None]
    cams_n = np.where(mx > 0, cams / np.maximum(mx, 1e-12), 0.0)    # per-patch normalisation for display
    return dict(cams=cams_n, cams_raw=cams, attn=attn.detach().cpu().numpy().ravel(),
                probs=torch.softmax(logits.detach(), 1).cpu().numpy()[0], class_idx=class_idx,
                outputs={k: v.detach() for k, v in outputs.items()})

def vit_gradcam_patches(model, patches, clin_t, attn, target_idx, k=GRADCAM_TOP_K):
    """ViT Grad-CAM for the predicted subtype on the whole bag, returned for the top-k
    attention patches at patch resolution. Display only: near-white pixels (all RGB > 235)
    are masked out and each CAM is normalised over tissue pixels only.
    Returns (top, cams (k,H,W) in [0,1], tissue masks (k,H,W) bool)."""
    import cv2
    # Parameters are frozen, so the input carries the gradient path to the hooked layer
    bag = torch.stack([patch_transforms(p) for p, _, _ in patches]).requires_grad_(True)
    res = vit_gradcam_bag(model, bag, clin_t, task='subtype', class_idx=target_idx)
    top = np.argsort(attn)[::-1][:min(k, len(patches))].copy()
    cams, masks = [], []
    for i in top:
        patch  = patches[i][0]
        cam    = cv2.resize(res["cams_raw"][i].astype(np.float32), patch.shape[1::-1],
                            interpolation=cv2.INTER_CUBIC).clip(0, None)
        tissue = ~(patch > 235).all(axis=2)
        peak   = cam[tissue].max() if tissue.any() else 0.0
        cams.append(np.where(tissue, cam / peak, 0.0) if peak > 0 else np.zeros_like(cam))
        masks.append(tissue)
    return top, np.stack(cams).astype(np.float32), np.stack(masks)

def _overlay(image, heat, mask=None, alpha=0.45):
    import cv2
    heat_u8  = np.uint8(np.clip(heat, 0, 1) * 255)
    heat_rgb = cv2.cvtColor(cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    blended  = cv2.addWeighted(image, 1 - alpha, heat_rgb, alpha, 0)
    if mask is None:
        return blended
    return np.where(mask[..., None], blended, image)

def build_explanations(display_img, scale, patches, attn, top, cams, masks=None):
    """Project patch-level attention and Grad-CAM back onto the display image.
    `masks` (optional, per top patch): only these pixels get the Grad-CAM colour."""
    import cv2
    h, w   = display_img.shape[:2]
    ps     = max(1, int(round(PATCH_SIZE * scale)))
    attn_m = np.zeros((h, w), np.float32)
    cov    = np.zeros((h, w), bool)
    a_norm = (attn - attn.min()) / (attn.max() - attn.min() + 1e-12)
    for (_, y, x), a in zip(patches, a_norm):
        ys, xs = int(y * scale), int(x * scale)
        attn_m[ys:ys + ps, xs:xs + ps] = a
        cov[ys:ys + ps, xs:xs + ps]    = True

    cam_m   = np.zeros((h, w), np.float32)
    cam_cov = np.zeros((h, w), bool)
    for j, (idx, cam) in enumerate(zip(top, cams)):
        _, y, x = patches[idx]
        ys, xs  = int(y * scale), int(x * scale)
        tile    = cv2.resize(cam.astype(np.float32), (ps, ps), interpolation=cv2.INTER_LINEAR)
        hh, ww  = cam_m[ys:ys + ps, xs:xs + ps].shape
        cam_m[ys:ys + hh, xs:xs + ww]   = tile[:hh, :ww]
        if masks is None:
            cam_cov[ys:ys + hh, xs:xs + ww] = True
        else:
            m = cv2.resize(masks[j].astype(np.uint8), (ps, ps), interpolation=cv2.INTER_NEAREST) > 0
            cam_cov[ys:ys + hh, xs:xs + ww] = m[:hh, :ww]

    gallery = []
    for j, (idx, cam) in enumerate(zip(top, cams)):
        patch = patches[idx][0]
        tile  = cv2.resize(cam.astype(np.float32), patch.shape[1::-1], interpolation=cv2.INTER_LINEAR)
        gallery.append({"patch": patch,
                        "overlay": _overlay(patch, tile, None if masks is None else masks[j]),
                        "attn": float(attn[idx]), "rank": len(gallery) + 1})

    return _overlay(display_img, attn_m, cov), _overlay(display_img, cam_m, cam_cov), gallery

# ── LLM Summary ───────────────────────────────────────────────────────────────
def validation_note():
    """One-line statement of test-set performance (from results/about_numbers.json)."""
    p = ACTIVE_PERFORMANCE
    if not p:
        return "Test-set performance: not available (results/about_numbers.json missing)."
    return (f"Test-set performance ({BACKBONE_NAME}): ER AUC {p['ER AUC']:.2f}, PR AUC {p['PR AUC']:.2f}, "
            f"HER2 AUC {p['HER2 AUC']:.2f}, subtype accuracy {p['subtype accuracy']:g}% (AUC {p['subtype AUC']:.2f}).")

def subtype_tie_flag(subtype_probs):
    """Flag text if the subtype probabilities are too low or too close to call, else None."""
    if not subtype_probs:
        return None
    top, second = sorted(subtype_probs.values(), reverse=True)[:2]
    if top < SUBTYPE_TIE_MAX_PROB or top - second < SUBTYPE_TIE_MIN_GAP:
        return (f"Subtype probabilities are nearly tied (top: {top:g}%, second: {second:g}%); "
                "the predicted subtype is indeterminate.")
    return None

def attention_share_note(attn_vals, k=ATTN_SHARE_TOP_K):
    """'Top-k patches carry X% of total attention (N patches in bag).'"""
    a = np.sort(np.asarray(attn_vals, dtype=np.float64))[::-1]
    share = 100 * a[:k].sum() / a.sum() if a.sum() > 0 else 0.0
    return f"Top-{min(k, len(a))} patches carry {share:.1f}% of total attention ({len(a)} patches in bag)."

def clinical_consistency_flags(subtype, surrogate, ki67, hist_grade, er_c=None, pr_c=None,
                               subtype_probs=None):
    """Combinations of model outputs and clinical inputs that a clinician should double-check."""
    flags = []
    tie = subtype_tie_flag(subtype_probs)
    if tie:
        flags.append(tie)
    if surrogate and surrogate != subtype:
        flags.append(f"The predicted subtype ({subtype}) disagrees with the subtype implied by the "
                     f"predicted receptor profile ({surrogate}).")
    if ki67 is not None and hist_grade:
        if hist_grade == 3 and ki67 < 14:
            flags.append(f"Grade 3 tumour with low Ki-67 ({ki67:g}%) is an unusual combination; "
                         "verify the Ki-67 count/sampling and the histological grade.")
        elif hist_grade == 1 and ki67 > 30:
            flags.append(f"Grade 1 tumour with high Ki-67 ({ki67:g}%) is an unusual combination; "
                         "verify the Ki-67 count/sampling and the histological grade.")
    if subtype == "Luminal A" and (hist_grade == 3 or (ki67 is not None and ki67 > 20)):
        flags.append("A Luminal A prediction alongside high-grade or high-proliferation features "
                     "should prompt consideration of Luminal B.")
    for name, p in (("ER", er_c), ("PR", pr_c)):
        if p is not None and 40 <= p <= 60:
            flags.append(f"{name} probability ({p}%) is close to 50%, so the predicted {name} "
                         "status is indeterminate.")
    return flags

def receptor_subtype_agreement(subtype, er, pr, her2):
    """Fixed-rule check of the predicted subtype against the predicted receptors.
    Triple Negative = ER-, PR-, HER2-; Luminal A/B = (ER+ or PR+) and HER2-; HER2(+) = HER2+.
    Returns 'agrees', 'partly disagrees (...)' or 'disagrees (...)'."""
    pos = lambda s: s == "Positive"
    if subtype == "Triple Negative":
        checks = [(not pos(er), "ER is predicted Positive"),
                  (not pos(pr), "PR is predicted Positive"),
                  (not pos(her2), "HER2 is predicted Positive")]
        expected = "ER-, PR- and HER2-"
    elif subtype in ("Luminal A", "Luminal B"):
        checks = [(pos(er) or pos(pr), "ER and PR are both predicted Negative"),
                  (not pos(her2), "HER2 is predicted Positive")]
        expected = "ER+ or PR+, with HER2-"
    elif subtype == "HER2(+)":
        checks = [(pos(her2), "HER2 is predicted Negative")]
        expected = "HER2+"
    else:
        return "not assessable"
    failed = [why for ok, why in checks if not ok]
    if not failed:
        return "agrees"
    detail = f"{'; '.join(failed)}; {subtype} expects {expected}"
    return f"{'disagrees' if len(failed) == len(checks) else 'partly disagrees'} ({detail})"

# Home-page review priority: ranks saved cases for clinician REVIEW, not treatment urgency.
REVIEW_TUMOUR_MM      = 50    # tumour size above this counts as a high-risk feature (T3)
REVIEW_HIGH_SCORE     = 7     # score >= this -> High review priority
REVIEW_MEDIUM_SCORE   = 4     # score >= this -> Medium

def review_priority(case):
    """(level, score, [(reason, kind)]) for one saved case, from clinician-entered features
    (kind 'risk', 2 points each), model-consistency checks ('check', 1 point) and
    workflow gaps ('todo', 1 point)."""
    def num(v):
        return None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)
    grade, ki67, size = num(case.get("hist_grade")), num(case.get("ki67")), num(case.get("tumour_size"))
    nodes, subtype    = str(case.get("lymph_nodes") or ""), case.get("molecular_subtype")
    reasons = []
    if nodes.startswith("N+"):
        reasons.append((f"Node positive {nodes[2:]}", "risk"))
    if size is not None and size > REVIEW_TUMOUR_MM:
        reasons.append((f"Tumour {size:g} mm", "risk"))
    if grade == 3:
        reasons.append(("Grade 3", "risk"))
    if ki67 is not None and ki67 > 20:
        reasons.append((f"Ki-67 {ki67:g}%", "risk"))
    agreement = receptor_subtype_agreement(subtype, case.get("er_status"),
                                           case.get("pr_status"), case.get("her2_status"))
    if agreement not in ("agrees", "not assessable"):
        reasons.append(("Subtype vs receptors mismatch", "check"))
    conf = num(case.get("confidence"))
    if conf is not None and conf < SUBTYPE_TIE_MAX_PROB:
        reasons.append((f"Low subtype probability ({conf:g}%)", "check"))
    if ki67 is not None and ((grade == 3 and ki67 < 14) or (grade == 1 and ki67 > 30)):
        reasons.append(("Unusual grade / Ki-67 combination", "check"))
    if subtype in ("Triple Negative", "HER2(+)"):
        reasons.append((f"Predicted {subtype}: confirm by IHC", "check"))
    if not case.get("has_report"):
        reasons.append(("No report generated", "todo"))
    score = sum(2 if kind == "risk" else 1 for _, kind in reasons)
    level = ("High" if score >= REVIEW_HIGH_SCORE else
             "Medium" if score >= REVIEW_MEDIUM_SCORE else "Routine")
    return level, score, reasons

def _facts_text(d, indent=""):
    """Render the facts dict as an indented plain-text list for the prompt."""
    out = []
    for k, v in d.items():
        if isinstance(v, dict):
            out.append(f"{indent}- {k}:")
            out.append(_facts_text(v, indent + "    "))
        elif isinstance(v, list):
            out.append(f"{indent}- {k}: " + ("none" if not v else ""))
            out.extend(f"{indent}    * {x}" for x in v)
        else:
            out.append(f"{indent}- {k}: {v}")
    return "\n".join(out)

# ── Report content (shared by both PDFs, the on-screen preview and the AI prompt) ─────────────
# Plain reliability label per receptor, from the deployed model's TEST-set AUC (about_numbers.json)
RELIABILITY_HIGHER_AUC   = 0.80   # AUC at or above this -> "higher"
RELIABILITY_MODERATE_AUC = 0.75   # AUC at or above this -> "moderate"; below -> "low"
RELIABILITY_RULE = (f"Reliability: higher = test AUC {RELIABILITY_HIGHER_AUC:.2f} or more; moderate = "
                    f"{RELIABILITY_MODERATE_AUC:.2f} to {RELIABILITY_HIGHER_AUC:.2f}; low = below "
                    f"{RELIABILITY_MODERATE_AUC:.2f}, or a probability within {MARKER_INDETERMINATE_BAND} "
                    "points of 50%.")
OVERALL_CONFIDENCE_RULE = (f"Overall confidence: very low if the top subtype is below {SUBTYPE_TIE_MAX_PROB}% or "
                           f"within {SUBTYPE_TIE_MIN_GAP} points of the runner-up; otherwise low below 60%, "
                           "moderate below 80%, higher from 80%.")
PROBABILITY_NOTE = ("Probabilities are raw, uncalibrated model outputs for the predicted class, not the chance "
                    "that the prediction is correct.")

def marker_reliability(task, prob):
    """'higher' / 'moderate' / 'low' for ER, PR or HER2: the test AUC of the deployed model
    (results/about_numbers.json), downgraded to 'low' when this case's probability is near 50%."""
    m = active_metrics()
    if not m or (prob is not None and abs(prob - 50) <= MARKER_INDETERMINATE_BAND):
        return "low"
    auc = m[task]["auc"]
    return "higher" if auc >= RELIABILITY_HIGHER_AUC else "moderate" if auc >= RELIABILITY_MODERATE_AUC else "low"

def _ranked_subtypes(subtype, conf, subtype_probs):
    probs = subtype_probs or {subtype: conf}
    return sorted(((k, float(v)) for k, v in probs.items() if v is not None), key=lambda kv: -kv[1])

def overall_confidence(subtype, conf, subtype_probs):
    """(level, one-line sentence) for the subtype call: top probability and margin to the runner-up."""
    ranked = _ranked_subtypes(subtype, conf, subtype_probs)
    (top_n, top_p), run = ranked[0], (ranked[1] if len(ranked) > 1 else None)
    if subtype_tie_flag(subtype_probs):
        level = "very low (indeterminate)"
    else:
        level = "low" if top_p < 60 else "moderate" if top_p < 80 else "higher"
    line = f"Overall confidence: {level}. {top_n} {top_p:.1f}%"
    line += (f", {top_p - run[1]:.1f} percentage points ahead of {run[0]} ({run[1]:.1f}%)." if run else ".")
    return level, line

def ki67_subtype_note(subtype, ki67):
    """Fixed-rule comparison of Ki-67 with the study's subtype definitions (Luminal A <= 20% < Luminal B)."""
    if ki67 is None:
        return "Ki-67 was not provided, so it cannot be compared with the subtype."
    if subtype == "Luminal A":
        return (f"Ki-67 {ki67:g}% is within the study's Luminal A range (20% or less)." if ki67 <= 20 else
                f"Ki-67 {ki67:g}% is above the study's Luminal A cut-off (20%); by the study's labelling rule "
                "it would point to Luminal B.")
    if subtype == "Luminal B":
        return (f"Ki-67 {ki67:g}% is within the study's Luminal B range (above 20%)." if ki67 > 20 else
                f"Ki-67 {ki67:g}% is at or below the study's Luminal B cut-off (20%); by the study's labelling "
                "rule it would point to Luminal A.")
    return f"Ki-67 is not part of the {subtype} definition used in this study."

def _clinical_values(d):
    """Display value per clinical feature (None = not provided, so the training average was used)."""
    ln = d.get("lymph_nodes")
    return {"age":          f"{float(d['age']):g} years" if d.get("age") else None,
            "tumour_size":  f"{float(d['tumour_size']):g} mm" if d.get("tumour_size") else None,
            "hist_grade":   f"{int(d['hist_grade'])}" if d.get("hist_grade") else None,
            "lymph_nodes":  ln if ln not in (None, "", "Unknown", "Not provided") else None,
            "ki67_numeric": f"{float(d['ki67']):g}%" if d.get("ki67") is not None else None}

def _receptor_agreement_sentence(subtype, er, pr, her2):
    """receptor_subtype_agreement() as a plain sentence."""
    agr = receptor_subtype_agreement(subtype, er, pr, her2)
    if agr == "agrees":
        return f"The predicted receptors agree with {subtype}."
    if agr == "not assessable":
        return "Agreement between the predicted receptors and the subtype cannot be assessed."
    return f"The predicted receptors {agr}."

def report_facts(d):
    """Every number and judgement in the report's Interpretation, computed here (never by the LLM).
    `d` holds the case: er/pr/her2 (+ _c probabilities), subtype, conf, subtype_probs, ki67, age,
    tumour_size, hist_grade, lymph_nodes and contributions."""
    subtype = d["subtype"]
    ranked  = _ranked_subtypes(subtype, d.get("conf"), d.get("subtype_probs"))
    run     = ranked[1] if len(ranked) > 1 else None
    level, _ = overall_confidence(subtype, d.get("conf"), d.get("subtype_probs"))
    surrogate = receptor_surrogate_subtype(d["er"], d["pr"], d["her2"], d.get("ki67"))
    vals = _clinical_values(d)
    towards, away, little, not_given = [], [], [], []
    image_alone = with_inputs = "not available"
    sc = (d.get("contributions") or {}).get("subtype")
    if sc and sc.get("contrib"):
        image_alone = f"{sc['reference']:.1f}% {subtype}"
        with_inputs = f"{sc['full']:.1f}% {subtype}"
        for k, v in sorted(sc["contrib"].items(), key=lambda kv: -abs(kv[1])):
            name = CLINICAL_DISPLAY[k]
            if vals.get(k) is None:
                not_given.append(f"{name} (not provided; training average used)")
            elif abs(v) < 0.05:
                little.append(f"{name} {vals[k]} ({v:+.1f} points)")
            else:
                (towards if v > 0 else away).append(f"{name} {vals[k]} ({v:+.1f} points)")
    receptors = {}
    for m in ("ER", "PR", "HER2"):
        p = d.get(f"{m.lower()}_c")
        receptors[m] = {"result": marker_status(d[m.lower()], p),
                        "probability": "not available" if p is None else f"{float(p):.1f}%",
                        "reliability": marker_reliability(m, p)}
    return {
        "predicted_subtype": f"{ranked[0][0]} ({ranked[0][1]:.1f}%)",
        "runner_up_subtype": f"{run[0]} ({run[1]:.1f}%)" if run else "not available",
        "margin_percentage_points": f"{ranked[0][1] - run[1]:.1f}" if run else "not available",
        "overall_confidence": level,
        "receptor_predictions": receptors,
        "image_alone": image_alone,
        "with_patient_inputs": with_inputs,
        "inputs_pushing_towards_predicted_subtype": towards,
        "inputs_pushing_away_from_predicted_subtype": away,
        "inputs_with_little_effect": little,
        "inputs_not_provided": not_given,
        "receptors_versus_subtype": _receptor_agreement_sentence(subtype, d["er"], d["pr"], d["her2"]),
        "subtype_implied_by_predicted_receptors_and_ki67": surrogate or "not assessable",
        "ki67_and_subtype": ki67_subtype_note(subtype, d.get("ki67")),
    }

# Section 3 of the reports: five labelled lines, written by Gemini or by the template below
INTERP_LABELS = ("What was predicted", "How sure the model is", "Image alone versus this patient's inputs",
                 "Clinical inputs that moved the prediction", "Agreement between receptors, Ki-67 and subtype")
# The AI version adds two labelled parts after the five lines; the template never has them
AI_EXTRA_LABELS = ("Patch description", "Management context")
AI_LABELS = INTERP_LABELS + AI_EXTRA_LABELS
MDT_SENTENCE = "Management is decided by the multidisciplinary team."   # last sentence of every interpretation
# Images sent to Gemini: the top-attention patches only (the PDF still shows ATTN_SHARE_TOP_K of them)
AI_PATCHES_FOR_GEMINI = 3
AI_PATCH_PX, AI_PATCH_JPEG_QUALITY = 224, 80
AI_PATCH_DISCLAIMER = ("Patch description and management context are AI-written from 3 sampled patches, not "
                       "validated for histopathology, and not a diagnosis.")
AI_TEXT_ONLY_DISCLAIMER = ("Management context is AI-written, not validated for histopathology, and not a diagnosis. "
                           "No patch images were sent for this summary.")
NO_IMAGES_PATCH_TEXT = "Not available: the patch images could not be sent, so no patch description was written."
TEXT_ONLY_SOURCE_NOTE = "text only: patch images not sent"

def template_interpretation(f):
    """The same five labelled lines as the AI interpretation, built from the facts with fixed wording."""
    sub = f["predicted_subtype"].rsplit(" (", 1)[0]
    rp  = f["receptor_predictions"]
    rec = ", ".join(f"{m} {r['result']} ({r['probability']})" for m, r in rp.items())
    l1 = (f"The model predicted {f['predicted_subtype']}"
          + (f", with {f['runner_up_subtype']} as the runner-up." if f["runner_up_subtype"] != "not available" else ".")
          + f" Receptor predictions: {rec}.")
    l2 = (f"Overall confidence is {f['overall_confidence']}"
          + (f": the top two subtypes are {f['margin_percentage_points']} percentage points apart."
             if f["margin_percentage_points"] != "not available" else ".")
          + " The probabilities are raw model outputs, not the chance that the prediction is correct.")
    if f["image_alone"] == "not available":
        l3 = "Input contributions are not available for this case."
        l4 = "Input contributions are not available for this case."
    else:
        l3 = (f"With all {N_CLIN_WORD} clinical inputs set to the training average, the same image gave {f['image_alone']}; "
              f"with this patient's inputs the model gave {f['with_patient_inputs']}.")
        parts = []
        for key, lead in (("inputs_pushing_towards_predicted_subtype", f"Towards {sub}"),
                          ("inputs_pushing_away_from_predicted_subtype", f"Away from {sub}"),
                          ("inputs_with_little_effect", "Little effect"),
                          ("inputs_not_provided", "Not provided")):
            if f[key]:
                parts.append(f"{lead}: {'; '.join(f[key])}.")
        l4 = " ".join(parts) + " These values show what the prediction relied on, not causation."
    l5 = f["receptors_versus_subtype"] + " " + f["ki67_and_subtype"]
    implied = f["subtype_implied_by_predicted_receptors_and_ki67"]
    if implied not in ("not assessable", sub):
        l5 += f" Together, the predicted receptors and Ki-67 would imply {implied}."
    # No management context in the template, but it ends with the same fixed sentence as the AI text
    return "\n".join(f"{lbl}: {txt}" for lbl, txt in zip(INTERP_LABELS, (l1, l2, l3, l4, l5))) + "\n" + MDT_SENTENCE

def parse_interpretation(text, labels=INTERP_LABELS):
    """[(label, text)] for the labelled lines in order (the five template lines by default, or AI_LABELS),
    or None if `text` lacks that structure. Text after the last label belongs to the last line."""
    if not text:
        return None
    pats = [re.compile(r"^[\s*#\-\d.)]*" + re.escape(lbl) + r"\s*[:\-]\s*(.*)$", re.I) for lbl in labels]
    items = []
    for raw in text.replace("\r", "").split("\n"):
        line = raw.strip().replace("**", "").replace("’", "'")
        if not line:
            continue
        k = len(items)
        m = pats[k].match(line) if k < len(pats) else None
        if m:
            items.append([labels[k], m.group(1).strip()])
        elif items:
            items[-1][1] = (items[-1][1] + " " + line).strip()
        else:
            return None                      # text before the first label
    if len(items) != len(labels) or any(not body for _, body in items):
        return None
    return [tuple(i) for i in items]

_NUM_RE = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")
_NAME_NUMS_RE = re.compile(r"Ki-67|HER2|ViT-S/16|ResNet-18|H&E|CDK4/6|PD-L1|BRCA1/2|BRCA1|BRCA2|PARP1", re.I)

def _unknown_numbers(text, facts):
    """Numbers in `text` that do not appear in the facts (names such as Ki-67 / HER2 are ignored)."""
    allowed = set(_NUM_RE.findall(_facts_text(facts))) | {"1", "2", "3", "4", "5"}
    return sorted(set(_NUM_RE.findall(_NAME_NUMS_RE.sub(" ", text))) - allowed)

def _interpretation_problems(text, facts):
    """[(kind, explanation)] for an AI interpretation that breaks a rule; [] if it is acceptable.
    Checks: the seven labelled parts in order, the fixed last sentence, and that every number is in the facts."""
    problems = []
    if parse_interpretation(text, AI_LABELS) is None:
        problems.append(("format", "it must be exactly seven lines, each starting with one of these labels, in "
                                   "this order: " + "; ".join(AI_LABELS)))
    if not text.rstrip().endswith(MDT_SENTENCE):
        problems.append(("ending", f'it must end with exactly this sentence: "{MDT_SENTENCE}"'))
    unknown = _unknown_numbers(text, facts)
    if unknown:
        problems.append(("numbers", "it used numbers that are not in CASE FACTS: " + ", ".join(unknown)))
    return problems

def _interpretation_prompt(facts, with_images=True):
    k = AI_PATCHES_FOR_GEMINI
    if with_images:
        seen = (f"- You also receive {k} image patches (H&E, {AI_PATCH_PX} px), the {k} tiles the model gave the most "
                f"attention. You see these {k} sampled patches only, not the whole slide, and no heatmap.")
        patch_line = (f"{AI_EXTRA_LABELS[0]}: one to three sentences describing only what is visible in the {k} patches, "
                      'in careful language ("appears", "may"). Do not claim tumour boundaries or a diagnosis. If the '
                      "patches seem inconsistent with the predicted subtype or receptor results, say so neutrally.")
    else:
        seen = "- No images were sent with this request: you have not seen the slide or any patch."
        patch_line = f"{AI_EXTRA_LABELS[0]}: write exactly: {NO_IMAGES_PATCH_TEXT}"
    return f"""You are writing the "Interpretation" section of a decision-support report for pathologists at Universiti Malaya Medical Centre (UMMC), Malaysia. A deep learning model ({BACKBONE_NAME}) analysed one breast cancer H&E slide image together with {N_CLIN_WORD} clinical inputs (age, tumour size, histological grade, lymph nodes, Ki-67).

CASE FACTS (computed by the software; these are the ONLY facts and numbers you may use):
{_facts_text(facts)}

Notes on the facts:
- image_alone is the predicted-subtype probability from the same image with all {N_CLIN_WORD} clinical inputs set to the training average. with_patient_inputs is the probability with this patient's values.
- The points next to each input are exact Shapley values: how much that input moved the predicted-subtype probability, in percentage points. They show what the prediction relied on, not causation.
- Probabilities are raw, uncalibrated model outputs.
{seen}

Write exactly seven lines, in this order. Start each line with its label exactly as written below, then a colon, then one to three short sentences in plain words for a clinician:
{INTERP_LABELS[0]}: the predicted subtype with its probability and the runner-up; the three receptor results with their probabilities.
{INTERP_LABELS[1]}: the overall_confidence and the margin in percentage points; say that the probabilities are raw model outputs.
{INTERP_LABELS[2]}: compare image_alone with with_patient_inputs, quoting both numbers. If they are "not available", say that input contributions are not available.
{INTERP_LABELS[3]}: which inputs pushed towards and which pushed away from the predicted subtype, with their points. Mention inputs_not_provided only if that list is not empty. Say that this shows reliance, not causation.
{INTERP_LABELS[4]}: state receptors_versus_subtype and ki67_and_subtype as given; if subtype_implied_by_predicted_receptors_and_ki67 differs from the predicted subtype, say so.
{patch_line}
{AI_EXTRA_LABELS[1]}: a short, general management context for the predicted subtype: name drug classes or approaches only, with no doses, no regimens and no patient-specific advice. End this line with exactly this sentence: "{MDT_SENTENCE}"

HARD RULES:
- Never override the model's predicted subtype or receptor results.
- Use only numbers that appear in CASE FACTS, copied exactly as written there; do not invent percentages or statistics.
- Never say that an input caused, drove, determines or explains the subtype; say the prediction "relied on" it.
- Do not state a stage, prognosis or survival for this patient.
- Plain text only: no markdown, bullets, headings or emoji; nothing before the first line and nothing after the final sentence."""

def gemini_patch_jpegs(gallery, k=AI_PATCHES_FOR_GEMINI):
    """JPEG bytes of the top-k attention patches (H&E only, no overlay), resized to AI_PATCH_PX and saved
    without metadata: no patient ID, file name or case ID is in the bytes. [] if there are none."""
    try:
        out = []
        for g in sorted(gallery or [], key=lambda g: g.get("rank", 0))[:k]:
            img = Image.fromarray(np.asarray(g["patch"])).convert("RGB")
            img = img.resize((AI_PATCH_PX, AI_PATCH_PX), Image.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=AI_PATCH_JPEG_QUALITY)
            out.append(buf.getvalue())
        return out
    except Exception as e:
        log.warning("Patch images for Gemini skipped: %s", type(e).__name__)
        return []

def _with_fixed_patch_line(text):
    """Text-only answers: the patch description is always the fixed 'not available' sentence."""
    items = parse_interpretation(text, AI_LABELS)
    if not items:
        return text
    return "\n".join(f"{lbl}: {NO_IMAGES_PATCH_TEXT if lbl == AI_EXTRA_LABELS[0] else body}" for lbl, body in items)

def generate_ai_summary(er, pr, her2, subtype, confidence, density, ki67,
                        er_c=0, pr_c=0, her2_c=0, age=None, tumour_size=None, hist_grade=None,
                        menopausal=None, lymph_nodes=None, family_history=False,
                        subtype_probs=None, n_patches=None, attn_vals=None, contributions=None, gallery=None):
    """Section 3 (Interpretation) of the detailed report: (text, source, error).
    Gemini writes it from report_facts and the top AI_PATCHES_FOR_GEMINI attention patches (from `gallery`).
    If the call with images fails, it is retried once without images. An answer with the wrong structure,
    without the fixed last sentence, or with numbers not in the facts is regenerated once; if it fails again,
    or every call fails, the fixed template is used. Only rule categories are logged, never the generated
    text. menopausal / n_patches etc. are accepted for old callers."""
    d = dict(er=er, pr=pr, her2=her2, subtype=subtype, conf=confidence, ki67=ki67, er_c=er_c, pr_c=pr_c,
             her2_c=her2_c, age=age, tumour_size=tumour_size, hist_grade=hist_grade, lymph_nodes=lymph_nodes,
             subtype_probs=subtype_probs, contributions=contributions)
    facts = report_facts(d)
    template = template_interpretation(facts)
    images = gemini_patch_jpegs(gallery)
    use_images, extra, problems = bool(images), "", []
    for attempt in range(2):
        text, model, err = _call_gemini(_interpretation_prompt(facts, use_images) + extra,
                                        images if use_images else None)
        if not text and use_images:
            log.warning("Gemini call with %d patch images failed (%s); retrying once without images", len(images), err)
            use_images = False
            text, model, err = _call_gemini(_interpretation_prompt(facts, False) + extra)
        if not text:
            log.error("All Gemini models failed; using template interpretation (last error: %s)", err)
            return template, TEMPLATE_SOURCE, err
        text = _strip_emoji(text).strip()
        if not use_images:
            text = _with_fixed_patch_line(text)
        problems = _interpretation_problems(text, facts)
        if not problems:
            return text, (f"Gemini API ({model})" if use_images else f"Gemini API ({model}, {TEXT_ONLY_SOURCE_NOTE})"), None
        log.warning("Gemini output (%s) rejected (%s)%s", model, ", ".join(k for k, _ in problems),
                    "; regenerating once" if attempt == 0 else "")
        extra = ("\n\nYour previous answer was rejected because " + "; and ".join(p for _, p in problems)
                 + ". Write it again and follow every rule.")
    log.error("Regenerated output still broke the rules (%s); using template interpretation",
              ", ".join(k for k, _ in problems))
    return template, TEMPLATE_SOURCE, "output rejected: " + ", ".join(k for k, _ in problems)

# Emoji / pictographs (incl. variation selectors, ZWJ, keycaps, tag sequences). Arrows,
# dashes and maths symbols are left alone; the PDF's _latin1 handles those.
EMOJI_RE = re.compile(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\u231A\u231B\u23E9-\u23F3"
                      r"\u23F8-\u23FA\uFE0E\uFE0F\u200D\u20E3\U000E0020-\U000E007F]")

def _strip_emoji(text):
    """Remove emoji from LLM text; tidies the spaces they leave behind."""
    if not text or not EMOJI_RE.search(text):
        return text
    text = EMOJI_RE.sub("", text)
    return "\n".join(re.sub(r"[ \t]{2,}", " ", line).strip() for line in text.split("\n"))

def _call_gemini(prompt, images=None):
    """Try each model in the chain; retry 429/503 with backoff. `images`: optional list of JPEG bytes,
    sent as image parts before the text prompt. Returns (text, model, last_error)."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        log.error("Gemini call skipped: GEMINI_API_KEY not set in .env")
        return None, None, "GEMINI_API_KEY not set"
    from google import genai   # imported on first use (keeps start-up fast)
    # SDK retries disabled; retries are handled below so each attempt is logged
    client = genai.Client(api_key=api_key, http_options=genai.types.HttpOptions(
        timeout=GEMINI_TIMEOUT_MS, retry_options=genai.types.HttpRetryOptions(attempts=1),
    ))
    contents = ([genai.types.Part.from_bytes(data=b, mime_type="image/jpeg") for b in images] + [prompt]
                if images else prompt)
    last_err = None
    for model in dict.fromkeys([LLM_MODEL, *FALLBACK_LLM_MODELS]):
        for attempt in range(len(GEMINI_RETRY_WAITS) + 1):
            try:
                # Generous output limit: "thinking" tokens count towards it
                resp = client.models.generate_content(
                    model=model, contents=contents,
                    config={"max_output_tokens": 8192},
                )
                text = (resp.text or "").strip()
                if not text:
                    reason = resp.candidates[0].finish_reason if resp.candidates else "no candidates"
                    raise ValueError(f"empty response (finish_reason={reason})")
                return text, model, None
            except Exception as e:
                status = getattr(e, "code", None)
                log.warning("Gemini call failed: model=%s attempt=%d exception=%s status=%s message=%s",
                            model, attempt + 1, type(e).__name__, status, e)
                last_err = f"{model}: {status or type(e).__name__}"
                if status in GEMINI_RETRYABLE and attempt < len(GEMINI_RETRY_WAITS):
                    time.sleep(GEMINI_RETRY_WAITS[attempt])
                    continue
                break   # 400/403/404, timeouts and other errors: move to the next model
    return None, None, last_err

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

class _ReportPDF:
    """Shared layout for the simple and the detailed report (A4, Helvetica, Latin-1 text)."""
    M = 12

    def __init__(self, subtitle, compact=False):
        from fpdf import FPDF, FontFace   # imported on first use (keeps start-up fast)
        self.compact = compact            # simple report: tighter spacing so it fits on one page
        self.M = 10 if compact else 12
        self.pdf = pdf = FPDF(format="A4")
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
        ki67, grade, fh = d.get("ki67"), d.get("hist_grade"), d.get("family_history")
        dens = d.get("density")
        fields = [
            ("Case ID", d.get("case_id") or d.get("file") or "N/A"), ("Patient ID", d.get("patient_id") or "N/A"),
            ("Date", time.strftime("%Y-%m-%d %H:%M")), ("Reviewing clinician", clinician or "______________"),
            ("Age", f"{int(d['age'])} years" if d.get("age") else "Not provided"),
            ("Tumour size", f"{int(d['tumour_size'])} mm" if d.get("tumour_size") else "Not provided"),
            ("Histological grade", {1: "Grade 1 (well diff.)", 2: "Grade 2 (moderately diff.)",
                                    3: "Grade 3 (poorly diff.)"}.get(grade, str(grade)) if grade else "Not provided"),
            ("Ki-67", "Not provided" if ki67 is None else
                      f"{ki67:g}% ({'high' if ki67 > 20 else 'borderline' if ki67 >= 14 else 'low'})"),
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
        notes = [her2_caution() + " Confirm HER2 with IHC (ISH if 2+).", "Ki-67: " + SUBTYPE_NOT_IMAGE_ONLY]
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

def _split_summary(summary):
    """Split the LLM/template summary into (section title, [short paragraphs])."""
    sections, title, lines = [], None, []
    for line in summary.replace("\r", "").split("\n"):
        line = line.strip().strip("*#").strip()
        if re.match(r"^\d\.\s+[A-Z][A-Z &/-]+$", line):
            if title or lines:
                sections.append((title, lines))
            title, lines = line, []
        elif line:
            lines.append(line)
    sections.append((title, lines))

    out = []
    for t, ls in sections:
        paras = []
        for line in ls:
            # Break long lines into paragraphs of ~2 sentences
            sents = re.split(r"(?<=[.!?])\s+(?=[A-Z])", line)
            for i in range(0, len(sents), 2):
                paras.append(" ".join(sents[i:i + 2]))
        out.append((t, paras))
    return out

def _latin1(text):
    """Core PDF fonts are latin-1 only; LLM text often contains dashes/symbols."""
    for a, b in {"—": "-", "–": "-", "≥": ">=", "≤": "<=", "→": "->", "•": "-",
                 "“": '"', "”": '"', "‘": "'", "’": "'", "…": "...", "×": "x", "≈": "~"}.items():
        text = text.replace(a, b)
    return text.encode("latin-1", "replace").decode("latin-1")

# ── Helpers ────────────────────────────────────────────────────────────────────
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
    """Workflow progress: 1 Clinical data > 2 Upload slide > 3 Results (current step in the gradient)."""
    parts = []
    for i, label in enumerate(("Clinical data", "Upload slide", "Results"), 1):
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


def marker_status(status, prob):
    """'Positive' / 'Negative', or 'Indeterminate' if the probability is within 50 +/- band."""
    if prob is not None and abs(prob - 50) <= MARKER_INDETERMINATE_BAND:
        return "Indeterminate"
    return status

def case_flags(data):
    """On-screen flags: the same consistency flags that the PDF and the AI summary use, plus the
    low-tissue flag (5 to TILE_MIN_TILES-1 tissue tiles), so it is counted in "Flags to review"."""
    flags = clinical_consistency_flags(data["subtype"], data.get("surrogate"), data.get("ki67"),
                                       data.get("hist_grade"), data.get("er_c"), data.get("pr_c"),
                                       data.get("subtype_probs"))
    if data.get("low_tissue"):
        flags = flags + [LOW_TISSUE_WARNING]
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
               *[f"{m}: {r['result']} ({r['probability']}), reliability {r['reliability']}." for m, r in rp.items()],
               conf_line]
    sections = [("Summary", summary)]
    flags = _report_flags(data)
    if flags:
        sections.append(("Flags to review", flags))
    sections += [
        ("Interpretation", [f"{lbl}: {txt}" for lbl, txt in parse_interpretation(template_interpretation(facts))]),
        ("Recommended confirmation", list(CONFIRMATION_ITEMS)),
        ("Model performance and limitations", [validation_note(), her2_caution(), "Ki-67: " + SUBTYPE_NOT_IMAGE_ONLY,
                                               PROBABILITY_NOTE]),
    ]
    return sections

def create_simple_pdf_report(data, clinician):
    """One-page A4 'simple' report: the detailed report's sections 1, 2, 3 (fixed template, no LLM
    text), 7, 8 and 9. Heatmaps, the checklist and the contributions table are in the detailed report."""
    r = _ReportPDF("Simple report", compact=True)
    r.case_details(data, clinician)
    r.summary_box(data, _report_flags(data))
    r.interpretation(parse_interpretation(template_interpretation(report_facts(data))),
                     "fixed template (no AI text in the simple report)")
    r.confirmation()
    r.performance(compact=True)
    r.signoff("Heatmaps, the pathologist review checklist and the input contributions table are in the "
              "detailed report.")
    return r.output()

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
    start_model_preload()   # model loads in the background while the user signs in

def login_card():
    # One centred glass card; sign-up replaces the sign-in contents inside the same card
    with st.container(key="login_card"):
        render_logo("210px", "login")
        if st.session_state.get("auth_view") == "signup":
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
            if st.button("Login", type="primary", icon=":material/login:", use_container_width=True):
                if not uid or not pwd:
                    st.error("Please enter your Staff ID and Password.")
                    return
                user = authenticate(uid, pwd)
                if user:
                    st.session_state.update(auth=True, user=user, page="Home")
                    st.rerun()
                else:
                    st.error("Invalid Staff ID or Password. Please try again.")
            if st.button("Create account", type="secondary", use_container_width=True):
                st.session_state["auth_view"] = "signup"
                st.rerun()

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
            ok = st.form_submit_button("Change password", type="primary", use_container_width=True)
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
        if st.button("Log out", use_container_width=True, key="force_pw_logout"):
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
        submitted = st.form_submit_button("Create account", type="primary", use_container_width=True)
    if submitted:
        ok, msg = create_account(full_name, username, password, confirm, role)
        if ok:
            st.session_state.update(auth_view="login", signup_msg=msg)
            st.rerun()
        st.error(msg)
    if st.button("Back to login", use_container_width=True):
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
    feat = "ViT" if MODEL_BACKBONE == "vit" else "ResNet-18"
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

REL_COLOURS = {"higher": "#2E9E6B", "moderate": "#E8A23A", "low": "#C62828"}

def _about_performance(A, act):
    import altair as alt
    import plotly.graph_objects as go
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
                  f'<span class="rel rel-{rel}">Reliability: {rel}</span></div>')
    st.markdown(f'<div class="tiles">{tiles}</div>', unsafe_allow_html=True)
    if det:
        b = det["bootstrap"]
        st.caption(f"{RELIABILITY_RULE.split(', or a probability')[0]}. Intervals: {b['interval']} bootstrap, "
                   f"{b['resamples']:,} resamples of the {A['dataset']['test']} test patients.")

    # 2. Accuracy per backbone with the majority-class baseline, and per-subtype F1
    acc_df = pd.DataFrame([{"Task": t, "Backbone": b, "Accuracy": 100 * met[b][t]["acc"]} for b in bbs for t in tasks])
    bars = alt.Chart(acc_df).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=alt.X("Task:N", sort=tasks, title=None, axis=alt.Axis(labelAngle=0, labelFontSize=13)),
        xOffset=alt.XOffset("Backbone:N", sort=bbs),
        y=alt.Y("Accuracy:Q", scale=alt.Scale(domain=[0, 100]), title="Test accuracy (%)"),
        color=alt.Color("Backbone:N", sort=bbs, title=None,
                        scale=alt.Scale(domain=bbs, range=["#F2B8CE", "#1FA39A", "#C2185B"][-len(bbs):]),
                        legend=alt.Legend(orient="top")),
        tooltip=["Backbone", "Task", alt.Tooltip("Accuracy:Q", format=".1f", title="Accuracy (%)")])
    layers = [bars]
    if det:
        base_df = pd.DataFrame([{"Task": t, "Majority baseline": 100 * det["tasks"][t]["majority_baseline_acc"]}
                                for t in tasks if t in det["tasks"]])
        layers.append(alt.Chart(base_df).mark_tick(color="#2B2233", thickness=3, size=70).encode(
            x=alt.X("Task:N", sort=tasks), y="Majority baseline:Q",
            tooltip=["Task", alt.Tooltip("Majority baseline:Q", format=".1f", title="Majority baseline (%)")]))
    chart = alt.layer(*layers).properties(height=300).configure_axis(
        labelColor="#4A3645", titleColor="#4A3645", gridColor="#F6E9EF", domainColor="#EBC6D6"
    ).configure_legend(labelColor="#4A3645").configure_view(stroke=None)
    c1, c2 = st.columns([1.2, 1])
    with c1:
        with st.container(border=True):
            st.markdown("**Test accuracy per backbone**")
            st.altair_chart(chart, use_container_width=True)
            if det:
                bl = ", ".join(f"{t} {100 * det['tasks'][t]['majority_baseline_acc']:.1f}%" for t in tasks)
                st.caption(f"Dark tick = majority baseline: accuracy from always predicting the most common class "
                           f"among the test patients ({bl}). A bar near its tick means accuracy alone shows little; "
                           "use AUC.")
    with c2:
        with st.container(border=True):
            st.markdown(f"**Per-subtype {term('F1')} ({act})**", unsafe_allow_html=True)
            if det:
                sf = det["subtype_f1"]
                names = list(sf)
                fig = go.Figure(go.Bar(
                    y=[f"{n} ({sf[n]['f1']:.2f})" for n in names], x=[sf[n]["f1"] for n in names], orientation="h",
                    marker_color=[SUBTYPE_COLOURS.get(n, "#C2185B") for n in names],
                    error_x=dict(type="data", symmetric=False, color="#4A3645", thickness=1.6, width=6,
                                 array=[sf[n]["ci"][1] - sf[n]["f1"] for n in names],
                                 arrayminus=[sf[n]["f1"] - sf[n]["ci"][0] for n in names]),
                    hovertemplate="%{y}: F1 %{x:.3f}<extra></extra>"))
                fig.update_layout(height=300, margin=dict(l=0, r=10, t=6, b=30), plot_bgcolor="rgba(0,0,0,0)",
                                  paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#2B2233", family="Inter"),
                                  xaxis=dict(range=[0, 1], title="F1 (whisker = 95% CI)", gridcolor="#F6E9EF"),
                                  yaxis=dict(autorange="reversed"))
                st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
            else:
                st.caption("Per-subtype figures need the saved test predictions for this backbone.")

    # 3. Confusion matrix (rows = true class)
    if det:
        cm = det["subtype_confusion"]
        z, labs = cm["rows_true_cols_pred"], cm["labels"]
        h1, h2 = st.columns([1.2, 1])
        with h1:
            with st.container(border=True):
                st.markdown(f"**Subtype confusion matrix ({act}, {A['dataset']['test']} test patients)**")
                fig = go.Figure(go.Heatmap(z=z, x=labs, y=labs, colorscale="Blues", showscale=False,
                                           text=z, texttemplate="%{text}", textfont=dict(size=15),
                                           hovertemplate="True %{y}, predicted %{x}: %{z}<extra></extra>"))
                fig.update_layout(height=330, margin=dict(l=0, r=0, t=6, b=0), paper_bgcolor="rgba(0,0,0,0)",
                                  font=dict(color="#2B2233", family="Inter"),
                                  xaxis=dict(title="Predicted", side="bottom"),
                                  yaxis=dict(title="True", autorange="reversed"))
                st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        with h2:
            bal = A.get("class_balance_test", {})
            rows = "".join(f'<div class="sbar-row"><span>{html.escape(k)}</span><div class="bar"><span style="width:{v}%;'
                           f'background:{"#E8A23A" if k.startswith("HER2") else SUBTYPE_COLOURS.get(k, "#C2185B")};">'
                           f'</span></div><span class="sbar-val">{v:.1f}%</span></div>' for k, v in bal.items())
            h = met[act].get("HER2", {})
            called = (f"At the 0.5 threshold {act} called {h['n_pred_pos']} test patients HER2-positive; "
                      f"{h['n_true_pos']} were." if "n_pred_pos" in h else "")
            st.markdown(f'<div class="card"><h4>Test-set class balance</h4>{rows}'
                        f'<p style="margin-top:10px;font-size:.84rem;color:#6B5566;">{called} '
                        f'{html.escape(SUBTYPE_NOT_IMAGE_ONLY)}</p></div>', unsafe_allow_html=True)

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

    # Evidence that the explanations are sound (numbers from about_numbers.json)
    dl, sc = (A or {}).get("deletion"), (A or {}).get("shap_check")
    if dl or sc:
        st.markdown(section_title("Checks on the explanations", "check", 10), unsafe_allow_html=True)
        cards = ""
        if dl:
            cards += (f'<div class="card"><h4>Deletion test ({dl["patients"]} test patients)</h4>'
                      f'<div class="test-num">{dl["gradcam_drop"]:.3f} vs {dl["random_drop"]:.3f}</div>'
                      f'<p>Probability drop when the Grad-CAM regions are masked, against random regions. Grad-CAM '
                      f'had the larger effect in {dl["gradcam_wins"]} of {dl["patients"]} patients. The regions '
                      'matter to the model; that does not make them tumour.</p></div>')
        if sc:
            cards += (f'<div class="card"><h4>Input contributions vs the SHAP library: {sc["result"]}</h4>'
                      f'<div class="test-num">max difference {sc["max_diff_pp"]} points</div>'
                      f'<p>{sc["values"]} values compared ({sc["cases"]} cases &times; {sc["tasks"]} tasks &times; '
                      f'{sc["inputs"]} clinical inputs) with {sc["library"]}, image held fixed. '
                      'This checks the arithmetic, not whether the model is right.</p></div>')
        st.markdown(f'<div class="test-grid">{cards}</div>', unsafe_allow_html=True)

def main_portal():
    import cv2
    import plotly.express as px
    import plotly.graph_objects as go
    inject_theme_css("main")
    model, model_err = load_model()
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
            if st.button(pg_name, key=f"nav_{pg_key}", icon=icon, use_container_width=True,
                         type="primary" if is_active else "secondary"):
                st.session_state["page"] = pg_key
                st.rerun()

        st.markdown("---")
        if model is not None:
            st.markdown(f'<div class="status-pill status-ok"><span class="status-dot"></span>'
                        f'<div>AI model loaded<div class="status-sub">{BACKBONE_NAME} &middot; '
                        f'weights verified</div></div></div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="status-pill status-err"><span class="status-dot"></span>'
                        f'<div>Model not loaded<div class="status-sub">{html.escape(str(model_err))}'
                        f'</div></div></div>', unsafe_allow_html=True)
        if stats_err:
            st.markdown(f'<div class="status-pill status-err"><span class="status-dot"></span>'
                        f'<div>Clinical stats not loaded<div class="status-sub">{html.escape(stats_err)}'
                        f'</div></div></div>', unsafe_allow_html=True)

        if st.button("New Case", icon=":material/add_circle:", use_container_width=True):
            for k in ["data","run_key","clinical",
                      "ki67_saved","patient_id_saved",
                      "age_saved","tumour_saved","grade_saved","lymph_count_saved",
                      "menopausal_saved","lymph_saved","lateral_saved","fhx_saved"]:
                st.session_state.pop(k, None)
            st.session_state["uploader_key"] += 1
            st.rerun()

        if st.button("Log Out", icon=":material/logout:", use_container_width=True):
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
                if st.button(f"Open {target}", key=f"step_{num}", icon=":material/arrow_forward:",
                             use_container_width=True):
                    st.session_state["page"] = target
                    st.rerun()
        st.markdown('<div style="height:14px"></div><div class="page-banner"><div class="page-header">Institutional Case History</div>'
                    '<div class="page-sub">Overview of analysed cases and saved reports.</div></div>',
                    unsafe_allow_html=True)
        rows = get_history(user.get("role","doctor"), user.get("staff_id",""))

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
                    st.plotly_chart(fig, use_container_width=True)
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
                    '(node positive, tumour &gt; 50 mm, grade 3, Ki-67 &gt; 20%); '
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
                st.plotly_chart(fig, use_container_width=True)
                st.caption(f"Model-predicted status across {len(latest)} patients "
                           "(latest case each). Not IHC results.")

            st.markdown('<div class="section-title" style="margin-top:18px;">All cases</div>',
                        unsafe_allow_html=True)
            subtypes = ["All"] + list(df["molecular_subtype"].unique()) if "molecular_subtype" in df else ["All"]
            flt      = st.selectbox("Filter by Subtype:", subtypes)
            disp     = df if flt == "All" else df[df["molecular_subtype"] == flt]

            display_cols = {
                "patient_id":"Patient ID","age":"Age","tumour_size":"Tumour (mm)",
                "hist_grade":"Grade","ki67":"Ki67(%)","menopausal":"Menopausal",
                "lymph_nodes":"Lymph Nodes","er_status":"ER","er_prob":"ER Prob.(%)",
                "pr_status":"PR","pr_prob":"PR Prob.(%)",
                "her2_status":"HER2","her2_prob":"HER2 Prob.(%)","molecular_subtype":"Subtype",
                "confidence":"Model Prob.(%)","model_backbone":"Model",
                "tissue_density":"Tissue Coverage","uploaded_by":"Doctor","created_at":"Date",
                "laterality":"Laterality","family_history":"Family Hx","case_id":"Case ID"
            }
            reports = disp[disp["has_report"] == 1]
            disp = disp.rename(columns=display_cols)
            disp["Report"] = disp["has_report"].map({1: "PDF", 0: "—"})
            disp["Family Hx"] = disp["Family Hx"].map({1: "Yes", 0: "No"}).fillna("No")
            # Menopausal status / laterality are no longer collected: kept in the DB, not shown here
            disp = disp.drop(columns=["prediction_id", "has_report", "Menopausal", "Laterality"], errors="ignore")
            # Each probability next to its prediction; cases saved before they were recorded stay blank
            cols = [c for c in disp.columns if c not in ("ER Prob.(%)", "PR Prob.(%)", "HER2 Prob.(%)", "Model")]
            for after, col in (("ER", "ER Prob.(%)"), ("PR", "PR Prob.(%)"), ("HER2", "HER2 Prob.(%)"),
                               ("Model Prob.(%)", "Model")):
                if col in disp.columns and after in cols:
                    cols.insert(cols.index(after) + 1, col)
                    # blank, not "None"; all text, so the column serialises cleanly (no Arrow warning)
                    disp[col] = disp[col].map(lambda v: "" if v is None or (isinstance(v, float) and np.isnan(v))
                                              else (f"{v:g}" if isinstance(v, (int, float)) else str(v)))
            st.dataframe(disp[cols], use_container_width=True, hide_index=True)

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
                hist_grade  = st.selectbox("Histological Grade (Nottingham)", [1,2,3], index=1,
                                            format_func=lambda x:{
                                                1:"Grade 1 — Well differentiated",
                                                2:"Grade 2 — Moderately differentiated",
                                                3:"Grade 3 — Poorly differentiated"
                                            }[x])
                # Menopausal status and laterality are no longer asked (not model inputs). The DB columns
                # stay; new records store NULL there and older records keep their values.
                # The model was trained on the NUMBER of metastatic nodes, not a category
                lymph_known    = st.checkbox("Lymph node count available?", value=True)
                lymph_count    = st.number_input("Number of metastatic lymph nodes", min_value=NODES_RANGE[0],
                                                 max_value=NODES_RANGE[1], value=0, step=1) if lymph_known else None
                if lymph_known:
                    hint("nodes", *NODES_RANGE)

        # Ki-67 is no longer collected. It is still one of the model's clinical inputs, so it is
        # always passed as "not provided" and imputed with the training-set mean (z = 0).
        ki67 = None
        if not lymph_known:
            st.info("Missing values are imputed with the training-set mean, as during training.")

        st.markdown("")
        patient_id = (patient_id or "").strip()
        if st.button("Save Patient Data", use_container_width=True, type="primary"):
            if not patient_id:
                st.error("Please enter a Patient ID. It cannot be blank.")
                st.stop()
            if patient_id_exists(patient_id):
                st.error(f"Patient ID {patient_id} is already in use. Please enter a different, unique Patient ID.")
                st.stop()
            st.session_state.update({
                "clinical": {
                    "age": float(age), "tumour_size_mm": float(tumour_size),
                    "hist_grade": float(hist_grade),
                    "lymph_nodes": None if lymph_count is None else float(lymph_count),
                    "ki67": None if ki67 is None else float(ki67),
                },
                "ki67_saved":        None if ki67 is None else float(ki67),
                "patient_id_saved":  patient_id,
                "age_saved":         age,
                "tumour_saved":      tumour_size,
                "grade_saved":       hist_grade,
                "menopausal_saved":  None,     # no longer collected
                "lymph_count_saved": lymph_count,
                "lymph_saved":       lymph_status(lymph_count),
                "lateral_saved":     None,     # no longer collected
                "fhx_saved":         family_history,
            })
            st.toast(f"Patient data saved (ID {patient_id}). Next: Slide Diagnosis.", icon=":material/check_circle:")

        saved_id = st.session_state.get("patient_id_saved") if st.session_state.get("clinical") else None
        with flow_ph:
            render_flow(2 if saved_id else 1)
        if saved_id:
            st.markdown(f'<div class="next-ready">{svg_icon("check", 20)}<span>Clinical data saved for '
                        f'{html.escape(str(saved_id))}. Step 2 is ready.</span></div>', unsafe_allow_html=True)
            if st.button("Continue to Slide Diagnosis", key="pd_next", icon=":material/arrow_forward:",
                         width="stretch"):
                st.session_state["page"] = "Slide Diagnosis"
                st.rerun()

    # ── SLIDE DIAGNOSIS ──
    elif pg == "Slide Diagnosis":
        st.markdown('<div class="page-banner"><div class="page-header">Slide Diagnosis</div>'
                    '<div class="page-sub">Upload an H&amp;E slide to predict ER, PR, HER2 and the '
                    'molecular subtype.</div></div>', unsafe_allow_html=True)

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
                with st.spinner("Running AI analysis — extracting patches, running inference, generating Grad-CAM..."):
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
                        slide            = load_slide(file_bytes)
                        patches          = extract_tissue_patches(slide)
                        slide.pop("full").close()   # free the full-res image early
                        density          = slide["density"]
                        feats            = extract_features(model, patches)
                        res              = run_inference(model, feats, clin, stats)
                        contributions    = compute_input_contributions(model, feats, res)   # None on error
                        if MODEL_BACKBONE == "vit":
                            top, cams, masks = vit_gradcam_patches(model, patches, res["clin_t"],
                                                                   res["attn"], res["subtype_idx"])
                        else:
                            top, cams    = gradcam_patches(model, patches, feats, res["clin_t"],
                                                           res["attn"], res["subtype_idx"])
                            masks        = None
                        disp, scale      = slide["thumb"], slide["scale"]
                        attn_map, heatmap, gallery = build_explanations(
                            disp, scale, patches, res["attn"], top, cams, masks)
                        elapsed          = time.perf_counter() - t0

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
                        case_id = f'{st.session_state["patient_id_saved"]}-{time.strftime("%Y%m%d-%H%M%S")}'
                        save_prediction(pid, case_id, res["er"], res["pr"], res["her2"],
                                        res["subtype"], res["conf"], f"{density}%",
                                        er_prob=res["er_c"], pr_prob=res["pr_c"],
                                        her2_prob=res["her2_c"], model_backbone=BACKBONE_NAME)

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
                        st.session_state["run_key"] = run_key
                        st.toast(f"Analysis complete ({len(patches)} patches, {elapsed:.1f}s)",
                                 icon=":material/check_circle:")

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
                st.markdown('<div class="magnifier-container">', unsafe_allow_html=True)
                st.image(data["img"],
                         caption=f"Specimen: {data['file']} (Hover to magnify)",
                         use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)
                st.markdown(
                    f'<div class="heatmap-legend">'
                    f'Patient: <b>{html.escape(str(data["patient_id"]))}</b> &nbsp;|&nbsp; '
                    f'Lymph Nodes: <b>{html.escape(str(data.get("lymph_nodes") or "Not provided"))}</b> &nbsp;|&nbsp; '
                    f'BRCA family history: <b>{"Yes" if data.get("family_history") else "No"}</b>'
                    f'</div>',
                    unsafe_allow_html=True
                )
                # Input contributions (Shapley) are no longer shown on screen; they are still
                # computed and used in the PDF report.

            with col_res:
                render_subtype_bars(data)
                render_subtype_reference(data["subtype"])   # flags are listed under the summary strip
                k67 = data["ki67"]
                k67_txt = "Not provided" if k67 is None else (
                    f'{k67:g}%<span class="metric-unit" style="font-size:.85rem;"> '
                    f'{"High" if k67 > 20 else "Borderline" if k67 >= 14 else "Low"}</span>')
                st.markdown(
                    f'<div style="display:flex;gap:12px;">'
                    f'<div class="metric-card" style="flex:1;"><div class="metric-label">Tissue coverage</div>'
                    f'<div class="metric-value">{data["density"]}<span class="metric-unit">%</span></div></div>'
                    f'<div class="metric-card" style="flex:1;"><div class="metric-label">Ki-67 (clinical input)</div>'
                    f'<div class="metric-value">{k67_txt}</div></div>'
                    f'</div>',
                    unsafe_allow_html=True
                )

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

        if "data" in st.session_state:
            data = st.session_state["data"]
            c1, c2, c3 = st.columns(3)
            with c1:
                st.image(data["img"], caption="Input slide", use_container_width=True)
                st.markdown(
                    '<div class="heatmap-legend"><b>Original specimen</b> as uploaded.</div>',
                    unsafe_allow_html=True
                )
            with c2:
                st.image(data["attn_map"], caption="MIL attention map (all patches)",
                         use_container_width=True)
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
                st.image(data["heatmap"], caption=f"Grad-CAM for '{data['subtype']}' (top patches)",
                         use_container_width=True)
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
            for col, g in zip(cols, data["gallery"]):
                with col:
                    st.image(g["patch"],   caption=f"#{g['rank']} attn {g['attn']:.3f}",
                             use_container_width=True)
                    st.image(g["overlay"], caption="Grad-CAM", use_container_width=True)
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
                st.plotly_chart(fig, use_container_width=True)
                st.markdown(
                    f'<div class="heatmap-legend">'
                    f'<span style="color:#DC2626;font-weight:600;">■</span> Highest attention (top patch) &nbsp;|&nbsp;'
                    f'<span style="color:#D97706;font-weight:600;">■</span> Top-{len(data["gallery"])} patches (Grad-CAM applied here) &nbsp;|&nbsp;'
                    f'<span style="color:#C2185B;font-weight:600;">■</span> Lower attention patches</div>',
                    unsafe_allow_html=True
                )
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
                with st.spinner("Writing the Interpretation section via AI..."):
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
            detailed_key = ("detailed", doc_name, data["summary"], data.get("summary_source"))
            if data["summary"] and detailed_key in pdf_cache:
                detailed_pdf = pdf_cache[detailed_key]
            elif data["summary"]:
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
                    contributions=data.get("contributions")
                )
                # Keep a copy in the DB so it can be re-downloaded from Case History
                # Hash the content, not the bytes (the PDF embeds a timestamp that changes every rerun)
                pdf_hash = hashlib.sha256(f'{doc_name}|{data["summary"]}'.encode()).hexdigest()
                if data.get("patient_db_id") and data.get("saved_pdf_hash") != pdf_hash:
                    save_report_pdf(data["patient_db_id"], detailed_pdf)
                    data["saved_pdf_hash"] = pdf_hash

            # One Gemini call per click: a click only queues a request when none is pending or
            # running, and both summary buttons are disabled while one is. The request is marked
            # as handled BEFORE the call, so a rerun during the call can never start a second one.
            def _request_summary():
                ss = st.session_state
                if ss.get("summary_req", 0) == ss.get("summary_done", 0) and not ss.get("summary_running"):
                    ss["summary_req"] = ss.get("summary_req", 0) + 1
            summary_busy = (st.session_state.get("summary_req", 0) != st.session_state.get("summary_done", 0)
                            or st.session_state.get("summary_running", False))

            # ── Buttons ──
            b1, b2 = st.columns(2)
            with b1:
                if style == "simple":
                    simple_key = ("simple", doc_name)
                    if simple_key not in pdf_cache:
                        pdf_cache[simple_key] = create_simple_pdf_report(data, doc_name)
                    st.download_button(
                        "Download PDF", data=pdf_cache[simple_key],
                        file_name=f"UMMC_Report_{data.get('case_id', data['patient_id'])}_simple.pdf",
                        mime="application/pdf", type="primary", icon=":material/download:",
                        use_container_width=True, key="dl_simple")
                elif detailed_pdf:
                    st.download_button(
                        "Download PDF", data=detailed_pdf,
                        file_name=f"UMMC_Report_{data.get('case_id', data['patient_id'])}.pdf",
                        mime="application/pdf", type="primary", icon=":material/download:",
                        use_container_width=True, key="dl_detailed")
                else:
                    st.button("Generate AI summary", type="primary", icon=":material/auto_awesome:",
                              use_container_width=True, key="gen_summary",
                              on_click=_request_summary, disabled=summary_busy)
            with b2:
                regen_label = "Regenerate summary" if data["summary"] else "Generate summary"
                st.button(regen_label, icon=":material/refresh:", use_container_width=True,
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
                if is_template:
                    st.markdown('<div class="notice notice-warn">AI summary unavailable: Gemini failed or its '
                                'text broke a report rule, so the Interpretation was written from a fixed '
                                'template using the same facts. Click Regenerate summary to try again (details '
                                'are in the app log).</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="notice notice-ok">Report generated by '
                                f'{html.escape(data.get("summary_source", "Gemini API"))}</div>',
                                unsafe_allow_html=True)

            # ── Preview ──
            meta = (f'<div class="rp-meta"><span><b>Case ID:</b> {html.escape(str(case_key))}</span>'
                    f'<span><b>Patient ID:</b> {html.escape(str(data["patient_id"]))}</span>'
                    f'<span><b>Slide file:</b> {html.escape(str(data["file"]))}</span>'
                    f'<span><b>Reviewing clinician:</b> {html.escape(doc_name) if doc_name else "______________"}</span>'
                    f'</div>')
            if style == "simple":
                body = "".join(
                    f'<h4>{html.escape(t.upper())}</h4><ul>'
                    + "".join(f"<li>{html.escape(x)}</li>" for x in bullets) + "</ul>"
                    for t, bullets in simple_report_sections(data))
                st.markdown(f'<div class="report-preview">{meta}{body}</div>', unsafe_allow_html=True)
            elif data["summary"]:
                items, src = interpretation_items(data, data["summary"], data.get("summary_source"))
                body = ('<h4>INTERPRETATION</h4>'
                        + "".join(f"<p><b>{html.escape(lbl)}:</b> {html.escape(txt)}</p>" for lbl, txt in items)
                        + f'<p style="font-size:.78rem;color:#6B5566;">Source: {html.escape(src)}. '
                          f'{html.escape(interpretation_basis(items, src))}</p>')
                disclaimer = ai_disclaimer(items, src)
                if disclaimer:
                    body += (f'<p style="font-size:.8rem;color:#6B4100;background:#FDF0D9;border:1px solid #F1CE8E;'
                             f'border-radius:8px;padding:6px 10px;"><b>Note:</b> {html.escape(disclaimer)}</p>')
                st.markdown(f'<div class="report-preview">{meta}{body}'
                            f'<h4>ALSO IN THE PDF</h4><p>Summary box with reliability labels, the top-attention '
                            f'patches with Grad-CAM (areas the model relied on, not tumour boundaries), the '
                            f'pathologist review checklist, input contributions, recommended confirmation and '
                            f'test-set performance.</p></div>', unsafe_allow_html=True)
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

# ── Run ────────────────────────────────────────────────────────────────────────
init_db_once(os.path.abspath(DB_PATH))
if "auth" not in st.session_state:
    st.session_state["auth"] = False
if not st.session_state["auth"]:
    login_screen()
elif (st.session_state.get("user") or {}).get("must_change_password"):
    change_password_screen()          # blocks every portal page until the password is changed
else:
    main_portal()
