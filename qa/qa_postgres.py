"""PostgreSQL checks for the app (persistent-db), run against a separate, empty TEST database.

Reads the connection string ONLY from the TEST_DATABASE_URL environment variable (never DATABASE_URL, .env or
st.secrets) and never prints it. Refuses to run if TEST_DATABASE_URL is the same as the app's DATABASE_URL.
Every account, patient and case it creates is named qapg<random>... and is deleted at the end, also when a check
fails or crashes.

PG1 tables exist after init_db (created automatically if missing)
PG2 sign-up creates a doctor account; login works; a wrong password is refused
PG3 a case is saved and listed in that doctor's Case History (and only their own case)
PG4 admin Case History (the real app page): every user's cases, with the "Uploaded by" column
PG5 the stored PDF reads back byte for byte

Run from the project folder (PowerShell):
    $env:TEST_DATABASE_URL = "<test database connection string>"
    .venv\\Scripts\\python qa\\qa_postgres.py
    Remove-Item Env:TEST_DATABASE_URL
Exit code: 0 all passed, 1 a check failed, 2 not run (missing setting or refused)."""
import os
import re
import secrets
import sys

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URL = os.environ.get("TEST_DATABASE_URL", "").strip()


def redact(text):
    """Remove the connection string (and its password) from any message before it is printed."""
    text = str(text)
    if URL:
        text = text.replace(URL, "<test database>")
        m = re.match(r"^[a-z0-9+]+://[^:/@]*:([^@]+)@", URL)
        if m:
            text = text.replace(m.group(1), "***")
    return re.sub(r"postgres(?:ql)?://\S+", "<connection string>", text)


def app_database_urls():
    """The app's own DATABASE_URL values (environment, .env, secrets.toml), only to refuse a match. Never printed."""
    found = [os.environ.get("DATABASE_URL", "")]
    try:
        from dotenv import dotenv_values
        found.append(dotenv_values(os.path.join(PROJ, ".env")).get("DATABASE_URL") or "")
    except Exception:
        pass
    try:
        import tomllib
        with open(os.path.join(PROJ, ".streamlit", "secrets.toml"), "rb") as f:
            found.append(str(tomllib.load(f).get("DATABASE_URL") or ""))
    except Exception:
        pass
    return {u.strip() for u in found if u and u.strip()}


if not URL:
    print("NOT RUN: TEST_DATABASE_URL is not set. Set it to a separate, empty PostgreSQL test database "
          "(never the production DATABASE_URL).")
    sys.exit(2)
if URL in app_database_urls():
    print("NOT RUN: TEST_DATABASE_URL is the same as the app's DATABASE_URL. Use a separate test database.")
    sys.exit(2)
try:
    import psycopg  # noqa: F401
except ImportError:
    print("NOT RUN: psycopg is not installed (pip install -r requirements.txt).")
    sys.exit(2)

# This process must never reach the production database or pick up the real admin list:
# app.py re-reads .env with override=True on every run, which would set DATABASE_URL and ADMIN_USERS here.
os.environ.pop("DATABASE_URL", None)
import dotenv
dotenv.load_dotenv = lambda *a, **k: False

os.chdir(PROJ)
sys.path.insert(0, PROJ)
import db as D

D.use_postgres(URL)

TAG = "qapg" + secrets.token_hex(3)
DOC, ADM = f"{TAG}_doc", f"{TAG}_adm"
PW = secrets.token_urlsafe(12)
PID_DOC, PID_ADM = f"{TAG.upper()}-D1", f"{TAG.upper()}-A1"
CASE_DOC, CASE_ADM = f"{PID_DOC}-1", f"{PID_ADM}-1"
PDF = b"%PDF-1.4\n" + secrets.token_bytes(5000) + b"\n%%EOF\n"
state = {}
results = []


def check(code, title, fn):
    try:
        ok, detail = fn()
    except Exception as e:                      # a crash is a failure with a short, redacted reason
        ok, detail = False, f"crashed: {type(e).__name__}: {redact(e)[:300]}"
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {code} {title}\n       {redact(detail)}")


def pg1():
    D.init_db()
    need = {"users": {"id", "staff_id", "password", "role"},
            "patients": {"id", "patient_id", "uploaded_by"},
            "predictions": {"id", "patient_db_id", "case_id", "confidence", "report_pdf"}}
    c = D.get_db()
    try:
        missing = {t: sorted(cols - D.table_columns(c, t)) for t, cols in need.items()}
    finally:
        c.close()
    missing = {t: m for t, m in missing.items() if m}
    return not missing, "all three tables present" if not missing else f"missing columns: {missing}"


def pg2():
    ok_d, msg_d = D.create_account("QA Doctor", DOC, PW, PW, "Clinician")
    ok_a, msg_a = D.create_account("QA Admin", ADM, PW, PW, "Clinician")
    u = D.authenticate(DOC, PW)
    wrong = D.authenticate(DOC, PW + "x")
    state["doc"], state["adm"] = u, D.authenticate(ADM, PW)
    ok = (ok_d and ok_a and u is not None and u.get("role") == "doctor" and "password" not in u
          and wrong is None and state["adm"] is not None)
    return ok, (f"accounts created={ok_d and ok_a}{'' if ok_d and ok_a else f' ({msg_d} / {msg_a})'}; "
                f"login={u is not None}; role={u and u.get('role')}; wrong password refused={wrong is None}")


def pg3():
    state["pid_doc"] = D.save_patient(PID_DOC, 55, 25, 2, None, None, "N0", None, False, DOC)
    D.save_prediction(state["pid_doc"], CASE_DOC, "Positive", "Negative", "Negative", "Luminal A", 61.25, "30%",
                      er_prob=70.5, pr_prob=40.0, her2_prob=20.0, model_backbone="ViT-S/16")
    state["pid_adm"] = D.save_patient(PID_ADM, 60, 30, 3, None, None, "N+(1-2)", None, True, ADM)
    D.save_prediction(state["pid_adm"], CASE_ADM, "Negative", "Negative", "Negative", "Triple Negative", 82.0, "40%")
    rows = D.get_history("own", DOC)
    mine = [r for r in rows if r["case_id"] == CASE_DOC]
    other = [r for r in rows if r["case_id"] == CASE_ADM]
    ok = (len(rows) == 1 and len(mine) == 1 and not other and mine[0]["patient_id"] == PID_DOC
          and float(mine[0]["confidence"]) == 61.25 and mine[0]["uploaded_by"] == DOC)
    return ok, (f"doctor's Case History rows={len(rows)}; own case listed={len(mine) == 1}; "
                f"other user's case hidden={not other}; confidence={mine[0]['confidence'] if mine else None}")


def pg4():
    if not state.get("adm") or not state.get("doc"):
        return False, "skipped: the test accounts were not created (see PG2)"
    from streamlit.testing.v1 import AppTest
    old = os.environ.get("ADMIN_USERS")
    os.environ["ADMIN_USERS"] = ADM               # only the test admin, for this process only
    try:
        admin_ok, doc_admin = D.is_admin(state["adm"]), D.is_admin(state["doc"])
        at = AppTest.from_file(os.path.join(PROJ, "app.py"), default_timeout=300)
        at.session_state["auth"] = True
        at.session_state["user"] = state["adm"]
        at.session_state["page"] = "Home"
        at.run()
        tables = [d.value for d in at.dataframe]
        exc = [redact(getattr(e, "message", e))[:200] for e in at.exception]
    finally:
        if old is None:
            os.environ.pop("ADMIN_USERS", None)
        else:
            os.environ["ADMIN_USERS"] = old
    df = next((t for t in tables if "Uploaded by" in t.columns), None)
    if df is None:
        return False, (f"no Case History table with an 'Uploaded by' column (tables={len(tables)}; "
                       f"is_admin={admin_ok}; exceptions={exc or 'none'})")
    ids = set(df["Patient ID"]) if "Patient ID" in df.columns else set()
    by = set(df["Uploaded by"])
    ok = admin_ok and not doc_admin and {PID_DOC, PID_ADM} <= ids and {DOC, ADM} <= by and not exc
    return ok, (f"is_admin: admin={admin_ok}, doctor={doc_admin}; rows on page={len(df)}; both users' cases shown="
                f"{ {PID_DOC, PID_ADM} <= ids}; 'Uploaded by' has both users={ {DOC, ADM} <= by}; "
                f"exceptions={exc or 'none'}")


def pg5():
    if not state.get("pid_doc"):
        return False, "skipped: no test case was saved (see PG3)"
    D.save_report_pdf(state["pid_doc"], PDF)
    rows = [r for r in D.get_history("own", DOC) if r["case_id"] == CASE_DOC]
    if not rows:
        return False, "the test case is missing from Case History, so its PDF could not be read"
    back = D.get_report_pdf(int(rows[0]["prediction_id"]))
    if back is None:
        return False, f"no PDF stored for the test case (has_report={rows[0]['has_report']}; get_report_pdf returned nothing)"
    same = bytes(back) == PDF
    return same and rows[0]["has_report"] == 1, (f"has_report={rows[0]['has_report']}; bytes identical={same} "
                                                 f"({len(back)} read / {len(PDF)} written)")


def cleanup():
    """Delete every row this run created (its two accounts, their patients and cases)."""
    users = (DOC, ADM)
    c = D.get_db()
    try:
        c.execute("DELETE FROM predictions WHERE patient_db_id IN "
                  "(SELECT id FROM patients WHERE uploaded_by IN (?, ?) OR patient_id IN (?, ?))",
                  users + (PID_DOC, PID_ADM))
        c.execute("DELETE FROM patients WHERE uploaded_by IN (?, ?) OR patient_id IN (?, ?)", users + (PID_DOC, PID_ADM))
        c.execute("DELETE FROM users WHERE LOWER(staff_id) IN (LOWER(?), LOWER(?))", users)
        c.commit()
        left = sum(c.execute(sql, params).fetchone()[0] for sql, params in (
            ("SELECT COUNT(*) FROM users WHERE LOWER(staff_id) IN (LOWER(?), LOWER(?))", users),
            ("SELECT COUNT(*) FROM patients WHERE uploaded_by IN (?, ?) OR patient_id IN (?, ?)",
             users + (PID_DOC, PID_ADM)),
            ("SELECT COUNT(*) FROM predictions WHERE case_id IN (?, ?)", (CASE_DOC, CASE_ADM))))
    finally:
        c.close()
    return left


print(f"PostgreSQL QA on the TEST database (run tag {TAG})")
try:
    check("PG1", "Tables exist (created on first connection)", pg1)
    check("PG2", "Create account and log in", pg2)
    check("PG3", "Case saved and listed", pg3)
    check("PG4", "Admin Case History: all users' cases + 'Uploaded by'", pg4)
    check("PG5", "Stored PDF bytes identical", pg5)
finally:
    try:
        left = cleanup()
        print(f"cleanup: test rows removed ({'none left' if left == 0 else f'{left} STILL PRESENT'})")
        if left:
            results.append(False)
    except Exception as e:
        results.append(False)
        print(f"cleanup FAILED: {type(e).__name__}: {redact(e)[:300]}")

passed = sum(results[:5])
print(f"\n{passed}/5 checks passed" + ("" if all(results) else " - see FAIL lines above"))
sys.exit(0 if results and all(results) else 1)
