"""Check that the configured PostgreSQL database works for this app, then remove the check's own rows.

Usage:
    .venv\\Scripts\\python tools\\check_postgres.py [--url-env DATABASE_URL]

With the connection string in DATABASE_URL (environment / .env / st.secrets; never printed) it:
  1. creates the tables if they do not exist,
  2. creates one throw-away account (pgcheck_<random>) through the app's own sign-up function and logs in with it,
  3. saves one case with a small PDF through the app's own save functions and reads it back,
  4. checks the stored PDF bytes are identical,
  5. deletes ONLY the rows it created (that account, its patient row and its prediction row),
and prints PASS or FAIL. Nothing else in the database is read for content, changed or deleted.
"""
import argparse, os, secrets, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description="Round-trip check of the PostgreSQL database (cleans up after itself).")
    p.add_argument("--url-env", default="DATABASE_URL")
    a = p.parse_args()
    os.chdir(ROOT); sys.path.insert(0, str(ROOT))
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=False)
    from config import get_setting
    import db
    url = (get_setting(a.url_env, "") or "").strip()
    if not url:
        sys.exit(f"{a.url_env} is not set.")
    db.use_postgres(url)
    tag = "pgcheck_" + secrets.token_hex(4)
    pw = secrets.token_urlsafe(16)
    pdf = b"%PDF-1.4\n% check_postgres " + secrets.token_bytes(64) + b"\n%%EOF\n"
    steps, pid = [], None
    try:
        db.init_db(); steps.append(("tables created / present", True))
        ok, msg = db.create_account("PG Check", tag, pw, pw, "Other"); steps.append(("create account", ok))
        user = db.authenticate(tag, pw); steps.append(("login", bool(user) and user.get("role") == "doctor"))
        pid = db.save_patient(f"{tag}-P", 50, 20, 2, None, None, "N0", None, False, tag)
        db.save_prediction(pid, f"{tag}-C", "Positive", "Negative", "Negative", "Luminal A", 61.0, "30%",
                           er_prob=70.0, pr_prob=60.0, her2_prob=80.0, model_backbone="check")
        db.save_report_pdf(pid, pdf)
        rows = db.get_history("own", tag)
        steps.append(("case saved and listed", len(rows) == 1 and rows[0]["case_id"] == f"{tag}-C"
                      and rows[0]["has_report"] == 1))
        back = db.get_report_pdf(int(rows[0]["prediction_id"])) if rows else None
        steps.append(("stored PDF bytes identical", back == pdf))
    except Exception as e:                           # type only: the message could contain connection details
        steps.append((f"error: {type(e).__name__}", False))
    finally:
        try:
            conn = db.get_db()
            try:
                if pid is not None:
                    conn.execute("DELETE FROM predictions WHERE patient_db_id=?", (pid,))
                    conn.execute("DELETE FROM patients WHERE id=? AND uploaded_by=?", (pid, tag))
                conn.execute("DELETE FROM users WHERE staff_id=?", (tag,))
                conn.commit()
                left = conn.execute("SELECT COUNT(*) FROM users WHERE staff_id=?", (tag,)).fetchone()[0]
                steps.append(("own test rows removed", left == 0))
            finally:
                conn.close()
        except Exception as e:
            steps.append((f"cleanup error: {type(e).__name__}", False))
    for name, ok in steps:
        print(f"  {'ok  ' if ok else 'FAIL'} {name}")
    print("PASS" if all(ok for _, ok in steps) else "FAIL")
    sys.exit(0 if all(ok for _, ok in steps) else 1)


if __name__ == "__main__":
    main()
