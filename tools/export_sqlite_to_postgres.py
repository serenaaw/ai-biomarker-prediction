"""Copy a SQLite hospital database into the configured PostgreSQL database (accounts, cases and stored PDFs).

Usage:
    .venv\\Scripts\\python tools\\export_sqlite_to_postgres.py --sqlite path\\to\\hospital.db [--url-env DATABASE_URL]

  --sqlite    the SQLite file to copy from. It is opened READ-ONLY and never changed.
  --url-env   name of the setting that holds the PostgreSQL connection string (default DATABASE_URL; tests use
              TEST_DATABASE_URL). Read from the environment / .env / st.secrets; never printed.

Idempotent and additive: tables are created if missing; an account whose username already exists (any capitalisation)
is skipped. A case is skipped only if an identical case is already there (same case ID, time, user, Patient ID,
subtype, probability and stored PDF): older databases reuse case IDs, so the case ID alone is not unique. Duplicate
cases are matched one for one, so every source case is copied exactly once and a second run adds nothing.
Nothing is ever deleted or updated.
Password hashes are copied unchanged (same PBKDF2 format, so existing passwords keep working).
"""
import argparse, hashlib, os, sqlite3, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USER_COLS = ["staff_id", "name", "password", "role", "report_role", "full_name", "created_at", "must_change_password"]
PATIENT_COLS = ["patient_id", "age", "tumour_size", "hist_grade", "ki67", "uploaded_by", "created_at", "menopausal",
                "lymph_nodes", "laterality", "family_history"]
PRED_COLS = ["case_id", "er_status", "pr_status", "her2_status", "molecular_subtype", "confidence", "tissue_density",
             "summary", "created_at", "report_pdf", "summary_source", "summary_prompt_version", "er_prob", "pr_prob",
             "her2_prob", "model_backbone"]


def case_key(case_id, created_at, uploaded_by, patient_id, subtype, confidence, pdf):
    """Identity of one saved case, the same on SQLite and PostgreSQL (the PDF by its SHA-256)."""
    conf = None if confidence is None else round(float(confidence), 6)
    digest = hashlib.sha256(bytes(pdf)).hexdigest() if pdf is not None else ""
    return (case_id, created_at, uploaded_by, patient_id, subtype, conf, digest)


def cases_to_copy(source_keys, target_keys):
    """Indices of source cases still missing from the target, matching duplicates one for one."""
    left = Counter(target_keys)
    todo = []
    for i, k in enumerate(source_keys):
        if left[k] > 0:
            left[k] -= 1                             # this copy is already there
        else:
            todo.append(i)
    return todo


CASE_SQL = ("SELECT pr.case_id, pr.created_at, p.uploaded_by, p.patient_id, pr.molecular_subtype, pr.confidence, "
            "pr.report_pdf, p.id AS pid, pr.id AS prid FROM predictions pr JOIN patients p ON p.id = pr.patient_db_id "
            "ORDER BY pr.id")


def main():
    p = argparse.ArgumentParser(description="Copy a SQLite hospital DB into PostgreSQL (additive, idempotent).")
    p.add_argument("--sqlite", required=True)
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
    src_path = Path(a.sqlite)
    if not src_path.is_file():
        sys.exit("SQLite file not found.")
    src = sqlite3.connect(f"{src_path.resolve().as_uri()}?mode=ro", uri=True)    # read-only
    src.row_factory = sqlite3.Row
    have = {t: {r["name"] for r in src.execute(f"PRAGMA table_info({t})")} for t in ("users", "patients", "predictions")}

    db.use_postgres(url)
    db.init_db()                                     # creates the tables on first use
    dst = db.get_db()
    added = {"users": 0, "cases": 0}
    skipped = {"users": 0, "cases": 0}
    try:
        taken = {r[0].lower() for r in dst.execute("SELECT staff_id FROM users")}
        for r in src.execute("SELECT * FROM users ORDER BY id"):
            if r["staff_id"].lower() in taken:
                skipped["users"] += 1
                continue
            vals = [r[c] if c in have["users"] else None for c in USER_COLS]
            dst.execute(f"INSERT INTO users ({', '.join(USER_COLS)}) VALUES ({', '.join('?' * len(USER_COLS))})", vals)
            taken.add(r["staff_id"].lower()); added["users"] += 1
        dst.commit()

        target = [case_key(*r[:7]) for r in dst.execute(CASE_SQL).fetchall()]
        links = src.execute(CASE_SQL).fetchall()
        todo = set(cases_to_copy([case_key(*tuple(r)[:7]) for r in links], target))
        skipped["cases"] = len(links) - len(todo)
        for n, link in enumerate(links):
            if n not in todo:
                continue
            pr = src.execute("SELECT * FROM predictions WHERE id=?", (link["prid"],)).fetchone()
            pt = src.execute("SELECT * FROM patients WHERE id=?", (link["pid"],)).fetchone()
            pvals = [pt[c] if c in have["patients"] else None for c in PATIENT_COLS]
            new_pid = db.insert_returning_id(
                dst, f"INSERT INTO patients ({', '.join(PATIENT_COLS)}) VALUES ({', '.join('?' * len(PATIENT_COLS))})", pvals)
            rvals = [pr[c] if c in have["predictions"] else None for c in PRED_COLS]
            i = PRED_COLS.index("report_pdf")
            if rvals[i] is not None:
                rvals[i] = bytes(rvals[i])
            dst.execute(f"INSERT INTO predictions (patient_db_id, {', '.join(PRED_COLS)}) "
                        f"VALUES (?, {', '.join('?' * len(PRED_COLS))})", [new_pid] + rvals)
            dst.commit()                              # one case at a time: an interrupted run can simply be repeated
            added["cases"] += 1
    finally:
        dst.close(); src.close()
    print(f"users: {added['users']} added, {skipped['users']} already there; "
          f"cases: {added['cases']} added, {skipped['cases']} already there")


if __name__ == "__main__":
    main()
