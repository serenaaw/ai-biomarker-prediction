"""Seed the demo account "demo.reviewer" (Demo Reviewer, Clinician, own cases only) with DEMO- cases.

Each manifest row is run through the same functions, in the same order, as the app's Slide Diagnosis and
Medical Report pages (load_slide -> extract_tissue_patches -> extract_features -> run_inference ->
compute_input_contributions -> vit_gradcam_patches -> build_explanations; generate_ai_summary;
create_pdf_report) and saved with the app's own db.py functions (create_account, save_patient,
save_prediction, update_summary, save_report_pdf).

Usage (run from anywhere; paths are resolved against the project folder):
    .venv\\Scripts\\python tools\\seed_demo.py --db COPY.db --manifest MANIFEST.csv --password-file FILE

  --db             SQLite file to seed (always SQLite, even if DATABASE_URL is set), or the word "postgres" to seed
                   the PostgreSQL database in DATABASE_URL. The project's real hospital.db and "postgres" are refused
                   unless --confirm-real-db "go real DB" is also given.
  --manifest       local, git-ignored CSV: patient_id, image, age, tumour_size_mm, grade, lymph_nodes, kind, report
                   patient_id   DEMO-xx (anything else is refused)
                   image        path to the slide JPG (its file name is never stored; the case stores DEMO-xx.jpg)
                   grade        1-3 or blank (blank = not recorded; imputed by the model as in training)
                   lymph_nodes  count, or blank = unknown
                   kind         "uat" (real slide + its real clinical values) or "synthetic" (clinical values
                                changed to show a feature; label "synthetic" is part of the Patient ID)
                   report       "yes" = AI-written sections (Gemini) + detailed PDF stored; "no" = case only
  --password-file  local, git-ignored file holding the demo password. Created with a random password if missing;
                   reused if present. The password is never printed.

Idempotent: cases whose Patient ID already exists for demo.reviewer are skipped; the account is created once.
A row whose AI sections cannot be written (Gemini unavailable -> fixed template) is NOT saved, so a rerun retries it.
Before the first write the target database is backed up next to it (sqlite backup API) and the backup is checked.
No password, hash, BCNB ID or answer-key value is stored, printed or kept in this file.
"""
import argparse, csv, os, re, secrets, sqlite3, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REAL_DB = ROOT / "hospital.db"
CONFIRM = "go real DB"
USERNAME, FULL_NAME, ROLE_LABEL = "demo.reviewer", "Demo Reviewer", "Clinician"
ID_RE = re.compile(r"^DEMO-[A-Z0-9-]{1,20}$")


def parse_args():
    p = argparse.ArgumentParser(description="Seed demo.reviewer with DEMO- cases (see module docstring).")
    p.add_argument("--db", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--password-file", required=True)
    p.add_argument("--confirm-real-db", default="")
    return p.parse_args()


def same_file(a, b):
    try:
        return os.path.samefile(a, b)
    except OSError:
        return Path(a).resolve() == Path(b).resolve()


def backup(db_path):
    """Online backup next to the database (hospital_backup_seed_<stamp>.db, git-ignored); checked before use."""
    db_path = Path(db_path)
    dst = db_path.with_name(f"{db_path.stem}_backup_seed_{time.strftime('%Y%m%d_%H%M%S')}.db")
    src = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
    out = sqlite3.connect(dst)
    try:
        src.backup(out)
        counts = lambda c: [c.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("users", "patients", "predictions")]
        ok = out.execute("PRAGMA quick_check").fetchone()[0] == "ok" and counts(src) == counts(out)
    finally:
        src.close(); out.close()
    if not ok:
        sys.exit(f"Backup check failed ({dst}); nothing was written.")
    return dst


def read_manifest(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    need = {"patient_id", "image", "age", "tumour_size_mm", "grade", "lymph_nodes", "kind", "report"}
    if not rows or need - set(rows[0]):
        sys.exit(f"Manifest needs columns: {sorted(need)}")
    seen = set()
    for r in rows:
        pid = r["patient_id"].strip()
        if not ID_RE.match(pid) or pid in seen:
            sys.exit(f"Refused: Patient ID {pid!r} is not a unique DEMO- ID.")
        if r["kind"] not in ("uat", "synthetic") or r["report"] not in ("yes", "no"):
            sys.exit(f"{pid}: kind must be uat|synthetic and report yes|no.")
        if r["kind"] == "synthetic" and "SYN" not in pid:
            sys.exit(f"{pid}: synthetic rows must carry SYN in the Patient ID.")
        if not Path(r["image"]).is_file():
            sys.exit(f"{pid}: image not found.")
        seen.add(pid)
    return rows


def password(path):
    path = Path(path)
    if path.exists():
        pw = path.read_text(encoding="utf-8").strip()
        if len(pw) < 8:
            sys.exit("Password file is empty or too short.")
        return pw
    pw = secrets.token_urlsafe(15)
    with open(path, "x", encoding="utf-8") as f:   # never overwrites
        f.write(pw + "\n")
    return pw


def main():
    a = parse_args()
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    pg = a.db.strip().lower() == "postgres"
    db_file = None if pg else Path(a.db)
    if pg:
        if a.confirm_real_db != CONFIRM:
            sys.exit(f'Refused: "postgres" is the hosted database. Re-run with --confirm-real-db "{CONFIRM}".')
    else:
        if not db_file.is_file():
            sys.exit("Database not found; this script never creates a new database.")
        if same_file(db_file, REAL_DB) and a.confirm_real_db != CONFIRM:
            sys.exit(f'Refused: {db_file} is the real database. Re-run with --confirm-real-db "{CONFIRM}" '
                     "after backing it up.")
    rows = read_manifest(a.manifest)

    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=True)
    import db
    if pg:
        from config import get_setting
        url = (get_setting("DATABASE_URL", "") or "").strip()
        if not url:
            sys.exit("DATABASE_URL is not set.")
        db.use_postgres(url)                            # never printed
        db.init_db()                                    # tables created on first connection
    else:
        db.use_sqlite(str(db_file.resolve()))           # this file only, whatever DATABASE_URL says
    conn = db.get_db()
    cols = {t: db.table_columns(conn, t) for t in ("users", "patients", "predictions")}
    conn.close()
    if not {"report_role", "full_name", "must_change_password"} <= cols["users"] or \
       not {"report_pdf", "summary_prompt_version", "er_prob", "model_backbone"} <= cols["predictions"]:
        sys.exit("Database schema is older than the app; open it once with the app (init_db) first.")

    if not pg:                                          # PostgreSQL: rows are only added, never changed or deleted
        print(f"backup: {backup(db_file).name}")

    # ── account (same function as the sign-up form) ──
    conn = db.get_db()
    acct = conn.execute("SELECT role, report_role, must_change_password FROM users WHERE staff_id=?", (USERNAME,)).fetchone()
    conn.close()
    if acct is None:
        pw = password(a.password_file)
        ok, msg = db.create_account(FULL_NAME, USERNAME, pw, pw, ROLE_LABEL)
        del pw
        if not ok:
            sys.exit(f"Account not created: {msg}")
        print(f"account {USERNAME}: created (doctor, clinician); password in the password file, not printed")
    else:
        print(f"account {USERNAME}: already present, unchanged")
    conn = db.get_db()
    acct = dict(conn.execute("SELECT id, staff_id, name, role, report_role, full_name, must_change_password "
                             "FROM users WHERE staff_id=?", (USERNAME,)).fetchone())
    conn.close()
    if acct["role"] != "doctor" or acct["report_role"] != "clinician" or acct["must_change_password"]:
        sys.exit(f"{USERNAME} exists with unexpected settings (role={acct['role']}, report_role={acct['report_role']}, "
                 f"must_change_password={acct['must_change_password']}); not changed, stopping.")

    # ── app modules (imported after DB_PATH is set) ──
    from config import BACKBONE_NAME, TEMPLATE_SOURCE, SUMMARY_PROMPT_VERSION
    from model import load_model, clinical_stats_or_error
    from preprocessing import load_slide, extract_tissue_patches, lymph_status, receptor_surrogate_subtype, SlideError
    from inference import extract_features, run_inference, compute_input_contributions
    from xai import vit_gradcam_patches, build_explanations
    from llm import generate_ai_summary, review_priority, overall_confidence
    from pdf_report import create_pdf_report
    from ai_report import parse_ai_summary
    from ui.components import case_flags
    model, err = load_model()
    stats, serr = clinical_stats_or_error()
    if model is None or stats is None:
        sys.exit(f"Model or clinical stats not loaded: {err or serr}")
    doc_name = db.reviewing_clinician(acct)

    def num(v, cast=float):
        v = (v or "").strip()
        return None if v == "" else cast(float(v))

    out = []
    for r in rows:
        pid = r["patient_id"].strip()
        conn = db.get_db()
        owners = {o[0] for o in conn.execute("SELECT uploaded_by FROM patients WHERE UPPER(TRIM(patient_id))=?", (pid.upper(),))}
        conn.close()
        if owners:
            out.append((pid, r["kind"], "skipped: already present" if owners == {USERNAME}
                        else "REFUSED: ID used by another account", None))
            continue
        age, size, grade, nodes = num(r["age"]), num(r["tumour_size_mm"]), num(r["grade"], int), num(r["lymph_nodes"])
        clin = {"age": age, "tumour_size_mm": size, "hist_grade": None if grade is None else float(grade),
                "lymph_nodes": nodes, "ki67": None}
        t0 = time.perf_counter()
        try:
            slide = load_slide(Path(r["image"]).read_bytes())
            patches = extract_tissue_patches(slide)
            slide.pop("full").close()
            feats = extract_features(model, patches)
            res = run_inference(model, feats, clin, stats)
            contributions = compute_input_contributions(model, feats, res)
            top, cams, masks = vit_gradcam_patches(model, patches, res["clin_t"], res["attn"], res["subtype_idx"], feats=feats)
            attn_map, heatmap, gallery = build_explanations(slide["thumb"], slide["scale"], patches, res["attn"], top, cams, masks)
        except SlideError as e:
            out.append((pid, r["kind"], f"slide refused: {e}", None)); continue
        elapsed = time.perf_counter() - t0
        case_id = f"{pid}-{time.strftime('%Y%m%d-%H%M%S')}"
        data = {"er": res["er"], "pr": res["pr"], "her2": res["her2"], "er_c": res["er_c"], "pr_c": res["pr_c"],
                "her2_c": res["her2_c"], "subtype": res["subtype"], "conf": res["conf"],
                "subtype_probs": res["subtype_probs"], "contributions": contributions,
                "surrogate": receptor_surrogate_subtype(res["er"], res["pr"], res["her2"], None),
                "density": slide["density"], "file": f"{pid}.jpg", "case_id": case_id, "ki67": None,
                "age": age, "tumour_size": size, "hist_grade": grade, "patient_id": pid,
                "lymph_nodes": lymph_status(nodes), "family_history": False, "gallery": gallery,
                "attn_vals": res["attn"].tolist(), "n_patches": len(patches), "low_tissue": slide["low_tissue"]}
        flags = case_flags(data)

        summary = source = pdf = None
        ai_note = "no report (case only)"
        if r["report"] == "yes":
            summary, source, gerr = generate_ai_summary(
                data["er"], data["pr"], data["her2"], data["subtype"], data["conf"], data["density"], None,
                er_c=data["er_c"], pr_c=data["pr_c"], her2_c=data["her2_c"], age=age, tumour_size=size,
                hist_grade=grade, menopausal=None, lymph_nodes=data["lymph_nodes"], family_history=False,
                subtype_probs=data["subtype_probs"], n_patches=data["n_patches"], attn_vals=data["attn_vals"],
                contributions=contributions, gallery=gallery)
            if source == TEMPLATE_SOURCE:
                out.append((pid, r["kind"], f"NOT SAVED: AI sections unavailable ({gerr}); rerun to retry", None))
                continue
            parsed = parse_ai_summary(summary, source) or {}
            n_ok = {s: len(parsed.get(s) or {}) for s in ("detailed", "simple")}
            n_rej = {s: len((parsed.get("rejected") or {}).get(s, [])) for s in ("detailed", "simple")}
            ai_note = (f"AI sections detailed {n_ok['detailed']} (fixed {n_rej['detailed']}), simple {n_ok['simple']} "
                       f"(fixed {n_rej['simple']}); prompt v{SUMMARY_PROMPT_VERSION}")
            pdf = create_pdf_report(
                case_id, data["er"], data["pr"], data["her2"], data["subtype"], data["conf"], data["density"],
                doc_name, summary, gallery, summary_source=source, er_c=data["er_c"], pr_c=data["pr_c"],
                her2_c=data["her2_c"], subtype_probs=data["subtype_probs"], slide_file=data["file"], age=age,
                tumour_size=size, hist_grade=grade, ki67=None, patient_id=pid, menopausal=None,
                lymph_nodes=data["lymph_nodes"], laterality=None, family_history=False,
                low_tissue=data["low_tissue"], attn_vals=data["attn_vals"], contributions=contributions)

        # ── save exactly as the app does ──
        pdb = db.save_patient(pid, age, size, grade, None, None, data["lymph_nodes"], None, False, USERNAME)
        db.save_prediction(pdb, case_id, res["er"], res["pr"], res["her2"], res["subtype"], res["conf"],
                           f"{slide['density']}%", er_prob=res["er_c"], pr_prob=res["pr_c"], her2_prob=res["her2_c"],
                           model_backbone=BACKBONE_NAME)
        if summary is not None:
            db.update_summary(pdb, case_id, summary, source)
            db.save_report_pdf(pdb, pdf)
        level = overall_confidence(res["subtype"], res["conf"], res["subtype_probs"])[0]
        out.append((pid, r["kind"], f"saved in {elapsed:.0f}s; {ai_note}",
                    dict(subtype=res["subtype"], conf=res["conf"], level=level, flags=flags,
                         pdf_kb=None if pdf is None else len(pdf) // 1024)))

    # ── per-run table + stored coverage ──
    print(f"\n{'Patient ID':<14}{'kind':<10}{'subtype':<17}{'prob':>6}  {'confidence':<11}{'PDF':>6}  result / flags")
    for pid, kind, msg, d in out:
        if d is None:
            print(f"{pid:<14}{kind:<10}{'':<17}{'':>6}  {'':<11}{'':>6}  {msg}")
            continue
        print(f"{pid:<14}{kind:<10}{d['subtype']:<17}{d['conf']:>5.1f}%  {d['level']:<11}"
              f"{(str(d['pdf_kb']) + 'KB') if d['pdf_kb'] else '-':>6}  {msg}")
        for f in d["flags"]:
            print(f"{'':<14}  flag: {f[:110]}")

    rows_db = db.get_history("doctor", USERNAME)
    demo = [x for x in rows_db if str(x["patient_id"]).startswith("DEMO-")]
    print(f"\nCase History for {USERNAME}: {len(rows_db)} cases ({len(demo)} DEMO-), "
          f"{sum(int(x['has_report']) for x in rows_db)} with a stored PDF")
    print(f"{'Patient ID':<14}{'subtype':<17}{'prob':>6}  {'priority':<9}{'PDF':<5}reasons")
    for x in sorted(rows_db, key=lambda x: x["patient_id"]):
        level, score, reasons = review_priority(x)
        print(f"{x['patient_id']:<14}{x['molecular_subtype']:<17}{x['confidence']:>5.1f}%  {level:<9}"
              f"{'yes' if x['has_report'] else 'no':<5}{'; '.join(t for t, _ in reasons)[:90]}")


if __name__ == "__main__":
    main()
