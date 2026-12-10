"""Evaluate the AI-written report sections on N BCNB test-set cases (needs a real GEMINI_API_KEY; makes real calls).

For each case it builds the same FACTS and CONTENT_BANK as the app (ai_report.py) from the saved test predictions
(results/vit_no_ki67_test_predictions.npz, 159 patients of results/split_ids.json "test") and the patient's BCNB
clinical values, calls Gemini once per report style (plus one retry of the failed sections), runs every validator, and prints: the pass
rate per section, the number of retries and fallbacks, and the text of every violation. No patient names exist in
BCNB; only the numeric BCNB ID is printed. No images are sent (the test predictions have no patches), so
patch_description is not evaluated. Input contributions are "not available" (they need the image features).

Run from the project folder (it never touches hospital.db):
  .venv\\Scripts\\python qa\\eval_ai_report.py --clinical "C:\\Users\\seren\\Downloads\\patient-clinical-data (3).xlsx" --n 30
Options: --seed 0 (which 30 cases), --out FILE (also save the per-case results as JSON; keep it out of the repo).
Reading the .xlsx needs openpyxl (it is in the project .venv; pip install openpyxl otherwise).
UNSURE: the npz rows are assumed to be in the order of split_ids.json "test" (make_about_numbers.py checks only the
count). If that order differs, each case still has consistent inputs for the validators, but the clinical values
would belong to a different patient than the predictions.
"""
import argparse, json, os, sys, collections
import numpy as np

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)
os.chdir(PROJ)

def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--clinical", required=True, help="BCNB clinical spreadsheet (.xlsx)")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="optional JSON file for per-case results (keep it out of the repo)")
    a = ap.parse_args()
    from dotenv import load_dotenv
    load_dotenv(override=True)
    from config import get_setting, SUBTYPE_LABELS, TEMPLATE_SOURCE
    if not get_setting("GEMINI_API_KEY"):
        sys.exit("GEMINI_API_KEY is not set (.env or environment). This script makes real Gemini calls; stopping.")
    import pandas as pd
    import ai_report as R
    from preprocessing import lymph_status

    ids = [str(int(float(x))) for x in json.load(open(os.path.join("results", "split_ids.json")))["test"]]
    npz = np.load(os.path.join("results", "vit_no_ki67_test_predictions.npz"))
    if len(ids) != len(npz["sub_true"]):
        sys.exit(f"{len(ids)} test IDs but {len(npz['sub_true'])} predictions; stopping.")
    clin = pd.read_excel(a.clinical).set_index("Patient ID")
    rng = np.random.default_rng(a.seed)
    order = rng.permutation(len(ids))
    per_section = collections.defaultdict(lambda: [0, 0])     # section -> [accepted, expected]
    retries = fallbacks = errors = 0
    violations, cases = [], []
    done = 0
    for i in order:
        if done >= a.n:
            break
        pid = ids[i]
        if int(pid) not in clin.index:
            continue
        row = clin.loc[int(pid)]
        grade = row["Histological grading"]
        probs = softmax(npz["sub_logits"][i]) * 100
        subs = {SUBTYPE_LABELS[k]: round(float(probs[k]), 2) for k in range(4)}
        top = max(subs, key=subs.get)
        d = {"subtype": top, "conf": subs[top], "subtype_probs": subs, "density": None,
             "age": float(row["Age(years)"]), "tumour_size": float(row["Tumour Size(cm)"]) * 10,
             "hist_grade": None if pd.isna(grade) else int(grade),
             "lymph_nodes": lymph_status(int(row["Number of lymph node metastases"])), "contributions": None}
        for m, key in (("er", "er_prob"), ("pr", "pr_prob"), ("her2", "her2_prob")):
            p = float(npz[key][i])
            d[m] = "Positive" if p >= 0.5 else "Negative"
            d[f"{m}_c"] = round(100 * max(p, 1 - p), 2)
        summary, source, err = R.generate_ai_report(d, gallery=None)
        done += 1
        facts = R.build_facts(d)
        if summary is None:
            fallbacks += sum(len(R.expected_keys(s, facts, False)) for s in R.STYLES)
            errors += 1
            cases.append({"bcnb_id": pid, "source": TEMPLATE_SOURCE, "error": err})
            print(f"[{done:2d}/{a.n}] BCNB {pid}: no usable AI text ({err})")
            continue
        ai = json.loads(summary)
        # report-interp: one request per style; requests beyond the first per style are retries
        n_retry = sum(max(0, (ai.get("info", {}).get(s, {}).get("requests") or 1) - 1) for s in R.STYLES)
        viol = {s: ai.get("info", {}).get(s, {}).get("violations", {}) for s in R.STYLES}
        retries += n_retry
        for s in R.STYLES:
            for k in R.expected_keys(s, facts, False):
                per_section[f"{s}.{k}"][1] += 1
                if k in ai[s]:
                    per_section[f"{s}.{k}"][0] += 1
            for k, kinds in viol[s].items():
                fallbacks += 1
                violations.append((pid, f"{s}.{k}", kinds))
        cases.append({"bcnb_id": pid, "source": source, "retries": n_retry,
                      "rejected": ai["rejected"], "violations": viol})
        print(f"[{done:2d}/{a.n}] BCNB {pid}: {top} {subs[top]:.1f}%, retries={n_retry}, "
              f"fallback sections={sum(len(v) for v in ai['rejected'].values())}")
    print(f"\nCases: {done}; calls with no usable AI text: {errors}; retries: {retries}; fallback sections: {fallbacks}")
    print(f"\n{'Section':38s} {'pass rate':>10s}")
    for k in sorted(per_section):
        ok, n = per_section[k]
        print(f"{k:38s} {ok:>3d}/{n:<3d} ({100 * ok / n:5.1f}%)")
    print("\nViolations (BCNB ID, section, rule):")
    for v in violations or [("none", "", "")]:
        print("  ", *v)
    if a.out:
        json.dump({"cases": cases, "per_section": per_section}, open(a.out, "w", encoding="utf-8"), indent=1)
        print(f"\nPer-case results saved to {a.out}")

if __name__ == "__main__":
    main()
