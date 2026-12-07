"""Cross-check the app's exact Shapley input contributions against the shap library (KernelExplainer).

Does NOT change app.py: app.py is imported read-only from a temporary working copy (fresh empty
database), so the real hospital.db is never opened.

Game being explained (same as app.compute_input_contributions):
  features : the clinical features in config.CLINICAL_FEATURES (4: age, tumour size, grade, lymph nodes)
  absent   : a clinical feature is set to its training mean (z = 0 after normalisation)
  image    : the patient's own image is held fixed in every evaluation; it is not a feature
  value    : predicted-class probability, in percentage points (x100), for subtype / ER / PR / HER2

KernelExplainer: one background row of training means, nsamples=64 (>= 2^n coalitions, so the
solution is exact). PASS if max |SHAP - app| < 1e-3 points.

Run:  .venv\\Scripts\\python verify_shap_library.py      Output: qa/shap_library_check.txt
"""
import io, os, shutil, sys, tempfile, time, logging, warnings, contextlib

PROJ = os.path.dirname(os.path.abspath(__file__))
OUT  = os.path.join(PROJ, "qa", "shap_library_check.txt")
SLIDES = [r"C:\Users\seren\Downloads\130.jpg", r"C:\Users\seren\Downloads\68.jpg",
          r"C:\Users\seren\Downloads\1.jpg", r"C:\Users\seren\Downloads\2 (1).jpg",
          r"C:\Users\seren\Downloads\537_crop.jpg"]
# Two clinical profiles per slide -> 10 test cases. None = not provided (imputed with the training mean).
PROFILES = [
    {"age": 59, "tumour_size_mm": 26, "hist_grade": 3, "lymph_nodes": 0,    "ki67": 50},
    {"age": 45, "tumour_size_mm": 18, "hist_grade": 1, "lymph_nodes": None, "ki67": 10},
    {"age": 71, "tumour_size_mm": 48, "hist_grade": 2, "lymph_nodes": 4,    "ki67": 25},
    {"age": 38, "tumour_size_mm": 12, "hist_grade": 3, "lymph_nodes": 1,    "ki67": None},
    {"age": 52, "tumour_size_mm": 35, "hist_grade": 2, "lymph_nodes": 0,    "ki67": 15},
    {"age": 66, "tumour_size_mm": 60, "hist_grade": 3, "lymph_nodes": 9,    "ki67": 70},
    {"age": 49, "tumour_size_mm": 22, "hist_grade": 1, "lymph_nodes": 2,    "ki67": 5},
    {"age": 57, "tumour_size_mm": 30, "hist_grade": 2, "lymph_nodes": None, "ki67": None},
    {"age": 41, "tumour_size_mm": 15, "hist_grade": 2, "lymph_nodes": 0,    "ki67": 35},
    {"age": 74, "tumour_size_mm": 40, "hist_grade": 3, "lymph_nodes": 3,    "ki67": 45},
]
TOL = 1e-3   # percentage points

def main():
    lines = []
    def out(s=""):
        print(s, flush=True); lines.append(s)

    # Temporary working copy: app.py unchanged, fresh empty DB, same model + stats + .env
    work = tempfile.mkdtemp(prefix="shapcheck_")
    for f in ("app.py", ".env", "train_clinical_stats.json", "best_mil_breast_cancer_model.pth", "best_mil_vit_model.pth"):
        if os.path.exists(os.path.join(PROJ, f)):
            shutil.copy(os.path.join(PROJ, f), work)
    os.chdir(work); sys.path.insert(0, work)
    logging.disable(logging.WARNING); warnings.filterwarnings("ignore")
    with contextlib.redirect_stderr(io.StringIO()):
        import numpy as np, torch, shap
        import app as A
        # Since app.py was split into modules, these are read from the module that defines them
        from config import CLINICAL_DISPLAY, CONTRIB_TASKS
        from inference import _heads_from_embedding
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None

    model, err = A.load_model()
    stats = A.load_clinical_stats()
    if model is None:
        out(f"Model could not be loaded: {err}"); return False
    names = [CLINICAL_DISPLAY[k] for k in A.CLINICAL_FEATURES]
    out("SHAP library cross-check of the app's input contributions")
    out(f"date: {time.strftime('%Y-%m-%d %H:%M')} | backbone: {A.BACKBONE_NAME} | shap {shap.__version__} | "
        f"torch {torch.__version__}")
    out(f"clinical features: {', '.join(names)}")
    out("absent feature -> training mean (z = 0); the patient's own image is held fixed")
    out(f"KernelExplainer: 1 background row, nsamples=64, l1_reg=False | PASS if max |diff| < {TOL} points")
    out()

    worst, n_cmp, rows = 0.0, 0, []
    case = 0
    for s_i, path in enumerate(SLIDES):
        slide = A.load_slide(open(path, "rb").read())
        patches = A.extract_tissue_patches(slide); slide.pop("full").close()
        feats = A.extract_features(model, patches)
        for clin in PROFILES[2 * s_i: 2 * s_i + 2]:
            case += 1
            res  = A.run_inference(model, feats, clin, stats)
            app_c = A.compute_input_contributions(model, feats, res)     # the app's own numbers
            if app_c is None:
                out(f"case {case}: app contributions unavailable"); continue
            emb = torch.mm(torch.as_tensor(np.asarray(res["attn"]), dtype=torch.float32).reshape(1, -1), feats.float())
            z = res["clin_t"].reshape(-1).numpy().astype(np.float64)
            n_in = A.NUM_CLINICAL_FEATURES
            x = z.reshape(1, -1)                                  # the patient's n_in z-scores
            background = np.zeros((1, n_in))                      # training means

            out(f"case {case:2d}: {os.path.basename(path)} ({len(patches)} patches) | clinical "
                + ", ".join(f"{k}={v}" for k, v in clin.items()))
            for task in CONTRIB_TASKS:
                idx = res["subtype_idx"] if task == "subtype" else (1 if res[task.lower()] == "Positive" else 0)

                def f(X, task=task, idx=idx, n_in=n_in):
                    X = np.asarray(X, dtype=np.float64)
                    clin_t = torch.as_tensor(X[:, :n_in], dtype=torch.float32)
                    with torch.no_grad():
                        logits = _heads_from_embedding(model, emb.expand(len(X), -1), clin_t)[task]
                        return 100 * torch.softmax(logits, dim=1)[:, idx].double().numpy()

                ex = shap.KernelExplainer(f, background, silent=True)
                phi = np.asarray(ex.shap_values(x, nsamples=64, l1_reg=False, silent=True)).reshape(-1)
                app_phi = np.array([app_c[task]["contrib"][k] for k in A.CLINICAL_FEATURES])
                diff = np.abs(phi - app_phi)
                worst = max(worst, float(diff.max())); n_cmp += len(diff)
                add = abs(phi.sum() - (app_c[task]["full"] - app_c[task]["reference"]))
                out(f"    {task:7s} class={app_c[task]['class']:16s} max|diff|={diff.max():.2e} "
                    f"sum(SHAP)-(full-ref)={add:.1e} | SHAP: "
                    + " ".join(f"{p:+.4f}" for p in phi) + " | app: " + " ".join(f"{p:+.4f}" for p in app_phi))
                rows.append((case, task, float(diff.max())))
            out()

    ok = n_cmp > 0 and worst < TOL
    out(f"Compared {n_cmp} values ({case} cases x 4 tasks x {A.NUM_CLINICAL_FEATURES} clinical features).")
    out(f"Maximum absolute difference: {worst:.3e} percentage points ({worst / 100:.3e} probability)")
    out(f"RESULT: {'PASS' if ok else 'FAIL'} (threshold {TOL} points)")
    out()
    out("The patient's own image is held fixed in every evaluation, exactly as in the app, so only the")
    out(f"{A.N_CLIN_WORD} clinical features are explained. The 10 cases pair 5 H&E slides with chosen clinical")
    out("values; they are not test-set patients.")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print(f"\nSaved to {OUT}")
    return ok

if __name__ == "__main__":
    sys.exit(0 if main() else 1)
