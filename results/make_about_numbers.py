"""Builds results/about_numbers.json: every number shown on the About page and in the PDF
reliability line, computed from saved files only. TEST split only (159 patients).

Sources (all in this folder unless stated):
  vit_no_ki67_test_predictions.npz (deployed 4-input ViT-S/16), resnet50_test_predictions.npz
                                                            -> metrics recomputed from predictions
  resnet18_test_results.json                                -> ResNet-18 metrics (no npz saved; read as reported)
  vit_no_ki67_test_results.json                             -> cross-check for the ViT recomputation
  split_ids.json                                            -> split sizes; the npz length must equal the test split
  ../04_gradcam_vit.ipynb (saved output)                    -> Grad-CAM deletion test (earlier 5-input ViT)
  (vit_test_predictions.npz / vit_test_results.json are the earlier 5-input ViT; kept, not used)
  ../qa/shap_library_check.txt                              -> Shapley vs shap-library check
  model code (torchvision / timm, no weights downloaded)    -> backbone parameter counts

Binary tasks use a 0.5 threshold on the positive-class probability, as in the evaluation notebooks.
"F1" for ER/PR/HER2 is reported two ways: macro F1 (mean of the two classes) and positive-class F1
(the figure stored in *_test_results.json). Subtype: accuracy, macro F1, macro one-vs-rest AUC.

Run:  .venv\\Scripts\\python results\\make_about_numbers.py
"""
import json, os, re, sys, time
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
OUT  = os.path.join(HERE, "about_numbers.json")
# ViT-S/16 = the deployed 4-input model (no Ki-67)
NPZ  = {"ViT-S/16": "vit_no_ki67_test_predictions.npz", "ResNet-50": "resnet50_test_predictions.npz",
        "ResNet-18": "resnet18_test_predictions.npz"}
JSON_RESULTS = {"ViT-S/16": "vit_no_ki67_test_results.json", "ResNet-18": "resnet18_test_results.json",
                "ResNet-50": "resnet50_test_results.json"}
TASKS = ("ER", "PR", "HER2")
SUBTYPES = ["Luminal A", "Luminal B", "HER2(+)", "Triple Negative"]


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def from_npz(path):
    d = np.load(path)
    out = {}
    for t in TASKS:
        y, p = d[f"{t.lower()}_true"], d[f"{t.lower()}_prob"]
        pred = (p >= 0.5).astype(int)
        out[t] = {"acc": accuracy_score(y, pred), "f1_macro": f1_score(y, pred, average="macro"),
                  "f1_pos": f1_score(y, pred, zero_division=0), "auc": roc_auc_score(y, p),
                  "n_pred_pos": int(pred.sum()), "n_true_pos": int(y.sum())}
    y, prob = d["sub_true"], softmax(d["sub_logits"])
    pred = prob.argmax(1)
    out["Subtype"] = {"acc": accuracy_score(y, pred), "f1_macro": f1_score(y, pred, average="macro"),
                      "auc": roc_auc_score(y, prob, multi_class="ovr", average="macro")}
    labels = {t: d[f"{t.lower()}_true"] for t in TASKS}
    return out, labels, d["sub_true"], len(y)


BOOT_N, BOOT_SEED = 2000, 0     # percentile bootstrap over test patients, fixed seed (reproducible)


def _ci(stat, n, rng):
    """95% percentile interval of stat(idx) over BOOT_N patient resamples (resamples where the
    statistic is undefined, e.g. one class only, are skipped)."""
    vals = []
    for _ in range(BOOT_N):
        idx = rng.integers(0, n, n)
        try:
            v = stat(idx)
        except ValueError:
            continue
        if v is not None and np.isfinite(v):
            vals.append(v)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return [float(lo), float(hi)]


def detail_from_npz(path):
    """Extra figures for the About page visuals, from the same saved predictions:
    95% bootstrap intervals (AUC, accuracy, per-subtype F1), the subtype confusion matrix
    (rows = true class) and the majority-class baseline accuracy per task (always predicting the
    most common class among the test patients)."""
    from sklearn.metrics import confusion_matrix
    d = np.load(path)
    rng = np.random.default_rng(BOOT_SEED)
    out = {"bootstrap": {"resamples": BOOT_N, "seed": BOOT_SEED, "interval": "95% percentile"}, "tasks": {}}
    for t in TASKS:
        y, p = d[f"{t.lower()}_true"], d[f"{t.lower()}_prob"]
        pred = (p >= 0.5).astype(int)
        n = len(y)
        maj = max(y.mean(), 1 - y.mean())
        out["tasks"][t] = {"auc_ci": _ci(lambda i: roc_auc_score(y[i], p[i]), n, rng),
                           "acc_ci": _ci(lambda i: accuracy_score(y[i], pred[i]), n, rng),
                           "majority_baseline_acc": float(maj)}
    y, prob = d["sub_true"], softmax(d["sub_logits"])
    pred = prob.argmax(1)
    n, k = len(y), len(SUBTYPES)
    f1s = f1_score(y, pred, average=None, labels=list(range(k)), zero_division=0)
    f1_ci = []
    for c in range(k):
        f1_ci.append(_ci(lambda i, c=c: f1_score(y[i] == c, pred[i] == c, zero_division=0), n, rng))
    out["tasks"]["Subtype"] = {
        "auc_ci": _ci(lambda i: roc_auc_score(y[i], prob[i], multi_class="ovr", average="macro",
                                              labels=list(range(k))), n, rng),
        "acc_ci": _ci(lambda i: accuracy_score(y[i], pred[i]), n, rng),
        "majority_baseline_acc": float(np.bincount(y, minlength=k).max() / n)}
    out["subtype_f1"] = {s: {"f1": float(f1s[c]), "ci": f1_ci[c]} for c, s in enumerate(SUBTYPES)}
    out["subtype_confusion"] = {"labels": SUBTYPES, "rows_true_cols_pred": confusion_matrix(
        y, pred, labels=list(range(k))).tolist()}
    return out


def from_results_json(path):
    """Metrics exactly as stored. Binary macro F1 is derived from the stored counts
    (accuracy, precision, recall, predicted and true positives), not re-estimated."""
    j = json.load(open(path))
    out = {}
    for b in j["binary"]:
        n, tp_true, pp = b["n"], b["n_true_pos"], b["n_pred_pos"]
        tp = round(b["rec"] * tp_true); fp = pp - tp; fn = tp_true - tp; tn = n - tp - fp - fn
        f1_neg = 2 * tn / (2 * tn + fn + fp) if (2 * tn + fn + fp) else 0.0
        out[b["task"]] = {"acc": b["acc"], "f1_pos": b["f1"], "f1_macro": (b["f1"] + f1_neg) / 2,
                          "auc": b["auc"], "n_pred_pos": pp, "n_true_pos": tp_true,
                          "_check_acc_from_counts": (tp + tn) / n}
    s = j["subtype"]
    out["Subtype"] = {"acc": s["acc"], "f1_macro": s["macro_f1"], "auc": s["macro_auc_ovr"]}
    return out, j["n_test_patients"]


def param_counts():
    import torch.nn as nn, torchvision.models as tvm, timm
    cnt = lambda m: sum(p.numel() for p in m.parameters())
    r18 = nn.Sequential(*list(tvm.resnet18(weights=None).children())[:-1])
    r50 = nn.Sequential(*list(tvm.resnet50(weights=None).children())[:-1])
    vit = timm.create_model("vit_small_patch16_224.augreg_in21k_ft_in1k", pretrained=False, num_classes=0)
    return {"ResNet-18": cnt(r18), "ResNet-50": cnt(r50), "ViT-S/16": cnt(vit)}


def deletion_test():
    nb = json.load(open(os.path.join(PROJ, "04_gradcam_vit.ipynb"), encoding="utf-8"))
    text = "\n".join("".join(o.get("text", "")) for c in nb["cells"] for o in c.get("outputs", []))
    cam = re.search(r"Grad-CAM tokens\s*:\s*([+-]?\d+\.\d+)", text)
    rnd = re.search(r"Random tokens\s*:\s*([+-]?\d+\.\d+)", text)
    win = re.search(r"Grad-CAM drop > random drop in (\d+)/(\d+) patients", text)
    if not (cam and rnd and win):
        return None
    return {"gradcam_drop": float(cam.group(1)), "random_drop": float(rnd.group(1)),
            "gradcam_wins": int(win.group(1)), "patients": int(win.group(2)),
            "source": "04_gradcam_vit.ipynb (saved output of the deletion-test cell)"}


def shap_check():
    path = os.path.join(PROJ, "qa", "shap_library_check.txt")
    if not os.path.exists(path):
        return None
    t = open(path, encoding="utf-8").read()
    g = lambda pat: (re.search(pat, t).group(1) if re.search(pat, t) else None)
    return {"result": g(r"RESULT:\s*(PASS|FAIL)"), "max_diff_pp": g(r"Maximum absolute difference:\s*([0-9.eE+-]+)"),
            "values": g(r"Compared (\d+) values"), "cases": g(r"\((\d+) cases"), "tasks": g(r"cases x (\d+) tasks"),
            "inputs": g(r"tasks x (\d+) (?:clinical features|players)"), "library": g(r"\| (shap [0-9.]+) \|"),
            "nsamples": g(r"nsamples=(\d+)"), "threshold_pp": g(r"PASS if max \|diff\| < ([0-9.eE+-]+) points"),
            "date": g(r"date: (\d{4}-\d{2}-\d{2})"), "source": "qa/shap_library_check.txt"}


def main():
    split = json.load(open(os.path.join(HERE, "split_ids.json")))
    n_split = {k: len(v) for k, v in split.items()}
    n_test = n_split["test"]
    about = {"generated": time.strftime("%Y-%m-%d %H:%M"), "split": "test", "threshold": 0.5,
             "dataset": {"name": "BCNB", "patients": sum(n_split.values()), **n_split,
                         "source": "results/split_ids.json"},
             "backbones": {}, "missing_files": [], "checks": []}

    class_balance = None
    for bb in ("ResNet-18", "ResNet-50", "ViT-S/16"):
        npz = os.path.join(HERE, NPZ[bb]); js = os.path.join(HERE, JSON_RESULTS[bb])
        if os.path.exists(npz):
            m, labels, sub_true, n = from_npz(npz)
            if n != n_test:
                sys.exit(f"{NPZ[bb]} has {n} patients but the test split has {n_test}. Stopping.")
            about["backbones"][bb] = {"metrics": m, "source": f"results/{NPZ[bb]} (recomputed)", "n": n,
                                      "detail": detail_from_npz(npz)}
            bal = {"ER positive": labels["ER"].mean() * 100, "PR positive": labels["PR"].mean() * 100,
                   "HER2 positive": labels["HER2"].mean() * 100,
                   **{s: float((sub_true == i).mean() * 100) for i, s in enumerate(SUBTYPES)}}
            if class_balance is None:
                class_balance = bal
            elif any(abs(class_balance[k] - bal[k]) > 1e-9 for k in bal):
                sys.exit(f"Test labels in {NPZ[bb]} differ from another npz. Stopping.")
        elif os.path.exists(js):
            m, n = from_results_json(js)
            if n != n_test:
                sys.exit(f"{JSON_RESULTS[bb]} reports {n} test patients but the split has {n_test}. Stopping.")
            about["backbones"][bb] = {"metrics": m, "source": f"results/{JSON_RESULTS[bb]} (as saved; no npz)", "n": n}
            about["missing_files"].append(NPZ[bb])
        else:
            about["missing_files"] += [NPZ[bb], JSON_RESULTS[bb]]
        if not os.path.exists(js) and os.path.exists(npz):
            about["missing_files"].append(f"{JSON_RESULTS[bb]} (cross-check not possible)")

    about["class_balance_test"] = {k: round(v, 1) for k, v in (class_balance or {}).items()}
    about["params"] = param_counts()
    about["deletion"] = deletion_test()
    about["shap_check"] = shap_check()

    # Cross-check every recomputed number against the saved *_test_results.json
    print(f"\nTEST split only: {n_test} patients (split_ids.json: train {n_split['train']}, val {n_split['val']}, "
          f"test {n_split['test']})\n")
    hdr = f"{'Backbone':10s} {'Task':8s} {'Metric':9s} {'script':>9s} {'saved json':>11s} {'match':>6s}"
    print(hdr); print("-" * len(hdr))
    for bb, info in about["backbones"].items():
        js = os.path.join(HERE, JSON_RESULTS[bb])
        saved = from_results_json(js)[0] if os.path.exists(js) else None
        for t, mm in info["metrics"].items():
            for key, label in (("acc", "acc"), ("f1_pos" if t != "Subtype" else "f1_macro", "F1*"), ("auc", "AUC")):
                if key not in mm:
                    continue
                v = mm[key]; s = saved[t][key] if saved else None
                ok = "n/a" if s is None else ("yes" if abs(v - s) < 1e-6 else "NO")
                if s is not None:
                    about["checks"].append({"backbone": bb, "task": t, "metric": key, "script": v, "saved": s, "match": ok == "yes"})
                print(f"{bb:10s} {t:8s} {label:9s} {v:9.4f} {('-' if s is None else f'{s:.4f}'):>11s} {ok:>6s}")
    print("\n* F1 column: positive-class F1 for ER/PR/HER2 (the stored figure), macro F1 for subtype.")
    print("  ResNet-18 rows are read from its json (no npz), so they match by construction.\n")
    print(f"{'Backbone':10s} {'Task':8s} {'Accuracy':>9s} {'macro F1':>9s} {'AUC':>7s}   source")
    for bb, info in about["backbones"].items():
        for t, mm in info["metrics"].items():
            print(f"{bb:10s} {t:8s} {mm['acc']*100:8.1f}% {mm['f1_macro']:9.3f} {mm['auc']:7.3f}   {info['source']}")
    print("\nTest-set class balance (%):", about["class_balance_test"])
    print("Backbone parameters:", about["params"])
    print("Deletion test:", about["deletion"])
    print("SHAP check:", about["shap_check"])
    print("Missing files:", about["missing_files"] or "none")
    bad = [c for c in about["checks"] if not c["match"]]
    if bad:
        print(f"\nMISMATCH in {len(bad)} values; about_numbers.json NOT written.")
        sys.exit(1)
    json.dump(about, open(OUT, "w", encoding="utf-8"), indent=1)
    print(f"\nAll {len(about['checks'])} cross-checked values match. Wrote {OUT}")


if __name__ == "__main__":
    main()
