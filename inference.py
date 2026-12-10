import logging, math
import numpy as np
import torch
from config import CLINICAL_FEATURES, CONTRIB_TASKS, NUM_CLINICAL_FEATURES, SUBTYPE_LABELS
from preprocessing import build_clinical_tensor, patch_transforms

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
# Players: the 4 clinical inputs. An absent input is set to its training mean (z = 0 after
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
    """Class probabilities for all 2^4 coalitions in one batch. Row m keeps clinical input j
    when bit j of m is set; the others are 0 (= training mean). Row 0 = reference, last row = full."""
    n = NUM_CLINICAL_FEATURES
    masks = torch.tensor([[(m >> j) & 1 for j in range(n)] for m in range(2 ** n)], dtype=torch.float32)
    clin  = masks * clinical_vec.reshape(1, n).float()
    emb   = patient_embedding.reshape(1, -1).float().expand(2 ** n, -1)
    return {k: torch.softmax(v, dim=1) for k, v in _heads_from_embedding(model, emb, clin).items()}

def clinical_contributions(model, patient_embedding, clinical_vec, class_idx, task="subtype", probs=None):
    """Exact Shapley value of each clinical input for one class, in percentage points.
    Returns {feature: delta}; the values sum to (full prob - reference prob), where reference =
    same image with all 4 clinical inputs at the training mean. Inputs that were not provided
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
    """Contributions for the predicted subtype and for ER/PR/HER2 (same 16-row batch, so cheap).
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
            if task == "subtype":   # report-interp: every subtype from the image alone (all inputs at the average)
                out[task]["reference_all"] = {SUBTYPE_LABELS[i]: 100 * float(probs[task][0, i])
                                              for i in range(probs[task].shape[1])}
        # Sanity check: the full coalition must reproduce the real model output
        if abs(out["subtype"]["full"] - res["conf"]) > 0.05:
            raise ValueError(f"full-coalition probability {out['subtype']['full']:.2f} != {res['conf']}")
        return out
    except Exception as e:
        logging.getLogger("ummc.xai").warning("Input contributions skipped: %s: %s", type(e).__name__, e)
        return None
