import os, io, re, time
import numpy as np
from PIL import Image
from config import (
    active_metrics, ACTIVE_PERFORMANCE, ATTN_SHARE_TOP_K, get_setting, BACKBONE_NAME, CLINICAL_DISPLAY, FALLBACK_LLM_MODELS,
    AI_FORBIDDEN_DRUGS, GEMINI_5XX, GEMINI_5XX_ATTEMPTS, GEMINI_5XX_WAIT_S, GEMINI_DAILY_QUOTA_DELAY_S,
    GEMINI_MIN_CALL_S, GEMINI_RETRY_WAITS, GEMINI_RETRYABLE, GEMINI_THINKING_LEVEL, GEMINI_TIME_BUDGET_S, GEMINI_TIMEOUT_MS, LLM_MODEL, log, LOW_COVERAGE_PCT, LUMINAL_UNDETERMINED,
    MARKER_INDETERMINATE_BAND, N_CLIN_WORD, PATCH_BLUR_BELOW, PATCH_DARK_BELOW, PATCH_LOW_TISSUE_BELOW,
    PATCH_QUALITY_FLAG, TILE_SAT_THRESHOLD,
    SUBTYPE_TIE_MAX_PROB, SUBTYPE_TIE_MIN_GAP, TEMPLATE_SOURCE
)
from preprocessing import receptor_surrogate_subtype
from perf import record

# ── LLM Summary ───────────────────────────────────────────────────────────────
def validation_note():
    """One-line statement of test-set performance (from results/about_numbers.json)."""
    p = ACTIVE_PERFORMANCE
    if not p:
        return "Test-set performance: not available (results/about_numbers.json missing)."
    return (f"Test-set performance ({BACKBONE_NAME}): ER AUC {p['ER AUC']:.3f}, PR AUC {p['PR AUC']:.3f}, "
            f"HER2 AUC {p['HER2 AUC']:.3f}, subtype accuracy {p['subtype accuracy']:g}% (AUC {p['subtype AUC']:.3f}).")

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
                               subtype_probs=None, er=None, pr=None):
    """Combinations of model outputs and clinical inputs that a clinician should double-check."""
    flags = []
    tie = subtype_tie_flag(subtype_probs)
    if tie:
        flags.append(tie)
    luminal_ok = surrogate == LUMINAL_UNDETERMINED and subtype in ("Luminal A", "Luminal B")
    # report-fixes: with ER or PR indeterminate the receptors cannot "imply" a subtype, so no mismatch is claimed
    er_pr_indeterminate = any(p is not None and abs(p - 50) <= MARKER_INDETERMINATE_BAND for p in (er_c, pr_c))
    if surrogate and surrogate != subtype and not luminal_ok and not er_pr_indeterminate:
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
    for name, p, st_ in (("ER", er_c, er), ("PR", pr_c, pr)):
        if p is not None and abs(float(p) - 50) <= MARKER_INDETERMINATE_BAND:
            # report-interp: the same figure as the receptor table (probability of the positive class)
            pos = float(p) if st_ in (None, "Positive") else 100 - float(p)
            flags.append(f"{name} probability ({pos:.1f}% positive) is close to 50%, so the predicted {name} "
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
RELIABILITY_HIGHER_AUC   = 0.80   # AUC at or above this -> "High"
RELIABILITY_MODERATE_AUC = 0.75   # AUC at or above this -> "Moderate"; below -> "Low"
RELIABILITY_RULE = (f"Reliability: High = test AUC {RELIABILITY_HIGHER_AUC:.2f} or more; Moderate = "
                    f"{RELIABILITY_MODERATE_AUC:.2f} to {RELIABILITY_HIGHER_AUC:.2f}; Low = below "
                    f"{RELIABILITY_MODERATE_AUC:.2f}, or a probability within {MARKER_INDETERMINATE_BAND} "
                    "points of 50%.")
OVERALL_CONFIDENCE_RULE = (f"Overall confidence: very low if the top subtype is below {SUBTYPE_TIE_MAX_PROB}% or "
                           f"within {SUBTYPE_TIE_MIN_GAP} points of the runner-up; otherwise low below 60%, "
                           "moderate below 80%, high from 80%.")
PROBABILITY_NOTE = ("Probabilities are raw, uncalibrated model outputs for the predicted class, not the chance "
                    "that the prediction is correct.")
# Receptor table legend (report-fixes): says which class the percentage belongs to
TABLE_PROBABILITY_NOTE = ("Probability = the model's probability for the class in brackets: the predicted class, or the "
                          "positive class when the result is indeterminate. Raw, uncalibrated model outputs, not the "
                          "chance that the result is correct.")

def receptor_probability_label(status, prob):
    """'94.1% (negative)' for a determinate result (probability of the predicted class); '54.5% (positive)' for an
    indeterminate one (probability of the positive class). '-' if there is no probability."""
    if prob is None:
        return "-"
    p = float(prob)
    if marker_status(status, p) == "Indeterminate":
        pos = p if status == "Positive" else 100 - p
        return f"{pos:.1f}% (positive)"
    return f"{p:.1f}% ({str(status).lower()})"

def marker_reliability(task, prob):
    """'High' / 'Moderate' / 'Low' for ER, PR or HER2: the test AUC of the deployed model
    (results/about_numbers.json), downgraded to 'Low' when this case's probability is near 50%."""
    m = active_metrics()
    if not m or (prob is not None and abs(prob - 50) <= MARKER_INDETERMINATE_BAND):
        return "Low"
    auc = m[task]["auc"]
    return "High" if auc >= RELIABILITY_HIGHER_AUC else "Moderate" if auc >= RELIABILITY_MODERATE_AUC else "Low"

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
        level = "low" if top_p < 60 else "moderate" if top_p < 80 else "high"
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
            "lymph_nodes":  ln if ln not in (None, "", "Unknown", "Not provided") else None}

AGREEMENT_NOT_ASSESSABLE_ER_PR = ("ER and/or PR are indeterminate, so receptor agreement with the predicted subtype "
                                  "cannot be assessed.")
AGREEMENT_NOT_ASSESSABLE_HER2 = "HER2 is indeterminate, so receptor agreement with the predicted subtype cannot be assessed."

def indeterminate_receptors(d):
    """Receptors whose probability is within the indeterminate band around 50% (e.g. ['ER', 'PR'])."""
    return [m for m in ("ER", "PR", "HER2") if marker_status(d.get(m.lower()), d.get(f"{m.lower()}_c")) == "Indeterminate"]

def _join(names):
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]

def agreement_not_assessable(d):
    """The sentence used instead of agree / disagree / imply when a receptor is indeterminate, else None.
    report-interp: names exactly the receptors that are indeterminate ("ER is indeterminate"), and says when the other
    receptors do not fit the predicted subtype either (e.g. "PR is negative")."""
    ind = indeterminate_receptors(d)
    if not ind:
        return None
    if not ("ER" in ind or "PR" in ind) and "HER2" not in ind:
        return None
    conflict = receptor_conflict(d)
    if conflict:
        return (f"{conflict['text']} Agreement with the predicted subtype cannot be confirmed until IHC is available.")
    verb = "is" if len(ind) == 1 else "are"
    return f"{_join(ind)} {verb} indeterminate, so receptor agreement with the predicted subtype cannot be fully assessed."

SUBTYPE_PATTERN = {"Luminal A": "ER or PR positive, HER2 negative", "Luminal B": "ER or PR positive, HER2 negative",
                   "HER2(+)": "HER2 positive", "Triple Negative": "ER, PR and HER2 negative"}

def receptor_conflict(d):
    """report-interp: the predicted receptors that do not fit the predicted subtype, with their exact status
    ({'issues': [("ER", "indeterminate"), ("PR", "negative")], 'text': "ER is indeterminate and PR is negative, which
    does not fit the usual Luminal A pattern (ER or PR positive, HER2 negative)."}), or None when they fit."""
    sub = d.get("subtype")
    st_ = {m: marker_status(d.get(m.lower()), d.get(f"{m.lower()}_c")) for m in ("ER", "PR", "HER2")}
    issues = []
    if sub in ("Luminal A", "Luminal B"):
        if "Positive" not in (st_["ER"], st_["PR"]):
            issues += [(m, st_[m].lower()) for m in ("ER", "PR")]
        if st_["HER2"] != "Negative":
            issues.append(("HER2", st_["HER2"].lower()))
    elif sub == "Triple Negative":
        issues = [(m, st_[m].lower()) for m in ("ER", "PR", "HER2") if st_[m] != "Negative"]
    elif sub == "HER2(+)":
        if st_["HER2"] != "Positive":
            issues.append(("HER2", st_["HER2"].lower()))
    else:
        return None
    if not issues:
        return None
    said = _join([f"{m} is {s}" for m, s in issues])
    return {"issues": issues, "text": f"{said}, which does not fit the usual {sub} pattern ({SUBTYPE_PATTERN[sub]})."}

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
        status = marker_status(d[m.lower()], p)
        # indeterminate: the positive-class probability, the same figure as the receptor table ("42.3% positive")
        prob = ("not available" if p is None else
                f"{(float(p) if d[m.lower()] == 'Positive' else 100 - float(p)):.1f}% positive"
                if status == "Indeterminate" else f"{float(p):.1f}%")
        receptors[m] = {"result": status,
                        "probability": prob,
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
        # report-fixes: an indeterminate receptor -> no agree / disagree / imply wording at all
        "receptors_versus_subtype": (agreement_not_assessable(d)
                                     or _receptor_agreement_sentence(subtype, d["er"], d["pr"], d["her2"])),
        "subtype_implied_by_predicted_receptors": ("not assessable" if agreement_not_assessable(d)
                                                   else surrogate or "not assessable"),
        # Patient-specific rules (report-richer), computed here, never by Gemini
        "tumour_size_band": size_band_line(d.get("tumour_size")) or "not provided",
        "lymph_nodes": nodes_line(d.get("lymph_nodes")),
        "high_risk_features": high_risk_features(d),
        "discordance": (discordance(d) or {}).get("reasons", []),
    }

# ── Patient-specific report rules (computed by the software, never by Gemini) ─────────────────
SIZE_BANDS = ((20, "<=20 mm"), (50, ">20-50 mm"))      # by size alone; above 50 -> ">50 mm"
# tonight-ready: one normal-size sentence under the receptor table (both reports and the screen preview)
RELIABILITY_EXPLAINER = ("Reliability reflects how well the model performed for that marker on the test set; it is not "
                         "the probability shown.")

def confidence_vs_accuracy_sentence():
    """One sentence for "How sure the model is": confidence is the gap to the runner-up, not the model's accuracy."""
    m = active_metrics() or {}
    acc = (m.get("Subtype") or {}).get("acc")
    return ("Overall confidence reflects the gap between the top subtype and the runner-up; it is not the model's "
            "accuracy" + (f" (subtype accuracy on the test set is {100 * acc:.1f}%)." if acc is not None else "."))

CAUSATION_SENTENCE = "These values show what the prediction relied on, not causation."

def larger_or_node_positive(d):
    """True when the tumour is over 20 mm or the lymph nodes are positive (as entered): only then are pre-operative,
    immune checkpoint inhibitor, BRCA-linked and other higher-risk options shown. The report has no stage."""
    try:
        big = d.get("tumour_size") not in (None, "") and float(d["tumour_size"]) > 20
    except (TypeError, ValueError):
        big = False
    return big or node_positive(d.get("lymph_nodes"))

def small_node_negative(d):
    """report-interp: True only for a tumour of 20 mm or less with N0 (both entered): only then is the Luminal A
    "chemotherapy often adds little benefit" line shown (never alongside the options for positive nodes)."""
    try:
        small = d.get("tumour_size") not in (None, "") and float(d["tumour_size"]) <= 20
    except (TypeError, ValueError):
        small = False
    return small and str(d.get("lymph_nodes") or "") == "N0"

def larger_or_node_positive_lead(d):
    """'With a tumour over 20 mm' / 'With positive lymph nodes' / both (as entered), for the conditional bullets."""
    try:
        big = d.get("tumour_size") not in (None, "") and float(d["tumour_size"]) > 20
    except (TypeError, ValueError):
        big = False
    pos = node_positive(d.get("lymph_nodes"))
    return ("With a tumour over 20 mm and positive lymph nodes (as entered)" if big and pos else
            "With a tumour over 20 mm (as entered)" if big else "With positive lymph nodes (as entered)")
DISCORDANCE_NOT_RELIED_ON = "The AI result should not be relied on for this case."
PROVISIONAL_LABEL = "Provisional AI-assisted impression"

def size_band(mm):
    """'<=20 mm', '>20-50 mm' or '>50 mm' from the tumour size alone; None if not given."""
    if mm in (None, "") or mm != mm:
        return None
    mm = float(mm)
    for limit, label in SIZE_BANDS:
        if mm <= limit:
            return label
    return ">50 mm"

def size_band_line(mm):
    band = size_band(mm)
    if band is None:
        return None
    return (f"Tumour size {float(mm):g} mm falls in the {band} range by size alone; formal staging needs "
            "pathology and imaging.")

def node_positive(status):
    return str(status or "").startswith("N+")

def nodes_line(status):
    """The BCNB lymph-node category as entered, plus 'node-positive' if N+."""
    if status in (None, "", "Unknown", "Not provided") or status != status:
        return "Lymph nodes: not provided."
    return f"Lymph nodes: {status}" + (" (node-positive)." if node_positive(status) else ".")

def high_risk_features(d):
    """Only the high-risk features present: grade 3, N+(>2), age 40 or under."""
    out = []
    try:
        if d.get("hist_grade") not in (None, "") and int(float(d["hist_grade"])) == 3:
            out.append("grade 3")
    except (TypeError, ValueError):
        pass
    if str(d.get("lymph_nodes") or "") == "N+(>2)":
        out.append("more than 2 positive lymph nodes (N+(>2))")
    try:
        if d.get("age") not in (None, "") and float(d["age"]) <= 40:
            out.append("age 40 or under")
    except (TypeError, ValueError):
        pass
    return out

def discordance(d):
    """{'reasons': [...], 'prioritise': '...', 'text': '...'} when receptors and subtype disagree, the top two
    subtypes are close, or overall confidence is low / very low; None otherwise."""
    sub, probs = d["subtype"], d.get("subtype_probs")
    reasons, tests = [], []
    # an indeterminate receptor makes agreement not assessable: no "disagrees" claim (report-fixes)
    agr = ("not assessable" if agreement_not_assessable(d)
           else receptor_subtype_agreement(sub, d.get("er"), d.get("pr"), d.get("her2")))
    if agr not in ("agrees", "not assessable"):
        reasons.append(f"The predicted receptors {agr}.")
        tests.append("ER, PR and HER2 by IHC (ISH if HER2 is 2+)")
    tie = subtype_tie_flag(probs)
    if tie:
        reasons.append(tie)
        pair = {n for n, _ in _ranked_subtypes(sub, d.get("conf"), probs)[:2]}
        if pair == {"Luminal A", "Luminal B"}:
            tests.append("Ki-67 (separates Luminal A from Luminal B)")
        elif "HER2(+)" in pair:
            tests.append("HER2 by IHC, with ISH if 2+")
        else:
            tests.append("ER, PR and HER2 by IHC (ISH if HER2 is 2+)")
    level, _ = overall_confidence(sub, d.get("conf"), probs)
    if level in ("low", "very low (indeterminate)"):
        reasons.append(f"Overall confidence is {level}.")
        if not tests:
            tests.append("ER, PR and HER2 by IHC (ISH if HER2 is 2+)")
    if not reasons:
        return None
    prioritise = "; ".join(dict.fromkeys(tests))
    return {"reasons": reasons, "prioritise": prioritise,
            "text": f"Prioritise: {prioritise}. {DISCORDANCE_NOT_RELIED_ON}"}

def needs_reliability_explainer(d):
    """A receptor shows a high probability (80% or more) but its reliability label is 'low'."""
    for k in ("er", "pr", "her2"):
        p = d.get(f"{k}_c")
        if p is not None and float(p) >= 80 and marker_reliability(k.upper(), p) == "Low":
            return True
    return False

# ── report-fixes: withhold subtype-specific text when the AI result cannot be relied on ──
WITHHELD_MANAGEMENT = ("Subtype-specific considerations are withheld because the AI result is indeterminate; they "
                       "depend on confirmed ER, PR, HER2 and Ki-67.")
WITHHELD_DESCRIPTION = "Subtype description withheld (indeterminate result)"
VERY_LOW = "very low (indeterminate)"

def confidence_very_low(d):
    return overall_confidence(d["subtype"], d.get("conf"), d.get("subtype_probs"))[0] == VERY_LOW

def withhold_subtype_specific(d):
    """Management: show only the subtype-independent lines when confidence is very low, or when the discordance box
    is there for a reason other than low confidence alone (e.g. receptors and subtype disagree). Low confidence
    alone keeps everything."""
    if confidence_very_low(d):
        return True
    dis = discordance(d)
    return bool(dis) and any(not r.startswith("Overall confidence is") for r in dis["reasons"])

def coverage_flag(density):
    """'Low tissue coverage (x%): ...' when the tissue coverage is below LOW_COVERAGE_PCT, else None."""
    try:
        v = float(str(density).rstrip("%").strip())
    except (TypeError, ValueError):
        return None
    if v < LOW_COVERAGE_PCT:
        return f"Low tissue coverage ({v:g}%): the image may not be representative of the tumour."
    return None

def patch_quality(gallery, k=3):
    """K2: per top-k attention patch (rank order): tissue fraction, mean brightness, blur (variance of the
    Laplacian) and whether it is dark, blurred or low in tissue. [] if there are no patches."""
    import cv2
    out = []
    for g in sorted(gallery or [], key=lambda g: g.get("rank", 0))[:k]:
        try:
            p = np.asarray(g["patch"]).astype(np.uint8)
            if p.ndim == 2:
                p = np.stack([p] * 3, -1)
            p = p[..., :3]
            grey = cv2.cvtColor(p, cv2.COLOR_RGB2GRAY)
            tissue = float(np.mean(cv2.cvtColor(p, cv2.COLOR_RGB2HSV)[..., 1] > TILE_SAT_THRESHOLD))
            bright = float(grey.mean())
            blur = float(cv2.Laplacian(grey, cv2.CV_64F).var())
        except Exception:
            continue
        dark, blurred, low = bright < PATCH_DARK_BELOW, blur < PATCH_BLUR_BELOW, tissue < PATCH_LOW_TISSUE_BELOW
        out.append({"rank": int(g.get("rank", len(out) + 1)), "tissue_fraction": round(tissue, 2),
                    "mean_brightness": round(bright, 1), "blur_laplacian_variance": round(blur, 1),
                    "dark": dark, "blurred": blurred, "low_tissue": low, "poor": dark or blurred or low})
    return out

def patch_quality_flag(gallery):
    """Flag text when 2 or more of the top 3 attention patches are dark, blurred or low in tissue, else None."""
    q = patch_quality(gallery)
    n = sum(x["poor"] for x in q)
    return PATCH_QUALITY_FLAG.format(n=n) if len(q) >= 2 and n >= 2 else None

def top1_attention_share(gallery):
    """Attention weight of the top patch as a % of the whole bag (MIL attention sums to 1), or None."""
    top = sorted(gallery or [], key=lambda g: g.get("rank", 0))[:1]
    try:
        return round(100 * float(top[0]["attn"]), 1) if top else None
    except (KeyError, TypeError, ValueError):
        return None

_REL_RANK = {"Low": 0, "Moderate": 1, "High": 2}

def weakest_receptor(d):
    """(marker, reliability, test AUC or None): the receptor with the lowest reliability; ties broken first by
    this case's probability (closest to 50% = indeterminate), then by the lower test AUC."""
    m = active_metrics() or {}
    rows = []
    for key, name in (("er", "ER"), ("pr", "PR"), ("her2", "HER2")):
        p = d.get(f"{key}_c")
        auc = (m.get(name) or {}).get("auc")
        dist = abs(float(p) - 50) if p is not None else 50.0
        near = dist <= MARKER_INDETERMINATE_BAND
        rows.append((_REL_RANK[marker_reliability(name, p)], not near, dist if near else 0.0,
                     auc if auc is not None else 1.0, name, marker_reliability(name, p), auc))
    r = min(rows)
    return r[4], r[5], r[6]

def weakest_receptor_reason(d, marker):
    """Why that receptor is the weakest link, in plain words."""
    p = d.get(f"{marker.lower()}_c")
    if p is not None and abs(float(p) - 50) <= MARKER_INDETERMINATE_BAND:
        return f"this case's probability is within {MARKER_INDETERMINATE_BAND:g} points of 50%"
    return "it has the lowest test AUC of the three receptors"

def subtype_class_metrics(subtype):
    """{precision, recall, n} on the test set for one subtype, from the saved confusion matrix of the deployed
    backbone in results/about_numbers.json; None if unavailable."""
    from config import ABOUT_ACTIVE_BACKBONE, ABOUT_NUMBERS
    try:
        conf = ABOUT_NUMBERS["backbones"][ABOUT_ACTIVE_BACKBONE]["detail"]["subtype_confusion"]
        labels, rows = conf["labels"], conf["rows_true_cols_pred"]
        i = labels.index(subtype)
    except (TypeError, KeyError, ValueError):
        return None
    tp = rows[i][i]
    n_true, n_pred = sum(rows[i]), sum(r[i] for r in rows)
    return {"precision": tp / n_pred if n_pred else None, "recall": tp / n_true if n_true else None, "n": n_true}

def provisional_impression(d):
    """2-4 lines: subtype, receptor pattern, grade, size band, nodes, overall confidence. Never a diagnosis."""
    level, _ = overall_confidence(d["subtype"], d.get("conf"), d.get("subtype_probs"))
    rec = ", ".join(f"{m} {marker_status(d[m.lower()], d.get(f'{m.lower()}_c'))}" for m in ("ER", "PR", "HER2"))
    conf = d.get("conf")
    lines = [f"Model output most consistent with {d['subtype']}"
             + (f" ({float(conf):.1f}%)" if conf is not None else "") + f"; predicted receptor pattern: {rec}."]
    g, band = d.get("hist_grade"), size_band(d.get("tumour_size"))
    parts = [f"histological grade {int(float(g))}" if g not in (None, "") else "histological grade not provided",
             (f"tumour {float(d['tumour_size']):g} mm ({band} by size alone)" if band else "tumour size not provided"),
             nodes_line(d.get("lymph_nodes")).rstrip(".").replace("Lymph nodes:", "lymph nodes")]
    lines.append(parts[0][0].upper() + "; ".join(parts)[1:] + ".")
    lines.append(f"Overall confidence: {level}. Not a diagnosis: requires IHC confirmation and pathologist verification.")
    return lines

# ── report-interp: "What this means" (one paragraph), from signals computed here ──────────────────────────────────
LIFT_MIN_POINTS = 15     # image alone -> with inputs: a rise of this many points means the inputs carried much of it
MAX_SIGNALS = 3          # the paragraph covers the 3 highest-priority signals (3 to 5 sentences in all)

def image_alone_top(d):
    """(subtype, probability %) that the image alone gives (all clinical inputs at the training average), or None."""
    sc = (d.get("contributions") or {}).get("subtype") or {}
    allp = sc.get("reference_all")
    if allp:
        k = max(allp, key=allp.get)
        return k, float(allp[k])
    if sc.get("reference") is not None:
        return d["subtype"], float(sc["reference"])
    return None

def interpretation_signals(d, gallery=None):
    """Signals for "What this means", highest priority first: [{'id', 'detailed', 'simple', 'words'}]. 'detailed' and
    'simple' are the fixed sentences (also given to Gemini to phrase); 'words' = groups of words, one of each group
    must appear in an AI paragraph that covers the signal. Never more than 2 numbers in all (only 'inputs_lifted')."""
    sub = d["subtype"]
    level, _ = overall_confidence(sub, d.get("conf"), d.get("subtype_probs"))
    dis = discordance(d)
    # an indeterminate result: no signal sentence names the subtype (it would read as the likely answer)
    vl = level == VERY_LOW or bool(dis and any(not r.startswith("Overall confidence is") for r in dis["reasons"]))
    name = "the top subtype" if vl else sub
    out = []
    if level == VERY_LOW:
        out.append({"id": "indeterminate", "words": [("indeterminate", "too close", "not settled", "could not",
                                                       "uncertain", "unclear")],
                    "detailed": "The top two subtypes are too close to call.",
                    "simple": "The model could not clearly choose one subtype."})
    elif level == "low":
        out.append({"id": "low_confidence", "words": [("low confidence", "confidence is low", "not very sure",
                                                        "weak", "uncertain", "less sure")],
                    "detailed": "Overall confidence is low, so the subtype is a weak call.",
                    "simple": "The model is not very sure about the subtype."})
    conflict = receptor_conflict(d)
    if conflict:
        words = [(m,) for m, _ in conflict["issues"]] + [tuple(dict.fromkeys(s for _, s in conflict["issues"]))]
        names = _join([f"{m} is {s}" for m, s in conflict["issues"]])
        text = (conflict["text"] if not vl else
                f"{names}, which does not fit the usual pattern of the top subtype ({SUBTYPE_PATTERN[sub]}).")
        out.append({"id": "receptor_conflict", "words": words, "detailed": text,
                    "simple": f"The receptor results ({names}) do not match the usual pattern of {name}."})
    top = image_alone_top(d)
    sc = (d.get("contributions") or {}).get("subtype") or {}
    if top and sc.get("full") is not None:
        img_sub, img_p = top
        full = float(sc["full"])
        if img_sub != sub:
            out.append({"id": "inputs_lifted", "words": [("image",), ("clinical", "inputs", "details")],
                        "detailed": f"From the image alone the model favoured {img_sub} ({img_p:.1f}%); this patient's "
                                    f"clinical inputs moved the result to {name}, so they carried much of the prediction.",
                        "simple": f"The image alone pointed to {img_sub}; the patient's details (age, size, grade, "
                                  f"nodes) changed the result to {name}."})
        elif full - float(sc.get("reference", full)) >= LIFT_MIN_POINTS:
            ref = float(sc["reference"])
            out.append({"id": "inputs_lifted", "words": [("image",), ("clinical", "inputs", "details")],
                        "detailed": f"From the image alone {name} was {ref:.1f}%; this patient's clinical inputs raised "
                                    f"it to {full:.1f}%, so they carried much of the prediction.",
                        "simple": f"The image alone gave a lower result for {name}; the patient's details (age, size, "
                                  "grade, nodes) raised it."})
    q = patch_quality(gallery if gallery is not None else d.get("gallery"))
    poor = len(q) >= 2 and sum(x["poor"] for x in q) >= 2
    low_cov = coverage_flag(d.get("density")) is not None
    if poor or low_cov or d.get("low_tissue"):
        # (worded differently from the patch description, which gives the detail)
        out.append({"id": "image_quality", "words": [("tissue", "artefact", "artifact", "blur", "dark", "coverage",
                                                       "image quality", "unclear")],
                    "detailed": ("Image quality limits this result (unclear top patches), so it may reflect the image "
                                 "rather than the tumour." if poor else
                                 "The image has little tissue, so it may not represent the tumour."),
                    "simple": "The image has little tissue or unclear areas, so the result may be less dependable."})
    if all(marker_reliability(m, d.get(f"{m.lower()}_c")) == "Low" for m in ("ER", "PR", "HER2")):
        out.append({"id": "all_receptors_low", "words": [("reliab",)],
                    "detailed": "All three receptor results have Low reliability, so none of them should be used "
                                "before IHC.",
                    "simple": "All three receptor results are of Low reliability, so laboratory tests are needed."})
    if not out:
        out.append({"id": "consistent", "words": [("fit", "agree", "consistent", "match")],
                    "detailed": f"The predicted receptors fit {name}, confidence is {level} and the image has adequate "
                                "tissue, so the result is internally consistent.",
                    "simple": f"The receptor results fit {name} and the model is reasonably sure."})
    return out[:MAX_SIGNALS]

def what_this_means_fixed(d, style, gallery=None):
    """The fixed "What this means" paragraph (3 to 5 sentences) from the same signals the AI is given."""
    sub = d["subtype"]
    sig = interpretation_signals(d, gallery)
    dis = discordance(d)
    first = ((dis or {}).get("prioritise") or "").split(";")[0].split(" by IHC")[0].split(" (")[0] or weakest_receptor(d)[0]
    vl = confidence_very_low(d) or bool(dis and any(not r.startswith("Overall confidence is") for r in dis["reasons"]))
    if style == "simple":
        lead = (f"The computer model's top match, {sub}, is uncertain and cannot be relied on yet." if vl else
                f"The computer model's closest match is {sub}.")
        end = "The laboratory tests (IHC) and the pathologist decide the final result."
    else:                       # an indeterminate result is never presented as the likely subtype
        lead = (f"The model's top match, {sub}, is indeterminate." if vl else
                f"The model's best match for this slide is {sub}.")
        end = f"Next step: confirm {first} first by IHC; the AI result is not a diagnosis."
    return " ".join([lead] + [s[style] for s in sig] + [end])

def conditional_workup(d):
    """Extra work-up rows that depend on this patient: germline BRCA1/2 testing (Triple Negative, age 60 or
    under) and systemic staging imaging (node-positive)."""
    from report_content import CONDITIONAL_WORKUP
    rows = []
    try:
        young = d.get("age") not in (None, "") and float(d["age"]) <= 60
    except (TypeError, ValueError):
        young = False
    if d.get("subtype") == "Triple Negative" and young:
        rows.append(CONDITIONAL_WORKUP["brca_tn_age60"])
    if node_positive(d.get("lymph_nodes")):
        rows.append(CONDITIONAL_WORKUP["staging_node_pos"])
    return rows

# Section 3 of the reports: five labelled lines, written by Gemini or by the template below
INTERP_LABELS = ("What was predicted", "How sure the model is", "Image alone versus this patient's inputs",
                 "Clinical inputs that moved the prediction", "Agreement between receptors and subtype")
# Gemini writes only these two labelled parts; the five lines above are always the fixed template, and
# management, work-up and follow-up come from report_content.py (never from Gemini)
AI_EXTRA_LABELS = ("Narrative", "Patch description")
AI_LABELS = AI_EXTRA_LABELS
MDT_SENTENCE = "Management is decided by the multidisciplinary team."   # last sentence of every interpretation
# Images sent to Gemini: the top-attention patches only (the PDF still shows ATTN_SHARE_TOP_K of them)
AI_PATCHES_FOR_GEMINI = 3
AI_PATCH_PX, AI_PATCH_JPEG_QUALITY = 224, 80
AI_PATCH_DISCLAIMER = ("The narrative and patch description are AI-written from the computed facts and 3 sampled "
                       "patches, not validated for histopathology, and not a diagnosis.")
AI_TEXT_ONLY_DISCLAIMER = ("The narrative is AI-written from the computed facts, not validated for histopathology, "
                           "and not a diagnosis. No patch images were sent for this summary.")
NO_IMAGES_PATCH_TEXT = "Not available: the patch images could not be sent, so no patch description was written."
TEXT_ONLY_SOURCE_NOTE = "text only: patch images not sent"

def template_interpretation(f):
    """The same five labelled lines as the AI interpretation, built from the facts with fixed wording."""
    sub = f["predicted_subtype"].rsplit(" (", 1)[0]
    rp  = f["receptor_predictions"]
    # tonight-ready: receptor percentages are shown in sections 2-3 (impression, summary table) only
    rec = ", ".join(f"{m} {r['result']}" for m, r in rp.items())
    l1 = (f"The model predicted {f['predicted_subtype']}"
          + (f", with {f['runner_up_subtype']} as the runner-up." if f["runner_up_subtype"] != "not available" else ".")
          + f" Receptor predictions: {rec} (probabilities in the summary table).")
    l2 = (f"Overall confidence is {f['overall_confidence']}"
          + (f": the top two subtypes are {f['margin_percentage_points']} percentage points apart."
             if f["margin_percentage_points"] != "not available" else ".")
          )   # report-interp: the raw-output sentence is printed once, under the receptor table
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
        l4 = " ".join(parts) + " " + CAUSATION_SENTENCE
    l5 = f["receptors_versus_subtype"]
    implied = f["subtype_implied_by_predicted_receptors"]
    if implied == LUMINAL_UNDETERMINED:
        l5 += (" Together, the predicted receptors imply a Luminal subtype. Luminal A versus B is separated by "
               "Ki-67, which this system does not use.")
    elif implied not in ("not assessable", sub):
        l5 += f" Together, the predicted receptors would imply {implied}."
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

# Specific drug names are not allowed in the AI text (drug CLASSES such as endocrine therapy are)
BANNED_DRUG_NAMES = AI_FORBIDDEN_DRUGS   # the list lives in config.py (easy to extend)
_DRUG_RE = re.compile(r"\b(" + "|".join(BANNED_DRUG_NAMES) + r")\b", re.I)

def _drug_names(text):
    """Specific drug names found in `text` (whole word, case-insensitive), in order, no repeats."""
    return list(dict.fromkeys(m.group(1).lower() for m in _DRUG_RE.finditer(text)))

# Internal fact keys (snake_case, e.g. overall_confidence, image_alone) must never reach the report text
_KEY_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]*[A-Za-z0-9]\b")
# Doses and dosing words; treatment orders
_DOSE_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|ug|g|ml|units?|iu|gy)\b(?:\s*/\s*(?:m2|m\^2|kg|day|week))?"
                      r"|\bmg\s*/\s*(?:m2|kg)\b|\b(?:dose|doses|dosage|dosing)\b", re.I)
_ORDER_RE = re.compile(r"\bshould be treated with\b|\bshould receive\b|\bmust be treated\b|\bmust receive\b", re.I)

def _leaked_keys(text):
    return list(dict.fromkeys(_KEY_RE.findall(text)))

def _interpretation_problems(text, facts):
    """[(kind, explanation)] for an AI interpretation that breaks a rule; [] if it is acceptable.
    Checks: the two labelled parts in order, the fixed last sentence, every number is in the facts, no specific
    drug names, no doses, no treatment orders ("should be treated with") and no internal key names."""
    problems = []
    if parse_interpretation(text, AI_LABELS) is None:
        problems.append(("format", "it must be exactly two lines, each starting with one of these labels, in "
                                   "this order: " + "; ".join(AI_LABELS)))
    if not text.rstrip().endswith(MDT_SENTENCE):
        problems.append(("ending", f'it must end with exactly this sentence: "{MDT_SENTENCE}"'))
    unknown = _unknown_numbers(text, facts)
    if unknown:
        problems.append(("numbers", "it used numbers that are not in CASE FACTS: " + ", ".join(unknown)))
    drugs = _drug_names(text)
    if drugs:
        problems.append(("drugs", "it named specific drugs (" + ", ".join(drugs) + "); do not name any drug"))
    doses = list(dict.fromkeys(m.group(0) for m in _DOSE_RE.finditer(text)))
    if doses:
        problems.append(("doses", "it mentioned doses or dosing (" + ", ".join(doses) + "); do not"))
    if _ORDER_RE.search(text):
        problems.append(("orders", 'it gave a treatment order such as "should be treated with"; do not'))
    keys = _leaked_keys(text)
    if keys:
        problems.append(("keys", "it used internal field names (" + ", ".join(keys) + "); use plain words"))
    return problems

# Plain-language labels for the facts in the prompt (Gemini never sees the internal snake_case keys)
FACT_LABELS = {
    "predicted_subtype": "Predicted subtype (probability)",
    "runner_up_subtype": "Runner-up subtype (probability)",
    "margin_percentage_points": "Margin between the top two subtypes (percentage points)",
    "overall_confidence": "Overall confidence",
    "receptor_predictions": "Receptor predictions",
    "result": "Result", "probability": "Probability", "reliability": "Reliability (from the test-set AUC)",
    "image_alone": "Image alone (all clinical inputs at the training average)",
    "with_patient_inputs": "With this patient's clinical inputs",
    "inputs_pushing_towards_predicted_subtype": "Inputs that pushed towards the predicted subtype (points)",
    "inputs_pushing_away_from_predicted_subtype": "Inputs that pushed away from the predicted subtype (points)",
    "inputs_with_little_effect": "Inputs with little effect",
    "inputs_not_provided": "Inputs not provided (training average used)",
    "receptors_versus_subtype": "Receptors versus subtype",
    "subtype_implied_by_predicted_receptors": "Subtype implied by the predicted receptors",
    "tumour_size_band": "Tumour size band",
    "lymph_nodes": "Lymph nodes",
    "high_risk_features": "High-risk features present",
    "discordance": "Discordance or uncertainty",
}

def _plain_facts(d):
    """The facts with plain-language labels instead of the internal keys (recursively)."""
    if isinstance(d, dict):
        return {FACT_LABELS.get(k, k): _plain_facts(v) for k, v in d.items()}
    return d

def _interpretation_prompt(facts, with_images=True):
    k = AI_PATCHES_FOR_GEMINI
    if with_images:
        seen = (f"- You also receive {k} image patches (H&E, {AI_PATCH_PX} px), the {k} tiles the model gave the most "
                f"attention. You see these {k} sampled patches only, not the whole slide, and no heatmap.")
        patch_line = (f"{AI_EXTRA_LABELS[1]}: one to three sentences describing only what is visible in the {k} patches, "
                      'in careful language ("appears", "may"). Do not claim tumour boundaries or a diagnosis. If the '
                      "patches seem inconsistent with the predicted subtype or receptor results, say so neutrally.")
    else:
        seen = "- No images were sent with this request: you have not seen the slide or any patch."
        patch_line = f"{AI_EXTRA_LABELS[1]}: write exactly: {NO_IMAGES_PATCH_TEXT}"
    return f"""You are helping to write the "Interpretation" section of a decision-support report for pathologists and the multidisciplinary team at Universiti Malaya Medical Centre (UMMC), Malaysia. A deep learning model ({BACKBONE_NAME}) analysed one breast cancer H&E slide image together with {N_CLIN_WORD} clinical inputs (age, tumour size, histological grade, lymph nodes). The software has already written the fixed lines of the section (what was predicted, how sure, image alone versus the patient's inputs, which inputs moved the prediction, agreement of receptors and subtype). You write only a short narrative around them and the patch description.

CASE FACTS (computed by the software; these are the ONLY facts and numbers you may use):
{_facts_text(_plain_facts(facts))}

Notes on the facts:
- "Image alone" is the predicted-subtype probability from the same image with all {N_CLIN_WORD} clinical inputs at the training average; "With this patient's clinical inputs" is the probability with this patient's values.
- The points next to each input are exact Shapley values: how much that input moved the predicted-subtype probability, in percentage points. They show what the prediction relied on, not causation.
- "Reliability" comes from how well the model performed on the test set for that receptor, not from this patient's probability.
- Probabilities are raw, uncalibrated model outputs.
{seen}

Write exactly two lines, in this order. Start each line with its label exactly as written below, then a colon:
{AI_EXTRA_LABELS[0]}: two to four short sentences in plain clinical language that tie the facts together: what the model output suggests and how sure it is (agreement of receptors and subtype, the margin, the reliability), any high-risk features present, and any discordance or uncertainty listed. Say that the result needs IHC confirmation and pathologist verification.
{patch_line} End this line with exactly this sentence: "{MDT_SENTENCE}"

HARD RULES:
- Never override the model's predicted subtype or receptor results, and never state a diagnosis.
- Use only numbers that appear in CASE FACTS, copied exactly as written there; do not invent percentages or statistics.
- Use plain words only; never write field names, variable names or anything with an underscore.
- Do not name any drug, dose, regimen or schedule, and do not write treatment orders such as "should be treated with". Management is covered elsewhere in the report.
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
    # the patch line keeps the fixed sentence and the closing MDT sentence
    return "\n".join(f"{lbl}: {NO_IMAGES_PATCH_TEXT + ' ' + MDT_SENTENCE if lbl == AI_EXTRA_LABELS[1] else body}"
                     for lbl, body in items)

def generate_ai_summary(er, pr, her2, subtype, confidence, density, ki67,
                        er_c=0, pr_c=0, her2_c=0, age=None, tumour_size=None, hist_grade=None,
                        menopausal=None, lymph_nodes=None, family_history=False,
                        subtype_probs=None, n_patches=None, attn_vals=None, contributions=None, gallery=None,
                        styles=("simple", "detailed")):
    """AI-written sections (ai_report.py): (summary, source, error), one Gemini request per report style in `styles`.
    Older description: One Gemini call (JSON, both styles) from FACTS + the reviewed CONTENT_BANK (+ up to 3 patches); every section is
    checked; one whole-call retry; sections still failing keep their fixed text. If no section is usable, or Gemini is
    unavailable, the fixed template is returned with TEMPLATE_SOURCE, as before. Only rule categories are logged,
    never the generated text. menopausal / n_patches etc. are accepted for old callers."""
    from ai_report import generate_ai_report          # imported here: ai_report imports this module
    d = dict(er=er, pr=pr, her2=her2, subtype=subtype, conf=confidence, ki67=ki67, er_c=er_c, pr_c=pr_c,
             her2_c=her2_c, age=age, tumour_size=tumour_size, hist_grade=hist_grade, lymph_nodes=lymph_nodes,
             subtype_probs=subtype_probs, contributions=contributions, density=density)
    # report-interp: one request per style in `styles` (the app asks for one style per click)
    return generate_ai_report(d, gallery, styles)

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

def _retry_delay_s(message):
    """Retry delay in seconds that Gemini suggests in an error message ('retryDelay': '59784s' or
    'retry in 16h36m24.4s'); None if there is none."""
    m = re.search(r"retryDelay'?\"?\s*:\s*'?\"?(\d+(?:\.\d+)?)s", message)
    if m:
        return float(m.group(1))
    m = re.search(r"retry in (?:(\d+)h)?(?:(\d+)m)?(?:(\d+(?:\.\d+)?)s)?", message, re.I)
    if m and any(m.groups()):
        h, mi, se = (float(x) if x else 0.0 for x in m.groups())
        return h * 3600 + mi * 60 + se
    return None

def is_daily_quota(status, message):
    """True for a 429 that will not clear within a minute: a daily / free-tier quota, or a retry delay over 60 s."""
    if status != 429:
        return False
    delay = _retry_delay_s(message or "")
    return bool(re.search(r"per ?day|PerDay|free[_ ]tier", message or "", re.I)) or (delay is not None
                                                                                     and delay > GEMINI_DAILY_QUOTA_DELAY_S)

def _call_gemini(prompt, images=None, response_schema=None, deadline=None, timeout_s=None, min_left_s=None):
    """Try each model in the chain. `images`: optional list of JPEG bytes, sent as image parts before the text prompt.
    `response_schema`: optional JSON schema (structured output, the reply is JSON). `deadline`: time.monotonic() value
    after which no new call is started (the report's time budget). Retry policy: a daily / free-tier 429 moves to the
    next model at once; a per-minute 429 waits GEMINI_RETRY_WAITS; 503/504 get at most GEMINI_5XX_ATTEMPTS attempts per
    model; timeouts and other errors move to the next model. `timeout_s`: per-request timeout (report-interp: 25 s for the
    first request, 20 s for the retry); `min_left_s`: no request starts with less time than this left (default
    GEMINI_MIN_CALL_S). Returns (text, model, last_error)."""
    min_left = GEMINI_MIN_CALL_S if min_left_s is None else min_left_s
    api_key = get_setting("GEMINI_API_KEY")   # environment / .env first, then st.secrets
    if not api_key:
        log.error("Gemini call skipped: GEMINI_API_KEY not set in .env")
        return None, None, "GEMINI_API_KEY not set"
    from google import genai   # imported on first use (keeps start-up fast)
    contents = ([genai.types.Part.from_bytes(data=b, mime_type="image/jpeg") for b in images] + [prompt]
                if images else prompt)
    left = lambda: None if deadline is None else deadline - time.monotonic()
    last_err = None
    for model in dict.fromkeys([LLM_MODEL, *FALLBACK_LLM_MODELS]):
        n_5xx = 0
        for attempt in range(len(GEMINI_RETRY_WAITS) + 1):
            remaining = left()
            if remaining is not None and remaining < min_left:
                log.warning("Gemini call not started: the time budget for this report is used up (%ds)",
                            GEMINI_TIME_BUDGET_S)
                return None, None, "time budget exceeded"
            timeout_ms = GEMINI_TIMEOUT_MS if timeout_s is None else int(min(GEMINI_TIMEOUT_MS, timeout_s * 1000))
            if remaining is not None:
                timeout_ms = int(min(timeout_ms, remaining * 1000))
            # SDK retries disabled; retries are handled here so each attempt is logged. The timeout never runs past
            # the report's time budget.
            client = genai.Client(api_key=api_key, http_options=genai.types.HttpOptions(
                timeout=timeout_ms, retry_options=genai.types.HttpRetryOptions(attempts=1),
            ))
            cfg = ({"max_output_tokens": 8192} if response_schema is None else
                   {"max_output_tokens": 8192, "response_mime_type": "application/json",
                    "response_schema": response_schema})
            if GEMINI_THINKING_LEVEL and model.startswith("gemini-3"):
                cfg["thinking_config"] = {"thinking_level": GEMINI_THINKING_LEVEL}
            t_call = time.perf_counter()
            try:
                # Generous output limit: "thinking" tokens count towards it
                resp = client.models.generate_content(model=model, contents=contents, config=cfg)
                text = (resp.text or "").strip()
                if not text:
                    reason = resp.candidates[0].finish_reason if resp.candidates else "no candidates"
                    raise ValueError(f"empty response (finish_reason={reason})")
                # Token counts only (never the prompt or the reply); thinking tokens are reported separately
                um = getattr(resp, "usage_metadata", None)
                log.info("Gemini usage: model=%s input_tokens=%s output_tokens=%s thinking_tokens=%s "
                         "total_tokens=%s images=%d seconds=%.1f", model, getattr(um, "prompt_token_count", None),
                         getattr(um, "candidates_token_count", None), getattr(um, "thoughts_token_count", None),
                         getattr(um, "total_token_count", None), len(images or []), time.perf_counter() - t_call)
                record("Gemini call", time.perf_counter() - t_call, model)
                return text, model, None
            except Exception as e:
                status = getattr(e, "code", None)
                log.warning("Gemini call failed: model=%s attempt=%d exception=%s status=%s seconds=%.1f message=%s",
                            model, attempt + 1, type(e).__name__, status, time.perf_counter() - t_call, e)
                last_err = f"{model}: {status or type(e).__name__}"
                if is_daily_quota(status, str(e)):
                    log.warning("Gemini daily / free-tier quota reached for %s; trying the next model", model)
                    break
                if status in GEMINI_5XX:
                    n_5xx += 1
                    wait = GEMINI_5XX_WAIT_S
                elif status in GEMINI_RETRYABLE and attempt < len(GEMINI_RETRY_WAITS):
                    wait = GEMINI_RETRY_WAITS[attempt]
                else:
                    break   # 400/403/404, timeouts and other errors: move to the next model
                if status in GEMINI_5XX and n_5xx >= GEMINI_5XX_ATTEMPTS:
                    break
                remaining = left()
                if remaining is not None and remaining - wait < min_left:
                    break   # no time for another attempt on this model
                time.sleep(wait)
    return None, None, last_err


def marker_status(status, prob):
    """'Positive' / 'Negative', or 'Indeterminate' if the probability is within 50 +/- band."""
    if prob is not None and abs(prob - 50) <= MARKER_INDETERMINATE_BAND:
        return "Indeterminate"
    return status
