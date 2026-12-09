"""AI-written narrative sections for both PDF reports (simple and detailed).

Gemini receives FACTS (computed here), the CONTENT_BANK (reviewed statements from report_content.py) and, for the
detailed report, up to 3 patch images. It returns JSON with one string per section (schema below). Every section is
checked on its own (validate_section); one whole-call retry; any section still failing falls back to the existing fixed
text for that section. The prompt text lives in prompts/*.txt and is read at run time.
"""
import json, os, re, time
from config import (AI_FORBIDDEN_DRUGS, AI_SERVICE_NOTE, CLINICAL_DISPLAY, GEMINI_MIN_CALL_S, GEMINI_TIME_BUDGET_S,
                    STRONG_INPUT_MIN_POINTS, TEMPLATE_SOURCE, log)
from llm import (larger_or_node_positive, _call_gemini, _KEY_RE, _NAME_NUMS_RE, _NUM_RE, _ranked_subtypes, _strip_emoji, conditional_workup,
                 confidence_very_low, discordance, gemini_patch_jpegs, high_risk_features, indeterminate_receptors,
                 nodes_line, overall_confidence, patch_quality, report_facts, size_band_line, TEXT_ONLY_SOURCE_NOTE,
                 top1_attention_share, weakest_receptor, weakest_receptor_reason)
from report_content import (COMMON_BRCA_TESTING, COMMON_CONFIRMATION, COMMON_FOLLOW_UP, COMMON_LOCAL_TREATMENT, CONDITIONAL_WORKUP,
                            KI67_GENERAL, KI67_ITEM, SUBTYPE_CONTENT, confirmation_for)

PROMPT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts")
STYLES = ("simple", "detailed")
# K2: "narrative" added; the "For this patient" work-up lines are rule-generated (pdf_report.workup_patient_lines)
SECTION_KEYS = ("mdt_summary", "impression", "narrative", "what_was_predicted", "confidence_reasoning",
                "image_vs_clinical", "clinical_inputs", "receptor_subtype_agreement", "patient_risk_features",
                "patch_description", "discordance_explanation", "management_discussion", "follow_up_plan")
SUMMARY_VERSIONS = (10, 11)        # 11 = K2 (narrative, no workup_rationale); 10 still readable
AI_SOURCE_LINE = ("AI-written from computed facts and the reviewed content bank; not validated for histopathology; "
                  "not a diagnosis")
FIXED_LINE = "fixed template"
REJECTED_LINE = "fixed template (AI text rejected)"
# Numbers allowed in AI text besides those in FACTS / CONTENT_BANK: size-band and rule thresholds
ALLOWED_THRESHOLDS = {"20", "50", "40", "60", "80", "10"}
# Treatment classes that are subtype-specific (not allowed in management text when the result is indeterminate)
SUBTYPE_SPECIFIC_TERMS = ("endocrine", "anti-her2", "anti her2", "chemotherapy", "immunotherapy", "genomic assay",
                          "targeted", "parp", "checkpoint", "platinum", "cdk4/6", "ovarian function")
INDETERMINATE_WORDS = ("indeterminate", "not be relied", "cannot", "uncertain", "unreliable", "not reliable",
                       "not confirmed", "withheld", "should not")
_DRUGS_RE = re.compile(r"\b(" + "|".join(re.escape(d) for d in AI_FORBIDDEN_DRUGS) + r")\b", re.I)
_DOSES_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|ug|g|ml|units?|iu|gy)\b|\bmg\s*/\s*(?:m2|kg)\b|\bgy\b"
                       r"|\bcycles?\b|\b(?:dose|doses|dosage|dosing)\b", re.I)
_PHRASES_RE = re.compile(r"should be treated|diagnosed with|the patient has", re.I)
_MARKDOWN_RE = re.compile(r"\*|`|^#{1,6}\s|^\s*[-•]\s", re.M)
_WORDS_RE = re.compile(r"\bguarantee\w*\b|\bcertain(?:ly)?\b", re.I)
# K2: internal terms (prompt vocabulary, file names, paths) never reach the report
_INTERNAL_RE = re.compile(r"content[\s_-]*bank|\bfacts\b|\b[\w.-]+\.(?:json|npz|npy|pth|pt|py|csv|txt|xlsx|pkl)\b"
                          r"|\b[A-Za-z]:[\\/]|\b(?:results|prompts|qa|ui|data|models?)/", re.I)
# K2: "should not be relied on" belongs to the impression (and the fixed discordance box) only
_RELIED_RE = re.compile(r"\brel(?:y|ied|ying)\s+(?:up)?on\b", re.I)
RELIED_ALLOWED = ("impression",)
# words that present a subtype as the answer (checked even when the subtype sits next to its probability)
LIKELY_WORDS = ("likely", "probabl", "most consistent", "consistent with", "suggest", "favour", "favor", "in keeping",
                "the answer", "indicates", "points to")
REPEAT_WORDS = 8                   # the same run of 8+ words may not appear in two sections
# K2: patch text when 2+ of the 3 top patches are dark, blurred or low in tissue
PATCH_POOR_WORDS = ("dark", "blur", "low tissue", "little tissue", "low-cellularity", "low cellularity", "sparse",
                    "artefact", "artifact", "out of focus", "background")
PATCH_TUMOUR_WORDS = ("nest", "sheet", "tumour cell", "tumor cell", "malignant", "carcinoma")

# ── prompt files ───────────────────────────────────────────────────────────────
def load_prompt(name):
    with open(os.path.join(PROMPT_DIR, name), encoding="utf-8") as f:
        return f.read()

def style_limits(style):
    """{section: max characters} from the 'LIMIT key n' lines of prompts/report_style_<style>.txt."""
    return {k: int(v) for k, v in re.findall(r"^LIMIT\s+(\w+)\s+(\d+)\s*$", load_prompt(f"report_style_{style}.txt"), re.M)}

def style_sentences(style):
    """{section: (min, max) sentences} from the 'SENTENCES key a b' lines of the style file."""
    return {k: (int(a), int(b)) for k, a, b in
            re.findall(r"^SENTENCES\s+(\w+)\s+(\d+)\s+(\d+)\s*$", load_prompt(f"report_style_{style}.txt"), re.M)}

def count_sentences(text):
    return len([x for x in re.split(r"(?<=[.!?])\s+|\n+", (text or "").strip()) if x.strip()])

# ── FACTS and CONTENT_BANK ─────────────────────────────────────────────────────
def build_facts(d, gallery=None):
    """One dict with everything the narrative may say about this patient (numbers already formatted)."""
    f = report_facts(d)
    gallery = gallery if gallery is not None else d.get("gallery")
    pq = patch_quality(gallery)
    n_poor = sum(x["poor"] for x in pq)
    share = top1_attention_share(gallery)
    weak, weak_rel, weak_auc = weakest_receptor(d)
    dis = discordance(d) or {}
    reasons = dis.get("reasons", [])
    very_low = confidence_very_low(d)
    discordant = any(not r.startswith("Overall confidence is") for r in reasons)
    probs = _ranked_subtypes(d["subtype"], d.get("conf"), d.get("subtype_probs"))
    cov = d.get("density")
    return {
        "patient": {
            "age": f"{float(d['age']):g} years" if d.get("age") not in (None, "") else "not provided",
            "tumour_size": f"{float(d['tumour_size']):g} mm" if d.get("tumour_size") not in (None, "") else "not provided",
            "tumour_size_band": size_band_line(d.get("tumour_size")) or "not provided",
            "histological_grade": f"{int(float(d['hist_grade']))}" if d.get("hist_grade") not in (None, "") else "not provided",
            "lymph_nodes": nodes_line(d.get("lymph_nodes")),
            "high_risk_features": high_risk_features(d),
            "tissue_coverage": "not available" if cov in (None, "") else f"{str(cov).rstrip('%')}%",
        },
        "prediction": {
            "predicted_subtype": f["predicted_subtype"],
            "subtype_probabilities": {k: f"{v:.1f}%" for k, v in probs},
            "runner_up_subtype": f["runner_up_subtype"],
            "margin_percentage_points": f["margin_percentage_points"],
            "overall_confidence": f["overall_confidence"],
        },
        "receptors": f["receptor_predictions"],
        "receptor_subtype_agreement": f["receptors_versus_subtype"],
        "subtype_implied_by_receptors": f["subtype_implied_by_predicted_receptors"],
        "discordance_reasons": reasons,
        "test_to_prioritise": dis.get("prioritise", ""),
        "image_alone": f["image_alone"],
        "with_patient_inputs": f["with_patient_inputs"],
        "clinical_input_contributions": {
            "towards_predicted_subtype": f["inputs_pushing_towards_predicted_subtype"],
            "away_from_predicted_subtype": f["inputs_pushing_away_from_predicted_subtype"],
            "little_effect": f["inputs_with_little_effect"],
            "not_provided": f["inputs_not_provided"],
        },
        "very_low_confidence": very_low,
        "discordant": discordant,
        "receptors_indeterminate": bool(indeterminate_receptors(d)),
        # K2: weakest link, attention concentration, the marker to confirm first
        "weakest_receptor": {"marker": weak, "reliability": weak_rel, "why": weakest_receptor_reason(d, weak),
                             "test_auc": f"{weak_auc:.2f}" if weak_auc is not None else "not available"},
        "top1_attention_share": f"{share:g}%" if share is not None else "not available",
        "confirm_first": (dis.get("prioritise") or "").split(" (")[0] or weak,
        # K2: software measures of the top attention patches (dark / blurred / low tissue)
        # tonight-ready: no measurements (brightness, blur, tissue %) - only plain yes/no quality flags
        "top_patches": [{"rank": x["rank"], "dark": x["dark"], "blurred": x["blurred"], "low_tissue": x["low_tissue"]}
                        for x in pq],
        "tumour_over_20mm_or_node_positive": larger_or_node_positive(d),
        "poor_patches": f"{n_poor} of {len(pq)}" if pq else "not available",
        "patches_mostly_poor": len(pq) >= 2 and n_poor >= 2,
    }

def content_bank(d, facts=None):
    """Reviewed statements for the prompt. If very_low_confidence or discordant: the general (subtype-independent)
    lines only, never the subtype-specific ones."""
    facts = facts or build_facts(d)
    vl = facts["very_low_confidence"] or facts["discordant"]
    rows = ([(i, KI67_GENERAL if i == KI67_ITEM else w) for i, w in COMMON_CONFIRMATION] if vl
            else confirmation_for(d["subtype"]))
    bank = {"confirmation_and_workup": [f"{i}: {w}" for i, w in rows]
                                       + [f"{i}: {w}" for i, w in conditional_workup(d)],
            "local_treatment": list(COMMON_LOCAL_TREATMENT),
            "follow_up": list(COMMON_FOLLOW_UP)}
    if not (facts["very_low_confidence"] or facts["discordant"]):
        c = SUBTYPE_CONTENT.get(d["subtype"], {})
        bank["subtype"] = d["subtype"]
        bank["typical_features"] = list(c.get("typical_features", []))
        bank["subtype_management"] = list(c.get("management_considerations", [])) + [COMMON_BRCA_TESTING]
        if larger_or_node_positive(d):     # tonight-ready: never for a tumour of 20 mm or less with N0
            bank["options_for_tumour_over_20mm_or_node_positive"] = list(c.get("larger_or_node_positive", []))
        bank["subtype_follow_up"] = [x for x in c.get("follow_up", []) if x not in COMMON_FOLLOW_UP]
    return bank

# ── schema (both styles in one call) ───────────────────────────────────────────
def _style_schema(style):
    props = {k: {"type": "STRING"} for k in SECTION_KEYS}
    if style != "detailed":
        props.pop("patch_description", None)
    return {"type": "OBJECT", "properties": props}

RESPONSE_SCHEMA = {"type": "OBJECT", "properties": {s: _style_schema(s) for s in STYLES}}

def build_prompt(facts, bank, with_images, feedback=""):
    seen = ("The detailed report comes with up to 3 image patches (H&E), the tiles the model weighted most. You see "
            "these patches only, not the whole slide." if with_images else
            "No images were sent: write no patch_description.")
    return (load_prompt("report_system.txt") + "\n\nSTYLE (simple report):\n" + load_prompt("report_style_simple.txt")
            + "\n\nSTYLE (detailed report):\n" + load_prompt("report_style_detailed.txt")
            + "\n\n" + seen
            + "\n\nReturn one JSON object with two keys, \"simple\" and \"detailed\", each holding the sections of that "
              "report.\n\nFACTS:\n" + json.dumps(facts, indent=1, ensure_ascii=False)
            + "\n\nCONTENT_BANK:\n" + json.dumps(bank, indent=1, ensure_ascii=False) + feedback)

# ── validators ─────────────────────────────────────────────────────────────────
def _allowed_numbers(facts, bank):
    src = json.dumps(facts, ensure_ascii=False) + " " + json.dumps(bank, ensure_ascii=False)
    return set(_NUM_RE.findall(_NAME_NUMS_RE.sub(" ", src))) | ALLOWED_THRESHOLDS

def section_text(value):
    """A section as plain text (workup_rationale is a list of {item, for_this_patient})."""
    if isinstance(value, list):
        return " ".join(f"{x.get('item', '')}: {x.get('for_this_patient', '')}" for x in value if isinstance(x, dict))
    return value if isinstance(value, str) else ""

def _has(text, words):
    t = text.lower()
    return any(w.lower() in t for w in words)

_STRONG_RE = re.compile(r"\bstrong(?:er|est|ly)?\b", re.I)
# words that name each clinical input in the text (CLINICAL_DISPLAY name -> pattern)
_INPUT_WORDS = {"Age": r"\bage\b", "Tumour size": r"\b(?:tumou?r\s+)?size\b", "Histological grade": r"\bgrade\b",
                "Lymph nodes": r"\b(?:lymph\s+)?nodes?\b"}
_POINTS_RE = re.compile(r"\(([+-]?\d+(?:\.\d+)?) points\)")

def input_points(facts):
    """{input display name: |contribution| in percentage points} from FACTS; inputs not provided count as 0."""
    c = facts.get("clinical_input_contributions", {})
    out = {}
    for group in ("towards_predicted_subtype", "away_from_predicted_subtype", "little_effect", "not_provided"):
        for item in c.get(group, []):
            name = next((n for n in CLINICAL_DISPLAY.values() if item.startswith(n)), None)
            if name:
                m = _POINTS_RE.search(item)
                out[name] = abs(float(m.group(1))) if m else 0.0
    return out

def strong_input_problems(text, facts):
    """Inputs called 'strong' (strong / stronger / strongest / strongly in the same sentence) whose contribution is below
    STRONG_INPUT_MIN_POINTS percentage points. Empty list = fine."""
    pts = input_points(facts)
    bad = []
    for sentence in re.split(r"(?<=[.!?;])\s+|\n+", text):
        if not _STRONG_RE.search(sentence):
            continue
        for name, pat in _INPUT_WORDS.items():
            if re.search(pat, sentence, re.I) and pts.get(name, 0.0) < STRONG_INPUT_MIN_POINTS and name not in bad:
                bad.append(name)
    return bad

# tonight-ready rules (b, c, f): no stage, options only for larger / node-positive disease, no "risk factor" for a
# small tumour or N0, no "pathological", no morphology, no numbers in the patch description, receptor percentages only
# in the impression and MDT summary
_STAGE_RE = re.compile(r"\bstage\s+(?:[0-4]|i{1,3}v?|iv)\b", re.I)
_OPTIONS_RE = re.compile(r"immunotherap\w*|immune checkpoint|checkpoint inhibitor|\bPARP\b|\bplatinum\b|neoadjuvant|"
                         r"pre-?operative|CDK4/6|ovarian function suppression|extended endocrine", re.I)
_PATHOLOGIC_RE = re.compile(r"\bpatholog(?:ic|ical|ically)\b", re.I)
_MORPH_RE = re.compile(r"\bcellular(?:ity)?\b|\bnucle(?:i|us|ar)\b|\bglands?\b|\bglandular\b|\bmito(?:tic|ses|sis)\b|"
                       r"\bpleomorph\w*|\bnecro(?:sis|tic)\b|\btubul(?:e|es|ar)\b|\bstroma\w*|\bmorpholog\w*", re.I)
_ASCO_NUCLEI_RE = re.compile(r"stained (?:tumou?r )?(?:cell )?nuclei", re.I)
_RISK_RE = re.compile(r"risk", re.I)
_NOT_RISK_RE = re.compile(r"\b(?:not|no|lower|low)\b[\s\w-]{0,20}risk|low-risk", re.I)
_SIZE_WORD_RE = re.compile(r"\bsize\b|\b\d+(?:\.\d+)?\s*mm\b|<=\s*20", re.I)
_N0_RE = re.compile(r"\bN0\b|node-negative|negative (?:lymph )?nodes", re.I)
PERCENT_SECTIONS = ("impression", "mdt_summary")

def _small_tumour(facts):
    m = re.match(r"(\d+(?:\.\d+)?)", str(facts.get("patient", {}).get("tumour_size", "")))
    return bool(m) and float(m.group(1)) <= 20

def risk_word_problems(text, facts):
    """Sentences calling a tumour of 20 mm or less, or N0, a risk factor / high-risk feature."""
    n0 = "N0" in str(facts.get("patient", {}).get("lymph_nodes", ""))
    small = _small_tumour(facts)
    bad = []
    for sent in re.split(r"(?<=[.!?;])\s+|\n+", text):
        if not _RISK_RE.search(sent) or _NOT_RISK_RE.search(sent):
            continue
        if (small and _SIZE_WORD_RE.search(sent)) or (n0 and _N0_RE.search(sent)):
            bad.append(sent.strip()[:80])
    return bad

# risk-def: "high-risk" / "high risk" only for the features the software's own rule flags (high_risk_features in
# FACTS: grade 3, more than 2 positive lymph nodes, age 40 or under). A tumour size, N+(1-2) or N0, a grade below 3 or
# an age over 40 called high-risk is rejected (one retry, then the fixed text for that section).
_HIGH_RISK_RE = re.compile(r"\bhigh[- ]risk\b", re.I)
_NO_HIGH_RISK_RE = re.compile(r"\b(?:no|not|none|without|neither|nor)\b[\s\w-]{0,25}\bhigh[- ]risk|"
                              r"\bhigh[- ]risk\s+features?\s*(?::|are|were|is)?\s*(?:none|absent|not present)", re.I)
_HR_FEATURE_RES = {     # feature mentioned in the sentence -> the flag in high_risk_features that allows it
    "tumour size": (re.compile(r"\bsize\b|\b\d+(?:\.\d+)?\s*mm\b|\b(?:large|larger|big|bigger)\s+tumou?r", re.I), None),
    "lymph nodes": (re.compile(r"\bnod(?:e|es|al)\b|\bN\+|\bN[0-3]\b|node-positive", re.I), "positive lymph nodes"),
    "grade": (re.compile(r"\bgrade\b", re.I), "grade 3"),
    "age": (re.compile(r"\bage\b|\baged\b|\byears?\b|\byoung", re.I), "age 40 or under"),
}

def high_risk_word_problems(text, facts):
    """[(feature, sentence)] for sentences calling something high-risk that the software's rule does not flag."""
    flags = " ".join(facts.get("patient", {}).get("high_risk_features") or []).lower()
    bad = []
    for sent in re.split(r"(?<=[.!?;])\s+|\n+", text):
        if not _HIGH_RISK_RE.search(sent) or _NO_HIGH_RISK_RE.search(sent):
            continue
        for feature, (pat, flag) in _HR_FEATURE_RES.items():
            if pat.search(sent) and not (flag and flag in flags):
                bad.append((feature, sent.strip()[:80]))
                break
    return bad

def receptor_percentages(text, facts):
    """Receptor probabilities (as in FACTS) written in the text, ignoring numbers that are also other facts."""
    rec = facts.get("receptors", {})
    nums = {m.group(1) for r in rec.values() for m in [re.match(r"(\d+(?:\.\d+)?)%", str(r.get("probability", "")))] if m}
    others = set(_NUM_RE.findall(json.dumps({k: v for k, v in facts.items() if k != "receptors"}, ensure_ascii=False)))
    return sorted(n for n in nums - others if re.search(rf"(?<![\d.]){re.escape(n)}(?!\d)", text))

def validate_section(key, value, facts, bank, limit, subtype, sentences=None):
    """[(kind, detail)] for one section; [] if it is acceptable. `sentences` = (min, max) or None."""
    text = section_text(value).strip()
    problems = []
    if not text:
        return [("empty", "the section is empty")]
    unknown = sorted(set(_NUM_RE.findall(_NAME_NUMS_RE.sub(" ", text))) - _allowed_numbers(facts, bank))
    if unknown:
        problems.append(("numbers", "numbers not in FACTS: " + ", ".join(unknown)))
    weak_strong = strong_input_problems(text, facts)
    if weak_strong:
        problems.append(("strong_input", f"called strong but below {STRONG_INPUT_MIN_POINTS:g} percentage point: "
                         + ", ".join(weak_strong)))
    if _STAGE_RE.search(text):
        problems.append(("stage", "a stage was written (the report has no stage): " + _STAGE_RE.search(text).group(0)))
    if not facts.get("tumour_over_20mm_or_node_positive") and _OPTIONS_RE.search(text):
        problems.append(("options_not_justified", "option only for a tumour over 20 mm or node-positive disease: "
                         + _OPTIONS_RE.search(text).group(0)))
    risky = risk_word_problems(text, facts)
    if risky:
        problems.append(("risk_factor", "a tumour of 20 mm or less, or N0, called a risk factor: " + risky[0]))
    high = high_risk_word_problems(text, facts)
    if high:
        problems.append(("high_risk_not_flagged", f"{high[0][0]} called high-risk, but only grade 3, more than 2 "
                         "positive lymph nodes or age 40 or under are high-risk features: " + high[0][1]))
    if _PATHOLOGIC_RE.search(text):
        problems.append(("pathologic", "'" + _PATHOLOGIC_RE.search(text).group(0) + "' is not in the input"))
    morph = _MORPH_RE.search(_ASCO_NUCLEI_RE.sub(" ", text))     # the ASCO/CAP IHC cut-off wording is not morphology
    if morph:
        problems.append(("morphology", "morphological claim: " + morph.group(0)))
    if key == "patch_description" and re.search(r"\d", text):
        problems.append(("patch_numbers", "numbers in the patch description"))
    if key not in PERCENT_SECTIONS and receptor_percentages(text, facts):
        problems.append(("receptor_percent", "receptor probabilities belong to the impression and summary only: "
                         + ", ".join(receptor_percentages(text, facts))))
    if _DRUGS_RE.search(text):
        problems.append(("drugs", "drug names: " + ", ".join(sorted({m.lower() for m in _DRUGS_RE.findall(text)}))))
    if _DOSES_RE.search(text):
        problems.append(("doses", "doses or dosing: " + ", ".join(sorted({m.group(0) for m in _DOSES_RE.finditer(text)}))))
    if _PHRASES_RE.search(text):
        problems.append(("orders", "forbidden phrase: " + _PHRASES_RE.search(text).group(0)))
    if _KEY_RE.search(text):
        problems.append(("keys", "field names: " + ", ".join(sorted(set(_KEY_RE.findall(text))))))
    if _MARKDOWN_RE.search(text):
        problems.append(("markdown", "markdown symbols"))
    if _WORDS_RE.search(text):
        problems.append(("words", "forbidden word: " + _WORDS_RE.search(text).group(0)))
    if _INTERNAL_RE.search(text):
        problems.append(("internal", "internal term or path: " + _INTERNAL_RE.search(text).group(0)))
    if key not in RELIED_ALLOWED and _RELIED_RE.search(text):
        problems.append(("repetition", "'should not be relied on' belongs to the impression only"))
    if sentences and not sentences[0] <= count_sentences(text) <= sentences[1]:
        problems.append(("sentences", f"{count_sentences(text)} sentences (needs {sentences[0]} to {sentences[1]})"))
    if key == "narrative":
        weak = facts.get("weakest_receptor", {}).get("marker", "")
        share = facts.get("top1_attention_share", "")
        first = facts.get("confirm_first", "")
        c = facts.get("clinical_input_contributions", {})
        inputs = c.get("towards_predicted_subtype", []) + c.get("away_from_predicted_subtype", [])
        input_words = {"Histological": "grade", "Lymph": "node", "Tumour": "size", "Age": "age"}
        need = []
        if weak and not re.search(rf"(?<![\w-]){re.escape(weak)}(?!\(\+\))(?![\w-])", text):
            need.append(f"the weakest receptor ({weak})")
        if share and share != "not available" and share not in text:
            need.append(f"the top patch attention share ({share})")
        first_re = re.compile(rf"(?<![\w-]){re.escape(first)}(?!\(\+\))(?![\w-])") if first else None
        if first and not any(first_re.search(s_) and re.search(r"\bfirst\b", s_, re.I)
                             for s_ in re.split(r"(?<=[.!?])\s+|\n+", text)):
            need.append(f"which marker to confirm first ({first})")
        if inputs and not _has(text, [input_words.get(x.split()[0], x.split()[0]) for x in inputs]):
            need.append("the strongest clinical inputs")
        if facts["patient"].get("high_risk_features") and not _has(
                text, [w for h in facts["patient"]["high_risk_features"] for w in (h.split(" (")[0], h.split()[0])]):
            need.append("the high-risk features")
        if need:
            problems.append(("narrative_content", "missing: " + "; ".join(need)))
    if key == "follow_up_plan":
        need = [n for n, words in (("pending tests", ("pending", "awaiting", "ihc", "ki-67")),
                                   ("who reviews", ("pathologist",)),
                                   ("what if the laboratory disagrees", ("disagree", "differ", "precedence")),
                                   ("the follow-up pattern", ("follow-up", "follow up", "surveillance", "schedule")))
                if not _has(text, words)]
        if need:
            problems.append(("follow_up_content", "missing: " + "; ".join(need)))
    if key == "patch_description" and facts.get("patches_mostly_poor"):
        if not _has(text, PATCH_POOR_WORDS) or _has(text, PATCH_TUMOUR_WORDS):
            problems.append(("patch_quality", f"{facts.get('poor_patches')} top patches are dark, blurred or low in "
                             "tissue: say so and do not describe tumour cells"))
    if facts["very_low_confidence"] or facts["discordant"]:
        sub_re = re.escape(subtype)
        for sent in re.split(r"(?<=[.!?])\s+|\n", text):
            # the name next to its own probability ("24.6% Luminal B", "Luminal B (35.9%)") only reports a number
            bare = re.sub(rf"\d+(?:\.\d+)?%\s*{sub_re}|{sub_re}\s*\(\d+(?:\.\d+)?%\)", " ", sent, flags=re.I)
            # the test description in the facts ("Ki-67 (separates Luminal A from Luminal B)") names subtypes only
            if facts.get("test_to_prioritise"):
                bare = bare.replace(facts["test_to_prioritise"], " ")
            likely = subtype.lower() in sent.lower() and any(w in sent.lower() for w in LIKELY_WORDS)
            if ((subtype.lower() in bare.lower() or likely)
                    and not any(w in sent.lower() for w in INDETERMINATE_WORDS)):
                problems.append(("subtype_as_likely", "presents the predicted subtype as likely: " + sent.strip()[:90]))
                break
        if key == "management_discussion" and (subtype.lower() in text.lower()
                                               or any(t in text.lower() for t in SUBTYPE_SPECIFIC_TERMS)):
            problems.append(("management_not_generic", "subtype-specific management for an indeterminate result"))
    if limit and len(text) > limit:
        problems.append(("too_long", f"{len(text)} characters (limit {limit})"))
    return problems

def expected_keys(style, facts, with_images):
    keys = [k for k in style_limits(style)]
    if not (facts["very_low_confidence"] or facts["discordant"]):
        keys = [k for k in keys if k != "discordance_explanation"]
    if not with_images or style == "simple":
        keys = [k for k in keys if k != "patch_description"]
    return keys

def _word_runs(text, n=REPEAT_WORDS):
    w = re.findall(r"\w+(?:[.,]\d+)?%?", section_text(text).lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}

def repeated_sections(sections):
    """{key: other_key}: sections sharing a run of REPEAT_WORDS+ words with an earlier section (SECTION_KEYS order)."""
    seen, out = {}, {}
    for k in SECTION_KEYS:
        if k not in sections:
            continue
        runs = _word_runs(sections[k])
        hit = next((seen[r] for r in runs if r in seen), None)
        if hit:
            out[k] = hit
            continue
        for r in runs:
            seen.setdefault(r, k)
    return out

def _parse_json(text):
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    try:
        obj = json.loads(t)
        return obj if isinstance(obj, dict) else None
    except ValueError:
        return None

# ── generation ─────────────────────────────────────────────────────────────────
def generate_ai_report(d, gallery=None):
    """(summary_json, source, error). summary_json holds, per style, the accepted AI sections and the rejected ones;
    source is 'Gemini API (model)' or TEMPLATE_SOURCE when no AI text could be used at all (all sections fixed)."""
    facts = build_facts(d, gallery)
    bank = content_bank(d, facts)
    images = gemini_patch_jpegs(gallery)
    use_images = bool(images)
    limits = {s: style_limits(s) for s in STYLES}
    sentences = {s: style_sentences(s) for s in STYLES}
    accepted = {s: {} for s in STYLES}
    failed = {s: {} for s in STYLES}
    feedback, model, err, retries = "", None, None, 0
    deadline = time.monotonic() + GEMINI_TIME_BUDGET_S       # one time budget for every Gemini call of this report
    service_failed = False                                     # True: some fixed text is there because the service failed
    for attempt in range(2):
        if attempt and deadline - time.monotonic() < GEMINI_MIN_CALL_S:
            log.warning("AI report: no time left for the retry (%ds budget); fixed text kept", GEMINI_TIME_BUDGET_S)
            service_failed, err = True, "time budget exceeded"
            break
        text, model_used, err = _call_gemini(build_prompt(facts, bank, use_images, feedback),
                                             images if use_images else None, response_schema=RESPONSE_SCHEMA,
                                             deadline=deadline)
        if not text and use_images and err not in (None, "GEMINI_API_KEY not set", "time budget exceeded"):
            log.warning("AI report call with %d patch images failed (%s); retrying once without images", len(images), err)
            use_images = False
            text, model_used, err = _call_gemini(build_prompt(facts, bank, False, feedback), None,
                                                 response_schema=RESPONSE_SCHEMA, deadline=deadline)
        if not text:
            service_failed = err != "GEMINI_API_KEY not set"
            break
        model = model_used or model
        obj = _parse_json(_strip_emoji(text)) or {}
        if not obj:
            failed = {s: {k: [("format", "not valid JSON")] for k in expected_keys(s, facts, use_images)} for s in STYLES}
        for s in STYLES:
            got = obj.get(s) if isinstance(obj.get(s), dict) else {}
            for k in expected_keys(s, facts, use_images):
                if k in accepted[s]:
                    continue                                    # keep the first valid version of a section
                probs = validate_section(k, got.get(k), facts, bank, limits[s].get(k), d["subtype"],
                                         sentences[s].get(k))
                if probs:
                    failed[s][k] = probs
                else:
                    accepted[s][k] = _strip_emoji(got[k]).strip()
                    failed[s].pop(k, None)
            for k, other in repeated_sections(accepted[s]).items():     # K2: no repetition between sections
                accepted[s].pop(k)
                failed[s][k] = [("repetition", f"repeats {REPEAT_WORDS}+ words of another section")]
        # a rejected patch description alone does not trigger the retry: the report then prints a fixed plain sentence
        if not any(k != "patch_description" for s in STYLES for k in failed[s]):
            break
        if attempt == 0:
            retries += 1
            # task 6: which rules reject the first answer (rule names and counts only; never the text)
            first_counts = {}
            for s in STYLES:
                for p in failed[s].values():
                    for kind in {kind for kind, _ in p}:
                        first_counts[kind] = first_counts.get(kind, 0) + 1
            log.info("AI report first-call rejections per rule (sections): %s", dict(sorted(first_counts.items())))
            kinds = sorted({kind for s in STYLES for p in failed[s].values() for kind, _ in p})
            feedback = ("\n\nYour previous answer broke these rules (" + ", ".join(kinds) + ") in these sections: "
                        + "; ".join(f"{s}.{k}" for s in STYLES for k in failed[s]) + ". Write the whole answer again "
                        "and follow every rule.")
            log.warning("AI report sections rejected (%s); retrying once", ", ".join(kinds))
    if not any(accepted[s] for s in STYLES):
        log.error("AI report: no AI section usable (last error: %s); fixed text used for every section", err)
        return None, TEMPLATE_SOURCE, err or "all sections rejected"
    rejected = {s: sorted(failed[s]) for s in STYLES}
    if any(rejected.values()):
        log.warning("AI report: fixed text kept for %s", {s: v for s, v in rejected.items() if v})
    source = f"Gemini API ({model})" if use_images else f"Gemini API ({model}, {TEXT_ONLY_SOURCE_NOTE})"
    summary = {"version": 11, "source": source, "retries": retries, "simple": accepted["simple"],
               "detailed": accepted["detailed"], "rejected": rejected,
               "service_note": bool(service_failed and any(rejected.values())),
               "violations": {s: {k: [kind for kind, _ in v] for k, v in failed[s].items()} for s in STYLES}}
    return json.dumps(summary, ensure_ascii=False), source, None

SECTION_NAMES = {"mdt_summary": "MDT summary", "impression": "provisional impression", "narrative": "narrative",
                 "what_was_predicted": "what was predicted", "confidence_reasoning": "how sure the model is",
                 "image_vs_clinical": "image alone versus inputs", "clinical_inputs": "clinical inputs",
                 "receptor_subtype_agreement": "receptor agreement", "patient_risk_features": "patient-specific features",
                 "patch_description": "patch description", "discordance_explanation": "why the result is uncertain",
                 "management_discussion": "management", "follow_up_plan": "follow-up"}

def service_note_text(ai, style):
    """The AI_SERVICE_NOTE line naming the sections of this report style that fell back to fixed text, or None when
    none did. `ai` = parse_ai_summary(...) or None (the whole report uses fixed text). Call it only when the note is
    needed (service_note_needed)."""
    if not ai:
        return AI_SERVICE_NOTE.rstrip(".") + ": all AI-written sections."
    names = [SECTION_NAMES.get(k, k.replace("_", " ")) for k in (ai.get("rejected") or {}).get(style, [])]
    return AI_SERVICE_NOTE.rstrip(".") + ": " + ", ".join(names) + "." if names else None

def service_note_needed(summary, source, err=None):
    """True when the report must show AI_SERVICE_NOTE: some or all sections use fixed text because the AI service
    failed or the time budget ran out (not when the key is missing and not when the text only broke a rule)."""
    if source == TEMPLATE_SOURCE:
        return bool(err) and err not in ("GEMINI_API_KEY not set", "all sections rejected")
    return bool((parse_ai_summary(summary, source) or {}).get("service_note"))

def parse_ai_summary(summary, source):
    """The stored AI report dict, or None (fixed text everywhere) for the template source or old summaries."""
    if not summary or source == TEMPLATE_SOURCE:
        return None
    obj = _parse_json(summary)
    return obj if obj and obj.get("version") in SUMMARY_VERSIONS else None

def ai_section(ai, style, key):
    """(text, status) for one section: status 'ai' (accepted AI text), 'rejected' (AI text was rejected; use the
    fixed text) or None (no AI report: fixed text)."""
    if not ai:
        return None, None
    if key in (ai.get(style) or {}):
        return ai[style][key], "ai"
    if key in (ai.get("rejected") or {}).get(style, []):
        return None, "rejected"
    return None, None
