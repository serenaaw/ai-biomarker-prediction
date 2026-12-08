"""AI-written narrative sections for both PDF reports (simple and detailed).

Gemini receives FACTS (computed here), the CONTENT_BANK (reviewed statements from report_content.py) and, for the
detailed report, up to 3 patch images. It returns JSON with one string per section (schema below). Every section is
checked on its own (validate_section); one whole-call retry; any section still failing falls back to the existing fixed
text for that section. The prompt text lives in prompts/*.txt and is read at run time.
"""
import json, os, re
from config import AI_FORBIDDEN_DRUGS, TEMPLATE_SOURCE, log
from llm import (_call_gemini, _KEY_RE, _NAME_NUMS_RE, _NUM_RE, _ranked_subtypes, _strip_emoji, conditional_workup,
                 confidence_very_low, discordance, gemini_patch_jpegs, high_risk_features, indeterminate_receptors,
                 nodes_line, overall_confidence, report_facts, size_band_line, TEXT_ONLY_SOURCE_NOTE)
from report_content import (COMMON_CONFIRMATION, COMMON_FOLLOW_UP, COMMON_LOCAL_TREATMENT, CONDITIONAL_WORKUP,
                            SUBTYPE_CONTENT)

PROMPT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts")
STYLES = ("simple", "detailed")
SECTION_KEYS = ("mdt_summary", "impression", "what_was_predicted", "confidence_reasoning", "image_vs_clinical",
                "clinical_inputs", "receptor_subtype_agreement", "patient_risk_features", "patch_description",
                "discordance_explanation", "workup_rationale", "management_discussion", "follow_up_plan")
AI_SOURCE_LINE = ("AI-written from computed facts and the reviewed content bank; not validated for histopathology; "
                  "not a diagnosis")
FIXED_LINE = "fixed template"
REJECTED_LINE = "fixed template (AI text rejected)"
# Numbers allowed in AI text besides those in FACTS / CONTENT_BANK: size-band and rule thresholds
ALLOWED_THRESHOLDS = {"20", "50", "40", "60", "80", "10"}
# Treatment classes that are subtype-specific (not allowed in management text when the result is indeterminate)
SUBTYPE_SPECIFIC_TERMS = ("endocrine", "anti-her2", "anti her2", "chemotherapy", "immunotherapy", "genomic assay",
                          "targeted")
INDETERMINATE_WORDS = ("indeterminate", "not be relied", "cannot", "uncertain", "unreliable", "not reliable",
                       "not confirmed", "withheld", "should not")
_DRUGS_RE = re.compile(r"\b(" + "|".join(re.escape(d) for d in AI_FORBIDDEN_DRUGS) + r")\b", re.I)
_DOSES_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|ug|g|ml|units?|iu|gy)\b|\bmg\s*/\s*(?:m2|kg)\b|\bgy\b"
                       r"|\bcycles?\b|\b(?:dose|doses|dosage|dosing)\b", re.I)
_PHRASES_RE = re.compile(r"should be treated|diagnosed with|the patient has", re.I)
_MARKDOWN_RE = re.compile(r"\*|`|^#{1,6}\s|^\s*[-•]\s", re.M)
_WORDS_RE = re.compile(r"\bguarantee\w*\b|\bcertain(?:ly)?\b", re.I)

# ── prompt files ───────────────────────────────────────────────────────────────
def load_prompt(name):
    with open(os.path.join(PROMPT_DIR, name), encoding="utf-8") as f:
        return f.read()

def style_limits(style):
    """{section: max characters} from the 'LIMIT key n' lines of prompts/report_style_<style>.txt."""
    return {k: int(v) for k, v in re.findall(r"^LIMIT\s+(\w+)\s+(\d+)\s*$", load_prompt(f"report_style_{style}.txt"), re.M)}

# ── FACTS and CONTENT_BANK ─────────────────────────────────────────────────────
def build_facts(d):
    """One dict with everything the narrative may say about this patient (numbers already formatted)."""
    f = report_facts(d)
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
    }

def content_bank(d, facts=None):
    """Reviewed statements for the prompt. If very_low_confidence or discordant: the general (subtype-independent)
    lines only, never the subtype-specific ones."""
    facts = facts or build_facts(d)
    bank = {"confirmation_and_workup": [f"{i}: {w}" for i, w in COMMON_CONFIRMATION]
                                       + [f"{i}: {w}" for i, w in conditional_workup(d)],
            "local_treatment": list(COMMON_LOCAL_TREATMENT),
            "follow_up": list(COMMON_FOLLOW_UP)}
    if not (facts["very_low_confidence"] or facts["discordant"]):
        c = SUBTYPE_CONTENT.get(d["subtype"], {})
        bank["subtype"] = d["subtype"]
        bank["typical_features"] = list(c.get("typical_features", []))
        bank["subtype_management"] = [m for m in c.get("management_considerations", []) if m not in COMMON_LOCAL_TREATMENT]
        bank["subtype_follow_up"] = [x for x in c.get("follow_up", []) if x not in COMMON_FOLLOW_UP]
    return bank

# ── schema (both styles in one call) ───────────────────────────────────────────
def _style_schema(style):
    props = {k: {"type": "STRING"} for k in SECTION_KEYS if k not in ("workup_rationale",)}
    if style == "detailed":
        props["workup_rationale"] = {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
            "item": {"type": "STRING"}, "for_this_patient": {"type": "STRING"}}}}
    else:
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

def validate_section(key, value, facts, bank, limit, subtype):
    """[(kind, detail)] for one section; [] if it is acceptable."""
    text = section_text(value).strip()
    problems = []
    if not text:
        return [("empty", "the section is empty")]
    unknown = sorted(set(_NUM_RE.findall(_NAME_NUMS_RE.sub(" ", text))) - _allowed_numbers(facts, bank))
    if unknown:
        problems.append(("numbers", "numbers not in FACTS: " + ", ".join(unknown)))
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
    if facts["very_low_confidence"] or facts["discordant"]:
        sub_re = re.escape(subtype)
        for sent in re.split(r"(?<=[.!?])\s+|\n", text):
            # the name next to its own probability ("24.6% Luminal B", "Luminal B (35.9%)") only reports a number
            bare = re.sub(rf"\d+(?:\.\d+)?%\s*{sub_re}|{sub_re}\s*\(\d+(?:\.\d+)?%\)", " ", sent, flags=re.I)
            # the FACTS test description ("Ki-67 (separates Luminal A from Luminal B)") names subtypes, not a verdict
            if facts.get("test_to_prioritise"):
                bare = bare.replace(facts["test_to_prioritise"], " ")
            if subtype.lower() in bare.lower() and not any(w in sent.lower() for w in INDETERMINATE_WORDS):
                problems.append(("subtype_as_likely", "presents the predicted subtype as likely: " + sent.strip()[:90]))
                break
        if key == "management_discussion" and (subtype.lower() in text.lower()
                                               or any(t in text.lower() for t in SUBTYPE_SPECIFIC_TERMS)):
            problems.append(("management_not_generic", "subtype-specific management for an indeterminate result"))
    # workup_rationale: the limit is per item (one short sentence per work-up item)
    sizes = [len(section_text([x])) for x in value] if isinstance(value, list) else [len(text)]
    if limit and max(sizes) > limit:
        problems.append(("too_long", f"{max(sizes)} characters (limit {limit}{' per item' if isinstance(value, list) else ''})"))
    return problems

def expected_keys(style, facts, with_images):
    keys = [k for k in style_limits(style)]
    if not (facts["very_low_confidence"] or facts["discordant"]):
        keys = [k for k in keys if k != "discordance_explanation"]
    if not with_images or style == "simple":
        keys = [k for k in keys if k != "patch_description"]
    return keys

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
    facts = build_facts(d)
    bank = content_bank(d, facts)
    images = gemini_patch_jpegs(gallery)
    use_images = bool(images)
    limits = {s: style_limits(s) for s in STYLES}
    accepted = {s: {} for s in STYLES}
    failed = {s: {} for s in STYLES}
    feedback, model, err, retries = "", None, None, 0
    for attempt in range(2):
        text, model_used, err = _call_gemini(build_prompt(facts, bank, use_images, feedback),
                                             images if use_images else None, response_schema=RESPONSE_SCHEMA)
        if not text and use_images:
            log.warning("AI report call with %d patch images failed (%s); retrying once without images", len(images), err)
            use_images = False
            text, model_used, err = _call_gemini(build_prompt(facts, bank, False, feedback), None,
                                                 response_schema=RESPONSE_SCHEMA)
        if not text:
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
                probs = validate_section(k, got.get(k), facts, bank, limits[s].get(k), d["subtype"])
                if probs:
                    failed[s][k] = probs
                else:
                    accepted[s][k] = got[k] if k == "workup_rationale" else _strip_emoji(got[k]).strip()
                    failed[s].pop(k, None)
        if not any(failed[s] for s in STYLES):
            break
        if attempt == 0:
            retries += 1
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
    summary = {"version": 10, "source": source, "retries": retries, "simple": accepted["simple"],
               "detailed": accepted["detailed"], "rejected": rejected,
               "violations": {s: {k: [kind for kind, _ in v] for k, v in failed[s].items()} for s in STYLES}}
    return json.dumps(summary, ensure_ascii=False), source, None

def parse_ai_summary(summary, source):
    """The stored AI report dict, or None (fixed text everywhere) for the template source or old summaries."""
    if not summary or source == TEMPLATE_SOURCE:
        return None
    obj = _parse_json(summary)
    return obj if obj and obj.get("version") == 10 else None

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
