"""Fixed clinical text for the PDF reports, one entry per predicted subtype.

Draft for clinical review. Sources to verify: NCCN Breast, ESMO, ASCO/CAP guidelines.
Reviewed by: ________ Date: ______

Rules for this file: plain text only; general and conditional ("if confirmed", "may be considered");
drug CLASSES only (no drug names, doses or schedules); no patient-specific orders. Statements that
depend on the patient (BRCA testing by age, staging imaging if node-positive, size band, high-risk
features) are added by the software from the rules in report_rules (pdf_report.py), not stored here.
"""

# Shared by every subtype
COMMON_CONFIRMATION = [
    ("ER and PR by immunohistochemistry (IHC)",
     "ASCO/CAP: 1% or more stained tumour nuclei = positive; 1-10% is reported as ER-low positive."),
    ("HER2 by IHC, with in situ hybridisation (ISH) if IHC is 2+ (equivocal)",
     "ASCO/CAP: IHC 3+ = positive; 0 or 1+ = negative; 2+ needs ISH."),
    ("Ki-67 by IHC",
     "Separates Luminal A from Luminal B; this system does not use Ki-67. Use the local laboratory method and cut-off."),
    ("Histopathology review of the tumour (type and grade)",
     "Confirms invasive carcinoma and the Nottingham grade entered."),
]

# K2: the Ki-67 row says "separates Luminal A from Luminal B" only for luminal predictions
KI67_ITEM = "Ki-67 by IHC"
KI67_NON_LUMINAL = "Records proliferation; not needed to define {subtype}."
KI67_GENERAL = "Records proliferation; use the local laboratory method and cut-off."

def confirmation_for(subtype):
    """Confirmation rows for one predicted subtype (Ki-67 wording depends on whether it is luminal)."""
    if subtype in ("Luminal A", "Luminal B"):
        return list(COMMON_CONFIRMATION)
    why = KI67_NON_LUMINAL.format(subtype=subtype) if subtype else KI67_GENERAL
    return [(i, why if i == KI67_ITEM else w) for i, w in COMMON_CONFIRMATION]

# K2: statements added 2026-12-08, marked "Draft for clinical review" (DRAFT_FOR_CLINICAL_REVIEW lists them).
DRAFT_LABEL = "Draft for clinical review"

COMMON_LOCAL_TREATMENT = [
    "If confirmed, surgery (breast-conserving surgery or mastectomy) with axillary staging is planned by the MDT.",
    "Radiotherapy is usually considered after breast-conserving surgery, and after mastectomy in selected cases, per the MDT.",
]

COMMON_FOLLOW_UP = [
    "Pending: ER, PR and HER2 (IHC, with ISH if needed), Ki-67 and the final histopathology report.",
    "Results to be reviewed by the reporting pathologist and discussed at the MDT meeting.",
    "If confirmatory testing disagrees with this AI result, the laboratory result takes precedence: "
    "re-evaluate the case and record the discordance.",
    "Clinical review and breast imaging surveillance per local protocol.",
]

SUBTYPE_CONTENT = {
    "Luminal A": {
        "typical_features": [
            "Hormone-receptor positive (ER and/or PR positive) and HER2 negative.",
            "In this study's labels, Ki-67 of 20% or less (Ki-67 is not used by this system).",
            "Usually lower grade and lower proliferation than Luminal B.",
            "Generally the molecular subtype with the most favourable outlook.",
        ],
        "confirmation_workup": None,
        "management_considerations": COMMON_LOCAL_TREATMENT + [
            "Endocrine therapy is the main systemic treatment class for hormone-receptor positive disease, if confirmed.",
            "A genomic assay may be considered where the benefit of chemotherapy is uncertain.",
            "Chemotherapy may be considered when risk features (for example nodal involvement or the genomic result) "
            "suggest benefit; the MDT decides.",
            # Draft for clinical review (K2)
            "Luminal A disease is usually treated with endocrine therapy; chemotherapy often adds little benefit, and "
            "a genomic assay may help decide, per local guideline.",
            "Endocrine therapy is usually given for several years; extended endocrine therapy may be considered for "
            "higher-risk disease, per the MDT.",
            "For premenopausal patients at higher risk, ovarian function suppression may be considered with endocrine "
            "therapy, per the MDT.",
        ],
        "follow_up": COMMON_FOLLOW_UP + [
            # Draft for clinical review (K2)
            "Late recurrence can occur many years after treatment, so long-term follow-up is usually advised; the "
            "schedule is set by the treating team.",
        ],
    },
    "Luminal B": {
        "typical_features": [
            "Hormone-receptor positive (ER and/or PR positive) and HER2 negative.",
            "In this study's labels, Ki-67 above 20% (Ki-67 is not used by this system).",
            "Higher proliferation and often higher grade than Luminal A.",
        ],
        "confirmation_workup": None,
        "management_considerations": COMMON_LOCAL_TREATMENT + [
            "Endocrine therapy is the main systemic treatment class for hormone-receptor positive disease, if confirmed.",
            "Chemotherapy is considered more often than for Luminal A; a genomic assay may help where its benefit is uncertain.",
            # Draft for clinical review (K2)
            "Luminal B disease is usually treated with endocrine therapy, and chemotherapy is often considered because "
            "of higher proliferation, per local guideline.",
            "For higher-risk disease, a CDK4/6 inhibitor with endocrine therapy may be considered, per local guideline.",
            "If a germline BRCA1/2 pathogenic variant is found in higher-risk disease, the MDT may consider a PARP "
            "inhibitor.",
        ],
        "follow_up": COMMON_FOLLOW_UP + [
            # Draft for clinical review (K2)
            "Recurrence can occur both early and late, so long-term follow-up is usually advised; the schedule is set "
            "by the treating team.",
        ],
    },
    "HER2(+)": {
        "typical_features": [
            "HER2 overexpression (IHC 3+) or HER2 gene amplification (ISH), whatever the ER/PR status.",
            "ER and PR may be positive or negative.",
            "Often higher grade.",
        ],
        "confirmation_workup": None,
        "management_considerations": COMMON_LOCAL_TREATMENT + [
            "If HER2 positivity is confirmed, anti-HER2 targeted therapy, usually combined with chemotherapy, is considered.",
            "Pre-operative (neoadjuvant) systemic therapy may be considered for larger or node-positive tumours, per the MDT.",
            "If the tumour is also hormone-receptor positive, endocrine therapy is considered as well.",
            # Draft for clinical review (K2)
            "HER2-positive disease is usually treated with HER2-targeted therapy combined with chemotherapy, if HER2 "
            "is confirmed positive by IHC or ISH.",
            "For stage II-III disease, pre-operative systemic therapy including HER2-targeted therapy is often "
            "considered; the response at surgery may guide further HER2-targeted treatment, per local guideline.",
        ],
        "follow_up": COMMON_FOLLOW_UP + [
            "If anti-HER2 therapy is given, cardiac function monitoring is usually required, per local protocol.",
            # Draft for clinical review (K2)
            "Recurrence risk is highest in the first few years after treatment, so follow-up is usually closer early "
            "on; the schedule is set by the treating team.",
        ],
    },
    "Triple Negative": {
        "typical_features": [
            "ER, PR and HER2 negative.",
            "Often high grade and highly proliferative.",
            "More common in younger patients and in carriers of a germline BRCA1 mutation.",
        ],
        "confirmation_workup": None,
        "management_considerations": COMMON_LOCAL_TREATMENT + [
            "Chemotherapy is the main systemic treatment class, if confirmed; pre-operative (neoadjuvant) treatment "
            "may be considered, per the MDT.",
            "Immunotherapy combined with chemotherapy may be considered for selected cases, per current guidelines "
            "and local availability.",
            "If a germline BRCA1/2 mutation is found, further targeted options may be discussed by the MDT.",
            # Draft for clinical review (K2)
            "Triple-negative disease is usually treated with chemotherapy-based systemic therapy; endocrine and "
            "HER2-targeted therapy are not expected to help if ER, PR and HER2 are confirmed negative.",
            "For stage II-III disease, pre-operative systemic therapy is often considered, and may include an immune "
            "checkpoint inhibitor, per local guideline.",
            "If a germline BRCA1/2 pathogenic variant is found, the MDT may consider additional options such as "
            "platinum-based chemotherapy or a PARP inhibitor.",
        ],
        "follow_up": COMMON_FOLLOW_UP + [
            "Genetic counselling if germline testing is performed.",
            # Draft for clinical review (K2)
            "Recurrence risk is highest in the first few years after treatment, so follow-up is usually closer early "
            "on; the schedule is set by the treating team.",
        ],
    },
}

# Added by the software only when the rule applies (see report_rules in pdf_report.py)
CONDITIONAL_WORKUP = {
    "brca_tn_age60": ("Germline BRCA1/2 testing",
                      "Usually considered for triple-negative breast cancer at age 60 or under."),
    "staging_node_pos": ("Systemic staging imaging",
                         "Considered for node-positive disease, per local protocol."),
}

for _name, _c in SUBTYPE_CONTENT.items():
    _c["confirmation_workup"] = confirmation_for(_name)

# Every statement added by K2 for clinical review (the reviewer signs the header of this file)
DRAFT_FOR_CLINICAL_REVIEW = [x for _c in SUBTYPE_CONTENT.values() for x in _c["management_considerations"] + _c["follow_up"]
                             if x.startswith(("Luminal A disease", "Endocrine therapy is usually given",
                                               "For premenopausal", "Late recurrence", "Luminal B disease",
                                               "For higher-risk disease", "If a germline BRCA1/2 pathogenic",
                                               "Recurrence can occur", "HER2-positive disease", "For stage II-III",
                                               "Recurrence risk is highest", "Triple-negative disease"))]
