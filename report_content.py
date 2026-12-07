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
        "confirmation_workup": COMMON_CONFIRMATION,
        "management_considerations": COMMON_LOCAL_TREATMENT + [
            "Endocrine therapy is the main systemic treatment class for hormone-receptor positive disease, if confirmed.",
            "A genomic assay may be considered where the benefit of chemotherapy is uncertain.",
            "Chemotherapy may be considered when risk features (for example nodal involvement or the genomic result) "
            "suggest benefit; the MDT decides.",
        ],
        "follow_up": COMMON_FOLLOW_UP,
    },
    "Luminal B": {
        "typical_features": [
            "Hormone-receptor positive (ER and/or PR positive) and HER2 negative.",
            "In this study's labels, Ki-67 above 20% (Ki-67 is not used by this system).",
            "Higher proliferation and often higher grade than Luminal A.",
        ],
        "confirmation_workup": COMMON_CONFIRMATION,
        "management_considerations": COMMON_LOCAL_TREATMENT + [
            "Endocrine therapy is the main systemic treatment class for hormone-receptor positive disease, if confirmed.",
            "Chemotherapy is considered more often than for Luminal A; a genomic assay may help where its benefit is uncertain.",
        ],
        "follow_up": COMMON_FOLLOW_UP,
    },
    "HER2(+)": {
        "typical_features": [
            "HER2 overexpression (IHC 3+) or HER2 gene amplification (ISH), whatever the ER/PR status.",
            "ER and PR may be positive or negative.",
            "Often higher grade.",
        ],
        "confirmation_workup": COMMON_CONFIRMATION,
        "management_considerations": COMMON_LOCAL_TREATMENT + [
            "If HER2 positivity is confirmed, anti-HER2 targeted therapy, usually combined with chemotherapy, is considered.",
            "Pre-operative (neoadjuvant) systemic therapy may be considered for larger or node-positive tumours, per the MDT.",
            "If the tumour is also hormone-receptor positive, endocrine therapy is considered as well.",
        ],
        "follow_up": COMMON_FOLLOW_UP + [
            "If anti-HER2 therapy is given, cardiac function monitoring is usually required, per local protocol.",
        ],
    },
    "Triple Negative": {
        "typical_features": [
            "ER, PR and HER2 negative.",
            "Often high grade and highly proliferative.",
            "More common in younger patients and in carriers of a germline BRCA1 mutation.",
        ],
        "confirmation_workup": COMMON_CONFIRMATION,
        "management_considerations": COMMON_LOCAL_TREATMENT + [
            "Chemotherapy is the main systemic treatment class, if confirmed; pre-operative (neoadjuvant) treatment "
            "may be considered, per the MDT.",
            "Immunotherapy combined with chemotherapy may be considered for selected cases, per current guidelines "
            "and local availability.",
            "If a germline BRCA1/2 mutation is found, further targeted options may be discussed by the MDT.",
        ],
        "follow_up": COMMON_FOLLOW_UP + [
            "Genetic counselling if germline testing is performed.",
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
