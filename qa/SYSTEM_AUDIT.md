# System audit: Explainable Deep Learning for Breast Cancer Histopathology Classification (BCNB)

Audit date: 2026-11-15. Read-only: no code, config, model or database was changed.

**How evidence was gathered**
- Line numbers refer to `Breast_Cancer_Project/app.py` as it is now: the pre-restyle version, plus the SHAP section added to the About page.
- "nb:" references point to text extracted from a notebook's saved code and outputs, giving the notebook file and cell number.
- The QA suite was run on throw-away copies of the project and database (section 8).
- The real `hospital.db` was only opened read-only.

Terms used once and defined here:
- **MIL (multiple-instance learning):** the model sees a "bag" of small image tiles (patches) from one patient but has only one label per patient.
- **Attention pooling:** a small network gives each patch a weight, and the bag is summarised as the weighted average of the patch features.
- **AUC:** how well a score separates two classes; 0.5 is chance level and 1.0 is perfect.
- **Majority-class baseline:** the accuracy you would get by always predicting the most common class.
- **Label leakage:** the model is given, as an input, information that is computed from the answer it is meant to predict.

---

## 1. Project map

```
FYP Stuff/
├── Breast_Cancer_Project/            ← the app (this audit)
│   ├── app.py                        Streamlit web app: login, prediction, explanations, Gemini report, PDFs, history, admin, About page (3,000+ lines)
│   ├── app_backup_before_restyle.py  copy of app.py before the pink restyle (diff: app.py only adds 4 lines at 141–144 and 22 lines at 2559–2580, the SHAP check)
│   ├── app_restyled_pink.py          the pink restyle that was undone (kept, not used)
│   ├── config_restyled_pink.toml     theme for the undone restyle (not used)
│   ├── best_mil_breast_cancer_model.pth   ResNet-18 checkpoint (45.7 MB, 2026-11-02)
│   ├── best_mil_vit_model.pth             ViT-S/16 checkpoint (87.4 MB, 2026-11-09)
│   ├── train_clinical_stats.json     training-set mean/SD of clinical inputs (10 entries; app uses 5)
│   ├── hospital.db                   SQLite database: users, patients, predictions, saved PDFs (56.5 MB)
│   ├── hospital_backup_20261113_0041.db   backup made before Phase 2 fixes
│   ├── create_user.py                command-line tool to create accounts / change passwords (prompted)
│   ├── verify_shap_library.py        cross-check of the app's Shapley numbers against the shap library
│   ├── test_vit_inference.py         one-slide CPU check of both backbones
│   ├── test_gemini.py                checks the Gemini key and model chain
│   ├── 04_gradcam_vit.ipynb          ViT Grad-CAM figures + deletion test (Colab)
│   ├── fyp_model/FYP_Stuff (1).ipynb early (May 2026) notebook, ResNet-18, training on CPU
│   ├── requirements.txt              Python packages (no versions pinned)
│   ├── .env                          GEMINI_API_KEY, GEMINI_MODEL, MODEL_BACKBONE (=vit)
│   ├── .streamlit/config.toml        light theme
│   ├── qa/                           shap_library_check.txt, this report
│   └── test_outputs/                 sample PDFs and 67 UI screenshots
├── FYP Model/
│   ├── 01_data_prep (2).ipynb        data preparation, OLD 7-input version (June 2026)
│   ├── 02_train (4).ipynb            training, OLD 7-input ResNet-18 (June 2026)
│   ├── 03_evaluate_(1) (1).ipynb     test evaluation of the OLD 7-input model (June 2026)
│   └── FYP2/01_data_prep_fyp (1).ipynb   data preparation, NEW 5-input version (2026-10-22)
├── train_id.txt / val_id.txt / test_id.txt   official BCNB split (630 / 210 / 218 patients) — not used by the project
├── patient-clinical-data.xlsx, WSIs-*.zip (18 parts), paper_patches.zip   BCNB data
├── FYP_FinalReport_22001424_Final.docx/.pdf  submitted report (2026-06-16)
├── FYP_Final_Report_v1.docx      later draft (2026-11-03)
└── FYP Viva Slides.pdf, logbooks, diagrams, literature
```

**Not on disk:**
- The training notebook for the two checkpoints the app loads. `app.py` lines 34-36 refer to `02_train_unfreeze_4_1.ipynb`; no such file exists. NOT VERIFIED how either checkpoint was trained.
- No ViT training notebook.
- No `split_ids.json`; the notebooks load it from Google Drive.
- No saved results files (no .npz, .csv or .json results anywhere in `FYP Stuff`; search output in section 3).

---

## 2. Models

### 2.1 Backbones and checkpoints

**Checkpoints on disk:**

| Backbone | In app code? | Checkpoint on disk | Size, date |
|---|---|---|---|
| ResNet-18 | yes, `BreastCancerMILModel` (line 652) | `best_mil_breast_cancer_model.pth` | 45,696,289 bytes, 2026-11-02 |
| ViT-S/16 (`vit_small_patch16_224.augreg_in21k_ft_in1k`) | yes, `ViTAttentionMIL` (line 698) | `best_mil_vit_model.pth` | 87,440,059 bytes, 2026-11-09 |
| ResNet-50 | **no** | **none** | only appears as numbers on the About page |

**Which model the app runs:**
- **Code default:** ResNet-18. `MODEL_BACKBONE = os.getenv("MODEL_BACKBONE", "resnet18")` at line 52.
- **What actually runs:** ViT-S/16, because `.env` sets `MODEL_BACKBONE=vit`.

**Load check (command output):** both checkpoints load with `strict=True` into the app's classes (0 missing, 0 unexpected keys). Both have a clinical input of **5** dimensions and 4 subtype outputs.

### 2.2 Architecture (from the code)

- **Bag size:** at most 70 patches (ResNet-18) or 40 (ViT), set at line 62.
  - Tiles are 256×256 px at native resolution, resized to 224.
  - Mostly-white or unstained tiles are dropped (`extract_tissue_patches`, line 898).
  - Fewer than 5 tissue tiles: the slide is refused (`TILE_REFUSE_BELOW`, line 70).
  - 5 to 19 tiles: the result is flagged as low tissue (`TILE_MIN_TILES`, line 69).
- **Attention pooling:** `Linear(512 or 384 → 128) → tanh → Linear(128 → 1)`, softmax over patches, then a weighted sum of patch features.
- **Clinical inputs (5):** age, tumour size, histological grade, lymph nodes and Ki-67 (line 37).
  - Each is z-scored with the training mean and SD.
  - A missing value is set to the training mean, that is z = 0 (`build_clinical_tensor`, line 839).
  - Tumour size is converted mm → cm and Ki-67 % → fraction, which matches the stats file (training means 2.245 cm and 0.310).
- **Fusion:** the clinical encoder (`5→64→64→64`, ReLU, dropout 0.2) is joined to the image embedding (512 or 384), then `Linear(→256)`, ReLU, dropout 0.3.
- **Four heads:** ER (2 classes), PR (2), HER2 (2), subtype (4: Luminal A, Luminal B, HER2(+), Triple Negative).

### 2.3 Parameter counts (computed by instantiating the app's classes)

| Part | ResNet-18 MIL | ViT-S/16 MIL |
|---|---|---|
| Backbone (feature extractor) | 11,176,512 | 21,665,664 |
| Attention | 65,793 | 49,409 |
| Clinical encoder | 8,704 | 8,704 |
| Fusion | 147,712 | 114,944 |
| 4 heads | 2,570 | 2,570 |
| **Total** | **11,401,291** | **21,841,291** |

ResNet-50 is not in the app; I computed it from torchvision: 23,508,032 without the final layer, 25,557,032 with it. The About page says "11.2M / 23.5M / 21.7M backbone parameters", which matches the backbone rows (11.18M, 23.51M, 21.67M rounded).

### 2.4 Training settings

**The checkpoints the app uses: NOT VERIFIED.** Their training notebook is not on disk (see section 1). The only training notebook present is `02_train (4).ipynb`, which trains the **old 7-input ResNet-18**. Its settings are listed below only because it is the only training code available:

**Data and inputs**
- **Split:** 740 / 159 / 159 patients (nb: 02_train cell 32 output).
  - This is the project's own split, not the official BCNB one, whose files list 630 / 210 / 218.
- **Clinical inputs: 7** — age, tumour_size, HER2_expression, hist_grade, lymph_nodes, ki67_numeric, luminal_b_signal (nb: 02_train line "CLINICAL_FEATURES =", `NUM_CLINICAL_FEATURES = 7`).
- **Label leakage:** `luminal_b_signal` is built from the true ER and PR labels plus Ki-67: `(ER_label==1) & (PR_label==1) & (ki67>0.20)` (nb: 01_data_prep (2), the `df_model['luminal_b_signal']` line). The model was given part of the answer as an input.
- **`HER2_expression`:** its training mean and SD were printed as 0.000 / 0.000 (nb: 02_train cell 12 output), so it was constant and had no effect.

**Oversampling**
- `RandomOverSampler` printed 740 → 1180 patients (nb: 02_train cell output).
- **It did not take effect:** the MIL train loader still had 740 bags, and the "after oversampling" subtype counts are 295 / 164 / 194 / 87 = 740 (nb: 02_train cell 31 output).
- The newer `FYP2/01_data_prep_fyp (1).ipynb` contains a comment saying this bug was fixed. Whether that fix was used to train the current checkpoints is NOT VERIFIED.

**Loss**
- **Class weights:** balanced inverse-frequency weights for ER, PR and HER2 (printed: ER [1.60, 0.73], PR [1.49, 0.75], HER2 [0.63, 2.44]).
- **Subtype weights:** set by hand to [1.0, 4.0, 5.0, 4.0]. The code comment says TN = 8.0, which does not match the value used.
- **Loss functions:** cross-entropy with label smoothing 0.1 for ER, PR and HER2; focal loss (γ = 2.5) for subtype.
- **Task weights:** ER 1, PR 1, HER2 1, subtype 2.

**Optimisation and checkpoint choice**
- **Optimiser:** Adam, learning rate 5e-5, weight decay 1e-4.
- **Schedule:** ReduceLROnPlateau (factor 0.3, patience 2), up to 25 epochs, early stopping after 6 epochs without improvement. Training stopped at epoch 18.
- **Best checkpoint:** chosen by **lowest average validation loss** (output: "Best model saved (val_loss=0.9069)" at epoch 12). The notebook's text says it is chosen by "best average validation accuracy", which does not match the code.

---

## 3. Results

**Saved results files:** none. A search of `FYP Stuff` for .npz, .csv, .json and .pkl files found only `train_clinical_stats.json` and two editor settings files. All numbers below come from saved notebook outputs or from constants in `app.py`.

### 3.1 Numbers that have a source on disk

These are all for the **old 7-input ResNet-18**, from `03_evaluate_(1) (1).ipynb`. That notebook defines `NUM_CLINICAL_FEATURES = 7`, so it cannot be the 5-input checkpoint the app now loads.

| Task | Validation acc. | Test acc. | Other test metrics | Source |
|---|---|---|---|---|
| ER | 92.45% | 86.79% | – | nb: 03_evaluate cells 10 and 13 outputs |
| PR | 89.94% | 86.16% | – | same |
| HER2 | 77.36% | 71.07% | – | same |
| Subtype | 67.30% | 60.38% (classification report: 0.62) | macro F1 0.58; macro AUC 0.8086 (OvR) / 0.7949 (OvO); per-class F1 LumA 0.81, LumB 0.70, HER2(+) 0.35, TN 0.44 | nb: 03_evaluate classification report and AUC cells |

**Split:** the test rows are on 159 test patients and the validation rows on 159 validation patients (printed in the same cells).

**Inconsistency inside that notebook:** "Test subtype Acc: 0.6038" but the classification report says accuracy 0.62. The two figures come from different evaluation passes.

**These numbers are affected by label leakage** (section 2.4) and do not describe the model the app runs.

### 3.2 Numbers in the app with no source on disk

`ABOUT_METRICS` (line 119) and `BACKBONE_PERFORMANCE` (line 110) contain:

| Backbone | ER acc / AUC | PR acc / AUC | HER2 acc / AUC | Subtype acc / AUC |
|---|---|---|---|---|
| ResNet-18 | 71.1 / 0.659 | 65.4 / 0.562 | 72.3 / 0.618 | 52.2 / 0.755 |
| ResNet-50 | 71.1 / 0.729 | 69.2 / 0.690 | 72.3 / 0.666 | 50.3 / 0.751 |
| ViT-S/16 | 82.4 / 0.838 | 78.0 / 0.760 | 71.7 / 0.700 | 56.0 / 0.789 |

**NOT VERIFIED.**
- I searched every notebook output for 0.659, 0.838, 0.789, 0.729 and 52.2; none were found.
- The app labels them "test set, 159 patients", but no file confirms which split they came from.
- No F1 figures exist for these models anywhere.
- The majority-class baselines (ER 80.5, PR 74.8, HER2 72.3, Subtype 40.9) and class balance figures are also NOT VERIFIED.

**Read against those baselines, if the numbers are right:**
- ResNet-18 and ResNet-50 are **below** the baseline for ER and PR, and only equal to it for HER2.
- ViT is above the baseline for ER and PR but slightly below it for HER2 (71.7 vs 72.3).

**Explainability tests**
- **Deletion test (VERIFIED):** Grad-CAM drop +0.0582 vs random +0.0200, with Grad-CAM larger in 28 of 30 patients (nb: 04_gradcam_vit cell 7 output). The About page shows 0.058 / 0.020 / 28 of 30, which matches.
- **Annotation test (NOT VERIFIED):** attention AUROC 0.67 and Grad-CAM pixel AUROC 0.50 are not found in any file.

### 3.3 Mismatches between documents

| Where | Says | Problem |
|---|---|---|
| Final report (`FYP_FinalReport_22001424_Final.docx`, abstract, sections 3.10.2–3.10.3, conclusion) | ResNet-18, "seven patient-level features", ER 86.8%, PR 86.2%, HER2 71.1%, subtype AUC 0.81, "derived luminal_b_signal feature" | Describes the old leaked model; the app uses a different, 5-input model. The v1 draft (2026-11-03) has the same text (3 occurrences of 86.8). |
| App About page / PDF / Gemini facts | ViT ER AUC 0.84, subtype accuracy 56% | No saved source (section 3.2). |
| Report vs app | Report never mentions ViT, Shapley contributions or the Gemini model chain | The report is behind the app. |
| Viva slides (`FYP Viva Slides.pdf`) | NOT VERIFIED | 82 MB; not read in this audit. |

---

## 4. App features

**How each feature was checked:**
- **QA:** the automated suite in section 8, run today on copies.
- **Code:** read in `app.py`.
- **DB:** read-only query of `hospital.db`.

| Feature | Status | Evidence |
|---|---|---|
| Login, wrong password, empty fields, SQL-injection strings | WORKS | QA B1–B4 pass. |
| Sign-up rules (length, match, duplicate, reserved admin names, role list) | WORKS | QA B5–B6. |
| Roles: doctor sees own cases, specialist sees all | WORKS | QA G1 (doctor 2/2, specialist 20/20). |
| Admin page and guard | WORKS | QA B9–B11. Admins are listed in `ADMIN_USERS` (`admin_usernames`, line 350). |
| New case: clinical input | WORKS, with limits | QA C1, C3–C6. Fields are integer-only; age 20–90. Out-of-range typing in a real browser is NOT VERIFIED (C2). |
| Image upload: bad files | WORKS | QA D3–D10 (clear messages, no prediction). |
| Prediction for 4 tasks | WORKS (technically) | QA D1/D1r: 130.jpg gives Triple Negative 59.06% (ViT) and 50.86% (ResNet-18). Accuracy of these predictions: see section 3. |
| Attention heatmap | WORKS | `build_explanations`, line 1188; QA E1. |
| Grad-CAM, ViT | WORKS | QA E1, E2 (1-patch bag), E3. |
| Grad-CAM, ResNet-18 | PARTLY | Runs (QA E1r), but on 130.jpg every map was all-zero. The app shows an info message for this case. |
| Shapley contribution chart | WORKS | QA D14 (sum check exact), D15 (failure never blocks); `verify_shap_library.py` PASS. |
| Gemini model and fallbacks | WORKS (mocked) | `gemini-3.5-flash`, then `gemini-3.1-flash-lite`, then `gemini-flash-lite-latest` (lines 178–180). |
| Gemini timeout and retries | WORKS (mocked) | 40 s timeout; retries on 429/503 after 2, 5 and 10 s (lines 182–184; QA F3–F7). |
| Banned-term filter | WORKS | QA F9, F9b, F14 (lines 81–95, 1530). |
| Template fallback and "Source:" label | WORKS | QA F5, F7, F8, F12. |
| Prompt version | WORKS | 6 (line 177; QA F15). |
| Live Gemini call today | NOT VERIFIED | Not run, to avoid API use. The DB holds 7 Gemini summaries from all three models (2026-10-21 to 2026-11-12). |
| Regenerate button (one call per click) | WORKS | QA F13. |
| Simple PDF (1 page) and detailed PDF (2 pages) | WORKS | QA F1, F2. |
| Non-Latin names in PDFs | BROKEN | QA F11: printed as "???". |
| History, re-download, probability columns | WORKS | QA G2, G3. All 20 real cases predate the probability columns, so they show blank (DB: 0 rows with `er_prob`). |
| Database under concurrent use | WORKS | QA G4 (2 × 150 writes, integrity ok). |
| CSV export (no hashes, formula guard) | WORKS | QA G5–G6. |
| About page: tabs, parameter counts, 28 numbers vs constants, SHAP section | WORKS as text | QA H1–H6. Several numbers are unsourced (section 3.2). |
| Missing checkpoint, stats file or `.env` | WORKS | QA A2–A4 (friendly messages). |

---

## 5. Explainability, exactly as implemented

**Shapley input contributions** (`compute_input_contributions`, line 1040; `clinical_contributions`, line 1024)
- **What is varied:** only the 5 clinical inputs.
- **Absent inputs:** an input that is "absent" is set to its training mean (z = 0).
- **Missing inputs:** an input that was not provided is already at z = 0, so it always gets 0.
- **The image is held fixed** at the patient's own pooled embedding in every coalition. The app reports it separately as "image evidence with average clinical inputs".
- **Method:** all 32 combinations are run in one batch; exact Shapley weights.
- **Check:** the values sum to the full probability minus the probability with all inputs at the mean. QA D14 for 130.jpg: +27.6661 = +27.6661.
- **Library comparison:** `qa/shap_library_check.txt` (2026-11-15, shap 0.54.1, KernelExplainer, nsamples = 64) gives a maximum difference of **2.98e-06 percentage points over 240 values: PASS**.
  - The 10 cases there are 5 local slides × 2 chosen clinical profiles, not test-set patients.
  - The image player is fixed, so its value is 0 by construction.

**Grad-CAM**
- **ResNet-18:** `layer4` (`model.feature_extractor[7]`, line 1087). The gradient is taken of the bag-level subtype logit; the map is shown for the top-6 attention patches.
- **ViT:** `blocks[-1].norm1`, reshaped to the 14×14 token grid (`vit_gradcam_bag`, line 1110). Near-white pixels are masked for display.

**Attention heatmap:** each analysed tile is coloured by its attention weight, min–max scaled to 0–1 and painted onto the slide thumbnail. Tiles that were not analysed stay uncoloured (`build_explanations`, lines 1193–1199).

**Are these described correctly?**

*App:* yes.
- The caption under the contributions chart says "Shows reliance, not causation".
- The Grad-CAM caption names the correct layer through `GRADCAM_LAYER` (line 56).
- The attention caption now says heatmaps are not tumour boundaries.

*About page:* yes, including the SHAP section.

*Final report:* no.
- It describes Grad-CAM and attention for the old ResNet-18 model only.
- It does not mention the ViT, Shapley contributions or the deletion test.
- It contains claims such as "the model attends to biologically meaningful morphological features" (report text, section 3.10 discussion). The quantitative evidence on disk only supports "the highlighted regions matter to the model" (deletion test). Whether they match tumour tissue is NOT VERIFIED; the annotation numbers have no source.

---

## 6. Safety and wording

**Treatment advice blocked**
- **Prompt hard rules** (lines 1485–1487): no treatment, drugs, surgery, staging, prognosis or survival.
- **Banned-term check:** a whole-word regex over 30 treatment terms and 15 staging/prognosis terms (lines 81–95). The output is regenerated once, then falls back to the template (lines 1498–1510).
- **Fixed sentence:** "Management is decided by the multidisciplinary team." is required in the summary, the simple PDF (line 2268) and the About page (line 2591).

**Diagnosis claims**
- The About page says "For pre-screening and decision support only. It does not make a diagnosis." (line 2587).
- The Home review list says it is "not a treatment-urgency assessment" (line 2815).

**Disclaimers**
- **PDFs:** both carry "AI-assisted preliminary diagnostic support only. All findings require confirmation by IHC and verification by a qualified pathologist." (lines 1810, 2321).
- **App results screens:** these show "Limited reliability. Confirm with IHC." for HER2 (line 2162) and "raw, uncalibrated" probability notes. The full disclaimer appears on the About page but **not** as a banner on the results screens.

**"Baseline" and majority-class wording still present**

*Majority-class baseline (a real comparison)*
- `ABOUT_METRICS["baseline"]`, line 134.
- About page chart and table, lines 2472, 2482–2483, 2490, 2500, 2504.
- Key line, line 2508.
- HER2 text, line 2527 ("match the majority baseline").

*"Baseline" meaning the Shapley reference point (all clinical inputs at the mean); a different meaning of the same word*
- Lines 1017, 1026, 1057.
- UI text, line 2227.
- PDF text, line 1755.
- The Gemini facts use the variable at line 1378, but the prompt text itself says "with all clinical inputs at average".

*The Gemini prompt (lines 1436–1530) contains no "majority" or "baseline" wording.*

---

## 7. Security and deployment

**Passwords** (code): PBKDF2-HMAC-SHA256, 260,000 iterations, random 16-byte salt, stored as `pbkdf2$…` (lines 304–326). Old unsalted SHA-256 hashes are accepted once and upgraded at the next login.

**Accounts in the real database** (read-only query):

| Account | Access | Stored as | Still the default password? |
|---|---|---|---|
| UM123 | specialist (all cases); also the admin if `ADMIN_USERS=UM123` | old SHA-256 | **yes ("um123")** |
| UM124 | doctor | old SHA-256 | **yes ("um124")** |
| UM125 | doctor | old SHA-256 | **yes ("um125")** |
| ImanSoffea | doctor | old SHA-256 | no |
| SerenaW | doctor | PBKDF2 | no |

- **Code:** no hard-coded passwords remain in `app.py` or `create_user.py` (grep for `um12[345]` returns nothing). Account seeding was removed.
- **Database:** the three default passwords above still work.

**Database location:** `DB_PATH = "hospital.db"`, relative to the working folder (line 45).
- On Hugging Face Spaces it would sit inside the app folder, which is **wiped on every restart**.
- It does not use `/data/hospital.db`, so data would **not** persist.

**Gemini key:** read from the environment with `os.getenv("GEMINI_API_KEY")` (line 1539), loaded from `.env` by `load_dotenv(override=True)` (line 24). The key is not hard-coded. On Spaces it would come from a Space secret.

**Missing before deployment**
1. **Database:** `DB_PATH` should be configurable and point to persistent storage.
2. **Requirements:**
   - `requirements.txt` has no version pins.
   - It lists `torch` without a CPU-only note for Linux.
   - It omits `altair`, which `app.py` imports; it is currently installed only as a Streamlit dependency.
   - `shap` (used by `verify_shap_library.py`) is not listed.
3. **Checkpoints:** 45.7 MB and 87.4 MB, so they need Git LFS on Hugging Face.
4. **Git:**
   - The Git repository root is `C:/Users/seren`, your whole home folder.
   - The project `.gitignore` lists only `.env`.
   - `hospital.db` and the backup contain patient data and would be committed if added.
5. **Credentials:** the three default-password accounts above.
6. **`ADMIN_USERS`** must be set as a secret.
7. **Data licence:** the BCNB licence (`FYP Stuff/README.txt`) forbids redistributing the dataset. Do not upload slides or patches to a public Space.

---

## 8. Testing

**Command:** I ran the existing QA suite (`qa_ab.py`, `qa_a_iso.py A2/A3`, `qa_cde.py vit`, `qa_cde.py resnet18`, `qa_fg.py`, `qa_ui.py`) today on throw-away copies of the project and database. The log is at `C:\Users\seren\AppData\Local\Temp\claude\e6a7cc08d6f77390\0878e232-71d9-4d3d-a40b-1c9b93d6a194\scratchpad\qa\run_log.txt`.

**Result: 89 PASS, 2 FAIL, 1 OPEN, 1 not testable, 4 information-only.**

| Test | Result | Cause |
|---|---|---|
| F11 Non-Latin name in PDF | FAIL | PDFs use a Latin-1-only font (`_latin1` replaces other characters with "?"). Real defect. |
| H11 Sidebar order | FAIL | The test expects the pink restyle's sidebar (Home, New case, History, About). The restyle was undone, so the app still shows Home, About the Model, Patient Data, … The **test** is out of date; the app is not broken. |
| B8 Default passwords | OPEN | The code is clean, but UM123, UM124 and UM125 still use their default passwords in the real database. |
| C2 Out-of-range typing | not testable | Needs a real browser. |
| I1/I2 | info | One 197-megapixel slide on CPU: 16.8 s and +1.5 GB with ViT; 7.2 s and +1.5 GB with ResNet-18. |

**Automated vs manual**

*Automated:*
- Everything in the QA suite above.
- `verify_shap_library.py`.
- `test_vit_inference.py` and `test_gemini.py`, which exist but were not run today.
- A browser end-to-end script from an earlier session, which tested the pink restyle (since undone), so it does not apply to the current app.

*Manual only (screenshots in `test_outputs/ui_screenshots`):*
- Look and feel.
- Phone-width layout.
- Live Gemini output quality.
- Typing in a real browser.

*Never tested:* model accuracy on the test set for the current checkpoints. No evaluation of the 5-input ResNet-18 or the ViT exists on disk.

---

## 9. Known problems and gaps

| # | Problem | Where | Severity | Suggested fix |
|---|---|---|---|---|
| 1 | The final report's results (ER 86.8%, PR 86.2%, AUC 0.81) come from an old model that received a label-derived input (`luminal_b_signal` = ER & PR & Ki-67>20%), so they are inflated by label leakage | Report docx; `01_data_prep (2).ipynb`; `03_evaluate` | **High** | Rewrite results and methods around the 5-input models; state the leakage and why it was removed. |
| 2 | No evaluation of the models the app actually runs is on disk; About/PDF/prompt numbers have no source | `ABOUT_METRICS` line 119, `BACKBONE_PERFORMANCE` line 110 | **High** | Re-run test evaluation for both checkpoints and save metrics, predictions and the split to files. |
| 3 | Training notebooks for the current checkpoints are missing; `split_ids.json` is missing | `app.py` lines 34–36 reference a missing notebook | **High** | Copy the training notebooks and `split_ids.json` from Google Drive into the project. |
| 4 | Three accounts still use default passwords; UM123 is specialist and admin | `hospital.db` users | **High** | `create_user.py --staff-id UM123 --set-password` (same for UM124 and UM125), or delete them. |
| 5 | Database would not persist on Hugging Face Spaces | `DB_PATH` line 45 | **High** (if deploying) | Read `DB_PATH` from an environment variable; use `/data/hospital.db`. |
| 6 | Old ResNet-18 and ResNet-50 numbers are below the majority-class baseline for ER/PR; ViT HER2 is below it | `ABOUT_METRICS` | Medium | Say this plainly in the report and viva; lead with AUC. |
| 7 | Oversampling had no effect in the old training notebook (740 bags, not 1180) | `02_train (4)` cell 31 output | Medium | Confirm whether the new training used the fixed version. |
| 8 | Annotation test numbers (AUROC 0.67 / 0.50) have no source | About page, `ABOUT_METRICS` line 140 | Medium | Find and save the notebook that produced them, or remove them. |
| 9 | Patient data at risk of being committed: Git root is the home folder; `.gitignore` covers only `.env` | `C:/Users/seren`, `.gitignore` | Medium | Add `*.db` to `.gitignore`; start a repository inside the project folder only. |
| 10 | Non-Latin names print as "???" in PDFs | `_latin1` | Medium | Embed a Unicode font in fpdf2; until then keep the "Latin letters" note. |
| 11 | ResNet-18 Grad-CAM all-zero on the sample slide | `gradcam_patches` line 1079 | Low | Mention as a limitation; ViT is the deployed backbone. |
| 12 | Full disclaimer not shown on results screens (only on About and PDFs) | results / report pages | Low | Add a one-line disclaimer banner. |
| 13 | Notebook says the checkpoint is chosen by validation accuracy; code uses validation loss. Subtype weight comment says TN = 8.0; code uses 4.0 | `02_train (4)` cells 23, 28–29 | Low | Correct the text. |
| 14 | `requirements.txt` unpinned; `altair` missing; `shap` missing for the verify script | `requirements.txt` | Low | `pip freeze` the working environment into a pinned file. |
| 15 | QA test H11 is out of date after the restyle undo | QA suite | Low | Update the test's expected sidebar order. |
| 16 | Leftover files: `app_restyled_pink.py`, `config_restyled_pink.toml`, `streamlit_err.txt` / `streamlit_out.txt`, the hospital backup | project folder | Low | Move to an `archive/` folder (keep the backup out of Git). |
| 17 | Project split (740/159/159) differs from the official BCNB split (630/210/218) | notebooks vs `train_id.txt` etc. | Low | State in the report that a custom stratified split was used. |

---

## 10. Plain-English summary

**What you built.**
- A Streamlit web app (`app.py`) that takes an H&E breast-biopsy image plus five clinical values (age, tumour size, grade, lymph nodes, Ki-67).
- It predicts ER, PR and HER2 status and the molecular subtype with an attention-based multiple-instance model. It runs ViT-S/16 by default and has ResNet-18 as an alternative.
- It shows where the model looked (attention map and Grad-CAM) and how much each clinical input moved the prediction (exact Shapley values).
- It writes a structured summary with Gemini, with a fallback chain, retries, a banned-word filter for treatment advice and a template if all models fail.
- It produces simple and detailed PDF reports, stores cases in a database with logins, roles and an admin export, and explains the model on an About page.

**Strong enough to show in the viva.**
- **Engineering quality:** 89 of 91 automated checks pass.
- **Explanations are checked, not just drawn:**
  - Shapley numbers match the independent shap library to 3e-06 percentage points.
  - Grad-CAM passed a deletion test (masking highlighted regions drops the prediction 0.058 vs 0.020 for random regions, in 28 of 30 patients).
- **Safety:** passwords are now properly hashed; the LLM cannot give treatment advice; every PDF carries a disclaimer.

**Must be stated honestly.**
- **The submitted report's headline numbers are not usable.** ER 86.8%, PR 86.2%, subtype AUC 0.81 came from an older model that was fed a feature built from the true ER and PR labels (label leakage).
- **The app runs a different model with no evaluation on disk.** Its About page numbers (ViT: ER AUC 0.84, subtype accuracy 56%; ResNet-18: ER accuracy 71.1% against a 80.5% majority baseline) have no saved source.
- **HER2 is near chance:** ViT HER2 AUC 0.70 and accuracy 71.7%, below the 72.3% "always negative" baseline.

**The 5 most important things to fix before submission, in order**
1. Re-run and save a test-set evaluation (accuracy, F1, AUC, confusion matrix) for the two checkpoints the app uses, with `split_ids.json`.
2. Rewrite the report's methods and results for the 5-input models, and explain that the earlier 86.8% result was removed because of label leakage.
3. Put the training notebooks for the current checkpoints (and the source of the annotation-test numbers) into the project folder.
4. Change or delete the default-password accounts UM123, UM124 and UM125.
5. Keep patient data out of Git: add `*.db` to `.gitignore` and use a repository limited to the project folder. If deploying, also make `DB_PATH` point to persistent storage.
