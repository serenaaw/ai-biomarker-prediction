# Report screenshots

Taken 2026-11-21 from a sandbox copy of the app with a new, empty database. Every account (Test Clinician, Test Admin,
New Staff) and every case (TEST-001, TEST-002) is fictional. Slides: public sample H&E images `9.jpg` (TEST-001) and
`130.jpg` (TEST-002). Model: ViT-S/16 attention-MIL (real weights, real predictions). Browser: Chromium, 1600x900 at
2x scale, light theme. PDF pages are rendered at 200 dpi.

All results images show case **TEST-001**, except `results_summary_template.png`, which shows TEST-002. That second
case was needed because the template appears only when Gemini is unavailable, so the sandbox's API key was blanked for it.

| File | What it shows | Report section |
|---|---|---|
| login_page.png | Login screen, empty | Implementation (UI) |
| login_error.png | Wrong-password message | Testing (authentication) |
| change_password_page.png | Forced password change at first login | Implementation (security) |
| home_page.png, home_page_2.png, home_page_3.png | Home as Clinician: workflow steps, case history summary, review priority, all cases | Implementation (UI) |
| home_page_admin.png | Home as Admin (Admin item in the sidebar) | System Design (roles) |
| sidebar_clinician.png | Sidebar only, Clinician | System Design (navigation) |
| sidebar_admin.png | Sidebar only, Admin | System Design (roles) |
| patient_data_page.png | Patient Data form with its default values (Patient ID is pre-filled with the next free ID) | Implementation (case entry) |
| patient_data_filled.png | Form filled for TEST-001: age 57, tumour 30 mm, grade 2, 1 lymph node | Implementation (case entry) |
| patient_data_validation_error.png | Save with a blank Patient ID: error message | Testing (input validation) |
| image_upload_page.png | Upload area before a file is chosen | Implementation (slide upload) |
| image_rejected.png | Plain background image refused: "No tissue detected" | Testing (input validation) |
| analysis_running.png | Spinner while the model runs | Implementation |
| results_overview.png, results_overview_2.png | Predicted subtype, ER/PR/HER2 with probabilities and reliability, flags, subtype probabilities, slide preview | Results / Implementation |
| results_attention.png | Input slide, MIL attention map and Grad-CAM overview, with legends | Results (explainability) |
| results_gradcam.png | Top-attention patches with Grad-CAM overlays | Results (explainability) |
| results_attention_weights.png | Attention weight of every patch in the bag | Results (explainability) |
| xai_page.png, xai_page_2.png, xai_page_3.png | Whole XAI Visualization page | Implementation |
| results_shapley.png | Input contributions (exact Shapley values). **Cropped from the detailed PDF**: the app shows these in the PDF only, not on screen | Results (explainability) |
| results_summary.png | AI Interpretation by Gemini (gemini-3.5-flash), with Patch description and Management context | Implementation (LLM report) |
| results_summary_template.png | Fixed-template Interpretation used when Gemini is unavailable (TEST-002) | Testing (fallback) |
| results_disclaimer.png | On-screen note under AI-written text (cropped) | Implementation (safety) |
| medical_report_page.png, _2, _3 | Medical Report page, simple style, before the AI summary | Implementation |
| medical_report_detailed.png, _2 | Medical Report page, detailed style with the AI summary | Implementation |
| report_pdf_simple_page1.png, report_pdf_simple_page2.png | Downloaded simple PDF, TEST-001 | Implementation (reports) |
| report_pdf_detailed_page1.png … page3.png | Downloaded detailed PDF, TEST-001. The general disclaimer is in the footer on page 3 | Implementation (reports) |
| patient_history_page.png | Institutional Case History: totals, subtype chart, recent cases | Implementation (records) |
| patient_history_table.png | All-cases table and the re-download selector | Implementation (records) |
| admin_page.png | Admin page: counts and export buttons | System Design (admin) |
| admin_export_csv.png | Export buttons area | Implementation (admin) |
| admin_export_csv_rows.png | First rows of the exported cases CSV (selected columns) | Implementation (admin) |
| admin_export_users_rows.png | Exported users CSV (no password hashes) | Implementation (admin) |
| about_page.png, about_page_2.png | About the Model: How it works | System Design |
| about_page_performance.png, _2, _3 | About: test-set AUC, backbone comparison, confusion matrix | Results / Evaluation |
| about_page_heatmaps.png, _2, _3 | About: how to read the heatmaps, explanation checks | System Design / Evaluation |

## Not captured

| Requested | Why |
|---|---|
| image_upload_done.png | The app has no "uploaded, not yet analysed" state: analysis starts as soon as a file is chosen. The uploaded file and slide preview appear in results_overview.png and results_overview_2.png. |
| case_history_detail.png | The app has no single-case view. Past cases are a table plus a re-download selector (patient_history_table.png). |
| admin_users_page.png | The Admin page has no user list on screen; users are only exported as CSV (admin_export_users_rows.png). |
| logout_confirmation.png | Log Out has no confirmation; it goes straight back to the login screen. |

## Richer PDF reports (2026-12-07)

Rendered at 150 dpi from PDFs built by the app's own code (4-input ViT-S/16), for two fictional cases. The AI
narrative in the detailed reports is a fixed placeholder text (no API call); everything else is the app's output.

| File | What it shows |
|---|---|
| report_richer_triple_negative_detailed_page1-4.png | Detailed report, TEST-TN-001 (Triple Negative, slide 130.jpg, age 45, grade 3, N+(>2)): low overall confidence, so the discordance box is shown; BRCA and staging work-up rows added |
| report_richer_triple_negative_simple_page1-2.png | Simple report for the same case |
| report_richer_luminal_detailed_page1-4.png | Detailed report, TEST-LUM-001 (Luminal A, slide 9.jpg, age 57, grade 2, N+(1-2)): no discordance; reliability note (PR high probability, reliability low); staging row added |
| report_richer_luminal_simple_page1-2.png | Simple report for the same case |

## Report fixes (2026-12-08)

Rendered at 150 dpi from PDFs built by the app's own code (4-input ViT-S/16) for two fictional cases that reproduce
real inputs: the stored subtype probability is matched exactly. Interpretation from the fixed template (no API call).

| File | What it shows |
|---|---|
| report_fixes_A019like_detailed_page1-4.png, report_fixes_A019like_simple_page1-2.png | TEST-A019LIKE (slide 9.jpg, age 76, 52 mm, grade 3, N+(1-2)): Luminal B 35.88%, very low confidence; ER and PR indeterminate ("cannot be assessed"; table "54.5% (positive)", "42.3% (positive)"); subtype description and subtype-specific management withheld |
| report_fixes_A018like_detailed_page1-4.png, report_fixes_A018like_simple_page1-2.png | TEST-A018LIKE (slide 130.jpg, age 39, 45 mm, grade 3, N+(>2)): Triple Negative 91.97%, higher confidence; receptors agree; full description and management; table "96.4% (negative)" |

## AI-written report sections (2026-12-08)

Rendered at 150 dpi from PDFs built by the app's own code (4-input ViT-S/16), same two fictional cases as above.
The narrative sections come from a FAKE Gemini JSON answer (no API call) that went through the app's real validators:
every section accepted on the first call. Each AI section carries the line "AI-written from computed facts and the
reviewed content bank; not validated for histopathology; not a diagnosis". Checked: no text outside the page, every AI
section present in full, detailed 4 pages and simple 2 pages.

| File | What it shows |
|---|---|
| ai_report_tn_confident_detailed_page1-4.png, ai_report_tn_confident_simple_page1-2.png | TEST-GOLD-TN (slide 130.jpg, age 39, 45 mm, grade 3, N+(>2)): Triple Negative 91.97%, higher confidence; AI impression and MDT summary near the top; AI patch description and "For this patient" work-up bullets (detailed) |
| ai_report_luminal_very_low_detailed_page1-4.png, ai_report_luminal_very_low_simple_page1-2.png | TEST-GOLD-LUM (slide 9.jpg, age 76, 52 mm, grade 3, N+(1-2)): Luminal B 35.88%, very low and discordant; AI text never presents the subtype as likely; generic management; AI discordance explanation above the fixed box; subtype description withheld |

## K2 report quality (2026-12-08)

Same two fictional cases and the same fake Gemini answer process as above (no API call; every section accepted by the
K2 validators on the first call). Shows: the Narrative (weakest receptor, top-patch attention share, marker to
confirm first), one AI-written line per section group with "fixed template" under the fixed parts, rule-generated
"For this patient" lines (one per work-up row), the Ki-67 row by prediction, the "Why the AI result is uncertain"
heading, the patch-quality flag (Luminal case: 3 of 3 top patches dark, blurred or low in tissue) and section 11
with the predicted-subtype precision/recall/test n row. No text outside the page; detailed 4 and 5 pages, simple 2.

| File | What it shows |
|---|---|
| k2_tn_confident_detailed_page1-4.png, k2_tn_confident_simple_page1-2.png | TEST-GOLD-TN: Triple Negative 91.97%, higher confidence; section 11 "Triple Negative 38.5% / 31.2% / 16" with "small test group; interpret with caution" |
| k2_luminal_very_low_detailed_page1-5.png, k2_luminal_very_low_simple_page1-2.png | TEST-GOLD-LUM: Luminal B 35.88%, very low; weakest receptor ER (probability within 10 points of 50%); patch-quality flag; generic management |
