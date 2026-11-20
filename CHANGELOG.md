# Changelog

All changes below are in `app.py` unless stated. None of them changes the model, the checkpoints,
any performance number or any database record. The repository was created after these changes,
so they are all in the initial commit (`7ae0c50`); this file records what each step did.

## 2026-11-21 — Housekeeping

- Removed the unused `tempfile` import (no undefined names or other unused imports found).
- Moved the seven `app_backup_before_*.py` files to `backups/old_app_versions/` and
  `hospital_backup_20261113_0041.db` to `backups/`.
- Deleted stale files after checking each one is in the zip backup
  `Breast_Cancer_Project_backup_20261121_013705.zip` (in the parent folder): older screenshots
  (v1–v10), old report PDFs, QA PDFs, two working backup folders, `config_restyled_pink.toml`
  (an old theme draft; `.streamlit/config.toml` holds the current pink theme), old Streamlit logs and
  an empty `testing` file.
- `.gitignore`: added `*.pth`, `backups/`, `app_backup_*.py` and `streamlit_*.txt`.
- The project is now its own git repository (previously the home folder was the repository root).
- The `patients.ki67` column is kept: older records hold values, and Case History, the admin export
  and the review-priority flags still read it.

## 2026-11-21 — Part 2: Gemini sees 3 patches and gives management context

- **Word filter removed.** Deleted `BANNED_TERMS`, `BANNED_SUMMARY_TERMS`, `BANNED_RE` and
  `_banned_terms`, and every rejection based on them. Kept: the check that every number comes from
  the computed facts, the structure check, one regeneration, and the template fallback.
- **Images.** `_call_gemini(prompt, images=None)` sends JPEG image parts before the text prompt.
  `gemini_patch_jpegs()` sends the top 3 attention patches only (plain H&E, 224 px, JPEG quality 80,
  no metadata). No patient ID, file name or case ID is in the images or the prompt. The PDF still
  shows 5 patches.
- **Fallback.** If the call with images fails, it is retried once without images (patch description
  then reads "Not available", Source says "text only"); if that fails too, the template is used.
  The 40 s timeout is unchanged.
- **Prompt v8** (`SUMMARY_PROMPT_VERSION = 8`): Gemini sees 3 sampled patches, not the whole slide;
  describes only what is visible, in careful language, with no boundaries or diagnosis; never
  overrides the predicted subtype or receptors; uses only numbers from the facts; gives general
  management context (drug classes or approaches only, no doses, regimens or patient-specific
  advice); ends with "Management is decided by the multidisciplinary team." Output: the five
  existing lines plus "Patch description" and "Management context".
- **Template.** Stays image-free with no management context, and now ends with the same
  multidisciplinary-team sentence.
- **Report wording.** The app preview and the PDF show a labelled note: "Patch description and
  management context are AI-written from 3 sampled patches, not validated for histopathology, and
  not a diagnosis." The Source line names the model and what the text was written from. The PDF
  note "No treatment advice is given." now reads "No patient-specific treatment advice is given."
- Summaries cached under prompt v7 are no longer reused.
- QA: new tests K1–K7 (3 image parts, invented number retried, failure to template, disclaimer and
  final sentence in the PDF, no IDs sent, prompt wording, app preview); banned-word tests removed.

## 2026-11-20 — Part 1: faster launch (no behaviour change)

- `cv2`, `plotly.express`, `plotly.graph_objects` and `altair` are imported inside the functions
  that use them instead of at start-up.
- `init_db()` runs once per server through `init_db_once()` (`st.cache_resource`), not on every
  rerun; a failure is not cached.
- The model preload thread runs one dummy forward pass under `torch.inference_mode()` after
  loading. Errors go to the log only. A lock makes sure it never runs at the same time as a real
  analysis (Grad-CAM hooks the shared model).
- Login background image is 206 KB (under 300 KB), so it was left as it is.

Measured on a sandbox copy (two runs each, seconds; run-to-run noise is 1–3 s):

| Measure | Before | After |
|---|---|---|
| App script first run (imports + login page) | 6.4 / 7.3 | 5.2 / 6.7 |
| `init_db()` per rerun | 0.002–0.005 | 0.0002–0.0004 |
| First analysis (app timer) | 15.6 / 15.9 | 14.8 / 13.9 |
| Second analysis (app timer) | 13.1 / 12.2 | 13.6 / 12.4 |

## 2026-11-20 — Ki-67 field removed from Patient Data

- The Ki-67 checkbox and number field are gone. Ki-67 is still one of the model's five clinical
  inputs, so it is always passed as "not provided" and the training-set average is used.
