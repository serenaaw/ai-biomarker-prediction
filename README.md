# AI Assisted Breast Cancer Classification

Streamlit portal that predicts ER, PR, HER2 and the molecular subtype from an H&E slide image and four
clinical inputs (age, tumour size, histological grade, lymph nodes), with attention and Grad-CAM heatmaps
and a PDF report. Research prototype for clinician review. Not a medical device. Not a diagnosis.

## Deployment

**Python 3.13** (tested: a fresh environment installed from `requirements.txt` alone passes the full QA suite).

```
pip install -r requirements.txt
streamlit run app.py
```

`requirements.txt` pins every package to the tested versions and installs the CPU-only PyTorch build
(its first line adds the PyTorch CPU package index). OpenCV is the headless build, so no GUI libraries
are needed on a server.

Files the app needs next to `app.py` (all in the repository):

- `best_mil_vit_model.pth`: the 4-input ViT-S/16 checkpoint (the only `.pth` file tracked).
- `train_clinical_stats.json`: training means and standard deviations of the clinical inputs.
- `results/about_numbers.json`: test-set numbers for the About page and the PDF reports.

### Secrets to set

Set these in the host's secrets settings (or as environment variables, or in a local `.env` file).
An environment variable always wins; the Streamlit secret of the same name is used only when the
variable is not set.

| Secret | Value to use | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | your Gemini API key | Key for the AI summary. Without it, the report uses the fixed template. |
| `ADMIN_USERS` | comma-separated usernames | Admin accounts (matched trimmed, any capitalisation): they see every user's cases in Case History (with an "Uploaded by" column, a filter by user and the stored PDF of any case) and the Admin page. Everyone else sees only their own cases. Default: nobody. |
| `MAX_SLIDE_MP` | `150` | Upload limit in megapixels. Larger images are refused from the image header, before decoding (keeps peak memory under about 2 GB). Unset: no limit. |
| `SIGNUP_ENABLED` | `true` or `false` | `false` hides the sign-up option and shows "Registration is closed." Default: `true`. |

### Database

`hospital.db` is created empty on first start (no accounts). It is git-ignored and must not be
uploaded. **On a cloud host without persistent storage, the database resets every time the app
restarts:** accounts, cases and saved reports are lost. Accounts still using an old unsalted
password hash must choose a new password at their next login.

#### Persistent database (optional): hosted PostgreSQL via `DATABASE_URL`

If the `DATABASE_URL` setting is set, the app stores accounts, cases and saved PDF reports in a hosted
PostgreSQL database instead of `hospital.db`, so nothing is lost when Streamlit Cloud restarts. If it is
not set, the app uses `hospital.db` exactly as before.

1. Create a free database at [neon.tech](https://neon.tech): new project (PostgreSQL 17, a region near
   your users), then **Connection details** and copy the connection string. It looks like
   `postgresql://USER:PASSWORD@HOST/DBNAME?sslmode=require` (keep `sslmode=require`).
2. Put it in **one** place, never in the repository:
   - local runs: a line `DATABASE_URL=postgresql://...` in `.env` (git-ignored);
   - Streamlit Cloud: **App settings > Secrets**, a line `DATABASE_URL = "postgresql://..."`.
3. Start the app. The tables are created automatically on the first connection. The free tier sleeps
   after about 5 minutes without use; the app retries the connection a few times while it wakes up.
4. Check it: `.venv\Scripts\python tools\check_postgres.py` creates one throw-away account and case
   with a PDF, reads them back, deletes only its own rows and prints PASS or FAIL.
5. Optional: copy an existing SQLite database into it (adds only; never deletes; safe to repeat):
   `.venv\Scripts\python tools\export_sqlite_to_postgres.py --sqlite hospital.db`
   Password hashes are copied unchanged, so existing passwords keep working.

**The connection string contains the database password. Never commit it, paste it into an issue or
share a screenshot of it.** If it leaks, reset the password in the Neon console. The app and the tools
never print it. The QA suite never uses `DATABASE_URL`; the PostgreSQL tests read `TEST_DATABASE_URL`
only (use a separate, empty test database for that). `create_user.py` works on the local SQLite file only.
