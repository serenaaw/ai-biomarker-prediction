# AI Assisted Breast Cancer Classification

Streamlit portal that predicts ER, PR, HER2 and the molecular subtype from an H&E slide image and four
clinical inputs (age, tumour size, histological grade, lymph nodes), with attention and Grad-CAM heatmaps
and a PDF report. Research prototype for clinician review. Not a medical device. Not a diagnosis.

## Deployment

**Python 3.12.**

```
pip install -r requirements.txt
streamlit run app.py
```

`requirements.txt` pins every package to the tested versions and installs the CPU-only PyTorch build
(its first line adds the PyTorch CPU package index). OpenCV is the headless build, so no GUI libraries
are needed on a server.

Files the app needs next to `app.py`:

- `best_mil_vit_model.pth`: the 4-input ViT-S/16 checkpoint (git-ignored; add it to the host separately).
- `train_clinical_stats.json`: training means and standard deviations of the clinical inputs.
- `results/about_numbers.json`: test-set numbers for the About page and the PDF reports.

Settings are read from environment variables (or a `.env` file). If a variable is not set, the
Streamlit secret of the same name is used (for example `.streamlit/secrets.toml` or the host's
secrets settings):

| Setting | Meaning |
|---|---|
| `GEMINI_API_KEY` | Key for the AI summary. Without it, the report uses the fixed template. |
| `ADMIN_USERS` | Comma-separated usernames with access to the Admin page. Default: nobody. |
| `MAX_SLIDE_MP` | Optional upload limit in megapixels. Larger images are refused from the image header, before decoding. Unset: no limit. |

`hospital.db` is created empty on first start (no accounts). It is git-ignored and must not be
uploaded. On a host without persistent storage, the database is reset when the app restarts.
