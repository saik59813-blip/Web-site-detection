# PhishGuard AI

A local Flask application that evaluates submitted URLs with a trained Scikit-learn Random Forest model. It extracts ten URL-only characteristics, records scans in SQLite, and displays real local scan aggregates. **It never resolves, requests, or opens a URL submitted for scanning.**

> A URL-only model is a limited signal, not a safety guarantee. Model confidence is the classifier's estimate for its predicted class; it is not the probability that a website is trustworthy. Do not enter sensitive information based only on this assessment.

## Requirements

- Python 3.10 or newer
- A real labeled URL CSV dataset (not included)
- Internet access in the browser to load Bootstrap, Chart.js, and web fonts from their CDNs; the Flask server itself does not require network access

## Install and run (Windows PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Prepare a CSV named `dataset\phishing_dataset.csv` with a `url` column and a `label` column. Labels must identify phishing as `1`, `phishing`, or `malicious`, and legitimate as `0`, `legitimate`, or `benign`. Common `-1` / `1` labels are interpreted as `-1` phishing and `1` legitimate. To use other column names:

```powershell
python train_model.py .\dataset\phishing_dataset.csv --url-column URL --label-column Label
```

Or use the default column names:

```powershell
python train_model.py
python app.py
```

Open <http://127.0.0.1:5000>. The training script evaluates a stratified held-out split and writes the measured metrics to `model\training_metrics.json`; it saves the fitted model to `model\phishing_model.joblib`. No model is bundled, so predictions remain disabled until a dataset is supplied and the model is trained.

### Dataset guidance

Obtain a publicly available, appropriately licensed phishing URL dataset and a representative benign URL dataset from their original publishers. Combine them into one CSV with a URL and binary label per row. Examples of sources to evaluate for suitability and license are the UCI Machine Learning Repository's phishing websites collection and reputable threat-intelligence research feeds; review each source's current terms, label semantics, freshness, and redistribution policy before use. Dataset URL formats and labels vary, so normalize the CSV to the schema above; training skips invalid URLs and reports how many rows were skipped. Keep related domains together where possible when splitting data to reduce train/test leakage. The included random stratified split is a basic classroom evaluation and is not a guarantee of performance on new campaigns.

Never use fabricated labels or treat a model trained on only a few hand-written examples as meaningful. The training process requires at least 20 valid examples with both classes, but larger and more representative datasets are strongly recommended. Examine actual `training_metrics.json` values before presenting model performance.

## Features

- Flask pages: home, scanner, dashboard, history, and about
- Shared training/prediction feature extraction for URL length, dots, special characters, HTTPS, IP addresses, subdomains, suspicious keywords, URL shorteners, `@`, and suspicious URL patterns
- CSRF protection, parameterized SQLite queries, scan rate limiting, input limits, basic browser security headers, and secure cookie defaults for production configuration
- URL search and result filters, clear-history action, downloadable PDF scan reports, copy-result action, and a dark/light theme toggle
- Dashboard charts and counts derived from SQLite records rather than placeholder values

## Configuration

Set a stable random secret for sessions before deployment:

```powershell
$env:PHISHGUARD_SECRET_KEY = "replace-with-a-long-random-secret"
```

Optional environment variables:

- `PHISHGUARD_MODEL`: path to a trusted, locally generated Joblib model
- `PHISHGUARD_DB`: path to the SQLite database
- `PHISHGUARD_COOKIE_SECURE=1`: mark session cookies Secure when served over HTTPS
- `FLASK_DEBUG=1`: enable Flask debug mode for local development only; never use in production

Joblib model files can execute code when loaded. Only load models you trained or otherwise trust. Use HTTPS and a production WSGI server when exposing this application beyond localhost; the built-in Flask server is for local development.

## Notes and limitations

- The app analyzes URL text only; it does not inspect page content, DNS, redirects, certificates, or reputation feeds.
- Some URL features (such as subdomain count) are intentionally simple lexical heuristics and do not use a public-suffix database.
- The displayed classifier confidence is not calibrated unless you separately calibrate and validate the model.
- SQLite scan history is local to this installation. There is no account system or cross-user authorization layer; do not expose a shared instance as a multi-user service without adding one.
- PDF reports are generated locally from saved scan data.

## Project layout

```text
app.py
feature_extraction.py
train_model.py
requirements.txt
dataset/                 # Add your licensed dataset CSV here
model/                    # Created by training: model and measured metrics
database/                 # SQLite database created automatically
templates/
static/css/style.css
static/js/script.js
```
