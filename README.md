# HireShield AI

**Intelligent detection of fraudulent job and internship opportunities**  
**Team DUOCODERS** — Sneha Palhade & Parth Palhade  
*"Don't just apply. Verify with AI."*

## Features
- **7-Stage Explainable Analysis Pipeline**: User Input → Preprocessing → TF-IDF & Signal Extraction → ML Classification → Risk Scoring (0–100) → Human-Readable Explanation → Final Safety Report.
- **Dual ML Candidate Models**: Evaluates **Logistic Regression** and **Random Forest** (implemented with NumPy + custom TF-IDF) on a balanced labeled dataset (`data/job_postings_dataset.csv`) using Precision, Recall, F1-score, and Confusion Matrix.
- **Explainable Risk Signals**: Detects upfront registration/kit fees, sensitive PII/bank credential requests, unverified free email domains & suspicious TLDs, unrealistic salary promises, and messaging-app-only (WhatsApp/Telegram) hiring.
- **Inline Suspicious Keyword Highlighting**: Highlights flagged phrases directly inside the submitted job description.
- **SQLite Analysis History**: Persists analyzed postings in `instance/hireshield.db` for inspection and audit.

## Quick Start
```bash
cd hireshield_ai
python app.py
```
Then open `http://127.0.0.1:5050` in your browser.
