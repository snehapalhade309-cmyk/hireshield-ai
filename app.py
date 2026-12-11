"""HireShield AI — Flask Application Server."""

from __future__ import annotations

import os
from flask import Flask, jsonify, render_template, request

from database import (
    delete_analysis_by_id,
    get_analysis_by_id,
    get_history,
    init_db,
    save_analysis,
    seed_initial_history_if_empty,
)
from dataset import ensure_dataset_csv
from ml_engine import HireShieldAnalyzer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "data", "job_postings_dataset.csv")
DB_PATH = os.path.join(BASE_DIR, "instance", "hireshield.db")

DEMO_PRESETS = [
    {
        "id": "scam_fee",
        "label": "High Risk: Fake Internship + Fee",
        "badge": "danger",
        "job_title": "Software Engineering Intern (Remote)",
        "company_name": "Google Career Partners India",
        "recruiter_email": "google.internships.desk@gmail.com",
        "company_website": "",
        "salary_offered": "65,000 INR/month",
        "job_description": (
            "Congratulations! You are shortlisted for our Summer Software Engineering Internship 2026. "
            "Work from home 2 hours daily and earn Rs 65,000 stipend per month! No technical interview required — "
            "direct selection based on resume. A refundable registration fee and onboarding kit deposit of Rs 1,499 "
            "must be paid via UPI before 5 PM today to receive your joining letter. Contact HR on WhatsApp immediately."
        ),
    },
    {
        "id": "scam_pii",
        "label": "High Risk: WFH & Identity Theft",
        "badge": "danger",
        "job_title": "Online Data Entry & Payroll Clerk",
        "company_name": "Apex Remote Staffing",
        "recruiter_email": "apex.remote.tasks@yahoo.com",
        "company_website": "http://apex-remote-apply.xyz",
        "salary_offered": "$95/hour",
        "job_description": (
            "Earn $95/hour doing simple copy paste work and form filling from home! No prior experience needed, "
            "guaranteed weekly income for college students. Interview conducted strictly on Telegram chat @apex_hr_bot. "
            "To activate your direct deposit profile before onboarding, submit your Aadhaar card, PAN card, "
            "bank account number, and OTP verification code today."
        ),
    },
    {
        "id": "medium_caution",
        "label": "Medium Risk: Unverified Recruiter",
        "badge": "warning",
        "job_title": "Junior Marketing & Operations Intern",
        "company_name": "NextWave Digital Solutions",
        "recruiter_email": "nextwave.hiring@gmail.com",
        "company_website": "",
        "salary_offered": "28,000 INR/month",
        "job_description": (
            "Looking for an enthusiastic student intern to support social media campaigns, lead outreach, and weekly "
            "analytics spreadsheets. Flexible remote hours with 28,000 INR/month stipend. Fast hiring timeline — "
            "message our coordinator on WhatsApp for a quick introductory call. Only 2 slots left this week."
        ),
    },
    {
        "id": "safe_legit",
        "label": "Low Risk: Verified Tech Internship",
        "badge": "success",
        "job_title": "Backend Software Engineering Intern",
        "company_name": "Razorpay",
        "recruiter_email": "campus-hiring@razorpay.com",
        "company_website": "https://razorpay.com/jobs",
        "salary_offered": "45,000 INR/month",
        "job_description": (
            "Razorpay is seeking a Backend Software Engineering Intern to join our Payments Platform team in Bengaluru. "
            "You will build REST APIs in Python and Go, write unit tests, and collaborate with mentors during code reviews. "
            "Required: data structures, SQL, and Git fundamentals. Selection includes an online coding assessment and "
            "two structured technical interviews. Razorpay never charges any application or onboarding fee."
        ),
    },
]

app = Flask(__name__)

# Initialize ML Pipeline & SQLite DB on startup
dataset_df = ensure_dataset_csv(DATASET_PATH)
analyzer = HireShieldAnalyzer(dataset_df)
init_db(DB_PATH)
seed_initial_history_if_empty(DB_PATH, analyzer, [DEMO_PRESETS[3], DEMO_PRESETS[2], DEMO_PRESETS[0]])


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/samples", methods=["GET"])
def api_samples():
    return jsonify({"samples": DEMO_PRESETS})


@app.route("/api/model-metrics", methods=["GET"])
def api_model_metrics():
    return jsonify(analyzer.metrics_summary)


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    data = request.get_json(silent=True) or {}
    job_description = (data.get("job_description") or "").strip()
    if len(job_description) < 15:
        return jsonify({"error": "Please enter a job description (at least 15 characters) to run the analysis."}), 400

    payload = {
        "job_title": (data.get("job_title") or "Untitled Role").strip(),
        "company_name": (data.get("company_name") or "Unspecified Company").strip(),
        "recruiter_email": (data.get("recruiter_email") or "").strip(),
        "company_website": (data.get("company_website") or "").strip(),
        "salary_offered": (data.get("salary_offered") or "").strip(),
        "job_description": job_description,
    }
    report = analyzer.analyze(payload)
    record_id = save_analysis(DB_PATH, report)
    report["id"] = record_id
    return jsonify(report)


@app.route("/api/history", methods=["GET"])
def api_history():
    return jsonify(get_history(DB_PATH, limit=30))


@app.route("/api/history/<int:record_id>", methods=["GET"])
def api_history_detail(record_id: int):
    report = get_analysis_by_id(DB_PATH, record_id)
    if not report:
        return jsonify({"error": "Analysis record not found."}), 404
    return jsonify(report)


@app.route("/api/history/<int:record_id>", methods=["DELETE"])
def api_history_delete(record_id: int):
    deleted = delete_analysis_by_id(DB_PATH, record_id)
    if not deleted:
        return jsonify({"error": "Record not found."}), 404
    return jsonify({"deleted": True, "id": record_id})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5050))
    app.run(host="0.0.0.0", port=port, debug=False)
