"""Verification suite for HireShield AI Flask app, ML pipeline, and SQLite persistence."""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import app as hs  # noqa: E402


def main():
    client = hs.app.test_client()

    # 1. Home page
    r_home = client.get("/")
    assert r_home.status_code == 200, f"GET / returned {r_home.status_code}"
    assert b"HireShield" in r_home.data

    # 2. ML Pipeline Metrics
    r_metrics = client.get("/api/model-metrics")
    assert r_metrics.status_code == 200
    metrics = r_metrics.get_json()
    print("ML_METRICS:", json.dumps({
        "dataset_total": metrics["dataset_total"],
        "train_size": metrics["train_size"],
        "test_size": metrics["test_size"],
        "tfidf_vocab_size": metrics["tfidf_vocab_size"],
        "selected_model": metrics["selected_model"],
        "candidates": metrics["candidates"],
    }, indent=2))

    # 3. Demo Presets Analysis
    r_samples = client.get("/api/samples")
    assert r_samples.status_code == 200
    samples = r_samples.get_json()["samples"]
    assert len(samples) == 4

    for s in samples:
        res = client.post("/api/analyze", json=s)
        assert res.status_code == 200, res.data
        rep = res.get_json()
        print(
            f"{s['id']}: score={rep['risk_score']} category={rep['risk_category']} "
            f"ml_prob={rep['ml_probability']}% signals={len(rep['warning_signals'])} "
            f"spans={len(rep['highlighted_spans'])}"
        )

    # Verify ordering expectations
    scam_fee_rep = client.post("/api/analyze", json=samples[0]).get_json()
    scam_pii_rep = client.post("/api/analyze", json=samples[1]).get_json()
    med_rep = client.post("/api/analyze", json=samples[2]).get_json()
    safe_rep = client.post("/api/analyze", json=samples[3]).get_json()

    assert scam_fee_rep["risk_category"] == "HIGH RISK", scam_fee_rep
    assert scam_pii_rep["risk_category"] == "HIGH RISK", scam_pii_rep
    assert med_rep["risk_category"] == "MEDIUM RISK", med_rep
    assert safe_rep["risk_category"] == "LOW RISK", safe_rep

    # 4. History & Delete
    r_hist = client.get("/api/history")
    assert r_hist.status_code == 200
    hist = r_hist.get_json()
    print("HISTORY_STATS:", hist["stats"])
    assert hist["stats"]["total"] >= 4

    first_id = hist["items"][0]["id"]
    r_detail = client.get(f"/api/history/{first_id}")
    assert r_detail.status_code == 200

    r_del = client.delete(f"/api/history/{first_id}")
    assert r_del.status_code == 200

    # 5. Validation check
    r_bad = client.post("/api/analyze", json={"job_description": "too short"})
    assert r_bad.status_code == 400

    print("ALL_CHECKS_PASSED")


if __name__ == "__main__":
    main()
