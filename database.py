"""SQLite persistence layer for HireShield AI analysis history and job posting records."""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime
from typing import Any, Dict, List, Optional


def get_connection(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: str) -> None:
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS analysis_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_title TEXT NOT NULL,
                company_name TEXT NOT NULL,
                recruiter_email TEXT DEFAULT '',
                company_website TEXT DEFAULT '',
                salary_offered TEXT DEFAULT '',
                job_description TEXT NOT NULL,
                risk_score INTEGER NOT NULL,
                risk_category TEXT NOT NULL,
                ml_probability REAL NOT NULL,
                report_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def save_analysis(db_path: str, report: Dict[str, Any]) -> int:
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO analysis_history (
                job_title, company_name, recruiter_email, company_website,
                salary_offered, job_description, risk_score, risk_category,
                ml_probability, report_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                report["job_title"],
                report["company_name"],
                report.get("recruiter_email", ""),
                report.get("company_website", ""),
                report.get("salary_offered", ""),
                report["job_description"],
                int(report["risk_score"]),
                report["risk_category"],
                float(report["ml_probability"]),
                json.dumps(report),
                now_str,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def get_history(db_path: str, limit: int = 25) -> Dict[str, Any]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, job_title, company_name, recruiter_email, salary_offered,
                   risk_score, risk_category, ml_probability, created_at
            FROM analysis_history
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

        stats_row = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN risk_category = 'HIGH RISK' THEN 1 ELSE 0 END) AS high_count,
                SUM(CASE WHEN risk_category = 'MEDIUM RISK' THEN 1 ELSE 0 END) AS medium_count,
                SUM(CASE WHEN risk_category = 'LOW RISK' THEN 1 ELSE 0 END) AS low_count,
                ROUND(AVG(risk_score), 1) AS avg_score
            FROM analysis_history
            """
        ).fetchone()

    return {
        "items": [dict(r) for r in rows],
        "stats": {
            "total": stats_row["total"] or 0,
            "high_count": stats_row["high_count"] or 0,
            "medium_count": stats_row["medium_count"] or 0,
            "low_count": stats_row["low_count"] or 0,
            "avg_score": stats_row["avg_score"] or 0,
        },
    }


def get_analysis_by_id(db_path: str, record_id: int) -> Optional[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, report_json, created_at FROM analysis_history WHERE id = ?",
            (record_id,),
        ).fetchone()
    if not row:
        return None
    report = json.loads(row["report_json"])
    report["id"] = row["id"]
    report["created_at"] = row["created_at"]
    return report


def delete_analysis_by_id(db_path: str, record_id: int) -> bool:
    with get_connection(db_path) as conn:
        cursor = conn.execute("DELETE FROM analysis_history WHERE id = ?", (record_id,))
        conn.commit()
        return cursor.rowcount > 0


def seed_initial_history_if_empty(db_path: str, analyzer: Any, samples: List[Dict[str, str]]) -> None:
    with get_connection(db_path) as conn:
        count = conn.execute("SELECT COUNT(*) FROM analysis_history").fetchone()[0]
    if count == 0:
        for sample in samples:
            report = analyzer.analyze(sample)
            save_analysis(db_path, report)
