"""PhishGuard AI Flask application."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from functools import wraps
from pathlib import Path
from typing import Iterator

import joblib
import pandas as pd
from flask import Flask, abort, flash, jsonify, redirect, render_template, request, send_file, url_for
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from flask_wtf.csrf import CSRFError, CSRFProtect
from io import BytesIO

from feature_extraction import FEATURE_NAMES, extract_features, normalize_url

ROOT = Path(__file__).resolve().parent
DB_PATH = Path(os.environ.get("PHISHGUARD_DB", ROOT / "database" / "scans.db"))
MODEL_PATH = Path(os.environ.get("PHISHGUARD_MODEL", ROOT / "model" / "phishing_model.joblib"))

app = Flask(__name__)
app.config.update(
    SECRET_KEY=os.environ.get("PHISHGUARD_SECRET_KEY", "dev-only-change-before-deploy"),
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get("PHISHGUARD_COOKIE_SECURE", "0") == "1",
    MAX_CONTENT_LENGTH=16 * 1024,
)
csrf = CSRFProtect(app)
limiter = Limiter(get_remote_address, app=app, default_limits=["120 per hour"], storage_uri="memory://")

MODEL = None
if MODEL_PATH.is_file():
    MODEL = joblib.load(MODEL_PATH)


@contextmanager
def get_db() -> Iterator[sqlite3.Connection]:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def init_db() -> None:
    with get_db() as connection:
        connection.execute(
            """CREATE TABLE IF NOT EXISTS scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                url TEXT NOT NULL,
                prediction INTEGER NOT NULL CHECK (prediction IN (0, 1)),
                confidence REAL NOT NULL CHECK (confidence >= 0 AND confidence <= 1),
                risk_level TEXT NOT NULL,
                features_json TEXT NOT NULL,
                scanned_at TEXT NOT NULL
            )"""
        )
        connection.execute("CREATE INDEX IF NOT EXISTS idx_scans_scanned_at ON scans(scanned_at)")


init_db()


@app.context_processor
def inject_current_year():
    return {"current_year": datetime.now().year}


@app.after_request
def security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; style-src 'self' https://cdn.jsdelivr.net https://fonts.googleapis.com 'unsafe-inline'; "
        "font-src 'self' https://fonts.gstatic.com; script-src 'self' https://cdn.jsdelivr.net https://cdn.jsdelivr.net/npm/chart.js 'unsafe-inline'; "
        "img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'none'"
    )
    return response


@app.errorhandler(CSRFError)
def handle_csrf_error(error):
    if request.is_json or request.accept_mimetypes.best == "application/json":
        return jsonify({"error": "CSRF validation failed."}), 400
    return error.description, 400


def model_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if MODEL is None:
            message = "The model is not trained. Add a labeled dataset and run: python train_model.py"
            if request.path == "/predict":
                return jsonify({"error": message}), 503
            flash(message, "warning")
        return view(*args, **kwargs)
    return wrapped


@app.get("/")
@model_required
def home():
    return render_template("index.html", model_ready=MODEL is not None)


@app.get("/scanner")
@model_required
def scanner():
    return render_template("scanner.html", model_ready=MODEL is not None)


def make_prediction(raw_url: str) -> tuple[str, dict[str, int], int, float, str]:
    normalized = normalize_url(raw_url)
    if MODEL is None:
        raise RuntimeError("The model is not trained.")
    features = extract_features(normalized)
    vector = pd.DataFrame([[features[name] for name in FEATURE_NAMES]], columns=FEATURE_NAMES)
    prediction = int(MODEL.predict(vector)[0])
    probabilities = MODEL.predict_proba(vector)[0]
    class_index = list(MODEL.classes_).index(prediction)
    confidence = float(probabilities[class_index])
    if prediction:
        risk = "high" if confidence >= 0.75 else "moderate"
    else:
        risk = "low" if confidence >= 0.75 else "moderate"
    return normalized, features, prediction, confidence, risk


@app.post("/predict")
@limiter.limit("10 per minute")
def predict():
    payload = request.get_json(silent=True) if request.is_json else request.form
    raw_url = payload.get("url", "") if payload else ""
    try:
        normalized, features, prediction, confidence, risk = make_prediction(raw_url)
    except (ValueError, RuntimeError) as exc:
        return jsonify({"error": str(exc)}), 400 if isinstance(exc, ValueError) else 503

    scanned_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with get_db() as connection:
        cursor = connection.execute(
            "INSERT INTO scans (url, prediction, confidence, risk_level, features_json, scanned_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (normalized, prediction, confidence, risk, json.dumps(features), scanned_at),
        )
        scan_id = cursor.lastrowid
    result = {
        "id": scan_id,
        "url": normalized,
        "prediction": prediction,
        "label": "Potential phishing website" if prediction else "Legitimate website",
        "confidence": confidence,
        "risk_level": risk,
        "features": features,
        "scanned_at": scanned_at,
        "report_url": url_for("download_report", scan_id=scan_id),
    }
    if request.is_json:
        return jsonify(result)
    return render_template("result.html", result=result)


def dashboard_data() -> dict[str, object]:
    with get_db() as connection:
        total, phishing, legitimate = connection.execute(
            "SELECT COUNT(*), COALESCE(SUM(prediction), 0), "
            "COALESCE(SUM(CASE WHEN prediction = 0 THEN 1 ELSE 0 END), 0) FROM scans"
        ).fetchone()
        recent = connection.execute("SELECT * FROM scans ORDER BY id DESC LIMIT 8").fetchall()
        since = (date.today() - timedelta(days=6)).isoformat()
        daily_rows = connection.execute(
            "SELECT substr(scanned_at, 1, 10) AS day, COUNT(*) AS total, "
            "SUM(CASE WHEN prediction = 1 THEN 1 ELSE 0 END) AS phishing "
            "FROM scans WHERE substr(scanned_at, 1, 10) >= ? GROUP BY day ORDER BY day",
            (since,),
        ).fetchall()
        trend_since = (date.today() - timedelta(days=29)).isoformat()
        trend_rows = connection.execute(
            "SELECT substr(scanned_at, 1, 10) AS day, COUNT(*) AS total, "
            "SUM(CASE WHEN prediction = 1 THEN 1 ELSE 0 END) AS phishing "
            "FROM scans WHERE substr(scanned_at, 1, 10) >= ? GROUP BY day ORDER BY day",
            (trend_since,),
        ).fetchall()
    by_day = {row["day"]: row for row in daily_rows}
    by_trend_day = {row["day"]: row for row in trend_rows}
    days = [(date.today() - timedelta(days=offset)) for offset in range(6, -1, -1)]
    daily = [{"day": item.isoformat(), "total": by_day[item.isoformat()]["total"] if item.isoformat() in by_day else 0,
              "phishing": by_day[item.isoformat()]["phishing"] if item.isoformat() in by_day else 0} for item in days]
    trend_days = [(date.today() - timedelta(days=offset)) for offset in range(29, -1, -1)]
    trend = [{"day": item.isoformat(), "total": by_trend_day[item.isoformat()]["total"] if item.isoformat() in by_trend_day else 0,
              "phishing": by_trend_day[item.isoformat()]["phishing"] if item.isoformat() in by_trend_day else 0} for item in trend_days]
    return {
        "total": total, "phishing": phishing, "legitimate": legitimate,
        "detection_rate": round(phishing * 100 / total, 1) if total else 0,
        "recent": recent, "daily": daily, "trend": trend,
    }


@app.get("/dashboard")
def dashboard():
    return render_template("dashboard.html", stats=dashboard_data())


@app.get("/history")
def history():
    query = request.args.get("q", "").strip()[:200]
    result_filter = request.args.get("result", "")
    sql = "SELECT * FROM scans WHERE 1=1"
    params: list[object] = []
    if query:
        sql += " AND url LIKE ?"
        params.append(f"%{query}%")
    if result_filter in {"phishing", "legitimate"}:
        sql += " AND prediction = ?"
        params.append(1 if result_filter == "phishing" else 0)
    sql += " ORDER BY id DESC LIMIT 500"
    with get_db() as connection:
        scans = connection.execute(sql, params).fetchall()
    return render_template("history.html", scans=scans, query=query, result_filter=result_filter)


@app.post("/history/delete")
def delete_history():
    with get_db() as connection:
        connection.execute("DELETE FROM scans")
    flash("Scan history cleared.", "success")
    return redirect(url_for("history"))


@app.get("/about")
def about():
    return render_template("about.html")


@app.get("/report/<int:scan_id>.pdf")
def download_report(scan_id: int):
    with get_db() as connection:
        scan = connection.execute("SELECT * FROM scans WHERE id = ?", (scan_id,)).fetchone()
    if scan is None:
        abort(404)
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.pdfgen import canvas
    except ImportError:
        abort(503, description="Install project requirements to enable PDF reports.")
    buffer = BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=letter)
    pdf.setTitle("PhishGuard AI Scan Report")
    pdf.setFont("Helvetica-Bold", 18)
    pdf.drawString(54, 744, "PhishGuard AI — Scan Report")
    pdf.setFont("Helvetica", 11)
    pdf.drawString(54, 710, f"URL: {scan['url'][:100]}")
    pdf.drawString(54, 690, f"Result: {'Potential phishing website' if scan['prediction'] else 'Legitimate website'}")
    pdf.drawString(54, 670, f"Model confidence: {scan['confidence']:.1%}")
    pdf.drawString(54, 650, f"Risk level: {scan['risk_level'].title()}")
    pdf.drawString(54, 630, f"Scanned at (UTC): {scan['scanned_at']}")
    pdf.drawString(54, 610, f"Analyzed URL features: {scan['features_json'][:100]}")
    pdf.drawString(54, 575, "Assessment is based on URL characteristics and is not a safety guarantee.")
    pdf.save()
    buffer.seek(0)
    return send_file(buffer, as_attachment=True, download_name=f"phishguard-scan-{scan_id}.pdf", mimetype="application/pdf")


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")
