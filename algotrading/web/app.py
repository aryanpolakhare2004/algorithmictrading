"""Flask web interface: an HTML dashboard plus a JSON API over the same pipeline
the CLI uses (algotrading.pipeline.run_pipeline).
"""

import time

from flask import Flask, jsonify, render_template, request, send_from_directory

from ..config import load_settings
from ..pipeline import run_pipeline
from ..report import save_chart
from .serialize import result_to_dict


def create_app() -> Flask:
    app = Flask(__name__)
    settings = load_settings()

    @app.get("/")
    def index():
        return render_template("index.html", default_universe=settings["default_universe"], error=None)

    @app.post("/run")
    def run_form():
        capital, tickers, advance_day, error = _parse_form(request.form)
        if error:
            return (
                render_template(
                    "index.html", default_universe=settings["default_universe"], error=error
                ),
                400,
            )

        result = run_pipeline(settings, capital=capital, tickers=tickers, advance_paper_day=advance_day)
        chart_filename = f"run_summary_{int(time.time())}.png"
        save_chart(result, settings["report_dir"], filename=chart_filename)

        data = result_to_dict(result, capital)
        return render_template("results.html", data=data, chart_filename=chart_filename)

    @app.post("/api/run")
    def run_api():
        payload = request.get_json(silent=True) or {}

        try:
            capital = float(payload["capital"])
        except (KeyError, TypeError, ValueError):
            return jsonify({"error": "capital (number) is required"}), 400
        if capital <= 0:
            return jsonify({"error": "capital must be positive"}), 400

        tickers = payload.get("tickers") or []
        if isinstance(tickers, str):
            tickers = [t.strip().upper() for t in tickers.split(",") if t.strip()]
        else:
            tickers = [str(t).strip().upper() for t in tickers if str(t).strip()]

        advance_day = bool(payload.get("advance_day", False))

        result = run_pipeline(settings, capital=capital, tickers=tickers, advance_paper_day=advance_day)
        return jsonify(result_to_dict(result, capital))

    @app.get("/report/<path:filename>")
    def report_file(filename):
        return send_from_directory(settings["report_dir"], filename)

    @app.get("/api/health")
    def health():
        return jsonify({"status": "ok"})

    return app


def _parse_form(form):
    raw_capital = form.get("capital", "").strip()
    try:
        capital = float(raw_capital)
    except ValueError:
        return None, None, None, "Capital must be a number."
    if capital <= 0:
        return None, None, None, "Capital must be positive."

    tickers_raw = form.get("tickers", "").strip()
    tickers = [t.strip().upper() for t in tickers_raw.split(",") if t.strip()] if tickers_raw else []

    advance_day = form.get("advance_day") == "on"

    return capital, tickers, advance_day, None
