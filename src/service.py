"""The prediction service (FastAPI). It only LOADS the saved model; it never trains.

Routes: GET /health, GET /model-info, POST /predict, GET /dashboard   (app.py adds GET /release)
"""
from html import escape
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from .config import FEATURES, UNITS


class EquipmentInput(BaseModel):
    """The request contract. Every key is required, but a value may be null (= missing reading,
    filled by the saved training imputer). Numbers must be real, finite and inside the range.
    Extra keys are rejected."""
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    temperature_c: float | None = Field(ge=-20, le=160)
    vibration_mm_s: float | None = Field(ge=0, le=60)
    pressure_kpa: float | None = Field(ge=0, le=1000)
    hours_since_service: float | None = Field(ge=0, le=30000)
    load_percent: float | None = Field(ge=0, le=100)
    machine_type: Literal["compressor", "fan", "pump"] | None


def to_row(payload):
    """One-row table in the exact training column order; null -> NaN for the imputer."""
    values = payload.model_dump()
    return pd.DataFrame([{f: (np.nan if values[f] is None else values[f]) for f in FEATURES}], columns=FEATURES)


def dashboard_html(metadata):
    """Build the page from saved metadata. Every text value goes through escape()."""
    summary, test = metadata["training_summary"], metadata["final_test"]

    stat_rows = "".join(
        f"<tr><th scope='row'>{escape(name)}</th><td>{escape(UNITS[name])}</td><td>{s['count']}</td>"
        f"<td>{s['missing']}</td><td>{s['mean']}</td><td>{s['sd']}</td><td>{s['min']}</td>"
        f"<td>{s['median']}</td><td>{s['max']}</td></tr>"
        for name, s in summary["numeric"].items())

    # simple SVG bar chart of the training temperature histogram
    hist = summary["temperature_histogram"]
    tallest = max(hist["counts"]) or 1
    bars = []
    for i, count in enumerate(hist["counts"]):
        height = 180 * count / tallest
        x = 50 + i * 60
        label = f"{hist['edges'][i]:.0f}-{hist['edges'][i + 1]:.0f}"
        bars.append(f"<rect x='{x}' y='{210 - height:.1f}' width='50' height='{height:.1f}' fill='#2a7f91'/>"
                    f"<text x='{x + 25}' y='{205 - height:.1f}' text-anchor='middle' font-size='12'>{count}</text>"
                    f"<text x='{x + 25}' y='228' text-anchor='middle' font-size='11'>{escape(label)}</text>")
    chart = (f"<svg role='img' aria-label='Histogram of training temperature' width='560' height='265'>"
             f"{''.join(bars)}<line x1='45' y1='210' x2='540' y2='210' stroke='#333'/>"
             f"<text x='290' y='255' text-anchor='middle' font-size='13'>Temperature (deg C), training rows</text>"
             f"<text x='14' y='120' font-size='13' transform='rotate(-90 14 120)'>Number of rows</text></svg>")
    hist_rows = "".join(f"<tr><td>{hist['edges'][i]:.1f} to {hist['edges'][i + 1]:.1f}</td><td>{c}</td></tr>"
                        for i, c in enumerate(hist["counts"]))

    type_rows = "".join(f"<tr><th scope='row'>{escape(k)}</th><td>{v['rows']}</td><td>{v['rate']:.1%}</td></tr>"
                        for k, v in summary["service_rate_by_machine_type"].items())
    cm = test["confusion_matrix"]
    metric_rows = "".join(f"<tr><th scope='row'>{name}</th><td>{test[name]:.3f}</td></tr>"
                          for name in ["roc_auc", "accuracy", "precision", "recall", "f1", "log_loss"])

    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Equipment service model</title>
<style>body{{font:16px Arial;max-width:1000px;margin:30px auto;padding:0 20px;color:#1d3340}}
table{{border-collapse:collapse;margin-bottom:24px}}td,th{{border:1px solid #c8d3d8;padding:5px 9px;text-align:left}}
h1,h2{{color:#1c5466}}.note{{background:#eef5f6;padding:12px}}</style></head><body>
<h1>Equipment service model — dashboard</h1>
<p>Model version: <strong id="model-version">{escape(str(metadata['model_version']))}</strong> ·
selected candidate: {escape(str(metadata['selected_candidate']))} · trained {escape(str(metadata['trained_at_utc']))}</p>
<p class="note">Educational simulation with fictional equipment readings. Not for real maintenance or safety decisions.</p>
<h2>1. Training data ({summary['rows']} rows)</h2>
<p>{escape(summary['population'])}. Needs service: <span id="positive-rate">{summary['positive_rate']:.1%}</span>
({summary['class_counts'].get('1', 0)} of {summary['rows']} rows).</p>
<table><caption>Descriptive statistics, training rows (mean and SD ignore missing values)</caption>
<tr><th>Feature</th><th>Unit</th><th>Count</th><th>Missing</th><th>Mean</th><th>SD</th><th>Min</th><th>Median</th><th>Max</th></tr>
{stat_rows}</table>
<table><caption>Share needing service by machine type, training rows</caption>
<tr><th>Machine type</th><th>Rows</th><th>Needs service</th></tr>{type_rows}</table>
<h2>2. Temperature distribution (training rows)</h2>{chart}
<table><caption>Histogram counts (same data as the chart)</caption><tr><th>Temperature bin (deg C)</th><th>Rows</th></tr>{hist_rows}</table>
<h2>3. Final test results (saved before release)</h2>
<p>{test['n']} held-out rows ({test['positive_cases']} needing service), threshold {test['threshold']:.2f}.
These numbers describe the held-out sample, not any single new prediction.</p>
<table><tr><th>Metric</th><th>Value</th></tr>{metric_rows}
<tr><th scope='row'>confusion matrix</th><td>TN {cm['tn']} · FP {cm['fp']} · FN {cm['fn']} · TP {cm['tp']}</td></tr></table>
</body></html>"""


def create_app(model_path):
    """Load one trusted model bundle ONE time and build the routes."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError("Train first: python -m src.train")
    bundle = joblib.load(path)        # only load a file this project created
    pipeline, metadata = bundle["pipeline"], bundle["metadata"]
    if metadata["features"] != FEATURES:
        raise ValueError("Saved feature list does not match this service")
    positive = list(pipeline.classes_).index(1)
    page = dashboard_html(metadata)   # built once from saved values

    app = FastAPI(title="Capstone equipment service", version=str(metadata["model_version"]))

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        # Only send back where and why it failed (the bad input could be NaN, which JSON can't hold)
        details = [{"loc": [str(part) for part in e["loc"]], "msg": e["msg"]} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": details})

    @app.get("/health")
    def health():
        return {"status": "ok", "model_loaded": True, "model_version": metadata["model_version"]}

    @app.get("/model-info")
    def model_info():
        return {"model_version": metadata["model_version"], "selected_candidate": metadata["selected_candidate"],
                "features": FEATURES, "numeric_units": UNITS, "positive_class": 1,
                "class_meanings": metadata["class_meanings"], "threshold": metadata["threshold"],
                "null_policy": "every key required; null allowed and filled with the saved training median/most-frequent value",
                "dataset_sha256": metadata["dataset_sha256"], "final_test": metadata["final_test"]}

    @app.post("/predict")
    def predict(payload: EquipmentInput):
        probability = float(pipeline.predict_proba(to_row(payload))[0, positive])
        prediction = int(probability >= metadata["threshold"])
        return {"prediction": prediction, "label": metadata["class_meanings"][str(prediction)],
                "probability_needs_service": probability, "threshold": metadata["threshold"],
                "model_version": metadata["model_version"]}

    @app.get("/dashboard", response_class=HTMLResponse)
    def dashboard():
        return page

    return app
