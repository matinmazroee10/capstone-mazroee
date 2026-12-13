"""Training orchestration. Importing this module does NOT train or write any files.

Run training with:   python -m src.train
"""
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version

import joblib
import pandas as pd
from sklearn.base import clone

from . import components
from .config import (DATA, FEATURES, METADATA, MODEL, MODEL_VERSION, REPORTS, ROOT, SEED,
                     SELECTION_METRIC, TARGET, THRESHOLD)
from .entities import Release


def train_release():
    """validate -> protect holdout -> CV on training rows -> pick winner -> fit on training rows
    -> test ONCE -> save pipeline + metadata + evidence."""
    data = pd.read_csv(DATA)
    audit = components.validate_data(data)
    train, test = components.split_data(data)

    cv_table, winner = components.compare_candidates(train)            # training rows only
    pipeline = clone(dict(components.candidate_models())[winner])
    pipeline.fit(train[FEATURES], train[TARGET])                         # frozen from here on

    test_report = components.evaluation_report(pipeline, test[FEATURES], test[TARGET], THRESHOLD)  # used once

    metadata = {
        "model_version": MODEL_VERSION,
        "selected_candidate": winner,
        "features": FEATURES,
        "target": TARGET,
        "positive_class": 1,
        "class_meanings": {"0": "routine", "1": "needs service"},
        "threshold": THRESHOLD,
        "selection_metric": SELECTION_METRIC,
        "seed": SEED,
        "split": {"method": "stratified train_test_split", "train_rows": len(train), "test_rows": len(test)},
        "dataset_filename": DATA.name,
        "dataset_sha256": components.file_sha256(DATA),
        "audit": audit,
        "cv_summary": cv_table[["candidate", "mean_cv_roc_auc", "sd_cv_roc_auc"]].round(4).to_dict("records"),
        "training_summary": components.summarize_training(train),
        "final_test": test_report,
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "versions": {"python": platform.python_version(),
                     **{p: version(p) for p in ["scikit-learn", "numpy", "pandas", "joblib", "fastapi", "pydantic"]}},
    }

    MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "metadata": metadata}, MODEL)
    METADATA.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    REPORTS.mkdir(exist_ok=True)
    cv_table.round(4).to_csv(REPORTS / "cv_results.csv", index=False)
    (REPORTS / "final_test.json").write_text(json.dumps(test_report, indent=2), encoding="utf-8")
    train[["record_id"]].to_csv(REPORTS / "train_ids.csv", index=False)
    test[["record_id"]].to_csv(REPORTS / "test_ids.csv", index=False)

    # expected_prediction.json comes from a DIRECT prediction with the saved pipeline (not from the API)
    example = json.loads((ROOT / "example_request.json").read_text())
    direct = predict_frame(pd.DataFrame([example]), MODEL).iloc[0]
    expected = {"model_version": MODEL_VERSION, "prediction": int(direct["prediction"]),
                "probability_needs_service": float(direct["probability_needs_service"])}
    (ROOT / "expected_prediction.json").write_text(json.dumps(expected, indent=2), encoding="utf-8")

    print(cv_table.round(4).to_string(index=False))
    print("selected:", winner)
    print("final test:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in test_report.items()})
    return Release(model_path=MODEL, metadata_path=METADATA, model_version=MODEL_VERSION)


def predict_frame(frame, model_path):
    """Load my saved bundle and predict with its saved threshold. Returns a small table."""
    bundle = joblib.load(model_path)          # only load a file this project made
    pipeline, metadata = bundle["pipeline"], bundle["metadata"]
    probability = pipeline.predict_proba(frame[FEATURES])[:, list(pipeline.classes_).index(1)]
    return pd.DataFrame({"probability_needs_service": probability,
                         "prediction": (probability >= metadata["threshold"]).astype(int)})
