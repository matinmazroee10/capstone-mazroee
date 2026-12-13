"""Automated checks for the data contract, saved release, API and dashboard.

Run:  python run_checks.py      (same as: python -m unittest discover -s tests -v)
"""
import json
import subprocess
import sys
import unittest
from unittest import mock

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.pipeline import Pipeline

from src import components
from src.config import DATA, FEATURES, MODEL, ROOT
from src.service import create_app, dashboard_html


class DataAndPipelineContract(unittest.TestCase):
    def test_supplied_data_passes_validation(self):
        audit = components.validate_data(pd.read_csv(DATA))
        self.assertEqual(audit["rows"], 1200)
        self.assertEqual(audit["missing"]["needs_service"], 0)

    def test_bad_target_is_rejected(self):
        frame = pd.read_csv(DATA)
        frame.loc[0, "needs_service"] = 2
        with self.assertRaises(ValueError):
            components.validate_data(frame)

    def test_out_of_range_value_is_rejected(self):
        frame = pd.read_csv(DATA)
        frame.loc[0, "load_percent"] = 150
        with self.assertRaises(ValueError):
            components.validate_data(frame)

    def test_split_is_disjoint_and_stratified(self):
        train, test = components.split_data(pd.read_csv(DATA))
        self.assertEqual((len(train), len(test)), (900, 300))
        self.assertTrue(set(train.record_id).isdisjoint(test.record_id))
        self.assertAlmostEqual(train.needs_service.mean(), test.needs_service.mean(), delta=0.01)

    def test_saved_split_matches_reproduced_split(self):
        train, _ = components.split_data(pd.read_csv(DATA))
        saved = pd.read_csv(ROOT / "reports" / "train_ids.csv")["record_id"]
        self.assertEqual(sorted(train.record_id), sorted(saved))

    def test_record_id_and_target_are_not_features(self):
        self.assertNotIn("record_id", FEATURES)
        self.assertNotIn("needs_service", FEATURES)


class SavedRelease(unittest.TestCase):
    def test_bundle_has_pipeline_and_metadata(self):
        bundle = joblib.load(MODEL)
        self.assertIsInstance(bundle["pipeline"], Pipeline)
        saved = json.loads((ROOT / "artifacts" / "metadata.json").read_text())
        self.assertEqual(bundle["metadata"]["model_version"], saved["model_version"])
        self.assertEqual(bundle["metadata"]["features"], FEATURES)

    def test_fresh_process_reload_agrees_with_expected_prediction(self):
        code = ("import json,joblib,pandas as pd;b=joblib.load('artifacts/model.joblib');"
                "x=json.load(open('example_request.json'));p=b['pipeline'];"
                "print(p.predict_proba(pd.DataFrame([x]))[0,list(p.classes_).index(1)])")
        out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
        expected = json.loads((ROOT / "expected_prediction.json").read_text())
        self.assertAlmostEqual(float(out.stdout.strip()), expected["probability_needs_service"], places=10)


class ServiceContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(create_app(MODEL))
        cls.bundle = joblib.load(MODEL)
        cls.version = cls.bundle["metadata"]["model_version"]
        cls.payload = json.loads((ROOT / "example_request.json").read_text())

    def post(self, body):
        return self.client.post("/predict", json=body)

    def test_health_and_model_info_share_version(self):
        self.assertEqual(self.client.get("/health").json()["model_version"], self.version)
        info = self.client.get("/model-info").json()
        self.assertEqual(info["model_version"], self.version)
        self.assertEqual(info["features"], FEATURES)

    def test_prediction_agrees_with_direct_pipeline(self):
        response = self.post(self.payload)
        self.assertEqual(response.status_code, 200)
        pipeline = self.bundle["pipeline"]
        direct = pipeline.predict_proba(pd.DataFrame([self.payload], columns=FEATURES))[0, list(pipeline.classes_).index(1)]
        self.assertTrue(np.isclose(response.json()["probability_needs_service"], direct))
        self.assertEqual(response.json()["model_version"], self.version)

    def test_nulls_are_accepted(self):
        response = self.post({k: None for k in FEATURES})
        self.assertEqual(response.status_code, 200)
        self.assertIn(response.json()["prediction"], (0, 1))

    def test_invalid_requests_are_rejected_with_422(self):
        missing = dict(self.payload)
        missing.pop("temperature_c")
        bad_requests = [missing,
                        {**self.payload, "temperature_c": "hot"},          # wrong type
                        {**self.payload, "load_percent": 140},             # out of range
                        {**self.payload, "machine_type": "boiler"},        # unknown category
                        {**self.payload, "record_id": 5}]                  # extra field
        for body in bad_requests:
            self.assertEqual(self.post(body).status_code, 422, body)

    def test_nan_is_rejected(self):
        body = json.dumps(self.payload).replace("70.0", "NaN", 1)
        response = self.client.post("/predict", content=body, headers={"Content-Type": "application/json"})
        self.assertEqual(response.status_code, 422)

    def test_dashboard_shows_saved_values(self):
        response = self.client.get("/dashboard")
        self.assertEqual(response.status_code, 200)
        self.assertIn("text/html", response.headers["content-type"])
        summary = self.bundle["metadata"]["training_summary"]
        self.assertIn(self.version, response.text)
        self.assertIn(f"{summary['positive_rate']:.1%}", response.text)
        self.assertIn(f"<td>{summary['numeric']['temperature_c']['mean']}</td>", response.text)

    def test_dashboard_escapes_text(self):
        metadata = json.loads(json.dumps(self.bundle["metadata"]))
        metadata["selected_candidate"] = "<script>alert(1)</script>"
        html = dashboard_html(metadata)
        self.assertNotIn("<script>alert(1)</script>", html)
        self.assertIn("&lt;script&gt;", html)

    def test_serving_never_trains(self):
        with mock.patch.object(Pipeline, "fit", side_effect=AssertionError("fit called while serving")):
            client = TestClient(create_app(MODEL))
            self.assertEqual(client.post("/predict", json=self.payload).status_code, 200)


if __name__ == "__main__":
    unittest.main()
