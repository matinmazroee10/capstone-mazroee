"""All the main choices in one place (paths, columns, rules, seed).

If something here changes, I explain why in reports/Decision_Report.md.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "capstone_default.csv"
ARTIFACT_DIR = ROOT / "artifacts"
MODEL = ARTIFACT_DIR / "model.joblib"
METADATA = ARTIFACT_DIR / "metadata.json"
REPORTS = ROOT / "reports"

SEED = 81                      # split, CV folds and models all use this seed
TEST_SIZE = 0.25               # 900 training rows / 300 final-test rows
CV_FOLDS = 3

ID_COLUMN = "record_id"        # only for tracing rows, never a feature
NUMERIC = ["temperature_c", "vibration_mm_s", "pressure_kpa", "hours_since_service", "load_percent"]
CATEGORICAL = ["machine_type"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "needs_service"       # 1 = needs service (positive class), 0 = routine
COLUMN_ORDER = [ID_COLUMN] + FEATURES + [TARGET]

MACHINE_TYPES = ["compressor", "fan", "pump"]
LIMITS = {                     # allowed input ranges (inclusive) from the data dictionary
    "temperature_c": (-20, 160),
    "vibration_mm_s": (0, 60),
    "pressure_kpa": (0, 1000),
    "hours_since_service": (0, 30000),
    "load_percent": (0, 100),
}
UNITS = {"temperature_c": "deg C", "vibration_mm_s": "mm/s", "pressure_kpa": "kPa",
         "hours_since_service": "hours", "load_percent": "%"}

THRESHOLD = 0.5                # fixed before testing
SELECTION_METRIC = "mean 3-fold training CV ROC-AUC (exact ties -> earlier candidate in the list)"
MODEL_VERSION = "capstone-mazroee-1.0.0"
