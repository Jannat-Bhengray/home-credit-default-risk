"""Central configuration: paths, file names and constants shared by all modules."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RANDOM_STATE = 42
TEST_SIZE = 0.20          # final hold-out test set (used once, at the very end)
CV_FOLDS = 3              # 3 folds keeps training time reasonable on ~246k rows

ID_COL = "SK_ID_CURR"
TARGET_COL = "TARGET"
# TARGET = 1 -> client had payment difficulties (late payment > X days on one of
# the first Y instalments); TARGET = 0 -> no recorded payment difficulties.
LABEL_MAPPING = {0: "no_payment_difficulties", 1: "payment_difficulties"}

# Sentinel used by Home Credit for "not employed / pensioner" (~1000 years).
DAYS_EMPLOYED_SENTINEL = 365243

# Protected attribute: kept for the fairness analysis, but NOT used as a model
# input (using gender in credit scoring is prohibited in many jurisdictions).
EXCLUDED_FEATURES = ["CODE_GENDER"]

# Column-cleaning thresholds (applied using the training split only)
MAX_MISSING_RATE = 0.60      # drop columns missing more than this ...
KEEP_DESPITE_MISSING = ["EXT_SOURCE_1", "OWN_CAR_AGE"]  # ... unless informative
NEAR_CONSTANT_RATE = 0.999   # drop columns where one value covers >99.9% of rows

N_COMPACT_FEATURES = 25      # size of the API-serving model's input set

MODEL_PATH = MODELS_DIR / "model.joblib"            # compact serving pipeline
FULL_MODEL_PATH = MODELS_DIR / "full_model.joblib"  # full analysis pipeline
METADATA_PATH = MODELS_DIR / "metadata.json"
# Application-only fallback, used by the API when a request has no history fields
APP_MODEL_PATH = MODELS_DIR / "application_model.joblib"
APP_METADATA_PATH = MODELS_DIR / "application_metadata.json"
