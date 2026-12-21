"""Paths and constants shared by every script."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "face_datasets"
TRAIN_CSV = DATA_DIR / "train.csv"
TEST_CSV = DATA_DIR / "test.csv"  # no labels: only used for final predictions
MODEL_DIR = ROOT / "my_models"
HISTORY_DIR = ROOT / "my_models_history"
RESULTS_DIR = ROOT / "results"

SEED = 42
VAL_FRACTION = 0.10
HOLDOUT_FRACTION = 0.10

# The dataset does not document this; it was confirmed by looking at samples.
GENDER_NAMES = {0: "female", 1: "male"}
AGE_BINS = [0, 12, 19, 29, 39, 49, 59, 69, 200]
AGE_BIN_NAMES = ["0-12", "13-19", "20-29", "30-39", "40-49", "50-59", "60-69", "70+"]


def model_path(name):
    return MODEL_DIR / f"{name}.keras"
