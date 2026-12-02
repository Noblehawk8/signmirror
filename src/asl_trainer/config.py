"""Project-wide constants: letter set, thresholds, paths."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
MODELS_DIR = ROOT / "models"
SAMPLES_CSV = RAW_DIR / "samples.csv"
MODEL_PATH = MODELS_DIR / "asl_classifier.joblib"
HAND_MODEL_PATH = MODELS_DIR / "hand_landmarker.task"

# 24 static letters; J and Z need motion and come later.
LETTERS = list("ABCDEFGHIKLMNOPQRSTUVWXY")

NUM_LANDMARKS = 21
FEATURE_COLUMNS = [f"{axis}{i}" for i in range(NUM_LANDMARKS) for axis in "xyz"]
CSV_HEADER = ["label", "session", *FEATURE_COLUMNS]

SAVE_EVERY_N_FRAMES = 3  # while recording, keep every 3rd frame (less near-duplicates)