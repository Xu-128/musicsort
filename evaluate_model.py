"""
Evaluate a trained model on testing data without retraining.

Usage:
    python evaluate_model.py

Requires a trained model at models/voice_svm_pipeline.joblib.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import load
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from audio_features import load_dataset

warnings.filterwarnings("ignore")

PROJECT_DIR = Path(__file__).resolve().parent
TEST_DIR = PROJECT_DIR / "testing"
MODEL_PATH = PROJECT_DIR / "models" / "voice_svm_pipeline.joblib"
RESULTS_DIR = PROJECT_DIR / "results"
CSV_PATH = RESULTS_DIR / "test_predictions.csv"

LABEL_NAMES = {0: "un-voices", 1: "voices"}

# ---------------------------------------------------------------------------
# 1. Load model
# ---------------------------------------------------------------------------
if not MODEL_PATH.exists():
    print(f"Error: model not found at {MODEL_PATH}")
    print("Run train_voice_classifier.py first to train and save the model.")
    raise SystemExit(1)

print("Loading model ...")
pipeline = load(MODEL_PATH)

# ---------------------------------------------------------------------------
# 2. Load testing data
# ---------------------------------------------------------------------------
print("Loading testing data ...")
X_test, y_test, test_paths = load_dataset(str(TEST_DIR))

print(f"Testing samples:  {X_test.shape[0]}")
print(f"Feature dimension: {X_test.shape[1]}")

# ---------------------------------------------------------------------------
# 3. Evaluate
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("Evaluating on test set ...")
print("=" * 60)

y_pred = pipeline.predict(X_test)
y_proba = pipeline.predict_proba(X_test)

acc = accuracy_score(y_test, y_pred)
print(f"\nAccuracy: {acc:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=[LABEL_NAMES[0], LABEL_NAMES[1]]))

print("Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print("               Predicted")
print("               un-voice  voice")
print(f"True un-voice  {cm[0, 0]:>8}  {cm[0, 1]:>5}")
print(f"True voice     {cm[1, 0]:>8}  {cm[1, 1]:>5}")

# ---------------------------------------------------------------------------
# 4. Save per-file predictions to CSV
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("Saving test predictions ...")
print("=" * 60)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

df = pd.DataFrame(
    {
        "file_path": test_paths,
        "true_label": y_test,
        "true_label_name": [LABEL_NAMES[l] for l in y_test],
        "predicted_label": y_pred,
        "predicted_label_name": [LABEL_NAMES[l] for l in y_pred],
        "probability_un_voice": y_proba[:, 0],
        "probability_voice": y_proba[:, 1],
        "correct": (y_test == y_pred),
    }
)
df.to_csv(CSV_PATH, index=False)
print(f"Saved {len(df)} predictions to {CSV_PATH}")

print("\n" + "=" * 60)
print("Done.")
print("=" * 60)
