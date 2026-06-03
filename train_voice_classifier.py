"""
Train a voice / no-voice classifier on MP3 audio files.

Usage:
    python train_voice_classifier.py

Expects:
    training/voices/*.mp3   — label 1 (voice)
    training/un-voices/*.mp3 — label 0 (no voice)
    testing/voices/*.mp3    — label 1 (voice)
    testing/un-voices/*.mp3  — label 0 (no voice)

Saves:
    models/voice_svm_pipeline.joblib
    models/model_info.json
    results/test_predictions.csv
"""

import json
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from audio_features import extract_features, load_dataset

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent
TRAIN_DIR = PROJECT_DIR / "training"
TEST_DIR = PROJECT_DIR / "testing"
MODEL_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"
MODEL_PATH = MODEL_DIR / "voice_svm_pipeline.joblib"
INFO_PATH = MODEL_DIR / "model_info.json"
CSV_PATH = RESULTS_DIR / "test_predictions.csv"

LABEL_NAMES = {0: "un-voices", 1: "voices"}

# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------
print("=" * 60)
print("Loading training data ...")
print("=" * 60)
X_train, y_train, train_paths = load_dataset(str(TRAIN_DIR))

print("\n" + "=" * 60)
print("Loading testing data ...")
print("=" * 60)
X_test, y_test, test_paths = load_dataset(str(TEST_DIR))

print(f"\nTraining samples: {X_train.shape[0]}")
print(f"Testing samples:  {X_test.shape[0]}")
print(f"Feature dimension: {X_train.shape[1]}")

# ---------------------------------------------------------------------------
# 2. Build and train pipeline
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("Training StandardScaler + PCA + SVM pipeline ...")
print("=" * 60)

pipeline = Pipeline(
    [
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=0.95, random_state=42)),
        ("svm", SVC(kernel="rbf", C=10, gamma="scale", probability=True,
                     class_weight="balanced", random_state=42)),
    ]
)

pipeline.fit(X_train, y_train)

pca_n = pipeline.named_steps["pca"].n_components_
print(f"\nPCA reduced features from {X_train.shape[1]} to {pca_n}")

# ---------------------------------------------------------------------------
# 3. Evaluate on test set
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

# ---------------------------------------------------------------------------
# 5. Save model and metadata
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("Saving model ...")
print("=" * 60)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
dump(pipeline, MODEL_PATH)
print(f"Model saved to {MODEL_PATH}")

meta = {
    "feature_dim": int(X_train.shape[1]),
    "pca_n_components": int(pca_n),
    "train_samples": int(X_train.shape[0]),
    "test_samples": int(X_test.shape[0]),
    "labels": [LABEL_NAMES[0], LABEL_NAMES[1]],
    "accuracy": float(acc),
    "feature_description": (
        "MFCC(20) + delta + delta2 stats (mean/std/min/max/median), "
        "Log-Mel(128) stats, "
        "Spectral Centroid/Rolloff/Bandwidth stats, "
        "Spectral Contrast(7) stats, "
        "Zero Crossing Rate stats, "
        "RMS Energy stats. "
        "Total fixed-length: 1000 features."
    ),
    "created_at": datetime.now(timezone.utc).isoformat(),
}
with open(INFO_PATH, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)
print(f"Model info saved to {INFO_PATH}")

print("\n" + "=" * 60)
print("Done.")
print("=" * 60)

print(
    "\nTo compare SVM, BP and Bayes models, run:\n"
    "  python train_compare_classifiers.py"
)
