"""
Train and compare SVM, BP, and Bayes voice classifiers on the same data.

Usage:
    python train_compare_classifiers.py

Expects:
    training/voices/*.mp3   — label 1 (voice)
    training/un-voices/*.mp3 — label 0 (no voice)
    testing/voices/*.mp3    — label 1 (voice)
    testing/un-voices/*.mp3  — label 0 (no voice)

Saves models, per-file predictions, and comparison results.
"""

import json
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.exceptions import ConvergenceWarning

from audio_features import load_dataset
from evaluation_utils import (
    evaluate_classifier,
    print_evaluation_results,
    save_predictions_csv,
)
from model_factory import (
    MODEL_DISPLAY_NAMES,
    create_model,
    get_available_models,
)

warnings.filterwarnings("ignore")

PROJECT_DIR = Path(__file__).resolve().parent
TRAIN_DIR = PROJECT_DIR / "training"
TEST_DIR = PROJECT_DIR / "testing"
MODEL_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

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
# 2. Train and evaluate each model
# ---------------------------------------------------------------------------
comparison_rows = []

for model_name in get_available_models():
    display_name = MODEL_DISPLAY_NAMES[model_name]

    print("\n" + "=" * 60)
    print(f"Training model: {display_name}")
    print("=" * 60)

    # --- Build pipeline ---
    pipeline = create_model(model_name)

    # --- Train ---
    train_start = time.time()

    if model_name == "bp":
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pipeline.fit(X_train, y_train)
            convergence_warnings = [
                w for w in caught
                if issubclass(w.category, ConvergenceWarning)
            ]
    else:
        pipeline.fit(X_train, y_train)

    train_time = time.time() - train_start

    pca_n = pipeline.named_steps["pca"].n_components_
    print(f"\nPCA reduced features from {X_train.shape[1]} to {pca_n}")

    if model_name == "bp" and convergence_warnings:
        print(
            "[WARN] MLPClassifier did not converge within max_iter. "
            "Consider increasing max_iter or adjusting learning_rate_init."
        )

    # --- Evaluate ---
    print("\n" + "-" * 40)
    print(f"Evaluating: {display_name}")
    print("-" * 40)

    metrics = evaluate_classifier(pipeline, X_test, y_test)
    print_evaluation_results(metrics, display_name)

    if metrics["roc_auc"] is None:
        print("[INFO] ROC-AUC could not be computed (possibly only one class in test set).")

    # --- Save model ---
    model_path = MODEL_DIR / f"voice_{model_name}_pipeline.joblib"
    dump(pipeline, model_path)
    model_size_kb = model_path.stat().st_size / 1024
    print(f"\nModel saved to {model_path} ({model_size_kb:.1f} KB)")

    # --- Save model info ---
    info = {
        "model": model_name,
        "display_name": display_name,
        "feature_dim": int(X_train.shape[1]),
        "pca_n_components": int(pca_n),
        "train_samples": int(X_train.shape[0]),
        "test_samples": int(X_test.shape[0]),
        "labels": ["un-voices", "voices"],
        "accuracy": float(metrics["accuracy"]),
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "f1": float(metrics["f1"]),
        "roc_auc": float(metrics["roc_auc"]) if metrics["roc_auc"] is not None else None,
        "train_time_sec": round(train_time, 3),
        "predict_time_sec": round(metrics["predict_time_sec"], 4),
        "model_size_kb": round(model_size_kb, 1),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    info_path = MODEL_DIR / f"model_info_{model_name}.json"
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    print(f"Model info saved to {info_path}")

    # --- Save per-file predictions ---
    csv_path = RESULTS_DIR / f"test_predictions_{model_name}.csv"
    save_predictions_csv(
        y_test, metrics["y_pred"], metrics["y_proba"], test_paths, csv_path
    )

    # --- Collect comparison row ---
    comparison_rows.append({
        "model": model_name,
        "display_name": display_name,
        "accuracy": round(float(metrics["accuracy"]), 4),
        "precision": round(float(metrics["precision"]), 4),
        "recall": round(float(metrics["recall"]), 4),
        "f1": round(float(metrics["f1"]), 4),
        "roc_auc": round(float(metrics["roc_auc"]), 4) if metrics["roc_auc"] is not None else None,
        "train_time_sec": round(train_time, 3),
        "predict_time_sec": round(metrics["predict_time_sec"], 4),
        "model_size_kb": round(model_size_kb, 1),
    })

# ---------------------------------------------------------------------------
# 3. Save comparison results
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("Model Comparison Summary")
print("=" * 60)

header = (
    f"{'model':<8} {'accuracy':>8} {'precision':>10} {'recall':>8} "
    f"{'f1':>8} {'roc_auc':>8} {'train_time_sec':>15}"
)
print(header)
print("-" * len(header))
for row in comparison_rows:
    auc_str = f"{row['roc_auc']:.4f}" if row["roc_auc"] is not None else "N/A"
    print(
        f"{row['display_name']:<8} "
        f"{row['accuracy']:>8.4f} "
        f"{row['precision']:>10.4f} "
        f"{row['recall']:>8.4f} "
        f"{row['f1']:>8.4f} "
        f"{auc_str:>8} "
        f"{row['train_time_sec']:>15.3f}"
    )

# CSV
comparison_csv = RESULTS_DIR / "model_comparison.csv"
df_comp = pd.DataFrame(comparison_rows)
df_comp.to_csv(comparison_csv, index=False)
print(f"\nSaved comparison results to: {comparison_csv}")

# JSON
comparison_json = RESULTS_DIR / "model_comparison.json"
with open(comparison_json, "w", encoding="utf-8") as f:
    json.dump(comparison_rows, f, indent=2, ensure_ascii=False)
print(f"Saved model comparison metadata to: {comparison_json}")

print("\n" + "=" * 60)
print("Done. All three models trained and compared.")
print("=" * 60)
