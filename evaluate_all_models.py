#!/usr/bin/env python3
"""Evaluate all trained voice-classification models.

Usage:
    python evaluate_all_models.py

Reads:
    testing/voices/*.mp3
    testing/un-voices/*.mp3
    models/*.joblib

Writes:
    results/test_model_comparison.csv
    results/test_model_comparison.json
    results/test_predictions_<model>.csv
    results/test_predictions_all_models.csv

This script does not read or write reports/.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import load
from sklearn.metrics import classification_report

from audio_features import load_dataset
from bayes_analysis_utils import evaluate_model_metrics, pca_metadata


PROJECT_DIR = Path(__file__).resolve().parent
TEST_DIR = PROJECT_DIR / "testing"
MODEL_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"

LABEL_NAMES = {0: "un-voices", 1: "voices"}
POSITIVE_LABEL = 1

MODEL_ORDER = [
    "svm",
    "bp",
    "bayes",
    "gaussian_nb",
    "lda",
    "qda",
    "logreg",
]

DISPLAY_NAMES = {
    "svm": "SVM",
    "bp": "BP Neural Network",
    "bayes": "Existing GaussianNB",
    "gaussian_nb": "GaussianNB retrained",
    "lda": "Shrinkage LDA",
    "qda": "Regularized QDA",
    "logreg": "Logistic Regression",
}

MODEL_FILE_NAMES = {
    "svm": "voice_svm_pipeline.joblib",
    "bp": "voice_bp_pipeline.joblib",
    "bayes": "voice_bayes_pipeline.joblib",
    "gaussian_nb": "voice_gaussian_nb_retrained_pipeline.joblib",
    "lda": "voice_lda_pipeline.joblib",
    "qda": "voice_qda_pipeline.joblib",
    "logreg": "voice_logreg_pipeline.joblib",
}

INFO_FILE_NAMES = {
    "svm": "model_info_svm.json",
    "bp": "model_info_bp.json",
    "bayes": "model_info_bayes.json",
    "gaussian_nb": "model_info_gaussian_nb_retrained.json",
    "lda": "model_info_lda.json",
    "qda": "model_info_qda.json",
    "logreg": "model_info_logreg.json",
}


def to_jsonable(value: Any) -> Any:
    """Convert numpy/pandas objects to JSON-safe Python objects."""
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, pd.Series):
        return value.tolist()
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(to_jsonable(payload), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def label_name(value: Any) -> str:
    try:
        return LABEL_NAMES.get(int(value), str(value))
    except Exception:
        return str(value)


def load_json_if_exists(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[WARN] Could not read metadata {path}: {exc}")
        return {}


def probability_columns(model, metrics: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Return P(un-voice), P(voice) using the fitted class order."""
    y_proba = metrics.get("y_proba")
    if y_proba is None:
        positive_scores = metrics.get("positive_scores")
        if positive_scores is None:
            n = len(metrics["y_pred"])
            return np.full(n, np.nan), np.full(n, np.nan)
        prob_voice = np.asarray(positive_scores, dtype=float)
        return 1.0 - prob_voice, prob_voice

    y_proba = np.asarray(y_proba, dtype=float)
    classes = list(getattr(model, "classes_", []))
    un_voice_idx = classes.index(0) if 0 in classes else 0
    voice_idx = classes.index(1) if 1 in classes else min(1, y_proba.shape[1] - 1)
    return y_proba[:, un_voice_idx], y_proba[:, voice_idx]


def build_prediction_frame(
    *,
    model_key: str,
    model,
    y_test: np.ndarray,
    test_paths: list[str],
    metrics: dict[str, Any],
) -> pd.DataFrame:
    y_pred = np.asarray(metrics["y_pred"])
    prob_un_voice, prob_voice = probability_columns(model, metrics)
    confidence = np.nanmax(np.vstack([prob_un_voice, prob_voice]), axis=0)

    return pd.DataFrame({
        "model": model_key,
        "display_name": DISPLAY_NAMES[model_key],
        "filename": [Path(p).name for p in test_paths],
        "file_path": test_paths,
        "true_label_id": [int(v) for v in y_test],
        "true_label": [label_name(v) for v in y_test],
        "predicted_label_id": [int(v) for v in y_pred],
        "predicted_label": [label_name(v) for v in y_pred],
        "correct": y_test == y_pred,
        "prob_un_voice": prob_un_voice,
        "prob_voice": prob_voice,
        "confidence": confidence,
    })


def load_model_and_metadata(model_key: str):
    model_path = MODEL_DIR / MODEL_FILE_NAMES[model_key]
    if not model_path.exists():
        raise FileNotFoundError(
            f"Missing model file: {model_path}. "
            "Run python train_all_models.py first."
        )

    model = load(model_path)
    metadata = load_json_if_exists(MODEL_DIR / INFO_FILE_NAMES[model_key])
    return model_path, model, metadata


def summary_row_from_metrics(
    *,
    model_key: str,
    model_path: Path,
    metadata: dict[str, Any],
    metrics: dict[str, Any],
    prediction_csv: Path,
    y_test: np.ndarray,
    model,
) -> tuple[dict[str, Any], dict[str, Any]]:
    y_pred = np.asarray(metrics["y_pred"])
    pca_n, pca_var = pca_metadata(model)
    model_size_kb = model_path.stat().st_size / 1024
    report_dict = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=[LABEL_NAMES[0], LABEL_NAMES[1]],
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=[LABEL_NAMES[0], LABEL_NAMES[1]],
        zero_division=0,
    )

    row = {
        "model": model_key,
        "display_name": DISPLAY_NAMES[model_key],
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "roc_auc": metrics["roc_auc"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "specificity": metrics["specificity"],
        "false_positive_rate": metrics["false_positive_rate"],
        "false_negative_rate": metrics["false_negative_rate"],
        "tn": metrics["tn"],
        "fp": metrics["fp"],
        "fn": metrics["fn"],
        "tp": metrics["tp"],
        "n_test_samples": int(len(y_test)),
        "n_correct": int(np.sum(y_test == y_pred)),
        "n_errors": int(np.sum(y_test != y_pred)),
        "predict_time_sec": round(float(metrics["predict_time_sec"]), 4),
        "train_time_sec": metadata.get("train_time_sec"),
        "best_cv_f1": metadata.get("best_cv_f1"),
        "best_params": metadata.get("best_params", {}),
        "pca_n_components": pca_n,
        "pca_explained_variance_sum": pca_var,
        "model_size_kb": round(float(model_size_kb), 1),
        "model_path": str(model_path.relative_to(PROJECT_DIR)),
        "prediction_csv": str(prediction_csv.relative_to(PROJECT_DIR)),
    }

    csv_row = row.copy()
    csv_row["best_params"] = json.dumps(
        to_jsonable(row["best_params"]),
        ensure_ascii=False,
    )
    csv_row["confusion_matrix"] = json.dumps(
        [[row["tn"], row["fp"]], [row["fn"], row["tp"]]],
        ensure_ascii=False,
    )

    json_row = row.copy()
    json_row["confusion_matrix"] = [[row["tn"], row["fp"]], [row["fn"], row["tp"]]]
    json_row["classification_report"] = report_dict
    json_row["classification_report_text"] = report_text
    return csv_row, json_row


def save_test_summaries(
    csv_rows: list[dict[str, Any]],
    json_rows: list[dict[str, Any]],
    all_predictions: list[pd.DataFrame],
    X_test: np.ndarray,
) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    comparison_csv = RESULTS_DIR / "test_model_comparison.csv"
    comparison_json = RESULTS_DIR / "test_model_comparison.json"
    all_predictions_csv = RESULTS_DIR / "test_predictions_all_models.csv"

    pd.DataFrame(csv_rows).to_csv(comparison_csv, index=False)
    if all_predictions:
        pd.concat(all_predictions, ignore_index=True).to_csv(
            all_predictions_csv,
            index=False,
        )

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "test_dir": str(TEST_DIR.relative_to(PROJECT_DIR)),
        "test_samples": int(X_test.shape[0]),
        "feature_dim": int(X_test.shape[1]),
        "positive_label": label_name(POSITIVE_LABEL),
        "comparison_csv": str(comparison_csv.relative_to(PROJECT_DIR)),
        "all_predictions_csv": str(all_predictions_csv.relative_to(PROJECT_DIR)),
        "models": json_rows,
    }
    write_json(comparison_json, payload)

    print(f"[INFO] Saved comparison: {comparison_csv.relative_to(PROJECT_DIR)}")
    print(f"[INFO] Saved comparison: {comparison_json.relative_to(PROJECT_DIR)}")
    print(f"[INFO] Saved all predictions: {all_predictions_csv.relative_to(PROJECT_DIR)}")


def print_comparison_table(rows: list[dict[str, Any]]) -> None:
    print("\n" + "=" * 102)
    print("Test Set Model Comparison")
    print("=" * 102)
    header = (
        f"{'model':<22} {'acc':>8} {'pre':>8} {'recall':>8} "
        f"{'f1':>8} {'auc':>8} {'fp':>5} {'fn':>5}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        auc = row["roc_auc"]
        auc_text = f"{auc:.4f}" if auc is not None else "N/A"
        print(
            f"{row['display_name']:<22} "
            f"{row['accuracy']:>8.4f} "
            f"{row['precision']:>8.4f} "
            f"{row['recall']:>8.4f} "
            f"{row['f1']:>8.4f} "
            f"{auc_text:>8} "
            f"{row['fp']:>5} "
            f"{row['fn']:>5}"
        )


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Loading testing data")
    print("=" * 60)
    X_test, y_test, test_paths = load_dataset(str(TEST_DIR))
    print(f"Testing samples: {X_test.shape[0]}")
    print(f"Feature dimension: {X_test.shape[1]}")

    csv_rows: list[dict[str, Any]] = []
    json_rows: list[dict[str, Any]] = []
    prediction_frames: list[pd.DataFrame] = []

    missing_models: list[str] = []

    for model_key in MODEL_ORDER:
        print("\n" + "=" * 60)
        print(f"Evaluating model: {DISPLAY_NAMES[model_key]}")
        print("=" * 60)
        try:
            model_path, model, metadata = load_model_and_metadata(model_key)
        except FileNotFoundError as exc:
            print(f"[ERROR] {exc}")
            missing_models.append(model_key)
            continue

        metrics = evaluate_model_metrics(model, X_test, y_test, POSITIVE_LABEL)
        pred_df = build_prediction_frame(
            model_key=model_key,
            model=model,
            y_test=y_test,
            test_paths=test_paths,
            metrics=metrics,
        )
        prediction_csv = RESULTS_DIR / f"test_predictions_{model_key}.csv"
        pred_df.to_csv(prediction_csv, index=False)
        prediction_frames.append(pred_df)
        print(f"[INFO] Saved predictions: {prediction_csv.relative_to(PROJECT_DIR)}")

        csv_row, json_row = summary_row_from_metrics(
            model_key=model_key,
            model_path=model_path,
            metadata=metadata,
            metrics=metrics,
            prediction_csv=prediction_csv,
            y_test=y_test,
            model=model,
        )
        csv_rows.append(csv_row)
        json_rows.append(json_row)

        auc = metrics["roc_auc"]
        auc_text = f"{auc:.4f}" if auc is not None else "N/A"
        print(
            f"[RESULT] acc={metrics['accuracy']:.4f}, "
            f"precision={metrics['precision']:.4f}, "
            f"recall={metrics['recall']:.4f}, "
            f"f1={metrics['f1']:.4f}, auc={auc_text}, "
            f"FP={metrics['fp']}, FN={metrics['fn']}"
        )

    if not csv_rows:
        print("[ERROR] No model could be evaluated.")
        sys.exit(1)

    save_test_summaries(csv_rows, json_rows, prediction_frames, X_test)
    print_comparison_table(csv_rows)

    if missing_models:
        missing_text = ", ".join(missing_models)
        print(
            f"\n[WARN] Skipped missing models: {missing_text}. "
            "Run python train_all_models.py if you need all seven models."
        )

    print("\nDone. Test results were saved under results/.")


if __name__ == "__main__":
    main()
