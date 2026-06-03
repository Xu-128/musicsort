"""
Shared evaluation utilities for voice classification models.
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

LABEL_NAMES = {0: "un-voices", 1: "voices"}


def evaluate_classifier(model, X_test, y_test):
    """Evaluate a trained classifier and return all metrics.

    Args:
        model: Trained sklearn Pipeline with predict and predict_proba.
        X_test: Feature matrix.
        y_test: True labels.

    Returns:
        dict with accuracy, precision, recall, f1, roc_auc,
        classification_report, confusion_matrix, y_pred, y_proba,
        predict_time_sec.
    """
    start = time.time()
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)
    predict_time = time.time() - start

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    # ROC-AUC: requires at least one sample from each class and predict_proba
    try:
        # y_proba[:, 1] is the voice-class probability
        auc = roc_auc_score(y_test, y_proba[:, 1])
    except ValueError:
        auc = None

    report = classification_report(
        y_test, y_pred,
        target_names=[LABEL_NAMES[0], LABEL_NAMES[1]],
        zero_division=0,
    )
    cm = confusion_matrix(y_test, y_pred)

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "roc_auc": auc,
        "classification_report": report,
        "confusion_matrix": cm,
        "y_pred": y_pred,
        "y_proba": y_proba,
        "predict_time_sec": predict_time,
    }


def print_evaluation_results(metrics, display_name):
    """Print formatted evaluation results for a single model.

    Args:
        metrics: dict returned by evaluate_classifier.
        display_name: Human-readable model name.
    """
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"F1-score: {metrics['f1']:.4f}")
    if metrics["roc_auc"] is not None:
        print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
    else:
        print("ROC-AUC: N/A (only one class present in test set)")

    print("\nClassification Report:")
    print(metrics["classification_report"])

    print("Confusion Matrix:")
    cm = metrics["confusion_matrix"]
    print("               Predicted")
    print("               un-voice  voice")
    print(f"True un-voice  {cm[0, 0]:>8}  {cm[0, 1]:>5}")
    print(f"True voice     {cm[1, 0]:>8}  {cm[1, 1]:>5}")


def save_predictions_csv(y_test, y_pred, y_proba, file_paths, csv_path):
    """Save per-file predictions to CSV.

    Args:
        y_test: True labels.
        y_pred: Predicted labels.
        y_proba: Probability matrix [n_samples, 2].
        file_paths: List of file path strings.
        csv_path: Output CSV path.
    """
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame({
        "file_path": file_paths,
        "true_label": y_test,
        "true_label_name": [LABEL_NAMES[l] for l in y_test],
        "predicted_label": y_pred,
        "predicted_label_name": [LABEL_NAMES[l] for l in y_pred],
        "probability_un_voice": y_proba[:, 0],
        "probability_voice": y_proba[:, 1],
        "correct": (y_test == y_pred),
    })
    df.to_csv(csv_path, index=False)
    print(f"Saved {len(df)} predictions to {csv_path}")
