#!/usr/bin/env python3
"""Train all voice-classification models.

Usage:
    python train_all_models.py

Reads:
    training/voices/*.mp3
    training/un-voices/*.mp3

Writes:
    models/*.joblib
    models/model_info_*.json
    results/train_model_comparison.csv
    results/train_model_comparison.json

This script does not read or write reports/.
"""

from __future__ import annotations

import json
import time
import warnings
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.exceptions import ConvergenceWarning

from audio_features import load_dataset
from bayes_analysis_utils import (
    build_baseline_and_improved_models,
    fit_or_tune_model,
    pca_component_candidates,
    pca_metadata,
)
from model_factory import create_model


PROJECT_DIR = Path(__file__).resolve().parent
TRAIN_DIR = PROJECT_DIR / "training"
MODEL_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"

LABEL_NAMES = {0: "un-voices", 1: "voices"}

BASELINE_MODELS = ["svm", "bp", "bayes"]
IMPROVED_MODELS = ["gaussian_nb", "lda", "qda", "logreg"]
MODEL_ORDER = BASELINE_MODELS + IMPROVED_MODELS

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


def label_counts(y_train: np.ndarray) -> dict[str, int]:
    counts = Counter(int(v) for v in y_train)
    return {LABEL_NAMES.get(k, str(k)): int(v) for k, v in sorted(counts.items())}


def fit_baseline_model(model_key: str, X_train: np.ndarray, y_train: np.ndarray):
    pipeline = create_model(model_key)
    start = time.time()
    convergence_warnings = []

    if model_key == "bp":
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pipeline.fit(X_train, y_train)
            convergence_warnings = [
                w for w in caught
                if issubclass(w.category, ConvergenceWarning)
            ]
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipeline.fit(X_train, y_train)

    train_time = time.time() - start
    return pipeline, train_time, convergence_warnings


def save_model_and_metadata(
    *,
    model_key: str,
    model,
    source: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    train_time_sec: float,
    best_cv_f1: float | None = None,
    best_params: dict[str, Any] | None = None,
    pca_candidates: list[int] | None = None,
) -> dict[str, Any]:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_DIR / MODEL_FILE_NAMES[model_key]
    dump(model, model_path)
    model_size_kb = model_path.stat().st_size / 1024

    pca_n, pca_var = pca_metadata(model)
    created_at = datetime.now(timezone.utc).isoformat()
    counts = label_counts(y_train)

    info = {
        "model": model_key,
        "display_name": DISPLAY_NAMES[model_key],
        "source": source,
        "model_path": str(model_path.relative_to(PROJECT_DIR)),
        "train_dir": str(TRAIN_DIR.relative_to(PROJECT_DIR)),
        "train_samples": int(X_train.shape[0]),
        "feature_dim": int(X_train.shape[1]),
        "class_counts": counts,
        "labels": LABEL_NAMES,
        "pipeline_steps": list(getattr(model, "named_steps", {}).keys()),
        "pca_n_components": pca_n,
        "pca_explained_variance_sum": pca_var,
        "pca_candidates": pca_candidates,
        "best_cv_f1": best_cv_f1,
        "best_params": best_params or {},
        "train_time_sec": round(float(train_time_sec), 3),
        "model_size_kb": round(float(model_size_kb), 1),
        "created_at": created_at,
    }

    info_path = MODEL_DIR / INFO_FILE_NAMES[model_key]
    write_json(info_path, info)

    csv_row = {
        "model": model_key,
        "display_name": DISPLAY_NAMES[model_key],
        "source": source,
        "train_samples": int(X_train.shape[0]),
        "n_un_voices": counts.get("un-voices", 0),
        "n_voices": counts.get("voices", 0),
        "feature_dim": int(X_train.shape[1]),
        "pca_n_components": pca_n,
        "pca_explained_variance_sum": pca_var,
        "best_cv_f1": best_cv_f1,
        "best_params": json.dumps(to_jsonable(best_params or {}), ensure_ascii=False),
        "train_time_sec": round(float(train_time_sec), 3),
        "model_size_kb": round(float(model_size_kb), 1),
        "model_path": str(model_path.relative_to(PROJECT_DIR)),
        "info_path": str(info_path.relative_to(PROJECT_DIR)),
        "created_at": created_at,
    }
    print(
        f"[INFO] Saved {DISPLAY_NAMES[model_key]} -> "
        f"{model_path.relative_to(PROJECT_DIR)} ({model_size_kb:.1f} KB)"
    )
    return csv_row


def save_training_summary(rows: list[dict[str, Any]], X_train: np.ndarray) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)

    csv_path = RESULTS_DIR / "train_model_comparison.csv"
    json_path = RESULTS_DIR / "train_model_comparison.json"
    df.to_csv(csv_path, index=False)

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "train_dir": str(TRAIN_DIR.relative_to(PROJECT_DIR)),
        "train_samples": int(X_train.shape[0]),
        "feature_dim": int(X_train.shape[1]),
        "models": rows,
    }
    write_json(json_path, payload)

    print(f"[INFO] Saved training summary: {csv_path.relative_to(PROJECT_DIR)}")
    print(f"[INFO] Saved training summary: {json_path.relative_to(PROJECT_DIR)}")


def print_training_table(rows: list[dict[str, Any]]) -> None:
    print("\n" + "=" * 86)
    print("Training Summary")
    print("=" * 86)
    header = (
        f"{'model':<22} {'pca_n':>7} {'cv_f1':>8} "
        f"{'train_sec':>10} {'size_kb':>10}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        cv_f1 = row["best_cv_f1"]
        cv_text = f"{cv_f1:.4f}" if cv_f1 is not None else "N/A"
        print(
            f"{row['display_name']:<22} "
            f"{str(row['pca_n_components']):>7} "
            f"{cv_text:>8} "
            f"{row['train_time_sec']:>10.3f} "
            f"{row['model_size_kb']:>10.1f}"
        )


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Loading training data")
    print("=" * 60)
    X_train, y_train, _train_paths = load_dataset(str(TRAIN_DIR))
    counts = label_counts(y_train)
    print(f"Training samples: {X_train.shape[0]}")
    print(f"Feature dimension: {X_train.shape[1]}")
    print(f"Class counts: {counts}")

    summary_rows: list[dict[str, Any]] = []

    for model_key in BASELINE_MODELS:
        print("\n" + "=" * 60)
        print(f"Training baseline model: {DISPLAY_NAMES[model_key]}")
        print("=" * 60)
        model, train_time, caught_warnings = fit_baseline_model(
            model_key,
            X_train,
            y_train,
        )
        if caught_warnings:
            print(
                "[WARN] BP did not fully converge within max_iter; "
                "the fitted model was still saved."
            )
        row = save_model_and_metadata(
            model_key=model_key,
            model=model,
            source="baseline",
            X_train=X_train,
            y_train=y_train,
            train_time_sec=train_time,
        )
        summary_rows.append(row)

    print("\n" + "=" * 60)
    print("Preparing CV grids for improved models")
    print("=" * 60)
    pca_candidates = pca_component_candidates(X_train, y_train)
    print(f"PCA component candidates: {pca_candidates}")
    improved_specs = build_baseline_and_improved_models(pca_candidates)

    for model_key in IMPROVED_MODELS:
        print("\n" + "=" * 60)
        print(f"Training improved model: {DISPLAY_NAMES[model_key]}")
        print("=" * 60)
        estimator, param_grid = improved_specs[model_key]
        fitted, best_params, train_time, best_cv_f1 = fit_or_tune_model(
            model_key,
            estimator,
            param_grid,
            X_train,
            y_train,
        )
        row = save_model_and_metadata(
            model_key=model_key,
            model=fitted,
            source="bayes_topic",
            X_train=X_train,
            y_train=y_train,
            train_time_sec=train_time,
            best_cv_f1=best_cv_f1,
            best_params=best_params,
            pca_candidates=pca_candidates,
        )
        summary_rows.append(row)

    save_training_summary(summary_rows, X_train)
    print_training_table(summary_rows)

    print("\nDone. All models were trained and saved.")


if __name__ == "__main__":
    main()
