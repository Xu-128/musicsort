"""
Evaluate trained voice classification models without retraining.

Usage:
    python evaluate_model.py                        # default: SVM
    python evaluate_model.py --model svm
    python evaluate_model.py --model bp
    python evaluate_model.py --model bayes
    python evaluate_model.py --model all

Requires trained model files at models/voice_{name}_pipeline.joblib.
"""

import argparse
import json
import sys
import warnings
from pathlib import Path

import pandas as pd
from joblib import load

from audio_features import load_dataset
from evaluation_utils import (
    evaluate_classifier,
    print_evaluation_results,
    save_predictions_csv,
)
from model_factory import MODEL_DISPLAY_NAMES, get_available_models

warnings.filterwarnings("ignore")

PROJECT_DIR = Path(__file__).resolve().parent
TEST_DIR = PROJECT_DIR / "testing"
MODEL_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"


def get_model_path(model_name: str) -> Path:
    """Return the model file path for a given model name."""
    return MODEL_DIR / f"voice_{model_name}_pipeline.joblib"


def evaluate_one_model(model_name: str, X_test, y_test, test_paths):
    """Evaluate a single model and save predictions."""
    display_name = MODEL_DISPLAY_NAMES[model_name]
    model_path = get_model_path(model_name)

    if not model_path.exists():
        print(
            f"[ERROR] Model file not found: {model_path}\n"
            f"Please run: python train_compare_classifiers.py"
        )
        return None

    print("=" * 60)
    print(f"Evaluating: {display_name}")
    print(f"Model: {model_path}")
    print("=" * 60)

    pipeline = load(model_path)
    metrics = evaluate_classifier(pipeline, X_test, y_test)
    print_evaluation_results(metrics, display_name)

    # Save predictions
    csv_path = RESULTS_DIR / f"test_predictions_{model_name}.csv"
    save_predictions_csv(
        y_test, metrics["y_pred"], metrics["y_proba"], test_paths, csv_path
    )

    result = {
        "model": model_name,
        "display_name": display_name,
        "accuracy": float(metrics["accuracy"]),
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "f1": float(metrics["f1"]),
        "roc_auc": float(metrics["roc_auc"]) if metrics["roc_auc"] is not None else None,
        "predict_time_sec": round(metrics["predict_time_sec"], 4),
    }
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate voice classification models."
    )
    parser.add_argument(
        "--model",
        choices=["svm", "bp", "bayes", "all"],
        default="svm",
        help="Model to evaluate (default: svm). Use 'all' to compare all models.",
    )
    args = parser.parse_args()

    # Load testing data once
    print("Loading testing data ...")
    X_test, y_test, test_paths = load_dataset(str(TEST_DIR))
    print(f"Testing samples:  {X_test.shape[0]}")
    print(f"Feature dimension: {X_test.shape[1]}\n")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.model == "all":
        all_results = []
        for model_name in get_available_models():
            result = evaluate_one_model(model_name, X_test, y_test, test_paths)
            if result:
                all_results.append(result)
            print()

        if all_results:
            print("=" * 60)
            print("Model Comparison Summary")
            print("=" * 60)
            header = (
                f"{'model':<8} {'accuracy':>8} {'precision':>10} "
                f"{'recall':>8} {'f1':>8} {'roc_auc':>8}"
            )
            print(header)
            print("-" * len(header))
            for r in all_results:
                auc_str = f"{r['roc_auc']:.4f}" if r["roc_auc"] is not None else "N/A"
                print(
                    f"{r['display_name']:<8} "
                    f"{r['accuracy']:>8.4f} "
                    f"{r['precision']:>10.4f} "
                    f"{r['recall']:>8.4f} "
                    f"{r['f1']:>8.4f} "
                    f"{auc_str:>8}"
                )
    else:
        evaluate_one_model(args.model, X_test, y_test, test_paths)

    print("\nDone.")


if __name__ == "__main__":
    main()
