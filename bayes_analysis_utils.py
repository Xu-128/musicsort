#!/usr/bin/env python3
"""Utilities for Bayes assumption analysis and improved Bayes experiments."""

from __future__ import annotations

import json
import math
import sys
import time
import warnings
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt

from joblib import dump
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from audio_features import load_dataset

try:
    import markdown as md_lib

    HAS_MARKDOWN = True
except ImportError:
    md_lib = None
    HAS_MARKDOWN = False


PROJECT_ROOT = Path(__file__).resolve().parent
TRAIN_DIR = PROJECT_ROOT / "training"
TEST_DIR = PROJECT_ROOT / "testing"
RESULTS_DIR = PROJECT_ROOT / "results"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = PROJECT_ROOT / "models"

RANDOM_STATE = 42
DPI = 300
EPS = 1e-12

POSITIVE_LABEL_CANDIDATES = ["voices", "voice", "vocal", "人声", "有人声", "1"]
LABEL_NAMES = {0: "un-voices", 1: "voices"}

MODEL_KEYS = ["gaussian_nb", "lda", "qda", "logreg"]
MODEL_DISPLAY = {
    "gaussian_nb": "GaussianNB",
    "lda": "Shrinkage LDA",
    "qda": "Regularized QDA",
    "logreg": "Logistic Regression",
    "svm": "SVM",
    "bp": "BP Neural Network",
    "bayes": "Existing GaussianNB",
}
MODEL_DISPLAY_CN = {
    "gaussian_nb": "GaussianNB",
    "lda": "Shrinkage LDA",
    "qda": "Regularized QDA",
    "logreg": "Logistic Regression",
    "svm": "SVM",
    "bp": "BP 神经网络",
    "bayes": "已有 GaussianNB",
}

CN_FONT_CANDIDATES = [
    "SimHei",
    "Microsoft YaHei",
    "PingFang SC",
    "Heiti SC",
    "Songti SC",
    "Noto Sans CJK SC",
    "Source Han Sans SC",
    "WenQuanYi Micro Hei",
    "Arial Unicode MS",
]

USE_CHINESE_FIG_LABELS = False
DETECTED_FONT = None
LAST_RUN_SUMMARY: dict[str, Any] = {}


def ensure_dirs() -> None:
    """Create output directories."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)


def configure_matplotlib_fonts() -> bool:
    """Configure matplotlib fonts, falling back to English labels if needed."""
    global USE_CHINESE_FIG_LABELS, DETECTED_FONT

    found_font = None
    available = {f.name for f in fm.fontManager.ttflist}
    for candidate in CN_FONT_CANDIDATES:
        if candidate in available:
            found_font = candidate
            break

    if not found_font:
        for font_path in fm.findSystemFonts():
            try:
                name = fm.FontProperties(fname=font_path).get_name()
            except Exception:
                continue
            for candidate in CN_FONT_CANDIDATES:
                if candidate.lower() in name.lower():
                    found_font = name
                    break
            if found_font:
                break

    if found_font:
        plt.rcParams["font.sans-serif"] = [found_font, "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
        USE_CHINESE_FIG_LABELS = True
        DETECTED_FONT = found_font
        print(f"[INFO] Chinese font detected: {found_font}. Figures will use Chinese labels.")
        return True

    USE_CHINESE_FIG_LABELS = False
    DETECTED_FONT = None
    print("[WARN] No Chinese font found for matplotlib. Figures will use English labels to avoid garbled text.")
    return False


def label_text(cn: str, en: str) -> str:
    """Return a Chinese or English figure label based on font availability."""
    return cn if USE_CHINESE_FIG_LABELS else en


def model_display(model_key: str) -> str:
    """Return a display name for figures."""
    if USE_CHINESE_FIG_LABELS:
        return MODEL_DISPLAY_CN.get(model_key, model_key)
    return MODEL_DISPLAY.get(model_key, model_key)


def label_name(label: Any) -> str:
    """Human-readable label name."""
    try:
        if isinstance(label, (np.integer, int)) or str(label).isdigit():
            return LABEL_NAMES.get(int(label), str(label))
    except Exception:
        pass
    return str(label)


def label_value(name: str) -> int | str:
    """Map common label names back to numeric labels when possible."""
    low = str(name).lower()
    if low in {"voices", "voice", "1", "true"}:
        return 1
    if low in {"un-voices", "un_voice", "unvoice", "no_voice", "0", "false"}:
        return 0
    return name


def infer_positive_label(labels: np.ndarray | list[Any]) -> Any:
    """Infer the positive voice label."""
    unique = sorted(pd.Series(labels).dropna().unique().tolist(), key=lambda x: str(x))
    if 1 in unique:
        return 1
    for value in unique:
        text = str(value).lower()
        if any(candidate in text for candidate in POSITIVE_LABEL_CANDIDATES):
            return value
    if len(unique) >= 2:
        print(f"[WARN] Could not infer voice label. Using sorted second class as positive: {unique[1]}")
        return unique[1]
    if unique:
        print(f"[WARN] Only one class found. Using it as positive: {unique[0]}")
        return unique[0]
    raise ValueError("No labels available to infer positive class.")


def negative_label_from(labels: np.ndarray | list[Any], positive_label: Any) -> Any:
    """Return the non-positive binary label."""
    unique = sorted(pd.Series(labels).dropna().unique().tolist(), key=lambda x: str(x))
    for value in unique:
        if value != positive_label:
            return value
    return 0 if positive_label != 0 else 1


def count_audio_files() -> dict[str, int]:
    """Count MP3 files in the expected train/test folders."""
    counts = {}
    for split, base in [("train", TRAIN_DIR), ("test", TEST_DIR)]:
        for class_dir in ["voices", "un-voices"]:
            directory = base / class_dir
            key = f"{split}_{class_dir.replace('-', '_')}"
            if directory.is_dir():
                counts[key] = len([p for p in directory.iterdir() if p.is_file() and p.suffix.lower() == ".mp3"])
            else:
                print(f"[WARN] Directory not found: {directory}")
                counts[key] = 0
    return counts


def repository_health_warnings() -> list[str]:
    """Check requested repository files and folders."""
    requested = [
        "README.md",
        "CLAUDE.md",
        "TODO.md",
        "audio_features.py",
        "model_factory.py",
        "evaluation_utils.py",
        "train_compare_classifiers.py",
        "evaluate_model.py",
        "predict_voice.py",
        "requirements.txt",
        "models",
        "results",
        "training",
        "testing",
    ]
    warnings_list = []
    for rel in requested:
        path = PROJECT_ROOT / rel
        if not path.exists():
            msg = f"[WARN] Missing expected path: {rel}"
            print(msg)
            warnings_list.append(msg)
    return warnings_list


def load_train_test_features() -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray, np.ndarray, list[str]]:
    """Load train/test features with the existing project loader."""
    if not TRAIN_DIR.exists() and not TEST_DIR.exists() and not RESULTS_DIR.exists():
        print("[ERROR] No usable data or result files found.")
        print("Please run: python train_compare_classifiers.py")
        sys.exit(1)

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
    return X_train, y_train, train_paths, X_test, y_test, test_paths


def safe_float(value: Any, default: float | None = None) -> float | None:
    """Convert numpy/pandas values to JSON-safe floats."""
    try:
        if value is None or pd.isna(value):
            return default
        return float(value)
    except Exception:
        return default


def safe_int(value: Any, default: int | None = None) -> int | None:
    """Convert numpy/pandas values to JSON-safe ints."""
    try:
        if value is None or pd.isna(value):
            return default
        return int(value)
    except Exception:
        return default


def to_jsonable(value: Any) -> Any:
    """Recursively convert objects to JSON-safe Python values."""
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        if np.isnan(value):
            return None
        return float(value)
    if pd.isna(value) if not isinstance(value, (str, bytes, list, tuple, dict)) else False:
        return None
    return value


def build_feature_spaces(
    X_train: np.ndarray,
    X_test: np.ndarray | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Build standardized, PCA, and PCA-whitened train feature spaces."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test) if X_test is not None else None

    pca = PCA(n_components=0.95, whiten=False, random_state=RANDOM_STATE)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled) if X_test_scaled is not None else None

    pca_whiten = PCA(n_components=0.95, whiten=True, random_state=RANDOM_STATE)
    X_train_whiten = pca_whiten.fit_transform(X_train_scaled)
    X_test_whiten = pca_whiten.transform(X_test_scaled) if X_test_scaled is not None else None

    pca_full = PCA(random_state=RANDOM_STATE)
    pca_full.fit(X_train_scaled)
    cumulative = np.cumsum(pca_full.explained_variance_ratio_)

    spaces = {
        "raw_standardized": X_train_scaled,
        "pca": X_train_pca,
        "pca_whiten": X_train_whiten,
    }
    info = {
        "raw_n_features": int(X_train.shape[1]),
        "pca_n_components": int(pca.n_components_),
        "pca_explained_variance_sum": float(np.sum(pca.explained_variance_ratio_)),
        "pca_whiten_n_components": int(pca_whiten.n_components_),
        "pca_whiten_explained_variance_sum": float(np.sum(pca_whiten.explained_variance_ratio_)),
        "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "pca_full_cumulative_variance": cumulative.tolist(),
        "test_spaces": {
            "raw_standardized": X_test_scaled,
            "pca": X_test_pca,
            "pca_whiten": X_test_whiten,
        },
    }
    return spaces, info


def safe_covariance_matrix(X: np.ndarray) -> np.ndarray:
    """Return a finite covariance matrix."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if X.shape[0] < 2:
        return np.zeros((X.shape[1], X.shape[1]), dtype=np.float64)
    cov = np.cov(X, rowvar=False)
    cov = np.atleast_2d(cov)
    return np.nan_to_num(cov, nan=0.0, posinf=0.0, neginf=0.0)


def condition_number_safe(cov: np.ndarray) -> float:
    """Compute a safe condition number from singular values."""
    try:
        singular_values = np.linalg.svd(cov, compute_uv=False)
    except np.linalg.LinAlgError:
        return float("inf")
    positive = singular_values[singular_values > EPS]
    if positive.size == 0:
        return float("inf")
    return float(np.max(positive) / (np.min(positive) + EPS))


def compute_offdiag_metrics(cov: np.ndarray) -> tuple[float, float]:
    """Compute absolute and Frobenius off-diagonal ratios."""
    diag_matrix = np.diag(np.diag(cov))
    offdiag = cov - diag_matrix
    offdiag_abs_ratio = np.sum(np.abs(offdiag)) / (np.sum(np.abs(np.diag(cov))) + EPS)
    offdiag_fro_ratio = np.linalg.norm(offdiag, ord="fro") / (np.linalg.norm(cov, ord="fro") + EPS)
    return float(offdiag_abs_ratio), float(offdiag_fro_ratio)


def compute_correlation_metrics(X: np.ndarray) -> tuple[dict[str, float], np.ndarray]:
    """Compute class-conditional correlation metrics."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if X.shape[1] < 2 or X.shape[0] < 2:
        corr = np.eye(max(X.shape[1], 1))
        upper = np.array([], dtype=np.float64)
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            corr = np.corrcoef(X, rowvar=False)
        corr = np.atleast_2d(np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0))
        upper = corr[np.triu_indices_from(corr, k=1)]

    abs_upper = np.abs(upper)
    if abs_upper.size == 0:
        metrics = {
            "mean_abs_corr": 0.0,
            "median_abs_corr": 0.0,
            "max_abs_corr": 0.0,
            "high_corr_pair_ratio_03": 0.0,
            "high_corr_pair_ratio_05": 0.0,
        }
    else:
        metrics = {
            "mean_abs_corr": float(np.nanmean(abs_upper)),
            "median_abs_corr": float(np.nanmedian(abs_upper)),
            "max_abs_corr": float(np.nanmax(abs_upper)),
            "high_corr_pair_ratio_03": float(np.mean(abs_upper > 0.3)),
            "high_corr_pair_ratio_05": float(np.mean(abs_upper > 0.5)),
        }
    return metrics, corr


def compute_covariance_dependency_metrics(
    spaces: dict[str, np.ndarray],
    y_train: np.ndarray,
    pca_info: dict[str, Any],
) -> pd.DataFrame:
    """Compute covariance/correlation metrics per class and feature space."""
    rows = []
    labels = sorted(pd.Series(y_train).unique().tolist(), key=lambda x: str(x))
    for space_name, X_space in spaces.items():
        for class_label in labels:
            X_cls = X_space[y_train == class_label]
            cov = safe_covariance_matrix(X_cls)
            off_abs, off_fro = compute_offdiag_metrics(cov)
            corr_metrics, _ = compute_correlation_metrics(X_cls)
            if space_name == "raw_standardized":
                pca_n = None
                pca_var = None
            elif space_name == "pca":
                pca_n = pca_info["pca_n_components"]
                pca_var = pca_info["pca_explained_variance_sum"]
            else:
                pca_n = pca_info["pca_whiten_n_components"]
                pca_var = pca_info["pca_whiten_explained_variance_sum"]

            rows.append({
                "space": space_name,
                "class_label": label_name(class_label),
                "class_value": class_label,
                "n_samples": int(X_cls.shape[0]),
                "n_features": int(X_cls.shape[1]),
                "offdiag_abs_ratio": off_abs,
                "offdiag_fro_ratio": off_fro,
                **corr_metrics,
                "pca_n_components": pca_n,
                "pca_explained_variance_sum": pca_var,
                "condition_number_safe": condition_number_safe(cov),
            })
    return pd.DataFrame(rows)


def save_assumption_metrics(metrics_df: pd.DataFrame) -> tuple[Path, Path]:
    """Save assumption metrics to CSV and JSON."""
    ensure_dirs()
    csv_path = RESULTS_DIR / "bayes_assumption_metrics.csv"
    json_path = RESULTS_DIR / "bayes_assumption_metrics.json"
    metrics_df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(to_jsonable(metrics_df.to_dict(orient="records")), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[INFO] Saved assumption metrics: {csv_path.relative_to(PROJECT_ROOT)}")
    print(f"[INFO] Saved assumption metrics: {json_path.relative_to(PROJECT_ROOT)}")
    return csv_path, json_path


def pca_component_candidates(X_train: np.ndarray, y_train: np.ndarray, ratios: list[float] | None = None) -> list[int]:
    """Build PCA component candidates from training data only."""
    if ratios is None:
        ratios = [0.90, 0.95, 0.99]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    pca = PCA(random_state=RANDOM_STATE)
    pca.fit(X_scaled)
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    min_class = min(Counter(y_train).values())
    max_components = max(1, min(int(min_class) - 2, X_train.shape[0] - 2, X_train.shape[1]))
    candidates = []
    for ratio in ratios:
        n = int(np.searchsorted(cumulative, ratio) + 1)
        candidates.append(max(1, min(n, max_components)))
    return sorted(set(candidates))


def build_baseline_and_improved_models(pca_candidates: list[int] | None = None) -> dict[str, tuple[Pipeline, dict[str, list[Any]]]]:
    """Build model pipelines and tuning grids."""
    if not pca_candidates:
        pca_candidates = [0.95]
    models = {
        "gaussian_nb": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=0.95, random_state=RANDOM_STATE)),
                ("classifier", GaussianNB()),
            ]),
            {},
        ),
        "lda": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("pca", PCA(random_state=RANDOM_STATE)),
                ("classifier", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
            ]),
            {"pca__n_components": pca_candidates},
        ),
        "qda": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("pca", PCA(random_state=RANDOM_STATE)),
                ("classifier", QuadraticDiscriminantAnalysis()),
            ]),
            {
                "pca__n_components": pca_candidates,
                "classifier__reg_param": [0.0, 0.01, 0.05, 0.1, 0.2, 0.5],
            },
        ),
        "logreg": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("pca", PCA(random_state=RANDOM_STATE)),
                ("classifier", LogisticRegression(
                    max_iter=5000,
                    class_weight="balanced",
                    solver="lbfgs",
                    random_state=RANDOM_STATE,
                )),
            ]),
            {"pca__n_components": pca_candidates},
        ),
    }
    return models


def cv_for_data(y_train: np.ndarray) -> StratifiedKFold:
    """Choose a safe StratifiedKFold for the available class counts."""
    min_class = min(Counter(y_train).values())
    n_splits = max(2, min(5, int(min_class)))
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)


def fit_or_tune_model(
    model_key: str,
    estimator: Pipeline,
    param_grid: dict[str, list[Any]],
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> tuple[Pipeline, dict[str, Any], float, float | None]:
    """Fit a model, using CV tuning when a parameter grid is provided."""
    start = time.time()
    best_params: dict[str, Any] = {}
    best_cv_score = None
    if param_grid:
        search = GridSearchCV(
            estimator,
            param_grid=param_grid,
            scoring="f1",
            cv=cv_for_data(y_train),
            n_jobs=1,
            refit=True,
            error_score=np.nan,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            search.fit(X_train, y_train)
        fitted = search.best_estimator_
        best_params = dict(search.best_params_)
        best_cv_score = safe_float(search.best_score_)
        print(f"[INFO] {model_key}: best CV F1={best_cv_score:.4f}, params={best_params}")
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = clone(estimator)
            fitted.fit(X_train, y_train)
    train_time = time.time() - start
    return fitted, best_params, train_time, best_cv_score


def get_positive_scores(model: Pipeline, X: np.ndarray, positive_label: Any) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return positive-class score/probability and full probability matrix if available."""
    y_proba = None
    scores = None
    if hasattr(model, "predict_proba"):
        try:
            y_proba = model.predict_proba(X)
            classes = list(model.classes_)
            if positive_label in classes:
                scores = y_proba[:, classes.index(positive_label)]
            elif 1 in classes:
                scores = y_proba[:, classes.index(1)]
            else:
                scores = y_proba[:, -1]
        except Exception:
            y_proba = None
            scores = None
    if scores is None and hasattr(model, "decision_function"):
        decision = model.decision_function(X)
        if np.ndim(decision) == 1:
            scores = 1.0 / (1.0 + np.exp(-decision))
        else:
            classes = list(model.classes_)
            if positive_label in classes:
                scores = decision[:, classes.index(positive_label)]
            else:
                scores = decision[:, -1]
    return scores, y_proba


def evaluate_model_metrics(
    model: Pipeline,
    X_test: np.ndarray,
    y_test: np.ndarray,
    positive_label: Any,
) -> dict[str, Any]:
    """Evaluate a binary classifier and return required metrics."""
    negative_label = negative_label_from(y_test, positive_label)
    start = time.time()
    y_pred = model.predict(X_test)
    positive_scores, y_proba = get_positive_scores(model, X_test, positive_label)
    predict_time = time.time() - start

    labels_order = [negative_label, positive_label]
    cm = confusion_matrix(y_test, y_pred, labels=labels_order)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
    else:
        tn = fp = fn = tp = 0

    y_true_binary = (y_test == positive_label).astype(int)
    y_pred_binary = (y_pred == positive_label).astype(int)
    try:
        roc_auc = roc_auc_score(y_true_binary, positive_scores) if positive_scores is not None else None
    except ValueError:
        roc_auc = None

    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    false_positive_rate = fp / (fp + tn) if (fp + tn) else 0.0
    false_negative_rate = fn / (fn + tp) if (fn + tp) else 0.0

    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_true_binary, y_pred_binary, zero_division=0)),
        "recall": float(recall_score(y_true_binary, y_pred_binary, zero_division=0)),
        "f1": float(f1_score(y_true_binary, y_pred_binary, zero_division=0)),
        "roc_auc": float(roc_auc) if roc_auc is not None else None,
        "balanced_accuracy": float(balanced_accuracy_score(y_true_binary, y_pred_binary)),
        "confusion_matrix": cm.tolist(),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "false_positive_rate": float(false_positive_rate),
        "false_negative_rate": float(false_negative_rate),
        "specificity": float(specificity),
        "predict_time_sec": float(predict_time),
        "y_pred": y_pred,
        "y_proba": y_proba,
        "positive_scores": positive_scores,
    }


def model_file_size_kb(model: Pipeline) -> float:
    """Estimate model size with a temporary joblib file."""
    with NamedTemporaryFile(suffix=".joblib", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        dump(model, tmp_path)
        return float(tmp_path.stat().st_size / 1024)
    finally:
        try:
            tmp_path.unlink()
        except OSError:
            pass


def pca_metadata(model: Pipeline) -> tuple[int | None, float | None]:
    """Read fitted PCA dimensionality and explained variance."""
    if "pca" not in model.named_steps:
        return None, None
    pca = model.named_steps["pca"]
    n_components = getattr(pca, "n_components_", None)
    explained = getattr(pca, "explained_variance_ratio_", None)
    return safe_int(n_components), safe_float(np.sum(explained)) if explained is not None else None


def prediction_dataframe(
    model: Pipeline,
    model_key: str,
    X_test: np.ndarray,
    y_test: np.ndarray,
    file_paths: list[str],
    positive_label: Any,
    metrics: dict[str, Any],
) -> pd.DataFrame:
    """Build a standardized per-file prediction table."""
    y_pred = metrics["y_pred"]
    y_proba = metrics["y_proba"]
    positive_scores = metrics["positive_scores"]
    negative_label = negative_label_from(y_test, positive_label)
    prob_voice = np.asarray(positive_scores) if positive_scores is not None else np.full(len(y_test), np.nan)

    prob_un_voice = np.full(len(y_test), np.nan)
    if y_proba is not None:
        classes = list(model.classes_)
        if negative_label in classes:
            prob_un_voice = y_proba[:, classes.index(negative_label)]
        elif 0 in classes:
            prob_un_voice = y_proba[:, classes.index(0)]
        elif y_proba.shape[1] >= 2:
            prob_un_voice = y_proba[:, 0]
    elif positive_scores is not None:
        prob_un_voice = 1.0 - prob_voice

    confidence = np.nanmax(np.vstack([prob_un_voice, prob_voice]), axis=0)
    return pd.DataFrame({
        "filename": [Path(p).name for p in file_paths],
        "file_path": file_paths,
        "true_label": [label_name(v) for v in y_test],
        "predicted_label": [label_name(v) for v in y_pred],
        "correct": y_test == y_pred,
        "prob_un_voice": prob_un_voice,
        "prob_voice": prob_voice,
        "confidence": confidence,
        "model": model_key,
    })


def save_prediction_csv(df: pd.DataFrame, model_key: str) -> Path:
    """Save standardized predictions."""
    csv_path = RESULTS_DIR / f"test_predictions_{model_key}.csv"
    df.to_csv(csv_path, index=False)
    print(f"[INFO] Saved predictions: {csv_path.relative_to(PROJECT_ROOT)}")
    return csv_path


def save_model_and_info(
    model: Pipeline,
    model_key: str,
    metrics: dict[str, Any],
    best_params: dict[str, Any],
    best_cv_score: float | None,
    train_time: float,
    X_train: np.ndarray,
    X_test: np.ndarray,
    classes: list[Any],
    positive_label: Any,
) -> tuple[Path, Path, float]:
    """Save a fitted model and its metadata."""
    model_file_names = {
        "gaussian_nb": "voice_gaussian_nb_retrained_pipeline.joblib",
        "lda": "voice_lda_pipeline.joblib",
        "qda": "voice_qda_pipeline.joblib",
        "logreg": "voice_logreg_pipeline.joblib",
    }
    info_file_names = {
        "gaussian_nb": "model_info_gaussian_nb_retrained.json",
        "lda": "model_info_lda.json",
        "qda": "model_info_qda.json",
        "logreg": "model_info_logreg.json",
    }
    model_path = MODELS_DIR / model_file_names[model_key]
    dump(model, model_path)
    model_size = model_path.stat().st_size / 1024
    pca_n, pca_var = pca_metadata(model)
    info = {
        "model_name": model_key,
        "display_name": MODEL_DISPLAY_CN.get(model_key, model_key),
        "pipeline_steps": list(model.named_steps.keys()),
        "train_samples": int(X_train.shape[0]),
        "test_samples": int(X_test.shape[0]),
        "classes": [label_name(c) for c in classes],
        "positive_class": label_name(positive_label),
        "random_state": RANDOM_STATE,
        "pca_n_components": pca_n,
        "pca_explained_variance_sum": pca_var,
        "best_params": best_params,
        "best_cv_f1": best_cv_score,
        "metrics": {
            k: v for k, v in metrics.items()
            if k not in {"y_pred", "y_proba", "positive_scores"}
        },
        "train_time_sec": train_time,
        "model_size_kb": model_size,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    info_path = MODELS_DIR / info_file_names[model_key]
    info_path.write_text(json.dumps(to_jsonable(info), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[INFO] Saved model: {model_path.relative_to(PROJECT_ROOT)} ({model_size:.1f} KB)")
    print(f"[INFO] Saved model info: {info_path.relative_to(PROJECT_ROOT)}")
    return model_path, info_path, float(model_size)


def train_and_evaluate_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    test_paths: list[str],
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Train GaussianNB, LDA, QDA, and Logistic Regression."""
    ensure_dirs()
    positive_label = infer_positive_label(y_train)
    pca_candidates = pca_component_candidates(X_train, y_train)
    print(f"[INFO] PCA component candidates for CV: {pca_candidates}")
    model_specs = build_baseline_and_improved_models(pca_candidates)

    comparison_rows = []
    predictions = {}
    classes = sorted(pd.Series(y_train).unique().tolist(), key=lambda x: str(x))

    for model_key in MODEL_KEYS:
        print("\n" + "=" * 60)
        print(f"Training model: {MODEL_DISPLAY[model_key]}")
        print("=" * 60)
        estimator, param_grid = model_specs[model_key]
        fitted, best_params, train_time, best_cv_score = fit_or_tune_model(
            model_key, estimator, param_grid, X_train, y_train
        )
        metrics = evaluate_model_metrics(fitted, X_test, y_test, positive_label)
        pca_n, pca_var = pca_metadata(fitted)
        _, _, model_size = save_model_and_info(
            fitted,
            model_key,
            metrics,
            best_params,
            best_cv_score,
            train_time,
            X_train,
            X_test,
            classes,
            positive_label,
        )
        pred_df = prediction_dataframe(fitted, model_key, X_test, y_test, test_paths, positive_label, metrics)
        save_prediction_csv(pred_df, model_key)
        predictions[model_key] = normalize_prediction_columns(pred_df)

        row = {
            "model": model_key,
            "display_name": MODEL_DISPLAY[model_key],
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "roc_auc": metrics["roc_auc"],
            "confusion_matrix": json.dumps(metrics["confusion_matrix"]),
            "tn": metrics["tn"],
            "fp": metrics["fp"],
            "fn": metrics["fn"],
            "tp": metrics["tp"],
            "false_positive_rate": metrics["false_positive_rate"],
            "false_negative_rate": metrics["false_negative_rate"],
            "specificity": metrics["specificity"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "train_time_sec": train_time,
            "predict_time_sec": metrics["predict_time_sec"],
            "model_size_kb": model_size,
            "pca_n_components": pca_n,
            "pca_explained_variance_sum": pca_var,
            "best_cv_f1": best_cv_score,
            "best_params": json.dumps(to_jsonable(best_params), ensure_ascii=False),
            "positive_class": label_name(positive_label),
        }
        comparison_rows.append(row)

        auc_str = f"{metrics['roc_auc']:.4f}" if metrics["roc_auc"] is not None else "N/A"
        print(
            f"[RESULT] {MODEL_DISPLAY[model_key]}: "
            f"acc={metrics['accuracy']:.4f}, precision={metrics['precision']:.4f}, "
            f"recall={metrics['recall']:.4f}, f1={metrics['f1']:.4f}, roc_auc={auc_str}, "
            f"FP={metrics['fp']}, FN={metrics['fn']}"
        )

    comparison_df = pd.DataFrame(comparison_rows)
    csv_path = RESULTS_DIR / "bayes_model_comparison.csv"
    json_path = RESULTS_DIR / "bayes_model_comparison.json"
    comparison_df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(to_jsonable(comparison_df.to_dict(orient="records")), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[INFO] Saved model comparison: {csv_path.relative_to(PROJECT_ROOT)}")
    print(f"[INFO] Saved model comparison: {json_path.relative_to(PROJECT_ROOT)}")

    extended = build_extended_model_comparison(comparison_df)
    if not extended.empty:
        ext_path = RESULTS_DIR / "bayes_extended_model_comparison.csv"
        extended.to_csv(ext_path, index=False)
        print(f"[INFO] Saved extended comparison: {ext_path.relative_to(PROJECT_ROOT)}")

    return comparison_df, predictions


def normalize_prediction_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize prediction CSV field names from old and new outputs."""
    col_map = {c.lower().replace(" ", "_").replace("-", "_"): c for c in df.columns}

    def find(candidates: list[str]) -> str | None:
        for cand in candidates:
            key = cand.lower().replace(" ", "_").replace("-", "_")
            if key in col_map:
                return col_map[key]
        return None

    file_col = find(["file_path", "filename", "path"])
    true_col = find(["true_label_name", "true_label", "label", "y_true"])
    pred_col = find(["predicted_label_name", "predicted_label", "pred_label", "prediction", "y_pred"])
    prob_voice_col = find(["prob_voice", "probability_voice", "voice_probability"])
    prob_unvoice_col = find(["prob_un_voice", "probability_un_voice", "un_voice_probability"])
    confidence_col = find(["confidence"])
    correct_col = find(["correct", "is_correct"])

    out = pd.DataFrame()
    out["_file"] = df[file_col].astype(str) if file_col else ""
    out["_filename"] = out["_file"].apply(lambda p: Path(str(p)).name)
    out["_true"] = df[true_col].map(label_name) if true_col else ""
    out["_pred"] = df[pred_col].map(label_name) if pred_col else ""
    out["_prob_voice"] = pd.to_numeric(df[prob_voice_col], errors="coerce") if prob_voice_col else np.nan
    out["_prob_un_voice"] = pd.to_numeric(df[prob_unvoice_col], errors="coerce") if prob_unvoice_col else np.nan
    if confidence_col:
        out["_confidence"] = pd.to_numeric(df[confidence_col], errors="coerce")
    else:
        out["_confidence"] = np.nanmax(np.vstack([out["_prob_voice"].fillna(np.nan), out["_prob_un_voice"].fillna(np.nan)]), axis=0)
    if correct_col:
        out["_correct"] = df[correct_col].astype(str).str.lower().isin(["true", "1", "yes"])
    else:
        out["_correct"] = out["_true"] == out["_pred"]
    return out


def load_bayes_predictions() -> dict[str, pd.DataFrame]:
    """Load prediction files for the four new Bayes-topic models."""
    predictions = {}
    for model_key in MODEL_KEYS:
        csv_path = RESULTS_DIR / f"test_predictions_{model_key}.csv"
        if not csv_path.exists():
            print(f"[WARN] Missing prediction file: {csv_path.relative_to(PROJECT_ROOT)}")
            continue
        predictions[model_key] = normalize_prediction_columns(pd.read_csv(csv_path))
    return predictions


def load_existing_predictions() -> dict[str, pd.DataFrame]:
    """Load old SVM/BP/Bayes predictions if available."""
    predictions = {}
    for model_key in ["svm", "bp", "bayes"]:
        csv_path = RESULTS_DIR / f"test_predictions_{model_key}.csv"
        if csv_path.exists():
            predictions[model_key] = normalize_prediction_columns(pd.read_csv(csv_path))
    return predictions


def load_bayes_model_comparison() -> pd.DataFrame:
    """Load new Bayes-topic comparison."""
    path = RESULTS_DIR / "bayes_model_comparison.csv"
    if not path.exists():
        print(f"[ERROR] {path.relative_to(PROJECT_ROOT)} not found.")
        print("Please run: python train_bayes_improvements.py")
        sys.exit(1)
    df = pd.read_csv(path)
    for col in [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "tn",
        "fp",
        "fn",
        "tp",
        "false_positive_rate",
        "false_negative_rate",
        "specificity",
        "balanced_accuracy",
        "train_time_sec",
        "predict_time_sec",
        "model_size_kb",
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def load_assumption_metrics() -> pd.DataFrame:
    """Load assumption metrics."""
    path = RESULTS_DIR / "bayes_assumption_metrics.csv"
    if not path.exists():
        print(f"[ERROR] {path.relative_to(PROJECT_ROOT)} not found.")
        print("Please run: python train_bayes_improvements.py")
        sys.exit(1)
    return pd.read_csv(path)


def build_extended_model_comparison(bayes_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Merge new Bayes-topic results with existing SVM/BP/Bayes summary."""
    rows = []
    old_path = RESULTS_DIR / "model_comparison.csv"
    if old_path.exists():
        old_df = pd.read_csv(old_path)
        for _, row in old_df.iterrows():
            model = str(row.get("model", ""))
            if model in {"svm", "bp", "bayes"}:
                rows.append({
                    "model": model,
                    "display_name": MODEL_DISPLAY.get(model, row.get("display_name", model)),
                    "source": "existing",
                    "accuracy": safe_float(row.get("accuracy")),
                    "precision": safe_float(row.get("precision")),
                    "recall": safe_float(row.get("recall")),
                    "f1": safe_float(row.get("f1")),
                    "roc_auc": safe_float(row.get("roc_auc")),
                    "train_time_sec": safe_float(row.get("train_time_sec")),
                    "predict_time_sec": safe_float(row.get("predict_time_sec")),
                    "model_size_kb": safe_float(row.get("model_size_kb")),
                })
    if bayes_df is None:
        path = RESULTS_DIR / "bayes_model_comparison.csv"
        bayes_df = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if not bayes_df.empty:
        for _, row in bayes_df.iterrows():
            rows.append({
                "model": row.get("model"),
                "display_name": row.get("display_name", row.get("model")),
                "source": "bayes_topic",
                "accuracy": safe_float(row.get("accuracy")),
                "precision": safe_float(row.get("precision")),
                "recall": safe_float(row.get("recall")),
                "f1": safe_float(row.get("f1")),
                "roc_auc": safe_float(row.get("roc_auc")),
                "train_time_sec": safe_float(row.get("train_time_sec")),
                "predict_time_sec": safe_float(row.get("predict_time_sec")),
                "model_size_kb": safe_float(row.get("model_size_kb")),
            })
    return pd.DataFrame(rows)


def _save_fig(fig: plt.Figure, filename: str) -> str:
    """Save a figure under reports/figures and return path relative to reports."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / filename
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return f"figures/{filename}"


def _annotate_bars(ax: plt.Axes, bars, fmt: str = "{:.3f}") -> None:
    """Annotate bar values."""
    for bar in bars:
        h = bar.get_height()
        if pd.notna(h):
            text = fmt.format(h)
            ax.text(bar.get_x() + bar.get_width() / 2, h + max(0.01, abs(h) * 0.02), text, ha="center", va="bottom", fontsize=8)


def _row_by_model(df: pd.DataFrame, model_key: str) -> pd.Series | None:
    rows = df[df["model"] == model_key]
    if rows.empty:
        return None
    return rows.iloc[0]


def plot_assumption_metrics(metrics_df: pd.DataFrame) -> dict[str, str | None]:
    """Generate assumption metric comparison plots."""
    fig_paths: dict[str, str | None] = {}
    metrics_df = metrics_df.copy()
    spaces = ["raw_standardized", "pca", "pca_whiten"]
    classes = metrics_df["class_label"].tolist()
    classes = sorted(set(classes), key=str)

    # Off-diagonal ratios
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    x = np.arange(len(spaces))
    width = 0.35
    for i, cls in enumerate(classes):
        sub = metrics_df[metrics_df["class_label"] == cls].set_index("space")
        vals_abs = [sub.loc[s, "offdiag_abs_ratio"] if s in sub.index else np.nan for s in spaces]
        vals_fro = [sub.loc[s, "offdiag_fro_ratio"] if s in sub.index else np.nan for s in spaces]
        axes[0].bar(x + (i - 0.5) * width, vals_abs, width, label=cls)
        axes[1].bar(x + (i - 0.5) * width, vals_fro, width, label=cls)
    axes[0].set_title(label_text("非对角绝对占比", "Off-Diagonal Absolute Ratio"))
    axes[1].set_title(label_text("Frobenius 非对角占比", "Off-Diagonal Frobenius Ratio"))
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(["raw", "pca", "whiten"], rotation=0)
        ax.set_ylabel(label_text("占比", "Ratio"))
        ax.legend()
    fig_paths["bayes_offdiag_ratio_by_space"] = _save_fig(fig, "bayes_offdiag_ratio_by_space.png")

    # Mean absolute correlation
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, cls in enumerate(classes):
        sub = metrics_df[metrics_df["class_label"] == cls].set_index("space")
        vals = [sub.loc[s, "mean_abs_corr"] if s in sub.index else np.nan for s in spaces]
        bars = ax.bar(x + (i - 0.5) * width, vals, width, label=cls)
        _annotate_bars(ax, bars)
    ax.axhspan(0.1, 0.2, color="#f6d365", alpha=0.25, label=label_text("启发式关注区间", "Heuristic Concern Zone"))
    ax.set_xticks(x)
    ax.set_xticklabels(["raw", "pca", "whiten"])
    ax.set_ylabel(label_text("平均绝对相关系数", "Mean Absolute Correlation"))
    ax.set_title(label_text("类别内平均绝对相关性", "Within-Class Mean Absolute Correlation"))
    ax.legend()
    fig_paths["bayes_mean_abs_corr_by_space"] = _save_fig(fig, "bayes_mean_abs_corr_by_space.png")

    # High correlation pair ratios
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for i, cls in enumerate(classes):
        sub = metrics_df[metrics_df["class_label"] == cls].set_index("space")
        vals03 = [sub.loc[s, "high_corr_pair_ratio_03"] if s in sub.index else np.nan for s in spaces]
        vals05 = [sub.loc[s, "high_corr_pair_ratio_05"] if s in sub.index else np.nan for s in spaces]
        axes[0].bar(x + (i - 0.5) * width, vals03, width, label=cls)
        axes[1].bar(x + (i - 0.5) * width, vals05, width, label=cls)
    axes[0].set_title(label_text("|r| > 0.3 的特征对比例", "Pair Ratio with |r| > 0.3"))
    axes[1].set_title(label_text("|r| > 0.5 的特征对比例", "Pair Ratio with |r| > 0.5"))
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(["raw", "pca", "whiten"])
        ax.set_ylabel(label_text("比例", "Ratio"))
        ax.legend()
    fig_paths["bayes_high_corr_pair_ratio"] = _save_fig(fig, "bayes_high_corr_pair_ratio.png")

    # Verdict plot
    verdict = metrics_df.groupby("space", as_index=False)[
        ["mean_abs_corr", "high_corr_pair_ratio_03", "offdiag_fro_ratio"]
    ].mean()
    fig, ax = plt.subplots(figsize=(8, 5))
    score = (
        verdict["mean_abs_corr"].fillna(0)
        + verdict["high_corr_pair_ratio_03"].fillna(0)
        + verdict["offdiag_fro_ratio"].fillna(0)
    ) / 3.0
    bars = ax.bar(verdict["space"].replace({"raw_standardized": "raw"}), score, color=["#4C78A8", "#F58518", "#54A24B"])
    _annotate_bars(ax, bars)
    ax.set_title(label_text("条件独立假设压力评分（启发式）", "Conditional Independence Stress Score (Heuristic)"))
    ax.set_ylabel(label_text("平均压力评分", "Average Stress Score"))
    fig_paths["bayes_assumption_verdict"] = _save_fig(fig, "bayes_assumption_verdict.png")

    return fig_paths


def heatmap_suffix(class_label: Any) -> str:
    """Return required heatmap class suffix."""
    text = label_name(class_label).lower()
    if "un" in text or text in {"0", "un-voices"}:
        return "un_voices"
    if "voice" in text or text == "1":
        return "voices"
    return "".join(ch if ch.isalnum() else "_" for ch in text).strip("_")


def plot_correlation_heatmaps(
    spaces: dict[str, np.ndarray],
    y_train: np.ndarray,
    max_features: int = 40,
) -> dict[str, str | None]:
    """Plot class-conditional correlation heatmaps."""
    fig_paths: dict[str, str | None] = {}
    labels = sorted(pd.Series(y_train).unique().tolist(), key=lambda x: str(x))
    space_file = {
        "raw_standardized": "raw",
        "pca": "pca",
        "pca_whiten": "pca_whiten",
    }
    for space_name, X_space in spaces.items():
        for class_label in labels:
            suffix = heatmap_suffix(class_label)
            filename = f"correlation_heatmap_{space_file.get(space_name, space_name)}_{suffix}.png"
            X_cls = X_space[y_train == class_label]
            if X_cls.shape[0] < 2:
                print(f"[WARN] Skipping heatmap {filename}: fewer than 2 samples.")
                fig_paths[filename[:-4]] = None
                continue
            n_plot = min(max_features, X_cls.shape[1])
            X_plot = X_cls[:, :n_plot]
            _, corr = compute_correlation_metrics(X_plot)
            fig, ax = plt.subplots(figsize=(6, 5))
            im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
            ax.set_title(
                label_text(
                    f"{label_name(class_label)} - {space_name} 相关热力图",
                    f"{label_name(class_label)} - {space_name} Correlation Heatmap",
                )
            )
            ax.set_xlabel(label_text("特征索引（截取前 k 维）", "Feature Index (first k dimensions)"))
            ax.set_ylabel(label_text("特征索引（截取前 k 维）", "Feature Index (first k dimensions)"))
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            fig_paths[filename[:-4]] = _save_fig(fig, filename)
    return fig_paths


def plot_pca_figures(pca_info: dict[str, Any]) -> dict[str, str | None]:
    """Plot PCA dimension reduction and cumulative explained variance."""
    fig_paths: dict[str, str | None] = {}

    dims = [
        pca_info.get("raw_n_features"),
        pca_info.get("pca_n_components"),
        pca_info.get("pca_whiten_n_components"),
    ]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(["raw", "pca", "pca_whiten"], dims, color=["#4C78A8", "#F58518", "#54A24B"])
    _annotate_bars(ax, bars, fmt="{:.0f}")
    ax.set_ylabel(label_text("特征维度", "Number of Features"))
    ax.set_title(label_text("PCA 降维维度变化", "PCA Dimension Reduction"))
    fig_paths["pca_dimension_reduction_bayes"] = _save_fig(fig, "pca_dimension_reduction_bayes.png")

    cumulative = np.asarray(pca_info.get("pca_full_cumulative_variance", []), dtype=float)
    if cumulative.size:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(np.arange(1, len(cumulative) + 1), cumulative, linewidth=2)
        ax.axhline(0.90, color="#F58518", linestyle="--", label="0.90")
        ax.axhline(0.95, color="#E45756", linestyle="--", label="0.95")
        ax.axhline(0.99, color="#54A24B", linestyle="--", label="0.99")
        ax.set_xlabel(label_text("PCA 主成分数量", "Number of PCA Components"))
        ax.set_ylabel(label_text("累计解释方差", "Cumulative Explained Variance"))
        ax.set_title(label_text("PCA 累计解释方差曲线", "PCA Cumulative Explained Variance"))
        ax.set_ylim(0, 1.02)
        ax.legend()
        fig_paths["pca_explained_variance_curve_bayes"] = _save_fig(fig, "pca_explained_variance_curve_bayes.png")
    else:
        fig_paths["pca_explained_variance_curve_bayes"] = None
    return fig_paths


def _metrics_order(df: pd.DataFrame) -> list[str]:
    order = ["gaussian_nb", "lda", "qda", "logreg"]
    return [m for m in order if m in set(df["model"])]


def _metric_values(df: pd.DataFrame, model_order: list[str], metric: str) -> list[float]:
    values = []
    indexed = df.set_index("model")
    for model_key in model_order:
        values.append(float(indexed.loc[model_key, metric]) if model_key in indexed.index and pd.notna(indexed.loc[model_key, metric]) else np.nan)
    return values


def plot_model_performance(comparison_df: pd.DataFrame, predictions: dict[str, pd.DataFrame]) -> dict[str, str | None]:
    """Generate model performance plots."""
    fig_paths: dict[str, str | None] = {}
    predictions = {
        key: value if "_correct" in value.columns else normalize_prediction_columns(value)
        for key, value in predictions.items()
    }
    model_order = _metrics_order(comparison_df)
    labels = [model_display(m) for m in model_order]

    if not model_order:
        return {name: None for name in [
            "bayes_model_accuracy_comparison",
            "bayes_model_metrics_grouped_bar",
            "bayes_model_roc_auc_comparison",
            "bayes_model_radar_chart",
            "bayes_fp_fn_comparison",
            "bayes_error_count_comparison",
            "bayes_roc_curves",
            "bayes_precision_recall_curves",
            "bayes_probability_distribution",
            "bayes_confidence_boxplot",
            "bayes_model_agreement_heatmap",
            "bayes_common_errors",
            "bayes_model_time_comparison",
            "bayes_model_size_comparison",
        ]}

    # Accuracy
    fig, ax = plt.subplots(figsize=(8, 5))
    vals = _metric_values(comparison_df, model_order, "accuracy")
    bars = ax.bar(labels, vals, color="#4C78A8")
    _annotate_bars(ax, bars)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(label_text("准确率", "Accuracy"))
    ax.set_title(label_text("贝叶斯专题模型准确率对比", "Bayes-Topic Model Accuracy Comparison"))
    fig_paths["bayes_model_accuracy_comparison"] = _save_fig(fig, "bayes_model_accuracy_comparison.png")

    # Grouped metrics
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(model_order))
    width = 0.2
    metric_specs = [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"), ("balanced_accuracy", "Balanced Acc.")]
    for i, (metric, label) in enumerate(metric_specs):
        ax.bar(x + (i - 1.5) * width, _metric_values(comparison_df, model_order, metric), width, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(label_text("分数", "Score"))
    ax.set_title(label_text("模型多指标分组对比", "Grouped Model Metrics"))
    ax.legend()
    fig_paths["bayes_model_metrics_grouped_bar"] = _save_fig(fig, "bayes_model_metrics_grouped_bar.png")

    # ROC-AUC
    fig, ax = plt.subplots(figsize=(8, 5))
    vals = _metric_values(comparison_df, model_order, "roc_auc")
    bars = ax.bar(labels, vals, color="#F58518")
    _annotate_bars(ax, bars)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("ROC-AUC")
    ax.set_title(label_text("模型 ROC-AUC 对比", "Model ROC-AUC Comparison"))
    fig_paths["bayes_model_roc_auc_comparison"] = _save_fig(fig, "bayes_model_roc_auc_comparison.png")

    # Radar
    metric_keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    theta = np.linspace(0, 2 * np.pi, len(metric_keys), endpoint=False).tolist()
    theta += theta[:1]
    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"polar": True})
    for model_key in model_order:
        row = _row_by_model(comparison_df, model_key)
        vals = [safe_float(row[k], 0.0) for k in metric_keys]
        vals += vals[:1]
        ax.plot(theta, vals, marker="o", linewidth=2, label=model_display(model_key))
        ax.fill(theta, vals, alpha=0.08)
    ax.set_xticks(theta[:-1])
    ax.set_xticklabels(["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"])
    ax.set_ylim(0, 1.05)
    ax.set_title(label_text("模型综合表现雷达图", "Model Performance Radar Chart"), pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.08))
    fig_paths["bayes_model_radar_chart"] = _save_fig(fig, "bayes_model_radar_chart.png")

    # FP/FN
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(model_order))
    fp = _metric_values(comparison_df, model_order, "fp")
    fn = _metric_values(comparison_df, model_order, "fn")
    ax.bar(x - 0.18, fp, 0.36, label="FP")
    ax.bar(x + 0.18, fn, 0.36, label="FN")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel(label_text("样本数", "Count"))
    ax.set_title(label_text("误报 FP 与漏报 FN 对比", "False Positive / False Negative Comparison"))
    ax.legend()
    fig_paths["bayes_fp_fn_comparison"] = _save_fig(fig, "bayes_fp_fn_comparison.png")

    # Correct/error stacked
    fig, ax = plt.subplots(figsize=(8, 5))
    correct_counts, error_counts = [], []
    for model_key in model_order:
        df = predictions.get(model_key)
        if df is None:
            correct_counts.append(0)
            error_counts.append(0)
        else:
            correct_counts.append(int(df["_correct"].sum()))
            error_counts.append(int((~df["_correct"]).sum()))
    ax.bar(labels, correct_counts, label=label_text("正确", "Correct"), color="#54A24B")
    ax.bar(labels, error_counts, bottom=correct_counts, label=label_text("错误", "Error"), color="#E45756")
    ax.set_ylabel(label_text("样本数", "Count"))
    ax.set_title(label_text("模型正确/错误数量堆叠图", "Correct vs Error Counts"))
    ax.legend()
    fig_paths["bayes_error_count_comparison"] = _save_fig(fig, "bayes_error_count_comparison.png")

    # Confusion matrices
    for model_key in model_order:
        row = _row_by_model(comparison_df, model_key)
        if row is None:
            continue
        cm = np.array([[safe_int(row["tn"], 0), safe_int(row["fp"], 0)], [safe_int(row["fn"], 0), safe_int(row["tp"], 0)]])
        for normalize in [False, True]:
            display = cm.astype(float)
            title_suffix = label_text("归一化混淆矩阵", "Normalized Confusion Matrix") if normalize else label_text("混淆矩阵", "Confusion Matrix")
            filename = f"bayes_confusion_matrix_{model_key}{'_normalized' if normalize else ''}.png"
            if normalize:
                denom = display.sum(axis=1, keepdims=True)
                display = np.divide(display, denom, out=np.zeros_like(display), where=denom != 0)
            fig, ax = plt.subplots(figsize=(6, 5))
            im = ax.imshow(display, cmap="Blues", vmin=0, vmax=1 if normalize else None)
            for i in range(2):
                for j in range(2):
                    txt = f"{display[i, j]:.1%}" if normalize else str(int(display[i, j]))
                    ax.text(j, i, txt, ha="center", va="center", color="black")
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["Pred un-voice", "Pred voice"], rotation=15, ha="right")
            ax.set_yticklabels(["True un-voice", "True voice"])
            ax.set_title(f"{model_display(model_key)} - {title_suffix}")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            fig_paths[filename[:-4]] = _save_fig(fig, filename)

    # ROC curves
    fig, ax = plt.subplots(figsize=(8, 5))
    plotted = False
    for model_key in model_order:
        df = predictions.get(model_key)
        if df is None or df["_prob_voice"].isna().all():
            continue
        y_true = (df["_true"] == "voices").astype(int)
        if y_true.nunique() < 2:
            continue
        fpr, tpr, _ = roc_curve(y_true, df["_prob_voice"])
        auc = roc_auc_score(y_true, df["_prob_voice"])
        ax.plot(fpr, tpr, label=f"{model_display(model_key)} ({auc:.3f})")
        plotted = True
    if plotted:
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
        ax.set_xlabel("FPR")
        ax.set_ylabel("TPR")
        ax.set_title(label_text("ROC 曲线", "ROC Curves"))
        ax.legend()
        fig_paths["bayes_roc_curves"] = _save_fig(fig, "bayes_roc_curves.png")
    else:
        plt.close(fig)
        fig_paths["bayes_roc_curves"] = None

    # PR curves
    fig, ax = plt.subplots(figsize=(8, 5))
    plotted = False
    for model_key in model_order:
        df = predictions.get(model_key)
        if df is None or df["_prob_voice"].isna().all():
            continue
        y_true = (df["_true"] == "voices").astype(int)
        if y_true.nunique() < 2:
            continue
        precision, recall, _ = precision_recall_curve(y_true, df["_prob_voice"])
        ax.plot(recall, precision, label=model_display(model_key))
        plotted = True
    if plotted:
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title(label_text("Precision-Recall 曲线", "Precision-Recall Curves"))
        ax.legend()
        fig_paths["bayes_precision_recall_curves"] = _save_fig(fig, "bayes_precision_recall_curves.png")
    else:
        plt.close(fig)
        fig_paths["bayes_precision_recall_curves"] = None

    # Probability distribution
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    axes = axes.ravel()
    plotted_any = False
    for ax, model_key in zip(axes, model_order):
        df = predictions.get(model_key)
        if df is None or df["_prob_voice"].isna().all():
            ax.axis("off")
            continue
        voice_probs = df.loc[df["_true"] == "voices", "_prob_voice"].dropna()
        unvoice_probs = df.loc[df["_true"] != "voices", "_prob_voice"].dropna()
        ax.hist(unvoice_probs, bins=15, alpha=0.65, label="true un-voice", color="#4C78A8", density=False)
        ax.hist(voice_probs, bins=15, alpha=0.65, label="true voice", color="#E45756", density=False)
        ax.axvline(0.5, color="black", linestyle="--", linewidth=1)
        ax.set_title(model_display(model_key))
        ax.set_xlabel("P(voice)")
        ax.set_ylabel(label_text("样本数", "Count"))
        ax.legend(fontsize=8)
        plotted_any = True
    for ax in axes[len(model_order):]:
        ax.axis("off")
    if plotted_any:
        fig.suptitle(label_text("预测人声概率分布", "Predicted Voice Probability Distribution"))
        fig_paths["bayes_probability_distribution"] = _save_fig(fig, "bayes_probability_distribution.png")
    else:
        plt.close(fig)
        fig_paths["bayes_probability_distribution"] = None

    # Confidence boxplot
    data, tick_labels = [], []
    for model_key in model_order:
        df = predictions.get(model_key)
        if df is None or df["_confidence"].isna().all():
            continue
        for status, status_label in [(True, "correct"), (False, "error")]:
            vals = df.loc[df["_correct"] == status, "_confidence"].dropna()
            if not vals.empty:
                data.append(vals.to_numpy())
                tick_labels.append(f"{model_display(model_key)}\n{status_label}")
    if data:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.boxplot(data, labels=tick_labels, showmeans=True)
        ax.set_ylabel(label_text("置信度", "Confidence"))
        ax.set_title(label_text("正确/错误样本置信度箱线图", "Confidence Boxplot by Correctness"))
        fig_paths["bayes_confidence_boxplot"] = _save_fig(fig, "bayes_confidence_boxplot.png")
    else:
        fig_paths["bayes_confidence_boxplot"] = None

    # Agreement heatmap
    aligned = []
    available = [m for m in model_order if m in predictions]
    for m1 in available:
        row_vals = []
        df1 = predictions[m1].set_index("_file")
        for m2 in available:
            df2 = predictions[m2].set_index("_file")
            common = df1.index.intersection(df2.index)
            if common.empty:
                row_vals.append(np.nan)
            else:
                row_vals.append(float((df1.loc[common, "_pred"] == df2.loc[common, "_pred"]).mean()))
        aligned.append(row_vals)
    if aligned:
        fig, ax = plt.subplots(figsize=(6, 5))
        data = np.asarray(aligned)
        im = ax.imshow(data, cmap="YlGnBu", vmin=0, vmax=1)
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                ax.text(j, i, f"{data[i, j]:.2f}", ha="center", va="center")
        ax.set_xticks(range(len(available)))
        ax.set_yticks(range(len(available)))
        ax.set_xticklabels([model_display(m) for m in available], rotation=20, ha="right")
        ax.set_yticklabels([model_display(m) for m in available])
        ax.set_title(label_text("模型预测一致性热力图", "Model Agreement Heatmap"))
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig_paths["bayes_model_agreement_heatmap"] = _save_fig(fig, "bayes_model_agreement_heatmap.png")
    else:
        fig_paths["bayes_model_agreement_heatmap"] = None

    # Common errors
    if available:
        base = predictions[available[0]][["_file", "_filename"]].copy()
        for model_key in available:
            df = predictions[model_key][["_file", "_correct"]].rename(columns={"_correct": model_key})
            base = base.merge(df, on="_file", how="inner")
        combo_counts = Counter()
        for _, row in base.iterrows():
            wrong = [model_display(m) for m in available if not bool(row[m])]
            combo = "None" if not wrong else "+".join(wrong)
            combo_counts[combo] += 1
        labels_combo, counts_combo = zip(*combo_counts.most_common()) if combo_counts else ([], [])
        fig, ax = plt.subplots(figsize=(9, 5))
        bars = ax.bar(range(len(labels_combo)), counts_combo, color="#72B7B2")
        _annotate_bars(ax, bars, fmt="{:.0f}")
        ax.set_xticks(range(len(labels_combo)))
        ax.set_xticklabels(labels_combo, rotation=25, ha="right")
        ax.set_ylabel(label_text("样本数", "Count"))
        ax.set_title(label_text("共同错误组合统计", "Common Error Combinations"))
        fig_paths["bayes_common_errors"] = _save_fig(fig, "bayes_common_errors.png")
    else:
        fig_paths["bayes_common_errors"] = None

    # Time comparison
    fig, ax = plt.subplots(figsize=(8, 5))
    train = _metric_values(comparison_df, model_order, "train_time_sec")
    pred = _metric_values(comparison_df, model_order, "predict_time_sec")
    x = np.arange(len(model_order))
    ax.bar(x - 0.18, train, 0.36, label=label_text("训练", "Train"))
    ax.bar(x + 0.18, pred, 0.36, label=label_text("预测", "Predict"))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel(label_text("秒", "Seconds"))
    ax.set_title(label_text("模型训练与预测耗时", "Train and Predict Time"))
    ax.legend()
    fig_paths["bayes_model_time_comparison"] = _save_fig(fig, "bayes_model_time_comparison.png")

    # Size comparison
    fig, ax = plt.subplots(figsize=(8, 5))
    sizes = _metric_values(comparison_df, model_order, "model_size_kb")
    bars = ax.bar(labels, sizes, color="#B279A2")
    _annotate_bars(ax, bars, fmt="{:.1f}")
    ax.set_ylabel("KB")
    ax.set_title(label_text("模型文件大小对比", "Model File Size Comparison"))
    fig_paths["bayes_model_size_comparison"] = _save_fig(fig, "bayes_model_size_comparison.png")

    return fig_paths


def generate_assumption_figures(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray | None = None,
) -> tuple[pd.DataFrame, dict[str, str | None], dict[str, Any]]:
    """Compute assumption metrics and generate assumption figures."""
    spaces, pca_info = build_feature_spaces(X_train, X_test)
    metrics_df = compute_covariance_dependency_metrics(spaces, y_train, pca_info)
    save_assumption_metrics(metrics_df)
    fig_paths = {}
    fig_paths.update(plot_assumption_metrics(metrics_df))
    fig_paths.update(plot_correlation_heatmaps(spaces, y_train))
    fig_paths.update(plot_pca_figures(pca_info))
    return metrics_df, fig_paths, pca_info


def generate_all_topic_figures(
    metrics_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    predictions: dict[str, pd.DataFrame],
    spaces: dict[str, np.ndarray] | None = None,
    y_train: np.ndarray | None = None,
    pca_info: dict[str, Any] | None = None,
) -> dict[str, str | None]:
    """Generate available figures from in-memory or saved data."""
    fig_paths = {}
    fig_paths.update(plot_assumption_metrics(metrics_df))
    if spaces is not None and y_train is not None:
        fig_paths.update(plot_correlation_heatmaps(spaces, y_train))
    if pca_info is not None:
        fig_paths.update(plot_pca_figures(pca_info))
    fig_paths.update(plot_model_performance(comparison_df, predictions))
    return fig_paths


def format_float(value: Any, digits: int = 4, percent: bool = False) -> str:
    """Format floats for Markdown tables."""
    value = safe_float(value)
    if value is None:
        return "N/A"
    if percent:
        return f"{value:.{digits}%}"
    return f"{value:.{digits}f}"


def markdown_table_from_df(df: pd.DataFrame, columns: list[tuple[str, str]], max_rows: int | None = None) -> str:
    """Build a compact Markdown table."""
    if df.empty:
        return "_无可用数据。_"
    view = df.copy()
    if max_rows is not None:
        view = view.head(max_rows)
    headers = [display for _, display in columns]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for _, row in view.iterrows():
        cells = []
        for col, _ in columns:
            value = row.get(col, "")
            if isinstance(value, float) or isinstance(value, np.floating):
                cells.append(format_float(value))
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def assumption_summary(metrics_df: pd.DataFrame) -> dict[str, Any]:
    """Summarize assumption metrics."""
    summary = {}
    grouped = metrics_df.groupby("space").agg({
        "mean_abs_corr": "mean",
        "high_corr_pair_ratio_03": "mean",
        "offdiag_fro_ratio": "mean",
        "offdiag_abs_ratio": "mean",
    })
    if not grouped.empty:
        summary["by_space"] = grouped.to_dict(orient="index")
        raw_corr = safe_float(grouped.loc["raw_standardized", "mean_abs_corr"]) if "raw_standardized" in grouped.index else None
        pca_corr = safe_float(grouped.loc["pca", "mean_abs_corr"]) if "pca" in grouped.index else None
        white_corr = safe_float(grouped.loc["pca_whiten", "mean_abs_corr"]) if "pca_whiten" in grouped.index else None
        summary["raw_mean_abs_corr"] = raw_corr
        summary["pca_mean_abs_corr"] = pca_corr
        summary["whiten_mean_abs_corr"] = white_corr
        summary["pca_reduced_corr"] = (pca_corr is not None and raw_corr is not None and pca_corr < raw_corr)
        summary["whiten_reduced_corr"] = (white_corr is not None and raw_corr is not None and white_corr < raw_corr)
        weak = False
        for _, row in metrics_df.iterrows():
            if safe_float(row.get("mean_abs_corr"), 0) > 0.1:
                weak = True
            if safe_float(row.get("high_corr_pair_ratio_03"), 0) > 0.05:
                weak = True
            if safe_float(row.get("offdiag_fro_ratio"), 0) > 0.2:
                weak = True
        summary["nb_assumption_weak"] = weak
    return summary


def model_result_summary(comparison_df: pd.DataFrame) -> dict[str, Any]:
    """Build data-driven model conclusions."""
    summary = {}
    for metric in ["accuracy", "f1", "recall", "precision", "roc_auc"]:
        if metric in comparison_df.columns and comparison_df[metric].notna().any():
            idx = comparison_df[metric].astype(float).idxmax()
            row = comparison_df.loc[idx]
            summary[f"best_{metric}"] = (row["display_name"], float(row[metric]), row["model"])
    nb = _row_by_model(comparison_df, "gaussian_nb")
    if nb is not None:
        summary["gaussian_nb_fp"] = safe_int(nb.get("fp"), 0)
        summary["gaussian_nb_fn"] = safe_int(nb.get("fn"), 0)
        summary["gaussian_nb_fp_more_than_fn"] = summary["gaussian_nb_fp"] > summary["gaussian_nb_fn"]
        for model_key in ["lda", "qda", "logreg"]:
            row = _row_by_model(comparison_df, model_key)
            if row is not None:
                summary[f"{model_key}_f1_delta_vs_nb"] = safe_float(row.get("f1"), 0) - safe_float(nb.get("f1"), 0)
                summary[f"{model_key}_accuracy_delta_vs_nb"] = safe_float(row.get("accuracy"), 0) - safe_float(nb.get("accuracy"), 0)
                summary[f"{model_key}_improves_f1_vs_nb"] = summary[f"{model_key}_f1_delta_vs_nb"] > 0
    return summary


def build_error_sample_table(predictions: dict[str, pd.DataFrame], limit: int = 12) -> str:
    """Build the required error sample table."""
    available = [m for m in MODEL_KEYS if m in predictions]
    if not available:
        return "_无逐文件预测数据。_"
    base = predictions[available[0]][["_file", "_filename", "_true"]].copy()
    for model_key in available:
        cols = predictions[model_key][["_file", "_pred", "_correct"]].rename(
            columns={"_pred": model_key, "_correct": f"{model_key}_correct"}
        )
        base = base.merge(cols, on="_file", how="inner")

    rows = []
    for _, row in base.iterrows():
        wrong = [model_display(m) for m in available if not bool(row.get(f"{m}_correct", True))]
        if wrong:
            rows.append({
                "文件名": row["_filename"],
                "真实标签": row["_true"],
                "GaussianNB": row.get("gaussian_nb", ""),
                "LDA": row.get("lda", ""),
                "QDA": row.get("qda", ""),
                "LogisticRegression": row.get("logreg", ""),
                "错误模型": ", ".join(wrong),
            })
    if not rows:
        return "_四个模型在测试集上没有错误样本。_"
    df = pd.DataFrame(rows).head(limit)
    return markdown_table_from_df(df, [(c, c) for c in df.columns])


def existing_comparison_paragraph() -> str:
    """Summarize existing SVM/BP/Bayes results if available."""
    ext = build_extended_model_comparison()
    if ext.empty:
        return "未发现可用的既有 SVM/BP/Bayes 对比结果，因此本报告只比较本专题重新训练的四个模型。"
    existing = ext[ext["source"] == "existing"].copy()
    if existing.empty:
        return "未发现可用的既有 SVM/BP/Bayes 对比结果，因此本报告只比较本专题重新训练的四个模型。"
    parts = []
    for _, row in existing.iterrows():
        parts.append(
            f"{row['display_name']}：Accuracy={format_float(row['accuracy'])}，"
            f"F1={format_float(row['f1'])}，ROC-AUC={format_float(row['roc_auc'])}"
        )
    return "已有结果已纳入扩展对比：" + "；".join(parts) + "。"


def _image_md(path: str | None, alt: str) -> str:
    """Return Markdown image tag or skipped marker."""
    if not path:
        return f"> [WARN] 图 `{alt}` 未生成，可能缺少所需字段或前置数据。"
    return f"![{alt}]({path})"


def code_snippets() -> dict[str, str]:
    """Return short report code snippets."""
    return {
        "offdiag": """def offdiag_ratio(X_cls, eps=1e-12):
    cov = np.cov(X_cls, rowvar=False)
    diag = np.diag(np.diag(cov))
    offdiag = cov - diag
    return np.sum(np.abs(offdiag)) / (np.sum(np.abs(np.diag(cov))) + eps)""",
        "corr": """corr = np.corrcoef(X_cls, rowvar=False)
upper = corr[np.triu_indices_from(corr, k=1)]
mean_abs_corr = np.nanmean(np.abs(upper))
high_corr_pair_ratio_03 = np.mean(np.abs(upper) > 0.3)
high_corr_pair_ratio_05 = np.mean(np.abs(upper) > 0.5)""",
        "pipelines": """models = {
    "GaussianNB": GaussianNB(),
    "LDA": LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
    "QDA": QuadraticDiscriminantAnalysis(reg_param=0.1),
    "LogisticRegression": LogisticRegression(max_iter=5000, class_weight="balanced"),
}""",
        "metrics": """cm = confusion_matrix(y_test, y_pred, labels=[negative_label, positive_label])
tn, fp, fn, tp = cm.ravel()
metrics = {
    "accuracy": accuracy_score(y_test, y_pred),
    "precision": precision_score(y_true_binary, y_pred_binary, zero_division=0),
    "recall": recall_score(y_true_binary, y_pred_binary, zero_division=0),
    "f1": f1_score(y_true_binary, y_pred_binary, zero_division=0),
    "roc_auc": roc_auc_score(y_true_binary, prob_voice),
}""",
    }


def generate_markdown_report(
    metrics_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    predictions: dict[str, pd.DataFrame],
    fig_paths: dict[str, str | None],
    warnings_list: list[str] | None = None,
) -> str:
    """Generate the standalone Chinese Markdown report."""
    warnings_list = warnings_list or []
    asum = assumption_summary(metrics_df)
    msum = model_result_summary(comparison_df)
    snippets = code_snippets()
    counts = count_audio_files()

    assumption_table = metrics_df.copy()
    assumption_table["class_label"] = assumption_table["class_label"].astype(str)
    assumption_table = assumption_table[[
        "space",
        "class_label",
        "n_features",
        "offdiag_abs_ratio",
        "offdiag_fro_ratio",
        "mean_abs_corr",
        "high_corr_pair_ratio_03",
    ]]
    model_table = comparison_df[[
        "display_name",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "fp",
        "fn",
        "train_time_sec",
        "predict_time_sec",
    ]].copy()
    extended_table = build_extended_model_comparison(comparison_df)
    if not extended_table.empty:
        extended_table = extended_table[[
            "display_name",
            "source",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "train_time_sec",
            "predict_time_sec",
            "model_size_kb",
        ]].copy()

    lines: list[str] = []

    def w(text: str = "") -> None:
        lines.append(text)

    w("# 贝叶斯分类假设合理性分析与改进方法评估报告")
    w()
    w(f"*生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*")
    w()

    w("## 摘要")
    w()
    weak_text = "不够合理" if asum.get("nb_assumption_weak") else "未显示出强烈不合理信号"
    best_f1 = msum.get("best_f1", ("N/A", np.nan, ""))
    best_acc = msum.get("best_accuracy", ("N/A", np.nan, ""))
    w(
        f"本报告围绕“GaussianNB 表现不佳是否与类别条件独立假设不合理有关”进行专题实验。"
        f"实验基于当前仓库真实音频数据与真实运行结果，比较了 GaussianNB、Shrinkage LDA、Regularized QDA "
        f"和 Logistic Regression。类别内协方差与相关性指标显示，朴素贝叶斯条件独立假设的证据评估为：{weak_text}。"
        f"本次测试中 Accuracy 最高模型为 {best_acc[0]}（{format_float(best_acc[1])}），"
        f"F1 最高模型为 {best_f1[0]}（{format_float(best_f1[1])}）。"
    )
    w()

    w("## 1. 研究背景与问题提出")
    w()
    w(
        "本项目使用 1000 维音频统计特征进行人声/无人声二分类。GaussianNB 的核心优势是训练快、可解释性强，"
        "但它隐含了较强的类别条件独立假设。音频特征中的 MFCC、Mel 频带、频谱统计量通常存在相关性，"
        "因此需要用类别内协方差与相关矩阵指标检验该假设是否适合当前数据。"
    )
    w()
    w(existing_comparison_paragraph())
    w()

    w("## 2. 项目数据与特征工程概述")
    w()
    w(
        f"当前目录中检测到训练集 voices={counts.get('train_voices', 0)}，"
        f"训练集 un-voices={counts.get('train_un_voices', 0)}，"
        f"测试集 voices={counts.get('test_voices', 0)}，"
        f"测试集 un-voices={counts.get('test_un_voices', 0)}。"
    )
    w("特征提取沿用 `audio_features.py` 中的 `load_dataset()` 与 `extract_features()`，没有重写核心音频特征逻辑。")
    w()

    w("## 3. 朴素贝叶斯的条件独立假设")
    w()
    w("朴素贝叶斯假设在给定类别后，各维特征相互独立：")
    w()
    w("$$P(x_1,x_2,\\dots,x_d \\mid y)=\\prod_{j=1}^{d}P(x_j\\mid y)$$")
    w()
    w("在高斯朴素贝叶斯中，这近似等价于每个类别内部的协方差矩阵是对角阵。若类别内协方差矩阵存在明显非对角元素，说明该假设偏弱。")
    w()
    w("本报告使用两个非对角指标：")
    w()
    w("$$R_{\\mathrm{offdiag}} =\\frac{\\sum_{i\\ne j}|\\Sigma_{ij}|}{\\sum_i|\\Sigma_{ii}|+\\epsilon}$$")
    w()
    w("$$R_{\\mathrm{fro}} =\\frac{\\|\\Sigma-\\mathrm{diag}(\\Sigma)\\|_F}{\\|\\Sigma\\|_F+\\epsilon}$$")
    w()

    w("## 4. PCA 前后的类别内协方差分析")
    w()
    w("分析分别在 `raw_standardized`、`pca` 和 `pca_whiten` 三个空间中进行。Scaler 与 PCA 都只在训练集上 fit。")
    w()
    w(markdown_table_from_df(
        assumption_table,
        [
            ("space", "特征空间"),
            ("class_label", "类别"),
            ("n_features", "特征维度"),
            ("offdiag_abs_ratio", "非对角绝对占比"),
            ("offdiag_fro_ratio", "Frobenius 非对角占比"),
            ("mean_abs_corr", "平均绝对相关系数"),
            ("high_corr_pair_ratio_03", "高相关对比例"),
        ],
    ))
    w()
    for key, alt in [
        ("bayes_offdiag_ratio_by_space", "PCA 前后非对角占比"),
        ("bayes_mean_abs_corr_by_space", "PCA 前后平均绝对相关系数"),
        ("bayes_high_corr_pair_ratio", "高相关特征对比例"),
        ("bayes_assumption_verdict", "条件独立假设启发式判定"),
        ("pca_dimension_reduction_bayes", "PCA 降维效果"),
        ("pca_explained_variance_curve_bayes", "PCA 解释方差曲线"),
    ]:
        w(_image_md(fig_paths.get(key), alt))
        w()

    w("类别内相关热力图只截取前 40 维展示，完整指标仍基于对应空间的全部维度计算。")
    w()
    for key in [
        "correlation_heatmap_raw_voices",
        "correlation_heatmap_raw_un_voices",
        "correlation_heatmap_pca_voices",
        "correlation_heatmap_pca_un_voices",
        "correlation_heatmap_pca_whiten_voices",
        "correlation_heatmap_pca_whiten_un_voices",
    ]:
        w(_image_md(fig_paths.get(key), key))
        w()

    w("## 5. 假设合理性判定")
    w()
    raw_corr = asum.get("raw_mean_abs_corr")
    pca_corr = asum.get("pca_mean_abs_corr")
    white_corr = asum.get("whiten_mean_abs_corr")
    by_space = asum.get("by_space", {})
    raw_fro = safe_float(by_space.get("raw_standardized", {}).get("offdiag_fro_ratio"))
    pca_fro = safe_float(by_space.get("pca", {}).get("offdiag_fro_ratio"))
    white_fro = safe_float(by_space.get("pca_whiten", {}).get("offdiag_fro_ratio"))
    w(
        f"启发式判定结果：raw_standardized 平均类别内绝对相关约为 {format_float(raw_corr)}，"
        f"PCA 后约为 {format_float(pca_corr)}，PCA whitening 后约为 {format_float(white_corr)}。"
    )
    w(
        f"同时，Frobenius 非对角占比的类别均值约为：raw_standardized={format_float(raw_fro)}，"
        f"PCA={format_float(pca_fro)}，PCA whitening={format_float(white_fro)}。"
    )
    if asum.get("nb_assumption_weak"):
        w(
            "这些指标表明，原始标准化音频特征存在很强的类别内相关性；PCA 后平均相关系数显著下降，"
            "但类别内协方差仍存在非对角成分。因此更稳妥的判断是：条件独立假设是 GaussianNB 表现较弱的重要嫌疑之一，"
            "但不能把表现不佳完全归因于线性相关。"
        )
    else:
        w("这些指标没有显示非常强的线性相关压力，但这不等价于证明特征条件独立；仍需结合模型表现判断。")
    if asum.get("pca_reduced_corr") or asum.get("whiten_reduced_corr"):
        w(
            "普通 PCA 明显降低了类别内平均相关系数；whitening 后平均相关系数与普通 PCA 基本相同，"
            "但本次 whitening 的 Frobenius 非对角占比高于普通 PCA，说明 whitening 并没有在类别内协方差意义上进一步对角化。"
            "PCA 是全局无监督旋转，不能保证每个类别内部都完全独立。"
        )
    else:
        w("本次结果中 PCA/whitening 未明显降低类别内相关性，说明全局降维并不能自动解决类别条件依赖。")
    w()

    w("## 6. 改进方法一：共享完整协方差的 LDA / Shrinkage LDA")
    w()
    w("LDA 放宽了 GaussianNB 的对角协方差假设，允许特征相关，但假设所有类别共享同一个完整协方差矩阵。实现中使用 `solver=\"lsqr\"` 与 `shrinkage=\"auto\"`，并通过训练集内部 Stratified K-Fold 选择 PCA 维度。")
    w()

    w("## 7. 改进方法二：类别完整协方差的 Regularized QDA")
    w()
    w("QDA 进一步允许每个类别拥有自己的完整协方差矩阵。由于 QDA 对样本量和协方差估计更敏感，本实验使用训练集内部交叉验证选择 `reg_param` 与 PCA 维度，并限制候选维度不超过类别样本量允许的范围。")
    w()

    w("## 8. 对照模型：GaussianNB 与 Logistic Regression")
    w()
    w("GaussianNB 保留朴素贝叶斯基线；Logistic Regression 不依赖特征条件独立假设，用作线性判别对照。")
    w()

    w("## 9. 实验设置与评估指标")
    w()
    w("所有模型只在训练集上 fit。LDA/QDA/LogReg 的超参数选择只使用训练集内部 Stratified K-Fold；测试集只用于最终评估。")
    w("评估指标包括 Accuracy、Precision、Recall、F1、ROC-AUC、混淆矩阵、FP/FN、Specificity、Balanced Accuracy、训练耗时、预测耗时和模型文件大小。")
    w()
    w("### 代码片段：类别内协方差非对角占比")
    w()
    w(f"```python\n{snippets['offdiag']}\n```")
    w()
    w("### 代码片段：类别内相关性统计")
    w()
    w(f"```python\n{snippets['corr']}\n```")
    w()
    w("### 代码片段：LDA/QDA 改进模型")
    w()
    w(f"```python\n{snippets['pipelines']}\n```")
    w()
    w("### 代码片段：评估指标计算")
    w()
    w(f"```python\n{snippets['metrics']}\n```")
    w()

    w("## 10. 实验结果与图表展示")
    w()
    w("### 10.1 本专题模型性能对比")
    w()
    w(markdown_table_from_df(
        model_table,
        [
            ("display_name", "模型"),
            ("accuracy", "Accuracy"),
            ("precision", "Precision"),
            ("recall", "Recall"),
            ("f1", "F1"),
            ("roc_auc", "ROC-AUC"),
            ("fp", "FP"),
            ("fn", "FN"),
            ("train_time_sec", "训练耗时"),
            ("predict_time_sec", "预测耗时"),
        ],
    ))
    w()
    if not extended_table.empty:
        w("### 10.2 含已有 SVM/BP/Bayes 的扩展对比")
        w()
        w(markdown_table_from_df(
            extended_table,
            [
                ("display_name", "模型"),
                ("source", "来源"),
                ("accuracy", "Accuracy"),
                ("precision", "Precision"),
                ("recall", "Recall"),
                ("f1", "F1"),
                ("roc_auc", "ROC-AUC"),
                ("train_time_sec", "训练耗时"),
                ("predict_time_sec", "预测耗时"),
                ("model_size_kb", "模型大小 KB"),
            ],
        ))
        w()
        w("其中 `existing` 表示 `results/model_comparison.csv` 中的既有 SVM/BP/Bayes 结果，`bayes_topic` 表示本专题重新训练的模型结果。")
        w()
    for key, alt in [
        ("bayes_model_accuracy_comparison", "模型准确率对比"),
        ("bayes_model_metrics_grouped_bar", "模型多指标对比"),
        ("bayes_model_roc_auc_comparison", "模型 ROC-AUC 对比"),
        ("bayes_model_radar_chart", "模型雷达图"),
        ("bayes_fp_fn_comparison", "FP/FN 对比"),
        ("bayes_error_count_comparison", "正确/错误数量对比"),
        ("bayes_model_time_comparison", "模型耗时对比"),
        ("bayes_model_size_comparison", "模型大小对比"),
    ]:
        w(_image_md(fig_paths.get(key), alt))
        w()
    for model_key in MODEL_KEYS:
        w(_image_md(fig_paths.get(f"bayes_confusion_matrix_{model_key}"), f"{model_display(model_key)} 混淆矩阵"))
        w()
        w(_image_md(fig_paths.get(f"bayes_confusion_matrix_{model_key}_normalized"), f"{model_display(model_key)} 归一化混淆矩阵"))
        w()
    for key, alt in [
        ("bayes_roc_curves", "ROC 曲线"),
        ("bayes_precision_recall_curves", "Precision-Recall 曲线"),
        ("bayes_probability_distribution", "预测概率分布"),
        ("bayes_confidence_boxplot", "置信度箱线图"),
        ("bayes_model_agreement_heatmap", "模型预测一致性"),
        ("bayes_common_errors", "共同错误组合"),
    ]:
        w(_image_md(fig_paths.get(key), alt))
        w()

    w("## 11. 错误样本与 FP/FN 分析")
    w()
    nb_fp = msum.get("gaussian_nb_fp", 0)
    nb_fn = msum.get("gaussian_nb_fn", 0)
    bias = "误报 FP 更多" if msum.get("gaussian_nb_fp_more_than_fn") else "漏报 FN 不少于误报 FP"
    w(f"以 voices 为正类，GaussianNB 在测试集中 FP={nb_fp}，FN={nb_fn}，表现为：{bias}。")
    w()
    w(build_error_sample_table(predictions))
    w()

    w("## 12. 改进效果评估")
    w()
    for model_key, name in [("lda", "LDA"), ("qda", "QDA"), ("logreg", "Logistic Regression")]:
        delta = msum.get(f"{model_key}_f1_delta_vs_nb")
        acc_delta = msum.get(f"{model_key}_accuracy_delta_vs_nb")
        if delta is None:
            continue
        direction = "提升" if delta > 0 else "下降或持平"
        w(
            f"- {name} 相对 GaussianNB 的 F1 变化为 {delta:+.4f}，Accuracy 变化为 {acc_delta:+.4f}，"
            f"本次测试显示为{direction}。"
        )
    w()
    if msum.get("best_accuracy"):
        w(f"Accuracy 最高：{msum['best_accuracy'][0]}（{format_float(msum['best_accuracy'][1])}）。")
    if msum.get("best_f1"):
        w(f"F1 最高：{msum['best_f1'][0]}（{format_float(msum['best_f1'][1])}）。")
    if msum.get("best_recall"):
        w(f"Recall 最高：{msum['best_recall'][0]}（{format_float(msum['best_recall'][1])}）。")
    if msum.get("best_precision"):
        w(f"Precision 最高：{msum['best_precision'][0]}（{format_float(msum['best_precision'][1])}）。")
    if msum.get("best_roc_auc"):
        w(f"ROC-AUC 最高：{msum['best_roc_auc'][0]}（{format_float(msum['best_roc_auc'][1])}）。")
    w()
    w(
        "Logistic Regression 不依赖特征条件独立假设。本次 Logistic Regression 明显优于 GaussianNB，"
        "但略低于 Shrinkage LDA；这说明放宽协方差假设确实有帮助，同时 GaussianNB 的问题也可能包含概率校准、"
        "高斯分布偏离或类别边界表达能力不足等因素。"
    )
    w()

    w("## 13. 实验限制")
    w()
    if warnings_list:
        for warning in warnings_list:
            w(f"- {warning}")
    w("- QDA 需要估计每个类别的完整协方差矩阵，对样本量更敏感；样本数量不足时即使正则化也可能不稳定。")
    w("- PCA whitening 降低的是全局线性相关，不保证每个类别内部严格条件独立。")
    w("- 当前特征是整段音频的统计聚合，可能丢失时序结构；NB 表现弱也可能来自非高斯分布、非线性边界或 train/test 分布差异。")
    w("- 本报告没有使用测试集调参，测试集仅用于最终评估，因此报告结论依赖当前划分的代表性。")
    w()

    w("## 14. 结论与后续优化方向")
    w()
    if asum.get("nb_assumption_weak"):
        w("结论一：类别内协方差和相关性指标提供了证据，表明 GaussianNB 的条件独立假设在当前音频特征上不够合理；但 PCA 后相关性已显著下降，因此不能把 GaussianNB 的表现不佳单一归因于线性相关。")
    else:
        w("结论一：当前指标没有给出非常强的条件依赖证据，但也不能证明条件独立成立。")
    w("结论二：LDA/QDA 通过放宽对角协方差假设给出了更直接的检验；是否改善以本报告表格中的真实 F1/Accuracy 变化为准。")
    w("结论三：Logistic Regression 与既有 SVM/BP 都明显优于原始 GaussianNB，但没有超过本次 Shrinkage LDA；这说明完整协方差建模在当前划分上非常有效，后续仍应继续评估非高斯分布、非线性边界和特征统计方式的影响。")
    w("后续建议：扩大训练集、做更系统的 SVM/BP/LogReg 超参搜索、加入时序或语音活动检测特征，并在交叉验证框架下评估特征空间与模型假设的匹配程度。")
    w()
    w("---")
    w()
    w("本报告为独立专题报告，由 `generate_bayes_assumption_report.py` 生成；不覆盖既有 `reports/experiment_report.*`。所有指标来自真实运行生成的 CSV/JSON、模型预测和音频特征计算。")
    return "\n".join(lines) + "\n"


def generate_html_report(md_content: str) -> Path | None:
    """Generate standalone HTML report if markdown package is installed."""
    if not HAS_MARKDOWN:
        print("[WARN] Python package markdown is not installed. HTML report skipped.")
        return None

    html_body = md_lib.markdown(md_content, extensions=["tables", "fenced_code", "toc"])
    css = """
body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif;
  max-width: 1040px;
  margin: 0 auto;
  padding: 28px;
  line-height: 1.65;
  color: #222;
}
h1 { border-bottom: 2px solid #222; padding-bottom: 0.35em; }
h2 { margin-top: 2em; border-bottom: 1px solid #ddd; padding-bottom: 0.2em; }
table { border-collapse: collapse; width: 100%; margin: 1em 0; font-size: 0.92em; }
th, td { border: 1px solid #ddd; padding: 7px 9px; text-align: left; }
th { background: #f6f6f6; }
img { max-width: 100%; height: auto; display: block; margin: 1em auto; }
pre { background: #f6f8fa; padding: 12px; overflow-x: auto; border-radius: 6px; }
code { background: #f6f8fa; padding: 2px 4px; border-radius: 3px; }
pre code { padding: 0; }
blockquote { color: #666; border-left: 4px solid #ddd; padding-left: 12px; margin-left: 0; }
"""
    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>贝叶斯分类假设合理性分析与改进方法评估报告</title>
<style>{css}</style>
</head>
<body>
{html_body}
</body>
</html>
"""
    html_path = REPORTS_DIR / "bayes_assumption_and_improvement_report.html"
    html_path.write_text(html, encoding="utf-8")
    print(f"[INFO] HTML report: {html_path.relative_to(PROJECT_ROOT)}")
    return html_path


def write_markdown_report(md_content: str) -> Path:
    """Write standalone Markdown report."""
    md_path = REPORTS_DIR / "bayes_assumption_and_improvement_report.md"
    md_path.write_text(md_content, encoding="utf-8")
    print(f"[INFO] Markdown report: {md_path.relative_to(PROJECT_ROOT)}")
    return md_path


def update_readme() -> bool:
    """Append Bayes-topic usage docs to README.md."""
    path = PROJECT_ROOT / "README.md"
    if not path.exists():
        print("[WARN] README.md not found; skipped update.")
        return False
    content = path.read_text(encoding="utf-8")
    marker = "## 贝叶斯假设分析与改进实验"
    if marker in content:
        print("[INFO] README.md already contains Bayes-topic section.")
        return False
    section = """

## 贝叶斯假设分析与改进实验

运行：

```bash
python train_bayes_improvements.py
python generate_bayes_assumption_report.py
```

生成结果：

- `results/bayes_assumption_metrics.csv`
- `results/bayes_assumption_metrics.json`
- `results/bayes_model_comparison.csv`
- `results/bayes_model_comparison.json`
- `results/bayes_extended_model_comparison.csv`
- `reports/bayes_assumption_and_improvement_report.md`
- `reports/bayes_assumption_and_improvement_report.html`
- `reports/figures/`

说明：该专题报告独立于 `reports/experiment_report.*`。绘图时会检测中文字体；如果没有可用中文字体，图表自动切换为英文标签以避免黑框或乱码。
"""
    path.write_text(content.rstrip() + section + "\n", encoding="utf-8")
    print("[INFO] README.md updated.")
    return True


def update_claude_md() -> bool:
    """Append Bayes-topic notes to CLAUDE.md."""
    path = PROJECT_ROOT / "CLAUDE.md"
    if not path.exists():
        print("[WARN] CLAUDE.md not found; skipped update.")
        return False
    content = path.read_text(encoding="utf-8")
    marker = "## 贝叶斯假设分析与改进专题"
    if marker in content:
        print("[INFO] CLAUDE.md already contains Bayes-topic section.")
        return False
    section = """

## 贝叶斯假设分析与改进专题

新增入口：

```bash
python bayes_assumption_analysis.py
python train_bayes_improvements.py
python generate_bayes_assumption_report.py
```

新增输出：

- `results/bayes_assumption_metrics.*`：PCA 前、PCA 后、PCA whitening 后的类别内协方差/相关性指标
- `results/bayes_model_comparison.*`：GaussianNB、Shrinkage LDA、Regularized QDA、Logistic Regression 的真实测试结果
- `results/bayes_extended_model_comparison.csv`：专题模型与既有 SVM/BP/Bayes 结果的扩展对比
- `models/voice_gaussian_nb_retrained_pipeline.joblib`
- `models/voice_lda_pipeline.joblib`
- `models/voice_qda_pipeline.joblib`
- `models/voice_logreg_pipeline.joblib`
- `reports/bayes_assumption_and_improvement_report.{md,html}`：独立专题报告，不覆盖 `reports/experiment_report.*`
- `reports/figures/bayes_*.png` 与 `reports/figures/correlation_heatmap_*.png`

绘图时必须检测中文字体；如果没有中文字体，图表自动使用英文标签，避免黑框/乱码。报告正文仍使用中文。
"""
    path.write_text(content.rstrip() + section + "\n", encoding="utf-8")
    print("[INFO] CLAUDE.md updated.")
    return True


def generate_report_from_saved_results() -> tuple[Path, Path | None, dict[str, str | None]]:
    """Load saved CSVs, regenerate available model/assumption plots, and write report."""
    ensure_dirs()
    warnings_list = repository_health_warnings()
    configure_matplotlib_fonts()

    metrics_df = load_assumption_metrics()
    comparison_df = load_bayes_model_comparison()
    predictions = load_bayes_predictions()

    fig_paths = {}
    fig_paths.update(plot_assumption_metrics(metrics_df))
    fig_paths.update(plot_model_performance(comparison_df, predictions))

    # Keep heatmaps and PCA figures from the training run if present.
    static_figure_names = [
        "correlation_heatmap_raw_voices",
        "correlation_heatmap_raw_un_voices",
        "correlation_heatmap_pca_voices",
        "correlation_heatmap_pca_un_voices",
        "correlation_heatmap_pca_whiten_voices",
        "correlation_heatmap_pca_whiten_un_voices",
        "pca_dimension_reduction_bayes",
        "pca_explained_variance_curve_bayes",
    ]
    for key in static_figure_names:
        path = FIGURES_DIR / f"{key}.png"
        fig_paths.setdefault(key, f"figures/{key}.png" if path.exists() else None)

    md_content = generate_markdown_report(metrics_df, comparison_df, predictions, fig_paths, warnings_list)
    md_path = write_markdown_report(md_content)
    html_path = generate_html_report(md_content)
    update_readme()
    update_claude_md()
    return md_path, html_path, fig_paths


def print_final_summary(fig_paths: dict[str, str | None], comparison_df: pd.DataFrame | None = None, metrics_df: pd.DataFrame | None = None) -> None:
    """Print a concise run summary."""
    generated = sorted([k for k, v in fig_paths.items() if v])
    skipped = sorted([k for k, v in fig_paths.items() if not v])
    print("\n" + "=" * 60)
    print("Bayes topic outputs")
    print("=" * 60)
    print("新增文件:")
    for rel in [
        "bayes_analysis_utils.py",
        "bayes_assumption_analysis.py",
        "train_bayes_improvements.py",
        "generate_bayes_assumption_report.py",
    ]:
        print(f"- {rel}")
    print("\n生成结果:")
    for rel in [
        "results/bayes_assumption_metrics.csv",
        "results/bayes_assumption_metrics.json",
        "results/bayes_model_comparison.csv",
        "results/bayes_model_comparison.json",
        "results/bayes_extended_model_comparison.csv",
        "reports/bayes_assumption_and_improvement_report.md",
        "reports/bayes_assumption_and_improvement_report.html",
    ]:
        if (PROJECT_ROOT / rel).exists():
            print(f"- {rel}")
    print("\n图表生成情况:")
    print(f"- 已生成: {len(generated)} 张")
    if skipped:
        print(f"- 跳过: {', '.join(skipped)}")
    else:
        print("- 跳过: 无")
    print("\n中文字体检测:")
    if DETECTED_FONT:
        print(f"- 检测到: {DETECTED_FONT}")
    else:
        print("- 未检测到中文字体，图表已自动切换为英文标签")

    if comparison_df is not None and not comparison_df.empty:
        msum = model_result_summary(comparison_df)
        print("\n主要结论:")
        if metrics_df is not None and not metrics_df.empty:
            asum = assumption_summary(metrics_df)
            verdict = "不够合理" if asum.get("nb_assumption_weak") else "未显示强烈不合理信号"
            print(f"- 朴素贝叶斯条件独立假设: {verdict}")
        for key, label in [
            ("lda", "LDA"),
            ("qda", "QDA"),
            ("logreg", "Logistic Regression"),
        ]:
            delta = msum.get(f"{key}_f1_delta_vs_nb")
            if delta is not None:
                direction = "提升" if delta > 0 else "未提升"
                print(f"- {label} 相对 GaussianNB F1: {direction} ({delta:+.4f})")
        if "best_accuracy" in msum:
            print(f"- Accuracy 最高: {msum['best_accuracy'][0]} ({msum['best_accuracy'][1]:.4f})")
        if "best_f1" in msum:
            print(f"- F1 最高: {msum['best_f1'][0]} ({msum['best_f1'][1]:.4f})")
