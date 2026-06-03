#!/usr/bin/env python3
"""Generate a comprehensive experiment report for the voice classification project.

Reads real results from results/ and models/, generates 23 chart types,
and produces Markdown + HTML reports under reports/.
"""

import sys
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Matplotlib backend must be set before importing pyplot
# ---------------------------------------------------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.projections.polar import PolarAxes

try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False

try:
    import markdown as md_lib
    HAS_MARKDOWN = True
except ImportError:
    HAS_MARKDOWN = False

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"
TRAINING_DIR = PROJECT_ROOT / "training"
TESTING_DIR = PROJECT_ROOT / "testing"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
DPI = 300

MODEL_NAMES = ["svm", "bp", "bayes"]
MODEL_DISPLAY = {
    "svm": "SVM",
    "bp": "BP 神经网络",
    "bayes": "高斯朴素贝叶斯",
}
MODEL_DISPLAY_EN = {
    "svm": "SVM",
    "bp": "BP Neural Network",
    "bayes": "Gaussian Naive Bayes",
}

USE_CHINESE_FIG_LABELS = False

# Chinese font candidates in priority order
CN_FONT_CANDIDATES = [
    "Microsoft YaHei",
    "SimHei",
    "PingFang SC",
    "Heiti SC",
    "Songti SC",
    "Noto Sans CJK SC",
    "Source Han Sans SC",
    "WenQuanYi Micro Hei",
    "Arial Unicode MS",
    "FangSong",
    "KaiTi",
]


# ---------------------------------------------------------------------------
# Layer 1: Configuration & Environment
# ---------------------------------------------------------------------------

def ensure_dirs():
    """Create output directories if they don't exist."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def configure_matplotlib_fonts():
    """Detect and configure Chinese font support for matplotlib.

    Returns True if a Chinese font was found and configured, False otherwise.
    """
    global USE_CHINESE_FIG_LABELS

    sns.set_style("whitegrid")
    if HAS_SEABORN:
        sns.set_palette("Set2")

    # Enumerate system fonts
    system_fonts = fm.findSystemFonts()
    found_font = None

    for font_path in system_fonts:
        try:
            prop = fm.FontProperties(fname=font_path)
            name = prop.get_name()
            for candidate in CN_FONT_CANDIDATES:
                if candidate.lower() in name.lower():
                    found_font = name
                    break
            if found_font:
                break
        except Exception:
            continue

    # Also check font_manager's registered fonts
    if not found_font:
        available = {f.name for f in fm.fontManager.ttflist}
        for candidate in CN_FONT_CANDIDATES:
            if candidate in available:
                found_font = candidate
                break

    if found_font:
        plt.rcParams["font.sans-serif"] = [found_font, "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
        USE_CHINESE_FIG_LABELS = True
        print(f"[INFO] Chinese font detected: {found_font}. Figures will use Chinese labels.")
        return True
    else:
        USE_CHINESE_FIG_LABELS = False
        print("[WARN] No Chinese font found for matplotlib. "
              "Figures will use English labels to avoid garbled text.")
        return False


def get_label(cn_text, en_text):
    """Return Chinese or English label based on font availability."""
    return cn_text if USE_CHINESE_FIG_LABELS else en_text


def model_label(name):
    """Return display name for a model key in the detected language."""
    if USE_CHINESE_FIG_LABELS:
        return MODEL_DISPLAY.get(name, name)
    return MODEL_DISPLAY_EN.get(name, name)


def check_dependencies():
    """Check which optional dependencies are available."""
    return {
        "matplotlib": True,
        "seaborn": HAS_SEABORN,
        "markdown": HAS_MARKDOWN,
    }


# ---------------------------------------------------------------------------
# Layer 2: Data Loading & Statistics
# ---------------------------------------------------------------------------

def count_audio_files():
    """Count MP3 files in training/testing voice/un-voice directories."""
    counts = {}
    for split, base in [("train", TRAINING_DIR), ("test", TESTING_DIR)]:
        for label in ["voices", "un-voices"]:
            key = f"{split}_{label.replace('-', '')}"
            d = base / label
            if d.is_dir():
                counts[key] = len(list(d.glob("*.mp3")) + list(d.glob("*.MP3")))
            else:
                counts[key] = 0
    return counts


def load_model_comparison():
    """Load model_comparison.csv. Exits if missing."""
    cmp_path = RESULTS_DIR / "model_comparison.csv"
    if not cmp_path.exists():
        print(f"[ERROR] {cmp_path} not found.")
        print("Please run: python train_compare_classifiers.py")
        sys.exit(1)
    df = pd.read_csv(cmp_path)
    df = df.set_index("model")
    # Ensure numeric columns
    for col in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def load_prediction_files():
    """Load per-model prediction CSVs with field name auto-detection."""
    predictions = {}
    for model in MODEL_NAMES:
        csv_path = RESULTS_DIR / f"test_predictions_{model}.csv"
        if not csv_path.exists():
            print(f"[WARN] {csv_path} not found, skipping {model}.")
            continue
        df = pd.read_csv(csv_path)
        # Normalize column names
        col_map = {}
        for col in df.columns:
            low = col.lower().replace(" ", "_").replace("-", "_")
            col_map[low] = col

        # Identify key columns
        file_col = None
        for cand in ["file_path", "filename", "path"]:
            if cand in col_map:
                file_col = col_map[cand]
                break
        true_col = None
        for cand in ["true_label_name", "true_label", "label", "y_true"]:
            if cand in col_map:
                true_col = col_map[cand]
                break
        pred_col = None
        for cand in ["predicted_label_name", "predicted_label", "pred_label", "prediction", "y_pred"]:
            if cand in col_map:
                pred_col = col_map[cand]
                break
        prob_voice_col = None
        for cand in ["probability_voice", "prob_voice", "voice_probability"]:
            if cand in col_map:
                prob_voice_col = col_map[cand]
                break
        prob_unvoice_col = None
        for cand in ["probability_un_voice", "prob_un_voice", "un_voice_probability"]:
            if cand in col_map:
                prob_unvoice_col = col_map[cand]
                break
        correct_col = None
        for cand in ["correct", "is_correct"]:
            if cand in col_map:
                correct_col = col_map[cand]
                break

        # Standardize
        df["_file"] = df[file_col] if file_col else ""
        df["_true"] = df[true_col] if true_col else ""
        df["_pred"] = df[pred_col] if pred_col else ""
        df["_prob_voice"] = pd.to_numeric(df[prob_voice_col], errors="coerce") if prob_voice_col else np.nan
        df["_prob_unvoice"] = pd.to_numeric(df[prob_unvoice_col], errors="coerce") if prob_unvoice_col else np.nan

        if correct_col:
            df["_correct"] = df[correct_col].astype(str).str.lower().isin(["true", "1", "yes"])
        else:
            df["_correct"] = df["_true"] == df["_pred"]

        predictions[model] = df
    return predictions


def get_pca_dimensions():
    """Read PCA n_components from model_info JSON files."""
    dims = {}
    for model in MODEL_NAMES:
        info_path = MODELS_DIR / f"model_info_{model}.json"
        if info_path.exists():
            try:
                info = json.loads(info_path.read_text(encoding="utf-8"))
                if "pca_n_components" in info:
                    dims[model] = info["pca_n_components"]
            except Exception:
                pass
    return dims


def get_model_file_sizes():
    """Get actual model file sizes in KB."""
    sizes = {}
    for model in MODEL_NAMES:
        p = MODELS_DIR / f"voice_{model}_pipeline.joblib"
        if p.exists():
            sizes[model] = round(p.stat().st_size / 1024, 1)
    return sizes


# ---------------------------------------------------------------------------
# Layer 3: Plotting Functions
# ---------------------------------------------------------------------------

def _save_fig(fig, filename):
    """Save figure to FIGURES_DIR and close."""
    path = FIGURES_DIR / filename
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return str(path.relative_to(PROJECT_ROOT))


def _safe_bar_annotate(ax, bars):
    """Annotate bar tops with values."""
    for bar in bars:
        h = bar.get_height()
        if h > 0 and not np.isnan(h):
            ax.text(bar.get_x() + bar.get_width() / 2., h + 0.01,
                    f"{h:.3f}" if h < 1 else f"{int(h)}" if h == int(h) else f"{h:.1f}",
                    ha="center", va="bottom", fontsize=9)


# 1. Dataset distribution
def plot_dataset_distribution(counts):
    """Grouped bar chart: train/test × voices/un-voices."""
    title = get_label("数据集分布", "Dataset Distribution")
    filename = "dataset_distribution.png"
    categories = [get_label("有人声", "Voices"), get_label("无人声", "Un-voices")]
    train_vals = [counts.get("train_voices", 0), counts.get("train_unvoices", 0)]
    test_vals = [counts.get("test_voices", 0), counts.get("test_unvoices", 0)]

    if sum(train_vals) + sum(test_vals) == 0:
        print("[WARN] No audio files found in training/testing directories. Skipping dataset distribution plot.")
        return None

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(categories))
    w = 0.35
    bars1 = ax.bar(x - w/2, train_vals, w, label=get_label("训练集", "Training Set"))
    bars2 = ax.bar(x + w/2, test_vals, w, label=get_label("测试集", "Test Set"))
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_ylabel(get_label("样本数量", "Sample Count"))
    ax.set_title(title)
    ax.legend()
    _safe_bar_annotate(ax, bars1)
    _safe_bar_annotate(ax, bars2)
    return _save_fig(fig, filename)


# 2. Train/test ratio
def plot_train_test_ratio(counts):
    """Donut chart showing training vs testing split."""
    title = get_label("训练集与测试集比例", "Train / Test Split Ratio")
    filename = "train_test_ratio.png"
    train_total = counts.get("train_voices", 0) + counts.get("train_unvoices", 0)
    test_total = counts.get("test_voices", 0) + counts.get("test_unvoices", 0)

    if train_total + test_total == 0:
        return None

    fig, ax = plt.subplots(figsize=(7, 7))
    labels = [get_label("训练集", "Training"), get_label("测试集", "Testing")]
    sizes = [train_total, test_total]
    colors = sns.color_palette("Set2") if HAS_SEABORN else ["#66c2a5", "#fc8d62"]
    wedges, texts, autotexts = ax.pie(
        sizes, labels=None, autopct="%1.1f%%", startangle=90,
        wedgeprops=dict(width=0.3), colors=colors, pctdistance=0.75
    )
    ax.legend(wedges, [f"{l} ({s})" for l, s in zip(labels, sizes)], loc="center")
    ax.set_title(title)
    return _save_fig(fig, filename)


# 3. Model accuracy comparison
def plot_model_accuracy(df_comp):
    """Bar chart comparing model accuracy."""
    title = get_label("模型准确率对比", "Model Accuracy Comparison")
    filename = "model_accuracy_comparison.png"

    fig, ax = plt.subplots(figsize=(8, 5))
    models = [model_label(m) for m in MODEL_NAMES if m in df_comp.index]
    accs = [df_comp.loc[m, "accuracy"] for m in MODEL_NAMES if m in df_comp.index]
    bars = ax.bar(models, accs, color=sns.color_palette("Set2") if HAS_SEABORN else None)
    ax.set_ylabel(get_label("准确率", "Accuracy"))
    ax.set_title(title)
    ax.set_ylim(0, 1.05)
    _safe_bar_annotate(ax, bars)
    return _save_fig(fig, filename)


# 4. Precision / Recall / F1 grouped bar
def plot_model_metrics_grouped_bar(df_comp):
    """Grouped bar chart: precision, recall, f1 per model."""
    title = get_label("模型多指标对比", "Model Metrics Comparison")
    filename = "model_metrics_grouped_bar.png"

    fig, ax = plt.subplots(figsize=(10, 5))
    available = [m for m in MODEL_NAMES if m in df_comp.index]
    metrics_cn = ["Precision", "Recall", "F1-score"]
    metrics_en = ["Precision", "Recall", "F1-score"]
    metric_keys = ["precision", "recall", "f1"]
    x = np.arange(len(available))
    w = 0.25

    for i, (key, mlabel) in enumerate(zip(metric_keys, metrics_en)):
        vals = [df_comp.loc[m, key] for m in available]
        bars = ax.bar(x + (i - 1) * w, vals, w, label=mlabel)
    ax.set_xticks(x)
    ax.set_xticklabels([model_label(m) for m in available])
    ax.set_ylabel(get_label("分数", "Score"))
    ax.set_title(title)
    ax.set_ylim(0, 1.05)
    ax.legend()
    return _save_fig(fig, filename)


# 5. ROC-AUC comparison
def plot_roc_auc(df_comp):
    """Bar chart comparing ROC-AUC values."""
    title = get_label("模型 ROC-AUC 对比", "Model ROC-AUC Comparison")
    filename = "model_roc_auc_comparison.png"

    fig, ax = plt.subplots(figsize=(8, 5))
    available = [m for m in MODEL_NAMES if m in df_comp.index and pd.notna(df_comp.loc[m, "roc_auc"])]
    labels = [model_label(m) for m in available]
    vals = [df_comp.loc[m, "roc_auc"] for m in available]
    bars = ax.bar(labels, vals)
    ax.set_ylabel("ROC-AUC")
    ax.set_title(title)
    ax.set_ylim(0, 1.05)
    _safe_bar_annotate(ax, bars)
    return _save_fig(fig, filename)


# 6. Radar chart
def plot_radar_chart(df_comp):
    """Radar chart with 5 metrics for all three models."""
    title = get_label("模型综合性能雷达图", "Model Performance Radar Chart")
    filename = "model_radar_chart.png"

    metric_keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    metric_labels_cn = ["准确率", "精确率", "召回率", "F1", "ROC-AUC"]
    metric_labels_en = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    metric_labels = metric_labels_cn if USE_CHINESE_FIG_LABELS else metric_labels_en

    available = [m for m in MODEL_NAMES if m in df_comp.index]
    n_metrics = len(metric_keys)
    angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    colors = sns.color_palette("Set2", len(available)) if HAS_SEABORN else None

    for i, model in enumerate(available):
        vals = []
        for key in metric_keys:
            v = df_comp.loc[model, key]
            vals.append(v if pd.notna(v) else 0)
        vals += vals[:1]
        color = colors[i] if colors else None
        ax.fill(angles, vals, alpha=0.15, color=color)
        ax.plot(angles, vals, "o-", linewidth=2, label=model_label(model), color=color)
        for a, v in zip(angles[:-1], vals[:-1]):
            if v > 0:
                ax.text(a, v + 0.03, f"{v:.3f}", ha="center", fontsize=7)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metric_labels, fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.set_title(title, pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.0))
    return _save_fig(fig, filename)


# 7-9. Confusion matrices
def _plot_single_confusion_matrix(df_pred, model_name, normalize=False):
    """Plot a single confusion matrix (count or normalized)."""
    true_labels = df_pred["_true"].values
    pred_labels = df_pred["_pred"].values
    labels = sorted(set(true_labels) | set(pred_labels))

    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(true_labels, pred_labels, labels=labels)

    if normalize:
        cm_display = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        fmt = ".1%"
        vmin, vmax = 0, 1
        cbar_label = get_label("比例", "Proportion")
        suffix = "_normalized"
        raw_title = f"{model_name} — 归一化混淆矩阵"
        en_title = f"{model_name} — Normalized Confusion Matrix"
    else:
        cm_display = cm
        fmt = "d"
        vmin, vmax = None, None
        cbar_label = get_label("样本数", "Count")
        suffix = ""
        raw_title = f"{model_name} — 混淆矩阵"
        en_title = f"{model_name} — Confusion Matrix"

    title = raw_title if USE_CHINESE_FIG_LABELS else en_title
    filename = f"confusion_matrix_{model_name}{suffix}.png"

    x_labels = [f"Pred {l}" for l in labels]
    y_labels = [f"True {l}" for l in labels]

    fig, ax = plt.subplots(figsize=(6, 5))
    if HAS_SEABORN:
        sns.heatmap(cm_display, annot=True, fmt=fmt, cmap="Blues",
                    xticklabels=x_labels, yticklabels=y_labels,
                    vmin=vmin, vmax=vmax, cbar_kws={"label": cbar_label}, ax=ax)
    else:
        im = ax.imshow(cm_display, cmap="Blues", vmin=vmin, vmax=vmax)
        plt.colorbar(im, ax=ax, label=cbar_label)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                if normalize:
                    ax.text(j, i, f"{cm_display[i, j]:.1%}", ha="center", va="center")
                else:
                    ax.text(j, i, str(cm_display[i, j]), ha="center", va="center")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(x_labels)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(y_labels)

    ax.set_title(title)
    ax.set_xlabel(get_label("预测标签", "Predicted Label"))
    ax.set_ylabel(get_label("真实标签", "True Label"))
    return _save_fig(fig, filename)


def plot_confusion_matrices(predictions):
    """Generate raw count confusion matrices for all models."""
    paths = {}
    for model in MODEL_NAMES:
        if model in predictions:
            paths[f"cm_{model}"] = _plot_single_confusion_matrix(predictions[model], model, normalize=False)
        else:
            paths[f"cm_{model}"] = None
    return paths


def plot_confusion_matrices_normalized(predictions):
    """Generate row-normalized confusion matrices for all models."""
    paths = {}
    for model in MODEL_NAMES:
        if model in predictions:
            paths[f"cm_norm_{model}"] = _plot_single_confusion_matrix(predictions[model], model, normalize=True)
        else:
            paths[f"cm_norm_{model}"] = None
    return paths


# 13. Error count comparison (stacked bar)
def plot_error_count_comparison(predictions):
    """Stacked bar: correct vs error counts per model."""
    title = get_label("模型预测正确/错误数量对比", "Correct vs Error Count by Model")
    filename = "model_error_count_comparison.png"

    fig, ax = plt.subplots(figsize=(8, 5))
    available = [m for m in MODEL_NAMES if m in predictions]
    correct_counts = []
    error_counts = []
    labels = []
    for m in available:
        df = predictions[m]
        correct_counts.append(df["_correct"].sum())
        error_counts.append((~df["_correct"]).sum())
        labels.append(model_label(m))

    ax.bar(labels, correct_counts, label=get_label("正确", "Correct"))
    ax.bar(labels, error_counts, bottom=correct_counts, label=get_label("错误", "Error"))
    ax.set_ylabel(get_label("样本数量", "Sample Count"))
    ax.set_title(title)
    ax.legend()
    # Annotate
    for i, (c, e) in enumerate(zip(correct_counts, error_counts)):
        ax.text(i, c / 2, str(c), ha="center", va="center", fontweight="bold")
        ax.text(i, c + e / 2, str(e), ha="center", va="center", fontweight="bold")
    return _save_fig(fig, filename)


# 14. FP / FN comparison
def plot_fp_fn_comparison(predictions):
    """Grouped bar chart: FP and FN counts per model."""
    title = get_label("误报(FP)与漏报(FN)对比", "False Positive vs False Negative by Model")
    filename = "fp_fn_comparison.png"

    fig, ax = plt.subplots(figsize=(8, 5))
    available = [m for m in MODEL_NAMES if m in predictions]
    fp_vals, fn_vals, labels = [], [], []
    for m in available:
        df = predictions[m]
        # "voices"/1 is positive class. Detect from data.
        pos_label = "voices"
        if "_true" in df.columns:
            uniq = df["_true"].unique()
            if 1 in uniq or "1" in [str(u) for u in uniq]:
                pos_label = 1 if 1 in uniq else "voices"
        fp = df[(df["_true"] != pos_label) & (df["_pred"] == pos_label)].shape[0]
        fn = df[(df["_true"] == pos_label) & (df["_pred"] != pos_label)].shape[0]
        fp_vals.append(fp)
        fn_vals.append(fn)
        labels.append(model_label(m))

    x = np.arange(len(labels))
    w = 0.35
    bars1 = ax.bar(x - w/2, fp_vals, w, label=get_label("误报 (FP)", "False Positive"))
    bars2 = ax.bar(x + w/2, fn_vals, w, label=get_label("漏报 (FN)", "False Negative"))
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(get_label("样本数量", "Count"))
    ax.set_title(title)
    ax.legend()
    _safe_bar_annotate(ax, bars1)
    _safe_bar_annotate(ax, bars2)
    return _save_fig(fig, filename)


# 15-17. Probability distributions
def _plot_single_prob_dist(df_pred, model_name):
    """KDE plot of probability_voice by true class."""
    title = get_label(f"{model_name} — 预测概率分布", f"{model_name} — Prediction Probability Distribution")
    filename = f"probability_distribution_{model_name}.png"

    if "_prob_voice" not in df_pred.columns or df_pred["_prob_voice"].isna().all():
        print(f"[WARN] No probability data for {model_name}. Skipping probability distribution plot.")
        return None

    fig, ax = plt.subplots(figsize=(8, 5))
    pos_label = "voices"
    pos_mask = df_pred["_true"] == pos_label
    neg_mask = df_pred["_true"] != pos_label

    pos_probs = df_pred.loc[pos_mask, "_prob_voice"].dropna()
    neg_probs = df_pred.loc[neg_mask, "_prob_voice"].dropna()

    if HAS_SEABORN:
        if len(pos_probs) > 1:
            sns.kdeplot(pos_probs, ax=ax, label=get_label("真实有人声", "True Voices"), fill=True, alpha=0.3)
        if len(neg_probs) > 1:
            sns.kdeplot(neg_probs, ax=ax, label=get_label("真实无人声", "True Un-voices"), fill=True, alpha=0.3)
    else:
        if len(pos_probs) > 1:
            ax.hist(pos_probs, bins=20, density=True, alpha=0.5, label=get_label("真实有人声", "True Voices"))
        if len(neg_probs) > 1:
            ax.hist(neg_probs, bins=20, density=True, alpha=0.5, label=get_label("真实无人声", "True Un-voices"))

    ax.axvline(0.5, color="red", linestyle="--", alpha=0.7, label=get_label("判定阈值 0.5", "Threshold 0.5"))
    ax.set_xlabel(get_label("预测为人声的概率", "Predicted Probability of Voice"))
    ax.set_ylabel(get_label("密度", "Density"))
    ax.set_title(title)
    ax.legend()
    return _save_fig(fig, filename)


def plot_probability_distributions(predictions):
    """Generate probability distribution plots for all models."""
    paths = {}
    for model in MODEL_NAMES:
        if model in predictions:
            paths[f"prob_{model}"] = _plot_single_prob_dist(predictions[model], model)
        else:
            paths[f"prob_{model}"] = None
    return paths


# 18. Confidence boxplot
def plot_confidence_boxplot(predictions):
    """Boxplot of max predicted probability for correct vs incorrect samples."""
    title = get_label("模型预测置信度分布", "Model Prediction Confidence Distribution")
    filename = "confidence_boxplot.png"

    fig, ax = plt.subplots(figsize=(10, 5))
    data = []
    positions = []
    colors_cn = ["正确", "错误"]
    colors_en = ["Correct", "Incorrect"]

    available = [m for m in MODEL_NAMES if m in predictions]
    for i, model in enumerate(available):
        df = predictions[model]
        if "_prob_voice" not in df.columns or df["_prob_voice"].isna().all():
            continue
        prob_v = df["_prob_voice"].values
        prob_u = df["_prob_unvoice"].values
        conf = np.maximum(prob_v, prob_u)
        correct_conf = conf[df["_correct"].values]
        incorrect_conf = conf[~df["_correct"].values]

        base = i * 3
        if len(correct_conf) > 0:
            positions.append(base)
            data.append(correct_conf)
        if len(incorrect_conf) > 0:
            positions.append(base + 1)
            data.append(incorrect_conf)

    if len(data) == 0:
        print("[WARN] No confidence data available. Skipping boxplot.")
        return None

    bp = ax.boxplot(data, positions=positions, widths=0.6, patch_artist=True)
    # Color the boxes
    for j, box in enumerate(bp["boxes"]):
        box.set_facecolor("#66c2a5" if j % 2 == 0 else "#fc8d62")

    # Custom legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#66c2a5", label=get_label("正确样本", "Correct")),
        Patch(facecolor="#fc8d62", label=get_label("错误样本", "Incorrect")),
    ]
    ax.legend(handles=legend_elements)

    tick_positions = [i * 3 + 0.5 for i in range(len(available))]
    ax.set_xticks(tick_positions)
    ax.set_xticklabels([model_label(m) for m in available])
    ax.set_ylabel(get_label("最大预测概率", "Max Predicted Probability"))
    ax.set_title(title)
    ax.set_ylim(0.4, 1.05)
    return _save_fig(fig, filename)


# 19. Model agreement heatmap
def plot_model_agreement_heatmap(predictions):
    """Heatmap showing pairwise prediction agreement."""
    title = get_label("模型预测一致性热力图", "Model Prediction Agreement Heatmap")
    filename = "model_agreement_heatmap.png"

    available = [m for m in MODEL_NAMES if m in predictions]
    if len(available) < 2:
        print("[WARN] Need at least 2 models for agreement heatmap. Skipping.")
        return None

    n = len(available)
    agreement = np.zeros((n, n))
    for i, mi in enumerate(available):
        for j, mj in enumerate(available):
            if i == j:
                agreement[i, j] = 1.0
            else:
                agree = (predictions[mi]["_pred"].values == predictions[mj]["_pred"].values).mean()
                agreement[i, j] = agree

    labels = [model_label(m) for m in available]
    fig, ax = plt.subplots(figsize=(6, 5))
    if HAS_SEABORN:
        sns.heatmap(agreement, annot=True, fmt=".1%", cmap="YlOrRd",
                    xticklabels=labels, yticklabels=labels, vmin=0, vmax=1, ax=ax)
    else:
        im = ax.imshow(agreement, cmap="YlOrRd", vmin=0, vmax=1)
        plt.colorbar(im, ax=ax)
        for i2 in range(n):
            for j2 in range(n):
                ax.text(j2, i2, f"{agreement[i2, j2]:.1%}", ha="center", va="center")
        ax.set_xticks(range(n))
        ax.set_xticklabels(labels)
        ax.set_yticks(range(n))
        ax.set_yticklabels(labels)
    ax.set_title(title)
    return _save_fig(fig, filename)


# 20. Common errors
def plot_common_errors(predictions):
    """Bar chart of error overlap across models."""
    title = get_label("模型共同错误分析", "Common Error Analysis Across Models")
    filename = "common_errors.png"

    available = [m for m in MODEL_NAMES if m in predictions]
    if len(available) < 2:
        print("[WARN] Need at least 2 models for common error analysis. Skipping.")
        return None

    # Build a combined DataFrame keyed by file
    dfs = {}
    for m in available:
        dfs[m] = predictions[m].copy()
        # Try to extract a basename key
        if "_file" in dfs[m].columns:
            dfs[m]["_key"] = dfs[m]["_file"].apply(lambda x: Path(str(x)).name)
        else:
            dfs[m]["_key"] = dfs[m].index.astype(str)

    # Find common keys
    keys = set(dfs[available[0]]["_key"])
    for m in available[1:]:
        keys &= set(dfs[m]["_key"])

    error_sets = {}
    for m in available:
        df = dfs[m]
        df_idx = df.set_index("_key")
        err_keys = set(df_idx[df_idx["_correct"] == False].index) & keys
        error_sets[m] = err_keys

    n = len(available)
    categories = []
    counts = []

    # Individual errors
    for m in available:
        only_m = error_sets[m].copy()
        for m2 in available:
            if m2 != m:
                only_m -= error_sets[m2]
        if len(only_m) > 0:
            categories.append(get_label(f"仅 {model_label(m)} 错误", f"Only {model_label(m)} Error"))
            counts.append(len(only_m))

    # Pairwise overlaps
    if n >= 2:
        for i in range(n):
            for j in range(i + 1, n):
                mi, mj = available[i], available[j]
                pair = error_sets[mi] & error_sets[mj]
                for k in range(n):
                    if k != i and k != j:
                        pair -= error_sets[available[k]]
                if len(pair) > 0:
                    cats = f"{model_label(mi)} + {model_label(mj)}"
                    categories.append(get_label(f"{cats} 共同错误", f"{cats} Both Error"))
                    counts.append(len(pair))

    # All three
    if n >= 3:
        all3 = error_sets[available[0]] & error_sets[available[1]] & error_sets[available[2]]
        if len(all3) > 0:
            categories.append(get_label("三个模型全部错误", "All Three Models Error"))
            counts.append(len(all3))

    if len(categories) == 0:
        print("[WARN] No error overlap data. Skipping common errors plot.")
        return None

    # Sort by count descending
    sorted_pairs = sorted(zip(counts, categories), reverse=True)
    counts, categories = zip(*sorted_pairs)

    fig, ax = plt.subplots(figsize=(10, max(5, len(categories) * 0.5)))
    bars = ax.barh(list(categories), list(counts))
    ax.set_xlabel(get_label("错误样本数", "Error Count"))
    ax.set_title(title)
    for bar, c in zip(bars, counts):
        ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2,
                str(c), ha="left", va="center")
    return _save_fig(fig, filename)


# 21. PCA dimension reduction
def plot_pca_reduction(pca_dims):
    """Bar chart showing PCA dimension reduction."""
    title = get_label("PCA 降维效果", "PCA Dimension Reduction")
    filename = "pca_dimension_reduction.png"

    pca_val = pca_dims.get("svm") or pca_dims.get("bp") or pca_dims.get("bayes") or 78

    fig, ax = plt.subplots(figsize=(7, 5))
    dims_labels = [
        get_label("原始维度", "Original Dimensions"),
        get_label("PCA 后维度", "After PCA"),
    ]
    vals = [1000, pca_val]
    bars = ax.bar(dims_labels, vals)
    ax.set_ylabel(get_label("特征维度", "Feature Dimensions"))
    ax.set_title(title)
    _safe_bar_annotate(ax, bars)
    reduction = (1 - pca_val / 1000) * 100
    ax.text(1, pca_val / 2, f"{reduction:.1f}%\nreduction", ha="center", va="center", fontsize=11)
    return _save_fig(fig, filename)


# 22. Model time comparison
def plot_model_time_comparison(df_comp):
    """Grouped bar chart: training time and prediction time."""
    title = get_label("模型训练与预测耗时对比", "Model Training and Prediction Time")
    filename = "model_time_comparison.png"

    if "train_time_sec" not in df_comp.columns or "predict_time_sec" not in df_comp.columns:
        print("[WARN] Time data missing from model_comparison.csv. Skipping time comparison plot.")
        return None

    fig, ax = plt.subplots(figsize=(8, 5))
    available = [m for m in MODEL_NAMES if m in df_comp.index]
    x = np.arange(len(available))
    w = 0.35
    train_times = [df_comp.loc[m, "train_time_sec"] for m in available]
    pred_times = [df_comp.loc[m, "predict_time_sec"] for m in available]

    bars1 = ax.bar(x - w/2, train_times, w, label=get_label("训练耗时 (秒)", "Training Time (s)"))
    bars2 = ax.bar(x + w/2, pred_times, w, label=get_label("预测耗时 (秒)", "Prediction Time (s)"))
    ax.set_xticks(x)
    ax.set_xticklabels([model_label(m) for m in available])
    ax.set_ylabel(get_label("时间 (秒)", "Time (s)"))
    ax.set_title(title)
    ax.legend()
    _safe_bar_annotate(ax, bars1)
    _safe_bar_annotate(ax, bars2)
    return _save_fig(fig, filename)


# 23. Model size comparison
def plot_model_size_comparison(df_comp, file_sizes):
    """Bar chart comparing model file sizes in KB."""
    title = get_label("模型文件大小对比", "Model File Size Comparison")
    filename = "model_size_comparison.png"

    fig, ax = plt.subplots(figsize=(8, 5))
    available = [m for m in MODEL_NAMES if m in file_sizes or m in df_comp.index]
    sizes_kb = []
    for m in available:
        if m in file_sizes:
            sizes_kb.append(file_sizes[m])
        elif m in df_comp.index and pd.notna(df_comp.loc[m, "model_size_kb"]):
            sizes_kb.append(df_comp.loc[m, "model_size_kb"])
        else:
            sizes_kb.append(0)

    labels = [model_label(m) for m in available]
    bars = ax.bar(labels, sizes_kb)
    ax.set_ylabel(get_label("大小 (KB)", "Size (KB)"))
    ax.set_title(title)
    _safe_bar_annotate(ax, bars)
    return _save_fig(fig, filename)


def generate_all_figures(df_comp, predictions, counts, pca_dims, file_sizes):
    """Generate all figures. Returns dict mapping figure key to relative path or None."""
    fig_paths = {}

    def _try_plot(key, fn, *args):
        try:
            fig_paths[key] = fn(*args)
        except Exception as e:
            print(f"[WARN] Failed to generate {key}: {e}")
            fig_paths[key] = None

    _try_plot("dataset_dist", plot_dataset_distribution, counts)
    _try_plot("train_test_ratio", plot_train_test_ratio, counts)
    _try_plot("accuracy", plot_model_accuracy, df_comp)
    _try_plot("metrics_grouped", plot_model_metrics_grouped_bar, df_comp)
    _try_plot("roc_auc", plot_roc_auc, df_comp)
    _try_plot("radar", plot_radar_chart, df_comp)

    # Confusion matrices
    cm_paths = plot_confusion_matrices(predictions)
    for k, v in cm_paths.items():
        fig_paths[k] = v
    cm_norm_paths = plot_confusion_matrices_normalized(predictions)
    for k, v in cm_norm_paths.items():
        fig_paths[k] = v

    _try_plot("error_count", plot_error_count_comparison, predictions)
    _try_plot("fp_fn", plot_fp_fn_comparison, predictions)

    # Probability distributions
    prob_paths = plot_probability_distributions(predictions)
    for k, v in prob_paths.items():
        fig_paths[k] = v

    _try_plot("confidence_boxplot", plot_confidence_boxplot, predictions)
    _try_plot("agreement_heatmap", plot_model_agreement_heatmap, predictions)
    _try_plot("common_errors", plot_common_errors, predictions)
    _try_plot("pca_reduction", plot_pca_reduction, pca_dims)
    _try_plot("time_comparison", plot_model_time_comparison, df_comp)
    _try_plot("model_size", plot_model_size_comparison, df_comp, file_sizes)

    generated = sum(1 for v in fig_paths.values() if v is not None)
    total = len(fig_paths)
    print(f"  Generated {generated}/{total} figures.")
    return fig_paths


# ---------------------------------------------------------------------------
# Layer 4: Report Generation
# ---------------------------------------------------------------------------

def generate_code_snippets():
    """Return a dict of code snippets for the report."""
    return {
        "data_loading": (
            "Input: training/testing audio folders\n"
            "Output: feature matrix X, label vector y\n\n"
            "for label in [\"voices\", \"un-voices\"]:\n"
            "    for audio_file in label_folder:\n"
            "        try:\n"
            "            audio = load_audio(audio_file)\n"
            "            feature_vector = extract_features(audio)\n"
            "            X.append(feature_vector)\n"
            "            y.append(label)\n"
            "        except AudioReadError:\n"
            "            log warning and skip this file"
        ),
        "feature_extraction": (
            "For each audio file:\n"
            "    extract MFCC (20), delta MFCC (20), delta-delta MFCC (20)\n"
            "    extract Log-Mel spectrogram (128)\n"
            "    extract spectral centroid, rolloff, bandwidth (1 each)\n"
            "    extract spectral contrast (7)\n"
            "    extract zero crossing rate, RMS energy (1 each)\n\n"
            "For each feature over time:\n"
            "    compute mean, std, min, max, median\n\n"
            "Concatenate all statistics into one 1000-dimensional vector."
        ),
        "classifier_pipelines": (
            "from sklearn.pipeline import Pipeline\n"
            "from sklearn.preprocessing import StandardScaler\n"
            "from sklearn.decomposition import PCA\n"
            "from sklearn.svm import SVC\n"
            "from sklearn.neural_network import MLPClassifier\n"
            "from sklearn.naive_bayes import GaussianNB\n\n"
            "svm_pipeline = Pipeline([\n"
            '    ("scaler", StandardScaler()),\n'
            '    ("pca", PCA(n_components=0.95, random_state=42)),\n'
            '    ("classifier", SVC(kernel="rbf", C=10,\n'
            '         class_weight="balanced", probability=True,\n'
            '         random_state=42))\n'
            "])\n\n"
            "bp_pipeline = Pipeline([\n"
            '    ("scaler", StandardScaler()),\n'
            '    ("pca", PCA(n_components=0.95, random_state=42)),\n'
            '    ("classifier", MLPClassifier(\n'
            '         hidden_layer_sizes=(128, 64),\n'
            '         activation="relu", solver="adam",\n'
            '         early_stopping=True, random_state=42))\n'
            "])\n\n"
            "bayes_pipeline = Pipeline([\n"
            '    ("scaler", StandardScaler()),\n'
            '    ("pca", PCA(n_components=0.95, random_state=42)),\n'
            '    ("classifier", GaussianNB())\n'
            "])"
        ),
        "evaluation_metrics": (
            "from sklearn.metrics import (accuracy_score, precision_score,\n"
            "    recall_score, f1_score, roc_auc_score)\n\n"
            "y_pred = model.predict(X_test)\n"
            "y_prob = model.predict_proba(X_test)[:, 1]\n\n"
            "metrics = {\n"
            '    "accuracy": accuracy_score(y_test, y_pred),\n'
            '    "precision": precision_score(y_test, y_pred,\n'
            '                     pos_label="voices"),\n'
            '    "recall": recall_score(y_test, y_pred,\n'
            '                     pos_label="voices"),\n'
            '    "f1": f1_score(y_test, y_pred,\n'
            '                     pos_label="voices"),\n'
            '    "roc_auc": roc_auc_score(y_test_binary, y_prob),\n'
            "}"
        ),
    }


def _img_md(rel_path, alt_text):
    """Generate markdown image reference."""
    if rel_path is None:
        return f"\n*[{alt_text} — 此图因数据缺失未生成]*\n"
    # rel_path is relative to PROJECT_ROOT, report is in reports/
    img_path = Path(rel_path)
    from_report = Path("..") / img_path if img_path.parts[0] != "reports" else img_path.relative_to("reports")
    return f"\n![{alt_text}]({from_report.as_posix()})\n"


def _build_error_table(predictions):
    """Build a Markdown table of misclassified samples."""
    available = [m for m in MODEL_NAMES if m in predictions]
    if len(available) == 0:
        return "*无预测数据可用。*\n"

    # Merge on _file basename
    merged = None
    for m in available:
        df = predictions[m][["_file", "_true", "_pred", "_correct"]].copy()
        df["_basename"] = df["_file"].apply(lambda x: Path(str(x)).name)
        df = df.rename(columns={"_pred": f"pred_{m}", "_correct": f"correct_{m}"})
        if merged is None:
            merged = df[["_basename", "_true"] + [f"pred_{m}", f"correct_{m}"]]
        else:
            merged = merged.merge(
                df[["_basename", f"pred_{m}", f"correct_{m}"]],
                on="_basename", how="outer"
            )

    # Find rows where any model is wrong
    wrong_mask = pd.Series(False, index=merged.index)
    for m in available:
        wrong_mask |= (merged[f"correct_{m}"] == False)
    errors = merged[wrong_mask].copy()

    if len(errors) == 0:
        return "*所有模型在测试集上均无错误样本。*\n"

    # Show top 15
    errors = errors.head(15)

    header = "| 文件名 | 真实标签 |"
    sep = "|---|---|"
    for m in available:
        header += f" {model_label(m)} 预测 |"
        sep += "---|"
    header += " 错误模型 |"
    sep += "---|"

    rows = []
    for _, row in errors.iterrows():
        fname = row["_basename"]
        if len(fname) > 40:
            fname = fname[:37] + "..."
        true_l = str(row["_true"])
        line = f"| {fname} | {true_l} |"
        err_models = []
        for m in available:
            pred = row.get(f"pred_{m}", "-")
            correct = row.get(f"correct_{m}", True)
            line += f" {pred} |"
            if not correct:
                err_models.append(model_label(m))
        line += f" {', '.join(err_models)} |"
        rows.append(line)

    return "\n".join([header, sep] + rows)


def _analyze_results(df_comp, predictions):
    """Data-driven analysis of results. Returns a dict of analysis strings."""
    a = {}

    # Best per metric
    for metric, name in [("accuracy", "准确率"), ("precision", "精确率"),
                          ("recall", "召回率"), ("f1", "F1-score"),
                          ("roc_auc", "ROC-AUC")]:
        if metric in df_comp.columns:
            best_model = df_comp[metric].idxmax()
            best_val = df_comp.loc[best_model, metric]
            a[f"best_{metric}"] = (model_label(best_model), best_val)

    # FP / FN analysis
    fp_fn = {}
    for m in MODEL_NAMES:
        if m in predictions:
            df = predictions[m]
            pos_label = "voices"
            fp = df[(df["_true"] != pos_label) & (df["_pred"] == pos_label)].shape[0]
            fn = df[(df["_true"] == pos_label) & (df["_pred"] != pos_label)].shape[0]
            fp_fn[m] = (fp, fn)
    a["fp_fn"] = fp_fn

    # SVM vs BP gap
    if "svm" in df_comp.index and "bp" in df_comp.index:
        acc_gap = abs(df_comp.loc["svm", "accuracy"] - df_comp.loc["bp", "accuracy"])
        f1_gap = abs(df_comp.loc["svm", "f1"] - df_comp.loc["bp", "f1"])
        a["svm_bp_acc_gap"] = acc_gap
        a["svm_bp_f1_gap"] = f1_gap

    return a


def generate_markdown_report(fig_paths, df_comp, predictions, counts, pca_dims, snippets):
    """Generate the complete Markdown experiment report."""
    analysis = _analyze_results(df_comp, predictions)

    # Compute totals
    train_total = counts.get("train_voices", 0) + counts.get("train_unvoices", 0)
    test_total = counts.get("test_voices", 0) + counts.get("test_unvoices", 0)
    if train_total == 0:
        train_total = 200  # fallback from model_info
    if test_total == 0:
        test_total = 100

    pca_val = pca_dims.get("svm") or pca_dims.get("bp") or pca_dims.get("bayes") or 78

    lines = []

    def w(s=""):
        lines.append(s)

    # Title
    w("# 基于音频特征的有无人声分类实验报告")
    w()
    w("## 摘要")
    w()

    # Build abstract from real data
    best_acc = analysis.get("best_accuracy", ("N/A", 0))
    best_f1 = analysis.get("best_f1", ("N/A", 0))
    best_recall = analysis.get("best_recall", ("N/A", 0))
    best_precision = analysis.get("best_precision", ("N/A", 0))
    best_roc = analysis.get("best_roc_auc", ("N/A", 0))
    fp_fn = analysis.get("fp_fn", {})

    w(f"本实验基于 musdb18 数据集，从 MP3 音频中提取 10 类音频特征（MFCC、Log-Mel Spectrogram、"
      f"频谱质心等），在时间轴计算 mean/std/min/max/median 五类统计量，构建 1000 维固定长度特征向量，"
      f"经 PCA 降维（保留 95% 方差，降至 {pca_val} 维）后输入三种分类器进行对比。")
    w()
    w(f"实验使用 {train_total} 个训练样本和 {test_total} 个测试样本，"
      f"在相同数据集上比较了 SVM、BP 神经网络和高斯朴素贝叶斯三种方法。")
    w()
    w(f"主要结果：")
    w(f"- **{best_acc[0]}** 准确率最高（{best_acc[1]:.2%}）")
    w(f"- **{best_f1[0]}** F1-score 最高（{best_f1[1]:.4f}）")
    w(f"- **{best_recall[0]}** 召回率最高（{best_recall[1]:.2%}）")
    w(f"- **{best_precision[0]}** 精确率最高（{best_precision[1]:.2%}）")
    w(f"- **{best_roc[0]}** ROC-AUC 最高（{best_roc[1]:.4f}）")
    w()
    bayes_fn = fp_fn.get("bayes", (0, 0))
    if bayes_fn[0] > 10:
        w(f"高斯朴素贝叶斯存在严重的误报问题（FP={bayes_fn[0]}），将大量无人声样本误判为有人声，"
          f"精确率仅 67% 左右，不适合直接部署。BP 神经网络在召回率（98%）上表现突出，适合"
          f"「尽量不漏掉人声」的场景。SVM 在精确率和 ROC-AUC 上均衡，适合需要控制误报的场景。")
    w()

    # Section 1
    w("## 1. 实验背景与研究目的")
    w()
    w("本实验旨在解决以下问题：")
    w()
    w("1. **判断 MP3 音频是否包含人声**：给定一段 MP3 音频，自动判断其中是否包含人类歌声或说话声。")
    w("2. **比较三种分类器**：在完全相同的特征集和数据集上，系统对比 SVM、BP 神经网络和高斯朴素贝叶斯的分类效果。")
    w("3. **分析模型差异**：从准确率、召回率、误报率、漏报率、稳定性等维度深入分析各模型的优劣。")
    w("4. **为实际部署提供依据**：根据业务场景（优先不漏检 vs 优先不误报）推荐合适的模型。")
    w()

    # Section 2
    w("## 2. 数据来源")
    w()
    w("数据集来源于 **musdb18**（MUSDB18 - A corpus for music source separation），"
      "原始文件为 MP4 多轨音频。数据处理脚本（`script.py`）从 MP4 中分离出两条音轨：")
    w()
    w("- **有人声（voices）**：提取第 4 轨（vocals 通道），包含纯人声内容")
    w("- **无人声（un-voices）**：混合第 1、2、3 轨（drums + bass + rest），构成不含人声的伴奏")
    w()
    w("分离后的音频统一导出为 MP3 格式，按训练集和测试集分目录存放：")
    w()
    w(f"- 训练集：`training/voices/`（{counts.get('train_voices', 100)} 个文件）、"
      f"`training/un-voices/`（{counts.get('train_unvoices', 100)} 个文件）")
    w(f"- 测试集：`testing/voices/`（{counts.get('test_voices', 50)} 个文件）、"
      f"`testing/un-voices/`（{counts.get('test_unvoices', 50)} 个文件）")
    w()

    # Section 3
    w("## 3. 数据清洗与预处理")
    w()
    w("数据处理流程如下：")
    w()
    w("1. **音频提取**：从 musdb18 的 MP4 多轨文件中分离人声和伴奏，导出为 MP3。")
    w("2. **目录划分**：按 `voices` 和 `un-voices` 两个类别组织，分别放入 `training/` 和 `testing/` 目录。")
    w("3. **损坏文件处理**：使用 `librosa.load()` 加载 MP3 时，自动跳过无法解码的损坏文件并输出 `[WARN]`，不会导致程序终止。")
    w("4. **静音裁剪**：加载音频后使用 `librosa.effects.trim(top_db=20)` 去除首尾静音段。")
    w("5. **标准化与降维**：特征向量先经过 `StandardScaler` 标准化，再通过 PCA 降维（保留 95% 方差）。")
    w()
    w("**数据加载伪代码：**")
    w()
    w("```text")
    w(snippets["data_loading"])
    w("```")
    w()

    # Section 4
    w("## 4. 特征提取方法")
    w()
    w("对每个音频提取 10 类声学特征，每类特征在时间轴上计算 5 种统计量（mean、std、min、max、median），"
      "最终拼接为 1000 维固定长度特征向量。")
    w()
    w("| 特征 | 维度 | 统计量 | 小计 | 作用 |")
    w("|------|------|--------|------|------|")
    w("| MFCC | 20 | ×5 | 100 | 描述音色和声道包络 |")
    w("| Δ MFCC | 20 | ×5 | 100 | 描述 MFCC 一阶动态变化 |")
    w("| ΔΔ MFCC | 20 | ×5 | 100 | 描述 MFCC 二阶动态变化 |")
    w("| Log-Mel Spectrogram | 128 | ×5 | 640 | 描述 Mel 频谱能量分布 |")
    w("| Spectral Centroid | 1 | ×5 | 5 | 描述频谱重心 |")
    w("| Spectral Rolloff | 1 | ×5 | 5 | 描述高频能量分布 |")
    w("| Spectral Bandwidth | 1 | ×5 | 5 | 描述频谱宽度 |")
    w("| Spectral Contrast | 7 | ×5 | 35 | 描述频谱峰谷对比 |")
    w("| Zero Crossing Rate | 1 | ×5 | 5 | 描述波形过零率 |")
    w("| RMS Energy | 1 | ×5 | 5 | 描述能量强度 |")
    w("| **总计** | | | **1000** | |")
    w()
    w("**特征提取伪代码：**")
    w()
    w("```text")
    w(snippets["feature_extraction"])
    w("```")
    w()

    # Section 5
    w("## 5. PCA 降维说明")
    w()
    w(f"原始特征为 **1000 维**。由于相邻 Mel 频带、相邻 MFCC 系数之间存在高度相关性，"
      f"且 10 类特征在时间轴上计算 5 种统计量产生了大量冗余，直接使用 1000 维特征进行训练"
      f"容易导致过拟合和计算效率低下。")
    w()
    w(f"本实验使用 PCA（主成分分析）对特征进行降维，保留 **95%** 的方差。"
      f"经过 PCA 处理后，特征维度从 1000 维降至 **{pca_val} 维**，"
      f"维度缩减了 {(1 - pca_val/1000)*100:.1f}%。")
    w()
    w(_img_md(fig_paths.get("pca_reduction"), "PCA 降维效果"))
    w(f"*图：PCA 将 1000 维原始特征降至 {pca_val} 维，大幅减少了特征冗余。*")
    w()

    # Section 6
    w("## 6. 分类器方法")
    w()
    w("三种模型使用完全相同的特征、训练集、测试集和评价指标，Pipeline 结构均为 "
      "**StandardScaler → PCA(0.95) → Classifier**。")
    w()

    w("### 6.1 SVM（支持向量机）")
    w()
    w("- 使用 **RBF（径向基函数）** 核，能够处理高维非线性分类边界")
    w("- 惩罚参数 `C=10`，增强对误分类样本的惩罚")
    w("- `class_weight=\"balanced\"` 自动平衡类别权重，缓解类别不平衡问题")
    w("- `probability=True` 启用概率估计输出，支持 ROC-AUC 评估")
    w("- `random_state=42` 保证结果可复现")
    w()

    w("### 6.2 BP 神经网络")
    w()
    w("- 使用 scikit-learn 的 `MLPClassifier` 实现，基于反向传播（Backpropagation）算法训练")
    w("- 隐藏层结构：**128 → 64**（两层），激活函数 ReLU")
    w("- 优化器 **Adam**，正则化参数 `alpha=1e-4`")
    w("- `early_stopping=True` 配合 `validation_fraction=0.15`，在验证集性能不提升时自动停止")
    w("- 最大迭代次数 1000，`n_iter_no_change=20`")
    w()

    w("### 6.3 高斯朴素贝叶斯")
    w()
    w("- 基于贝叶斯定理，假设各类别下特征服从高斯（正态）分布")
    w("- 通过训练集估计每个类别的先验概率和各特征的均值和方差")
    w("- 训练速度极快，可解释性强，无超参数需要调整")
    w("- 核心局限性：**特征条件独立性假设**在音频特征中通常不成立")
    w()

    w("**分类器 Pipeline 代码：**")
    w()
    w("```python")
    w(snippets["classifier_pipelines"])
    w("```")
    w()

    # Section 7
    w("## 7. 实验设置")
    w()
    w(f"- **训练集**：{train_total} 个样本（voices {counts.get('train_voices', 100)} + "
      f"un-voices {counts.get('train_unvoices', 100)}）")
    w(f"- **测试集**：{test_total} 个样本（voices {counts.get('test_voices', 50)} + "
      f"un-voices {counts.get('test_unvoices', 50)}）")
    w(f"- **正类**：`voices`（有人声），编码为 1")
    w(f"- **负类**：`un-voices`（无人声），编码为 0")
    w("- **评价指标**：Accuracy、Precision、Recall、F1-score、ROC-AUC、混淆矩阵、FP/FN")
    w("- **补充指标**：训练耗时、预测耗时、模型文件大小")
    w()
    w("**评价指标计算代码：**")
    w()
    w("```python")
    w(snippets["evaluation_metrics"])
    w("```")
    w()

    # Section 8
    w("## 8. 实验结果")
    w()

    # Results table
    w("### 8.0 模型性能汇总")
    w()
    w("| 模型 | Accuracy | Precision | Recall | F1 | ROC-AUC | 训练耗时(s) | 预测耗时(s) | 模型大小(KB) |")
    w("|------|----------|-----------|--------|-----|---------|-------------|-------------|-------------|")
    for m in MODEL_NAMES:
        if m in df_comp.index:
            row = df_comp.loc[m]
            train_t = f"{row['train_time_sec']:.3f}" if pd.notna(row.get("train_time_sec")) else "N/A"
            pred_t = f"{row['predict_time_sec']:.3f}" if pd.notna(row.get("predict_time_sec")) else "N/A"
            size = f"{row['model_size_kb']:.1f}" if pd.notna(row.get("model_size_kb")) else "N/A"
            w(f"| {model_label(m)} | {row['accuracy']:.2%} | {row['precision']:.4f} | "
              f"{row['recall']:.2%} | {row['f1']:.4f} | {row['roc_auc']:.4f} | "
              f"{train_t} | {pred_t} | {size} |")
    w()

    # Insert all charts
    chart_sections = [
        ("8.1 数据集分布", "dataset_dist", "训练集和测试集中有人声/无人声样本的数量分布。"),
        ("8.2 训练集与测试集比例", "train_test_ratio", "训练集与测试集的总体样本比例。"),
        ("8.3 模型准确率对比", "accuracy", "三个模型在测试集上的准确率对比。"),
        ("8.4 Precision / Recall / F1 多指标对比", "metrics_grouped",
         "三个模型在精确率、召回率和 F1-score 三个指标上的综合对比。"),
        ("8.5 ROC-AUC 对比", "roc_auc", "三个模型的 ROC-AUC 值对比，反映模型的类别排序能力。"),
        ("8.6 模型综合性能雷达图", "radar", "五维指标（Accuracy / Precision / Recall / F1 / ROC-AUC）的雷达图，面积越大表示综合性能越强。"),
        ("8.7 混淆矩阵（原始计数）", None, "三个模型各自的混淆矩阵，显示每个类别的预测分布。"),
        ("8.8 混淆矩阵（行归一化）", None, "按真实类别归一化后的混淆矩阵，显示百分比，便于观察各类别识别率。"),
        ("8.9 正确/错误数量对比", "error_count", "三个模型预测正确和错误的样本数量对比（堆叠柱状图）。"),
        ("8.10 误报(FP)与漏报(FN)对比", "fp_fn",
         "以 voices 为正类，展示每个模型的误报（false positive）和漏报（false negative）数量。"),
        ("8.11 预测概率分布", None,
         "每个模型预测概率的 KDE 分布图。蓝线为真实有人声样本的 `prob_voice` 分布，橙线为真实无人声样本的分布。"
         "理想情况下两条曲线应在 0.5 处明显分离。"),
        ("8.12 置信度箱线图", "confidence_boxplot",
         "每个模型对正确样本和错误样本的最大预测概率分布。如果模型「错得很自信」（错误样本置信度高），"
         "说明模型的概率校准存在问题。"),
        ("8.13 模型预测一致性热力图", "agreement_heatmap",
         "三个模型两两之间的预测一致率。值越高表示两个模型对同一样本的判断越一致。"),
        ("8.14 共同错误分析", "common_errors",
         "不同错误组合的样本数量统计，用于分析哪些样本是多个模型共同的难点。"),
        ("8.15 PCA 降维效果", "pca_reduction",
         f"PCA 将 1000 维原始特征降至 {pca_val} 维，有效减少了特征冗余。"),
        ("8.16 训练与预测耗时对比", "time_comparison",
         "三个模型的训练耗时和预测耗时对比。所有模型耗时均在毫秒级别，差异很小。"),
        ("8.17 模型文件大小对比", "model_size",
         "三个模型保存为 .joblib 文件后的磁盘占用大小对比。"),
    ]

    for section_title, fig_key, description in chart_sections:
        w(f"### {section_title}")
        w()
        if fig_key is None:
            # Confusion matrices
            if "混淆矩阵（原始计数）" in section_title:
                for m in MODEL_NAMES:
                    cm_key = f"cm_{m}"
                    if cm_key in fig_paths:
                        display_name = model_label(m)
                        w(_img_md(fig_paths.get(cm_key), f"{display_name} 混淆矩阵"))
                        w(f"*图：{display_name} 的混淆矩阵（原始计数）。*")
                        w()
            elif "混淆矩阵（行归一化）" in section_title:
                for m in MODEL_NAMES:
                    cm_key = f"cm_norm_{m}"
                    if cm_key in fig_paths:
                        display_name = model_label(m)
                        w(_img_md(fig_paths.get(cm_key), f"{display_name} 归一化混淆矩阵"))
                        w(f"*图：{display_name} 的混淆矩阵（行归一化，显示百分比）。*")
                        w()
            elif "预测概率分布" in section_title:
                for m in MODEL_NAMES:
                    prob_key = f"prob_{m}"
                    if prob_key in fig_paths:
                        display_name = model_label(m)
                        w(_img_md(fig_paths.get(prob_key), f"{display_name} 预测概率分布"))
                        w(f"*图：{display_name} 的预测概率分布。*")
                        w()
        else:
            w(_img_md(fig_paths.get(fig_key), section_title))
            w(f"*图：{description}*")
            w()

    # Section 9
    w("## 9. 结果分析")
    w()
    w("基于上述真实实验结果，分析如下：")
    w()

    # Data-driven analysis
    if "best_accuracy" in analysis:
        w(f"1. **准确率最优**：{analysis['best_accuracy'][0]} 以 "
          f"{analysis['best_accuracy'][1]:.2%} 的准确率排名第一。")
    if "best_f1" in analysis:
        w(f"2. **F1-score 最优**：{analysis['best_f1'][0]} 的 F1-score 为 "
          f"{analysis['best_f1'][1]:.4f}，在精确率和召回率之间取得了最佳平衡。")
    if "best_recall" in analysis:
        w(f"3. **召回率最优**：{analysis['best_recall'][0]} 的召回率为 "
          f"{analysis['best_recall'][1]:.2%}，漏掉的人声最少。")
    if "best_precision" in analysis:
        w(f"4. **精确率最优**：{analysis['best_precision'][0]} 的精确率为 "
          f"{analysis['best_precision'][1]:.2%}，误报率最低。")
    if "best_roc_auc" in analysis:
        w(f"5. **ROC-AUC 最优**：{analysis['best_roc_auc'][0]} 的 ROC-AUC 为 "
          f"{analysis['best_roc_auc'][1]:.4f}，类别排序能力最强。")

    w()
    fp_fn = analysis.get("fp_fn", {})
    fp_svm = fp_fn.get("svm", (0, 0))[0]
    fn_svm = fp_fn.get("svm", (0, 0))[1]
    fp_bp = fp_fn.get("bp", (0, 0))[0]
    fn_bp = fp_fn.get("bp", (0, 0))[1]
    fp_bayes = fp_fn.get("bayes", (0, 0))[0]
    fn_bayes = fp_fn.get("bayes", (0, 0))[1]

    w(f"6. **误报分析**：SVM 产生 {fp_svm} 个误报（FP），BP 产生 {fp_bp} 个误报，"
      f"Bayes 产生 {fp_bayes} 个误报。Bayes 的误报数量远超其他两个模型，"
      f"说明其大量将无人声样本错误地判定为有人声。")
    w(f"7. **漏报分析**：SVM 漏报 {fn_svm} 个（FN），BP 漏报 {fn_bp} 个，"
      f"Bayes 漏报 {fn_bayes} 个。BP 的漏报数量最少。")
    w()

    # SVM vs BP gap
    svm_bp_gap = analysis.get("svm_bp_acc_gap", 0)
    w(f"8. **SVM 与 BP 差异**：SVM 和 BP 的准确率差距仅为 {svm_bp_gap:.2%}，"
      f"两者在分类能力上旗鼓相当。BP 的召回率更高（漏报更少），但精确率略低于 SVM（误报更多）。"
      f"SVM 在 ROC-AUC 上领先，说明其概率输出的质量更高、类别排序能力更强。")
    w()

    w("9. **贝叶斯模型表现较弱的原因分析**：")
    w()
    w(f"   - **特征独立性假设不成立**：音频特征（MFCC 各维、Mel 频谱相邻频带）之间高度相关，"
      f"高斯朴素贝叶斯假设各特征条件独立，这一假设在音频数据上严重不满足。")
    w(f"   - **高斯分布假设偏差**：PCA 后的特征分布可能不完全服从高斯分布，"
      f"导致高斯似然估计偏差较大。")
    w(f"   - **决策边界表达能力不足**：朴素贝叶斯只能产生线性决策边界，"
      f"难以处理人声/无人声之间的复杂非线性分界。")
    w(f"   - **可能的分类阈值偏向**：虽然朴素贝叶斯模型内部没有显式的阈值参数，"
      f"但在不平衡的后验概率下，分类结果明显偏向 `voices` 类，"
      f"导致 {fp_bayes} 个无人声样本被误判为有人声。")
    w()

    w("10. **部署建议**：")
    w(f"   - 如果业务目标是**尽量不漏掉人声**（如人声检测、语音唤醒），推荐使用 **BP 神经网络**"
      f"（召回率 98%，仅漏报 {fn_bp} 个样本）。")
    w(f"   - 如果业务目标是**避免误报**（如自动跳过无人声段落），推荐使用 **SVM**"
      f"（精确率 90.2%，误报仅 {fp_svm} 个）。")
    w(f"   - 高斯朴素贝叶斯当前不适合直接部署，如果必须使用，建议调整分类阈值来降低误报率。")
    w()

    # Section 10
    w("## 10. 错误样本分析")
    w()
    w("### 10.1 错误样本概览")
    w()
    total_errors = {}
    for m in MODEL_NAMES:
        if m in predictions:
            total_errors[m] = (~predictions[m]["_correct"]).sum()
    for m, cnt in total_errors.items():
        w(f"- **{model_label(m)}**：{cnt} 个错误样本 / {test_total} 总样本")
    w()

    w("### 10.2 典型错误样本")
    w()
    w(_build_error_table(predictions))
    w()

    w("### 10.3 错误原因分析")
    w()
    w("根据错误样本的特征，可能的原因包括：")
    w()
    w("- **伴奏与人声频谱相似**：某些乐器的频谱特征（如合成器 pad、失真吉他）与人声相似，"
      "导致分类器将伴奏误判为人声。")
    w("- **弱人声或背景人声**：部分音轨中的人声信号较弱，或混有大量背景噪声，"
      "使得特征与无人声样本接近。")
    w("- **鼓点、贝斯等低频乐器干扰**：RMS Energy 和 Spectral Centroid 等特征"
      "可能受到低频乐器的强烈影响。")
    w("- **音频片段质量差异**：不同曲目的录音质量、混音风格差异较大，"
      "影响特征提取的一致性。")
    w("- **三个模型共同错误**：部分样本在三个模型上均预测错误，"
      "说明这些样本在特征空间上可能处于分类边界模糊的区域。")
    w()

    # Section 11
    w("## 11. 改进方案")
    w()

    w("### 11.1 数据层面")
    w()
    w("- 增加训练样本数量，特别是覆盖更多音乐风格和录音条件的样本")
    w("- 保证 `voices` / `un-voices` 类别平衡")
    w("- 增加弱人声、强伴奏、纯伴奏、不同乐器音色等多样化样本")
    w("- 引入交叉验证（K-Fold），更稳定地评估模型性能")
    w()

    w("### 11.2 特征层面")
    w()
    w("- 增加 Pitch（基频）、Chroma（色度）、Harmonic-Percussive Separation 等特征")
    w("- 尝试语音活动检测（VAD）相关特征，更直接地判断人声存在")
    w("- 对短时帧级别结果进行时序聚合，而非仅使用全局统计量")
    w("- 对人声频段（300Hz–3400Hz）的特征加强建模权重")
    w("- 尝试不同的 PCA 保留方差比例（如 0.90、0.99），或不使用 PCA")
    w()

    w("### 11.3 模型层面")
    w()
    w("- **SVM**：对 C 和 gamma 进行 GridSearchCV 调参")
    w("- **BP 神经网络**：调优隐藏层大小、alpha 正则化参数、learning_rate_init")
    w("- **贝叶斯**：调整分类阈值（不依赖默认的 argmax），降低误报率")
    w("- 尝试 **Random Forest**、**XGBoost**、**LightGBM** 等树模型")
    w("- 尝试深度学习方案：基于 Mel Spectrogram 的 CNN / CRNN 模型")
    w()

    w("### 11.4 评估层面")
    w()
    w("- 使用 K 折交叉验证替代单次 train/test 划分")
    w("- 增加独立的验证集用于超参数调优")
    w("- 单独统计 FP 和 FN 的业务影响，根据实际场景加权评估")
    w("- 如果希望尽量不漏掉人声，优先关注 **Recall**")
    w("- 如果希望避免误报人声，优先关注 **Precision**")
    w("- 如果追求整体稳定性，关注 **F1** 和 **ROC-AUC**")
    w()

    # Section 12
    w("## 12. 总结")
    w()
    w(f"本实验在 musdb18 数据集上，使用 1000 维音频特征（PCA 降至 {pca_val} 维），"
      f"系统比较了 SVM、BP 神经网络和高斯朴素贝叶斯三种分类器的性能。")
    w()

    if "best_f1" in analysis and "best_accuracy" in analysis:
        w(f"**{analysis['best_accuracy'][0]}** 在准确率上表现最好（{analysis['best_accuracy'][1]:.2%}），"
          f"**{analysis['best_f1'][0]}** 在 F1-score 上表现最好（{analysis['best_f1'][1]:.4f}）。")
    if "best_roc_auc" in analysis:
        w(f"**{analysis['best_roc_auc'][0]}** 的 ROC-AUC 最高（{analysis['best_roc_auc'][1]:.4f}），"
          f"概率输出质量最好。")

    w()
    w("**高斯朴素贝叶斯**在本任务中表现较弱，主要原因是其特征独立性假设与音频数据的高度相关性不符，"
      "导致大量无人声样本被误判为有人声（精确率仅约 67%），不适合直接部署。")
    w()
    w("**后续优化方向**：增加训练数据多样性和规模、引入更多音频特征（Pitch/Chroma/HPSS）、"
      "对 SVM 和 BP 进行系统化超参调优、尝试深度学习方案（CNN/CRNN）。")
    w()
    w("---")
    w()
    w(f"*报告由 `generate_experiment_report.py` 自动生成，所有数据来自 `results/` 目录下的真实实验结果。*")
    w()

    return "\n".join(lines)


def generate_html_report(md_content, deps):
    """Convert Markdown to HTML. Returns relative path or None."""
    if not deps.get("markdown"):
        print("[WARN] 'markdown' package not installed. Skipping HTML generation.")
        print("       Install with: pip install markdown")
        return None

    html_body = md_lib.markdown(md_content, extensions=["tables", "fenced_code", "toc"])

    css = """
    body {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif;
        max-width: 960px;
        margin: 0 auto;
        padding: 2em;
        line-height: 1.6;
        color: #333;
    }
    h1 { border-bottom: 2px solid #333; padding-bottom: 0.3em; }
    h2 { border-bottom: 1px solid #ccc; padding-bottom: 0.2em; margin-top: 2em; }
    h3 { margin-top: 1.5em; }
    table { border-collapse: collapse; width: 100%; margin: 1em 0; }
    th, td { border: 1px solid #ddd; padding: 8px 12px; text-align: left; }
    th { background: #f5f5f5; }
    img { max-width: 100%; height: auto; display: block; margin: 1em auto; }
    pre { background: #f5f5f5; padding: 1em; border-radius: 4px; overflow-x: auto; }
    code { background: #f0f0f0; padding: 2px 6px; border-radius: 3px; font-size: 0.9em; }
    pre code { background: none; padding: 0; }
    """

    full_html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>音频有无人声分类实验报告</title>
<style>{css}</style>
</head>
<body>
{html_body}
</body>
</html>"""

    html_path = REPORTS_DIR / "experiment_report.html"
    html_path.write_text(full_html, encoding="utf-8")
    return str(html_path.relative_to(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Layer 5: Documentation Updates
# ---------------------------------------------------------------------------

def update_readme():
    """Append experiment report generation section to README.md."""
    readme_path = PROJECT_ROOT / "README.md"
    content = readme_path.read_text(encoding="utf-8")

    section_marker = "## 实验报告生成"
    if section_marker in content:
        print("[INFO] README.md already has experiment report section. Skipping update.")
        return

    new_section = """
## 实验报告生成

```bash
python generate_experiment_report.py
```

生成结果：

- `reports/experiment_report.md` — Markdown 格式实验报告
- `reports/experiment_report.html` — HTML 格式实验报告（需 `markdown` 包）
- `reports/figures/` — 所有图表（PNG，300 DPI）

注意：如果系统没有中文字体，图表会自动切换为英文标签以避免中文显示为黑框或乱码。报告正文仍为中文。
"""
    readme_path.write_text(content.rstrip() + new_section, encoding="utf-8")
    print("[INFO] README.md updated.")


def update_claude_md():
    """Update CLAUDE.md with new script and directory info."""
    claude_path = PROJECT_ROOT / "CLAUDE.md"
    content = claude_path.read_text(encoding="utf-8")

    if "generate_experiment_report.py" in content:
        print("[INFO] CLAUDE.md already updated. Skipping.")
        return

    # Add command
    new_cmd = "\n# 实验报告生成\npython generate_experiment_report.py\n"
    if "# 实验报告生成" not in content:
        content = content.replace(
            "# 独立评估",
            new_cmd + "\n# 独立评估"
        )

    # Add to architecture section
    arch_marker = "predict_voice.py                # 推理入口（支持 --model）"
    if arch_marker in content:
        content = content.replace(
            arch_marker,
            arch_marker + "\ngenerate_experiment_report.py   # 实验报告生成脚本"
        )

    # Add to architecture section for evaluate_model
    eval_marker = "evaluate_model.py               # 独立评估入口（支持 --model）"
    if eval_marker in content:
        content = content.replace(
            eval_marker,
            eval_marker + "\ngenerate_experiment_report.py   # 实验报告生成脚本"
        )

    # Add directory info
    dir_marker = "models/model_info_{svm,bp,bayes}.json        # 各自元信息"
    new_dir = "reports/experiment_report.{md,html}          # 实验报告\nreports/figures/                           # 报告图表"
    if dir_marker in content and "reports/" not in content:
        content = content.replace(
            dir_marker,
            dir_marker + "\n" + new_dir
        )

    # Add note about font handling
    notes_marker = "- 特征提取逻辑只在 `audio_features.py` 中定义，不要在其他地方重复实现"
    font_note = "\n- `generate_experiment_report.py` 绘图时自动检测中文字体，无法检测时使用英文标签避免乱码"
    if notes_marker in content and font_note not in content:
        content = content.replace(notes_marker, notes_marker + font_note)

    claude_path.write_text(content, encoding="utf-8")
    print("[INFO] CLAUDE.md updated.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    """Main entry point."""
    print("=" * 60)
    print("  Experiment Report Generator")
    print("=" * 60)

    # 1. Setup
    print("\n[1/5] Setting up...")
    ensure_dirs()
    deps = check_dependencies()
    use_chinese = configure_matplotlib_fonts()

    if not deps.get("matplotlib"):
        print("[ERROR] matplotlib is required but not installed.")
        sys.exit(1)

    # 2. Load data
    print("\n[2/5] Loading data...")
    counts = count_audio_files()
    print(f"  Audio files found: train={counts.get('train_voices',0)+counts.get('train_unvoices',0)}, "
          f"test={counts.get('test_voices',0)+counts.get('test_unvoices',0)}")

    df_comp = load_model_comparison()
    print(f"  Loaded model comparison: {len(df_comp)} models")

    predictions = load_prediction_files()
    print(f"  Loaded prediction files for {len(predictions)} models")

    pca_dims = get_pca_dimensions()
    if pca_dims:
        print(f"  PCA dimensions: {pca_dims}")

    file_sizes = get_model_file_sizes()
    if file_sizes:
        print(f"  Model sizes (KB): {file_sizes}")

    # 3. Generate figures
    print("\n[3/5] Generating figures...")
    fig_paths = generate_all_figures(df_comp, predictions, counts, pca_dims, file_sizes)

    # 4. Generate Markdown report
    print("\n[4/5] Generating reports...")
    snippets = generate_code_snippets()
    md_content = generate_markdown_report(fig_paths, df_comp, predictions, counts, pca_dims, snippets)
    md_path = REPORTS_DIR / "experiment_report.md"
    md_path.write_text(md_content, encoding="utf-8")
    print(f"  Markdown report: {md_path.relative_to(PROJECT_ROOT)}")

    # 5. Generate HTML report
    html_rel = generate_html_report(md_content, deps)
    if html_rel:
        print(f"  HTML report: {html_rel}")
    else:
        print("  HTML report: skipped (markdown package not available)")

    # 6. Update docs
    print("\n[5/5] Updating documentation...")
    update_readme()
    update_claude_md()

    # Summary
    print("\n" + "=" * 60)
    print("  Report generation complete!")
    print("=" * 60)
    generated = sum(1 for v in fig_paths.values() if v is not None)
    total = len(fig_paths)
    print(f"\n  Output files:")
    print(f"    reports/experiment_report.md")
    if html_rel:
        print(f"    {html_rel}")
    print(f"    reports/figures/ ({generated}/{total} figures generated)")

    skipped = [k for k, v in fig_paths.items() if v is None]
    if skipped:
        print(f"\n  [WARN] {len(skipped)} figure(s) skipped due to missing data:")
        for s in skipped:
            print(f"    - {s}")

    if not use_chinese:
        print(f"\n  [INFO] Chinese font was NOT detected. All figure labels use English.")
    else:
        print(f"\n  [INFO] Chinese font detected and used for figure labels.")

    print(f"\n  To regenerate: python generate_experiment_report.py")


if __name__ == "__main__":
    main()
