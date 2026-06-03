"""
Unified model factory for voice classification.

Creates StandardScaler + PCA + classifier pipelines for SVM, BP, and Bayes.
"""

from sklearn.decomposition import PCA
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

MODEL_DISPLAY_NAMES = {
    "svm": "SVM",
    "bp": "BP 神经网络",
    "bayes": "高斯朴素贝叶斯",
}


def get_available_models():
    return ["svm", "bp", "bayes"]


def create_model(model_name: str) -> Pipeline:
    """Create a classification pipeline for the given model name.

    Args:
        model_name: one of "svm", "bp", "bayes".

    Returns:
        sklearn Pipeline with steps: scaler → pca → classifier.
    """
    if model_name == "svm":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=0.95, random_state=42)),
            ("classifier", SVC(
                kernel="rbf",
                C=10,
                gamma="scale",
                class_weight="balanced",
                probability=True,
                random_state=42,
            )),
        ])
    elif model_name == "bp":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=0.95, random_state=42)),
            ("classifier", MLPClassifier(
                hidden_layer_sizes=(128, 64),
                activation="relu",
                solver="adam",
                alpha=1e-4,
                learning_rate_init=1e-3,
                max_iter=1000,
                early_stopping=True,
                validation_fraction=0.15,
                n_iter_no_change=20,
                random_state=42,
            )),
        ])
    elif model_name == "bayes":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=0.95, random_state=42)),
            ("classifier", GaussianNB()),
        ])
    else:
        raise ValueError(
            f"Unknown model: {model_name!r}. "
            f"Available: {get_available_models()}"
        )
