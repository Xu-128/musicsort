"""
Predict whether a single MP3 file contains human voice.

Usage:
    python predict_voice.py path/to/audio.mp3                  # default: SVM
    python predict_voice.py path/to/audio.mp3 --model svm
    python predict_voice.py path/to/audio.mp3 --model bp
    python predict_voice.py path/to/audio.mp3 --model bayes

Requires trained model files at models/voice_{name}_pipeline.joblib.
"""

import argparse
import sys
from pathlib import Path

from joblib import load

from audio_features import extract_features
from model_factory import MODEL_DISPLAY_NAMES


def main():
    parser = argparse.ArgumentParser(
        description="Predict whether an MP3 file contains human voice."
    )
    parser.add_argument(
        "file_path",
        help="Path to the MP3 file to classify.",
    )
    parser.add_argument(
        "--model",
        choices=["svm", "bp", "bayes"],
        default="svm",
        help="Model to use for prediction (default: svm).",
    )
    args = parser.parse_args()

    if not Path(args.file_path).exists():
        print(f"Error: file not found: {args.file_path}")
        sys.exit(1)

    # Load model
    model_dir = Path(__file__).resolve().parent / "models"
    model_path = model_dir / f"voice_{args.model}_pipeline.joblib"
    if not model_path.exists():
        print(f"[ERROR] Model file not found: {model_path}")
        print("Please run: python train_compare_classifiers.py")
        sys.exit(1)

    pipeline = load(model_path)

    # Extract features
    print(f"Model: {MODEL_DISPLAY_NAMES[args.model]}")
    print(f"Extracting features from: {args.file_path}")
    try:
        features = extract_features(args.file_path)
    except Exception as e:
        print(f"Error extracting features: {e}")
        sys.exit(1)

    # Predict
    proba = pipeline.predict_proba([features])[0]
    pred = int(pipeline.predict([features])[0])

    label_names = {0: "un-voices (no human voice)", 1: "voices (human voice)"}
    print(f"\nPrediction: {label_names[pred]}")
    print(f"  Probability (un-voice): {proba[0]:.4f}")
    print(f"  Probability (voice):    {proba[1]:.4f}")


if __name__ == "__main__":
    main()
