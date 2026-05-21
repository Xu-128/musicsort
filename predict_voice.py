"""
Predict whether a single MP3 file contains human voice.

Usage:
    python predict_voice.py path/to/audio.mp3

Requires a trained model at models/voice_svm_pipeline.joblib.
"""

import sys
from pathlib import Path

from joblib import load

from audio_features import extract_features

LABEL_NAMES = {0: "un-voices (no human voice)", 1: "voices (human voice)"}


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: python predict_voice.py <path/to/audio.mp3>")
        sys.exit(1)

    file_path = sys.argv[1]
    if not Path(file_path).exists():
        print(f"Error: file not found: {file_path}")
        sys.exit(1)

    # Load model
    model_dir = Path(__file__).resolve().parent / "models"
    model_path = model_dir / "voice_svm_pipeline.joblib"
    if not model_path.exists():
        print(f"Error: model not found at {model_path}")
        print("Run train_voice_classifier.py first to train and save the model.")
        sys.exit(1)

    pipeline = load(model_path)

    # Extract features
    print(f"Extracting features from: {file_path}")
    try:
        features = extract_features(file_path)
    except Exception as e:
        print(f"Error extracting features: {e}")
        sys.exit(1)

    # Predict
    proba = pipeline.predict_proba([features])[0]
    pred = int(pipeline.predict([features])[0])

    print(f"\nPrediction: {LABEL_NAMES[pred]}")
    print(f"  Probability (un-voice): {proba[0]:.4f}")
    print(f"  Probability (voice):    {proba[1]:.4f}")


if __name__ == "__main__":
    main()
