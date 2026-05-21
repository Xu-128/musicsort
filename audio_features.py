"""
Shared audio feature extraction and dataset loading for voice classification.
"""

import warnings
from pathlib import Path

import numpy as np
import librosa
from tqdm import tqdm


def compute_statistics(feature_matrix: np.ndarray) -> np.ndarray:
    """Compute per-row statistics (mean, std, min, max, median) over time axis.

    Args:
        feature_matrix: 2D array of shape [n_features, n_frames].

    Returns:
        1D array of shape [n_features * 5] with statistics concatenated per row.
    """
    stats = []
    for row in feature_matrix:
        stats.extend([np.mean(row), np.std(row), np.min(row), np.max(row), np.median(row)])
    return np.array(stats, dtype=np.float32)


def extract_features(file_path: str, sr: int = 22050) -> np.ndarray:
    """Extract a fixed-length feature vector from an MP3 file.

    Args:
        file_path: Path to the MP3 file.
        sr: Target sample rate.

    Returns:
        1D numpy array of fixed length (1000 features).
    """
    y, sr_actual = librosa.load(file_path, sr=sr, mono=True, duration=None)

    # Trim silence
    y, _ = librosa.effects.trim(y, top_db=20)

    if len(y) < sr * 0.1:  # shorter than 0.1s
        raise ValueError(f"Audio too short ({len(y)} samples)")

    features = []

    # --- MFCC + Δ + ΔΔ ---
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
    features.append(compute_statistics(mfcc))
    features.append(compute_statistics(mfcc_delta))
    features.append(compute_statistics(mfcc_delta2))

    # --- Log-Mel Spectrogram ---
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, power=2.0)
    log_mel = librosa.power_to_db(mel, ref=np.max)
    features.append(compute_statistics(log_mel))

    # --- Spectral Centroid ---
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    features.append(compute_statistics(centroid))

    # --- Spectral Rolloff ---
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85)
    features.append(compute_statistics(rolloff))

    # --- Spectral Bandwidth ---
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    features.append(compute_statistics(bandwidth))

    # --- Spectral Contrast ---
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    features.append(compute_statistics(contrast))

    # --- Zero Crossing Rate ---
    zcr = librosa.feature.zero_crossing_rate(y)
    features.append(compute_statistics(zcr))

    # --- RMS Energy ---
    rms = librosa.feature.rms(y=y)
    features.append(compute_statistics(rms))

    return np.concatenate(features)


def _iter_mp3(directory: Path) -> list[Path]:
    """List all MP3 files (case-insensitive) in a directory."""
    return sorted(
        f for f in directory.iterdir()
        if f.is_file() and f.suffix.lower() == ".mp3"
    )


def load_dataset(base_dir: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load features and labels from a dataset directory.

    Expects structure:
        base_dir/voices/*.mp3  -> label 1
        base_dir/un-voices/*.mp3 -> label 0

    Args:
        base_dir: Path to 'training' or 'testing' directory.

    Returns:
        X: Feature matrix [n_samples, n_features].
        y: Label array [n_samples].
        paths: File paths for each sample.
    """
    base = Path(base_dir)
    voices_dir = base / "voices"
    unvoices_dir = base / "un-voices"

    if not voices_dir.exists() and not unvoices_dir.exists():
        raise FileNotFoundError(f"Neither '{voices_dir}' nor '{unvoices_dir}' exists")

    categories = [
        (voices_dir, 1, "voices"),
        (unvoices_dir, 0, "un-voices"),
    ]

    X_list, y_list, paths_list = [], [], []

    for directory, label, name in categories:
        if not directory.exists():
            print(f"[WARN] Directory not found: {directory} — skipping class '{name}'")
            continue
        files = _iter_mp3(directory)
        if not files:
            print(f"[WARN] No MP3 files found in {directory}")
            continue

        for fp in tqdm(files, desc=f"Loading {base.name}/{name}"):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    feats = extract_features(str(fp))
                X_list.append(feats)
                y_list.append(label)
                paths_list.append(str(fp))
            except Exception as e:
                print(f"[WARN] Skipping {fp}: {e}")

    if not X_list:
        raise RuntimeError(f"No valid audio files found in {base_dir}")

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int32)
    return X, y, paths_list
