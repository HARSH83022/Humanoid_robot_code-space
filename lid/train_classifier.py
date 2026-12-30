"""
Offline language classifier using MFCC features + MLP.
No HuggingFace models needed — runs entirely on local audio files.

Dataset:
- FLEURS: Afrikaans, English, Xhosa, Zulu (WAV files)
- Sesotho MP3 folder (uses os.walk to handle special chars in path)

Output: backend/app/lang_classifier/model.pkl
"""

import os
import io
import pickle
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
FLEURS_BASE = BASE_DIR / "FLEURS_5_LANGUAGES" / "kaggle" / "working" / "FLEURS_5_LANGUAGES"
SESOTHO_BASE = BASE_DIR / "Sesotho [st] mp3-low"
OUTPUT_DIR = BASE_DIR / "backend" / "app" / "lang_classifier"
SAMPLE_RATE = 16000
N_MFCC = 40
MAX_DURATION_SEC = 10

LABEL_MAP = {"Afrikaans": 0, "English": 1, "Xhosa": 2, "Zulu": 3, "Sesotho": 4}
ID_TO_LANG = {v: k for k, v in LABEL_MAP.items()}
ID_TO_CODE = {0: "afr", 1: "eng", 2: "xho", 3: "zul", 4: "sot"}


def load_audio(path) -> np.ndarray:
    import soundfile as sf
    from pydub import AudioSegment
    path = str(path)
    ext = Path(path).suffix.lower()
    fmt = ext.lstrip(".") if ext in (".wav", ".mp3", ".flac", ".ogg") else "wav"
    try:
        audio = AudioSegment.from_file(path, format=fmt)
    except Exception:
        audio = AudioSegment.from_file(path)
    audio = audio.set_frame_rate(SAMPLE_RATE).set_channels(1).set_sample_width(2)
    buf = io.BytesIO()
    audio.export(buf, format="wav")
    buf.seek(0)
    arr, _ = sf.read(buf, dtype="float32")
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    return arr[: SAMPLE_RATE * MAX_DURATION_SEC]


def extract_features(arr: np.ndarray) -> np.ndarray:
    """Extract MFCC + delta + spectral features."""
    try:
        import librosa
        mfcc = librosa.feature.mfcc(y=arr, sr=SAMPLE_RATE, n_mfcc=N_MFCC)
        delta = librosa.feature.delta(mfcc)
        delta2 = librosa.feature.delta(mfcc, order=2)
        # spectral features
        sc = librosa.feature.spectral_centroid(y=arr, sr=SAMPLE_RATE)
        sr_feat = librosa.feature.spectral_rolloff(y=arr, sr=SAMPLE_RATE)
        zcr = librosa.feature.zero_crossing_rate(arr)
        feats = np.concatenate([
            mfcc.mean(axis=1), mfcc.std(axis=1),
            delta.mean(axis=1), delta.std(axis=1),
            delta2.mean(axis=1), delta2.std(axis=1),
            sc.mean(axis=1), sr_feat.mean(axis=1), zcr.mean(axis=1),
        ])
        return feats
    except ImportError:
        # fallback — basic spectral bands
        frame_len, hop = 512, 256
        frames = [arr[i:i + frame_len] for i in range(0, len(arr) - frame_len, hop)]
        if not frames:
            return np.zeros(N_MFCC * 2)
        frames = np.array(frames)
        spec = np.abs(np.fft.rfft(frames, axis=1))
        bands = np.array_split(spec, N_MFCC, axis=1)
        return np.concatenate([
            np.array([b.mean() for b in bands]),
            np.array([b.std() for b in bands]),
        ])


def collect_samples():
    samples = []

    # FLEURS languages (use os.listdir — no glob needed)
    for lang_name in ["Afrikaans", "English", "Xhosa", "Zulu"]:
        folder = FLEURS_BASE / lang_name
        if not folder.exists():
            print(f"  WARNING: {folder} not found")
            continue
        files = [f for f in folder.iterdir() if f.suffix.lower() == ".wav"]
        for f in files:
            samples.append((f, LABEL_MAP[lang_name]))
        print(f"  {lang_name}: {len(files)} files")

    # Sesotho — use os.walk to handle [st] in path name (glob fails on brackets)
    # Requires ffmpeg for MP3 decoding — skip if MP3s fail
    sesotho_files = []
    for root, dirs, files in os.walk(str(SESOTHO_BASE)):
        for f in files:
            if f.lower().endswith(".mp3"):
                sesotho_files.append(Path(root) / f)
        if len(sesotho_files) >= 40:
            break

    sesotho_files = sesotho_files[:40]

    # Test one file first to check if MP3 decoding works
    mp3_works = False
    if sesotho_files:
        try:
            load_audio(sesotho_files[0])
            mp3_works = True
        except Exception as e:
            print(f"  WARNING: MP3 decoding failed ({e})")
            print("  Install ffmpeg: winget install --id Gyan.FFmpeg -e")
            print("  Skipping Sesotho for now — will retrain after ffmpeg install")

    if mp3_works:
        for f in sesotho_files:
            samples.append((f, LABEL_MAP["Sesotho"]))
        print(f"  Sesotho: {len(sesotho_files)} files")
    else:
        print(f"  Sesotho: 0 files (ffmpeg not installed)")
        # Remove Sesotho from label map for this run
        for key in ["Sesotho"]:
            if key in LABEL_MAP:
                LABEL_MAP.pop(key)
    print(f"  Total: {len(samples)} samples")
    return samples


def train():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Collecting audio files...")
    samples = collect_samples()
    if len(samples) < 10:
        print("ERROR: Not enough samples found.")
        return

    print("\nExtracting features...")
    X, y = [], []
    for i, (path, label) in enumerate(samples):
        try:
            arr = load_audio(path)
            feat = extract_features(arr)
            X.append(feat)
            y.append(label)
            if (i + 1) % 10 == 0:
                print(f"  {i+1}/{len(samples)}")
        except Exception as e:
            print(f"  Skipping {Path(str(path)).name}: {e}")

    if not X:
        print("ERROR: No features extracted.")
        return

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)
    print(f"\nFeature matrix: {X.shape}")

    # Normalize
    X_mean = X.mean(axis=0)
    X_std = X.std(axis=0) + 1e-8
    X_norm = (X - X_mean) / X_std

    # Train/val split
    np.random.seed(42)
    idx = np.random.permutation(len(X_norm))
    split = int(len(idx) * 0.8)
    tr, va = idx[:split], idx[split:]
    X_tr, y_tr = X_norm[tr], y[tr]
    X_va, y_va = X_norm[va], y[va]

    from sklearn.neural_network import MLPClassifier
    from sklearn.metrics import classification_report

    print("\nTraining MLP classifier...")
    clf = MLPClassifier(
        hidden_layer_sizes=(512, 256, 128),
        activation="relu",
        max_iter=1000,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.15,
        learning_rate_init=0.001,
        n_iter_no_change=20,
        verbose=False,
    )
    clf.fit(X_tr, y_tr)

    preds = clf.predict(X_va)
    from sklearn.metrics import accuracy_score
    val_acc = accuracy_score(y_va, preds)
    print(f"\nValidation accuracy: {val_acc*100:.1f}%")
    print(classification_report(y_va, preds, target_names=list(LABEL_MAP.keys())))

    # Save — use actual LABEL_MAP (may be 4 or 5 classes)
    actual_id_to_lang = {v: k for k, v in LABEL_MAP.items()}
    actual_id_to_code = {
        LABEL_MAP[k]: v for k, v in
        {"Afrikaans": "afr", "English": "eng", "Xhosa": "xho", "Zulu": "zul", "Sesotho": "sot"}.items()
        if k in LABEL_MAP
    }
    model_data = {
        "classifier": clf,
        "X_mean": X_mean,
        "X_std": X_std,
        "id_to_lang": actual_id_to_lang,
        "id_to_code": actual_id_to_code,
        "n_mfcc": N_MFCC,
        "sample_rate": SAMPLE_RATE,
    }
    out_path = OUTPUT_DIR / "model.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(model_data, f)
    print(f"\nModel saved to {out_path}")


if __name__ == "__main__":
    train()
