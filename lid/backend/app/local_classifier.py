"""
Local language classifier using MFCC features.
Trained offline on local audio files — no internet required.
"""

import io
import logging
import pickle
import numpy as np
from pathlib import Path

logger = logging.getLogger(__name__)
MODEL_PATH = Path(__file__).parent / "lang_classifier" / "model.pkl"
SAMPLE_RATE = 16000
MAX_DURATION_SEC = 10


class LocalLangDetector:
    _instance = None

    def __init__(self):
        self.ready = False
        self.clf = None
        self.X_mean = None
        self.X_std = None
        self.id_to_lang = {}
        self.id_to_code = {}
        self.n_mfcc = 40
        self._load()

    def _load(self):
        if not MODEL_PATH.exists():
            logger.info("Local classifier model not found — run train_classifier.py first")
            return
        try:
            with open(MODEL_PATH, "rb") as f:
                data = pickle.load(f)
            self.clf = data["classifier"]
            self.X_mean = data["X_mean"]
            self.X_std = data["X_std"]
            self.id_to_lang = data["id_to_lang"]
            self.id_to_code = data["id_to_code"]
            self.n_mfcc = data.get("n_mfcc", 40)
            self.ready = True
            logger.info("Local language classifier loaded successfully")
        except Exception as e:
            logger.warning(f"Failed to load local classifier: {e}")

    def _extract_features(self, arr: np.ndarray) -> np.ndarray:
        try:
            import librosa
            mfcc = librosa.feature.mfcc(y=arr, sr=SAMPLE_RATE, n_mfcc=self.n_mfcc)
            return np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])
        except ImportError:
            return self._extract_features_numpy(arr)

    def _extract_features_numpy(self, arr: np.ndarray) -> np.ndarray:
        frame_len, hop = 512, 256
        frames = [arr[i:i + frame_len] for i in range(0, len(arr) - frame_len, hop)]
        if not frames:
            return np.zeros(self.n_mfcc * 2)
        frames = np.array(frames)
        spec = np.abs(np.fft.rfft(frames, axis=1))
        bands = np.array_split(spec, self.n_mfcc, axis=1)
        band_means = np.array([b.mean() for b in bands])
        band_stds = np.array([b.std() for b in bands])
        return np.concatenate([band_means, band_stds])

    def predict(self, audio_bytes: bytes, filename: str = "audio.wav") -> tuple[str, str, float]:
        if not self.ready:
            return "Unsupported Language", "unsupported", 0.0
        try:
            import soundfile as sf
            from pydub import AudioSegment

            ext = Path(filename).suffix.lower().lstrip(".")
            fmt = ext if ext in ("wav", "mp3", "flac", "ogg", "webm", "m4a") else "wav"
            try:
                audio = AudioSegment.from_file(io.BytesIO(audio_bytes), format=fmt)
            except Exception:
                audio = AudioSegment.from_file(io.BytesIO(audio_bytes))
            audio = audio.set_frame_rate(SAMPLE_RATE).set_channels(1).set_sample_width(2)
            buf = io.BytesIO()
            audio.export(buf, format="wav")
            buf.seek(0)
            arr, _ = sf.read(buf, dtype="float32")
            if arr.ndim > 1:
                arr = arr.mean(axis=1)
            arr = arr[: SAMPLE_RATE * MAX_DURATION_SEC]

            feat = self._extract_features(arr).reshape(1, -1)
            feat_norm = (feat - self.X_mean) / (self.X_std + 1e-8)

            if hasattr(self.clf, "predict_proba"):
                probs = self.clf.predict_proba(feat_norm)[0]
                pred_id = int(probs.argmax())
                confidence = float(probs[pred_id])
            else:
                pred_id = int(self.clf.predict(feat_norm)[0])
                confidence = 0.80

            language = self.id_to_lang.get(pred_id, "Unsupported Language")
            code = self.id_to_code.get(pred_id, "unsupported")
            logger.info(f"Local classifier: {language} ({code}) conf={confidence:.3f}")
            return language, code, confidence

        except Exception as e:
            logger.warning(f"Local classifier predict failed: {e}")
            return "Unsupported Language", "unsupported", 0.0


_detector: LocalLangDetector | None = None


def get_detector() -> LocalLangDetector:
    global _detector
    if _detector is None:
        _detector = LocalLangDetector()
    return _detector
