"""Audio: preview cache, sound embeddings (Discogs-EffNet), acoustic descriptors, classification heads, tempo and key.

Settings follow research/RESEARCH.md. Model weights are CC BY-NC-SA 4.0: personal use only.
"""
from __future__ import annotations

import hashlib
import logging
import math
import threading
import warnings
from pathlib import Path

import numpy as np
import requests

from . import config
from .music import to_camelot

log = logging.getLogger(__name__)
warnings.filterwarnings("ignore", module="librosa")
EFFNET_URL = "https://essentia.upf.edu/models/feature-extractors/discogs-effnet/discogs-effnet-bsdynamic-1.onnx"
EFFNET_SHA = ("a280825b", "e43c")  # prefix and suffix recorded in research
ESSENTIA_HEADS: dict[str, dict] = {
    "danceability": {
        "filename": "danceability-discogs-effnet-1.onnx",
        "url": "https://essentia.upf.edu/models/classification-heads/danceability/danceability-discogs-effnet-1.onnx",
        "positive_index": 0,  # ["danceable", "not_danceable"]
    },
    "mood_party": {
        "filename": "mood_party-discogs-effnet-1.onnx",
        "url": "https://essentia.upf.edu/models/classification-heads/mood_party/mood_party-discogs-effnet-1.onnx",
        "positive_index": 1,  # ["non_party", "party"]
    },
    "mood_aggressive": {
        "filename": "mood_aggressive-discogs-effnet-1.onnx",
        "url": "https://essentia.upf.edu/models/classification-heads/mood_aggressive/mood_aggressive-discogs-effnet-1.onnx",
        "positive_index": 0,  # ["aggressive", "not_aggressive"]
    },
    "mood_relaxed": {
        "filename": "mood_relaxed-discogs-effnet-1.onnx",
        "url": "https://essentia.upf.edu/models/classification-heads/mood_relaxed/mood_relaxed-discogs-effnet-1.onnx",
        "positive_index": 1,  # ["non_relaxed", "relaxed"]
    },
    "voice_instrumental": {
        "filename": "voice_instrumental-discogs-effnet-1.onnx",
        "url": "https://essentia.upf.edu/models/classification-heads/voice_instrumental/voice_instrumental-discogs-effnet-1.onnx",
        "positive_index": 1,  # ["instrumental", "voice"]
    },
    "engagement": {
        "filename": "engagement_regression-discogs-effnet-1.onnx",
        "url": "https://essentia.upf.edu/models/classification-heads/engagement/engagement_regression-discogs-effnet-1.onnx",
        "positive_index": 0,  # 1-d regression scalar in [0, 1]
    },
}
_lock = threading.Lock()
_models: dict = {}
_http = requests.Session()
_http.headers["User-Agent"] = "grooveyard/0.1"


def _model_path() -> Path:
    path = config.cache_dir("models") / "discogs-effnet-bsdynamic-1.onnx"
    if not path.exists():
        log.info("downloading %s", EFFNET_URL)
        r = _http.get(EFFNET_URL, timeout=120)
        r.raise_for_status()
        data = r.content
        digest = hashlib.sha256(data).hexdigest()
        if not (digest.startswith(EFFNET_SHA[0]) and digest.endswith(EFFNET_SHA[1])):
            raise RuntimeError(f"EffNet model checksum mismatch: {digest}")
        tmp = path.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(path)
    return path


def _effnet():
    with _lock:
        if "effnet" not in _models:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            _models["effnet"] = ort.InferenceSession(str(_model_path()), opts, providers=["CPUExecutionProvider"])
        return _models["effnet"]


def load(path: str | Path, sr: int, duration: float | None = None, middle_of: float | None = None) -> np.ndarray:
    import librosa

    offset = max(0.0, middle_of / 2 - (duration or 0) / 2) if middle_of and duration else 0.0
    y, _ = librosa.load(str(path), sr=sr, mono=True, offset=offset, duration=duration)
    return y


def embed(y16k: np.ndarray) -> np.ndarray | None:
    """1280-d L2-normalised embedding from 16 kHz mono audio."""
    import librosa

    mel = librosa.feature.melspectrogram(
        y=y16k, sr=16000, n_fft=512, hop_length=256, n_mels=96, power=1.0, fmin=0, fmax=8000, center=False
    )
    mel = np.log10(1 + 10000 * mel).T.astype(np.float32)
    k = mel.shape[0] // 128
    if k == 0:
        return None
    out = _effnet().run(["embeddings"], {"melspectrogram": mel[: k * 128].reshape(k, 128, 96)})[0]
    v = out.mean(axis=0)
    return (v / (np.linalg.norm(v) + 1e-9)).astype(np.float32)


def _deeprhythm():
    with _lock:
        if "dr" not in _models:
            from deeprhythm import DeepRhythmPredictor

            _models["dr"] = DeepRhythmPredictor(device="cpu", quiet=True)
        return _models["dr"]


def _skey():
    with _lock:
        if "skey" not in _models:
            import torch
            from skey import key_detection as kd

            ckpt = kd.load_checkpoint(kd.DEFAULT_CHECKPOINT_PATH)
            dev = torch.device("cpu")
            _models["skey"] = (kd, ckpt["audio"]["sr"], dev, *kd.load_model_components(ckpt, dev))
        return _models["skey"]


_infer_lock = threading.Lock()


def tempo(y: np.ndarray, sr: int) -> float | None:
    try:
        with _infer_lock:
            return round(float(_deeprhythm().predict_from_audio(y, sr)), 2)
    except Exception as e:  # noqa: BLE001
        log.warning("tempo failed: %s", e)
        return None


def key(y: np.ndarray, sr: int) -> str | None:
    try:
        import librosa
        import torch

        kd, ksr, dev, hcqt, chromanet, crop_fn = _skey()
        ya = librosa.resample(y, orig_sr=sr, target_sr=ksr) if sr != ksr else y
        with _infer_lock:
            out = kd.infer_key(hcqt, chromanet, crop_fn, torch.from_numpy(ya).float().unsqueeze(0).to(dev), dev)
        return to_camelot(str(out))
    except Exception as e:  # noqa: BLE001
        log.warning("key failed: %s", e)
        return None


def preview_file(url: str) -> Path:
    path = config.cache_dir("previews") / (hashlib.sha1(url.encode()).hexdigest() + ".mp3")
    if not path.exists():
        r = _http.get(url, timeout=30)
        r.raise_for_status()
        tmp = path.with_suffix(".part")
        tmp.write_bytes(r.content)
        tmp.replace(path)
    return path


def acoustic_descriptors(y: np.ndarray, sr: int) -> dict[str, float]:
    """Cheap, deterministic acoustic descriptors from mono audio (zero downloads).

    Returns bounded floats:
      - rms_db:        mean RMS loudness in dBFS, clipped to [-60, 0]
      - energy:        normalised loudness in [0, 1]
      - crest_factor:  peak-to-RMS dynamic range indicator in [0, 1]
      - brightness:    energy-weighted mean spectral centroid / Nyquist in [0, 1]
      - flatness:      energy-weighted mean spectral flatness in [0, 1]
      - onset_density: normalised onset flux activity in [0, 1]
    """
    silent = {
        "rms_db": -60.0,
        "energy": 0.0,
        "crest_factor": 0.0,
        "brightness": 0.0,
        "flatness": 0.0,
        "onset_density": 0.0,
    }
    arr = np.asarray(y, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=0 if arr.shape[0] <= arr.shape[-1] else -1)
    arr = np.nan_to_num(arr.reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    if arr.size == 0 or sr <= 0:
        return silent
    peak = float(np.max(np.abs(arr)))
    if not math.isfinite(peak) or peak <= 1e-10:
        return silent

    rms_global = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))
    if not math.isfinite(rms_global) or rms_global <= 1e-10:
        return silent

    crest_db = 20.0 * math.log10(max(peak / rms_global, 1.0))
    crest_factor = float(np.clip(crest_db / 30.0, 0.0, 1.0))

    n = arr.size
    if n >= 16:
        import librosa

        n_fft = min(2048, n)
        hop = max(1, min(512, n_fft // 4))
        S = np.abs(librosa.stft(arr, n_fft=n_fft, hop_length=hop))
        rms_frames = librosa.feature.rms(y=arr, frame_length=n_fft, hop_length=hop)[0]
        rms_mean = float(np.mean(rms_frames)) if rms_frames.size else rms_global

        frame_energy = S.sum(axis=0)
        energy_sum = float(frame_energy.sum())
        if energy_sum > 1e-10:
            centroid = librosa.feature.spectral_centroid(S=S, sr=sr)[0]
            flat = librosa.feature.spectral_flatness(S=S)[0]
            mean_centroid = float(np.average(centroid, weights=frame_energy))
            brightness = float(np.clip(mean_centroid / (sr / 2.0), 0.0, 1.0))
            flatness = float(np.clip(float(np.average(flat, weights=frame_energy)), 0.0, 1.0))
        else:
            brightness = 0.0
            flatness = 0.0

        if n >= 512:
            oenv = librosa.onset.onset_strength(y=arr, sr=sr, hop_length=hop, n_fft=n_fft)
            onset_mean = float(np.mean(oenv)) if oenv.size else 0.0
            onset_mean = max(0.0, onset_mean) if math.isfinite(onset_mean) else 0.0
            onset_density = float(np.clip(1.0 - math.exp(-onset_mean / 2.0), 0.0, 1.0))
        else:
            onset_density = 0.0
    else:
        rms_mean = rms_global
        brightness = 0.0
        flatness = 0.0
        onset_density = 0.0

    rms_db = float(np.clip(20.0 * math.log10(max(rms_mean, 1e-10)), -60.0, 0.0))
    energy = float(np.clip((rms_db + 60.0) / 60.0, 0.0, 1.0))

    return {
        "rms_db": round(rms_db, 4),
        "energy": round(energy, 4),
        "crest_factor": round(crest_factor, 4),
        "brightness": round(brightness, 4),
        "flatness": round(flatness, 4),
        "onset_density": round(onset_density, 4),
    }


def _head_path(name: str, *, download: bool = False) -> Path | None:
    spec = ESSENTIA_HEADS[name]
    path = config.cache_dir("models") / spec["filename"]
    if path.exists():
        return path
    if not download:
        return None
    try:
        r = _http.get(spec["url"], timeout=60)
        r.raise_for_status()
        tmp = path.with_suffix(".part")
        tmp.write_bytes(r.content)
        tmp.replace(path)
        return path
    except Exception as e:  # noqa: BLE001
        log.debug("essentia head %s download unavailable: %s", name, e)
        return None


def _head_session(name: str, *, download: bool = False):
    path = _head_path(name, download=download)
    if path is None:
        return None
    key_name = f"head:{name}"
    with _lock:
        cached = _models.get(key_name)
        if cached is not None and cached[0] == path:
            return cached[1]
        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
            _models[key_name] = (path, sess)
            return sess
        except Exception as e:  # noqa: BLE001
            log.debug("essentia head %s load failed: %s", name, e)
            return None


def classify_heads(embedding: np.ndarray | None, *, download: bool = False) -> dict[str, float]:
    """Run any available cached Essentia Discogs-EffNet ONNX classification heads on a 1280-d embedding.

    Degrades gracefully to {} when head models are not on disk (with download=False) or fail.
    """
    if embedding is None:
        return {}
    x = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
    if x.size == 0 or not np.all(np.isfinite(x)):
        return {}

    out: dict[str, float] = {}
    for name, spec in ESSENTIA_HEADS.items():
        sess = _head_session(name, download=download)
        if sess is None:
            continue
        try:
            inputs = sess.get_inputs()
            inp_name = inputs[0].name if inputs else "model/Placeholder"
            raw = sess.run(None, {inp_name: x})[0]
            arr = np.asarray(raw, dtype=np.float32).reshape(-1)
            if arr.size == 0:
                continue
            if arr.size == 1:
                val = float(arr[0])
            else:
                idx = int(spec.get("positive_index", 0))
                val = float(arr[idx] if 0 <= idx < arr.size else arr[0])
            if math.isfinite(val):
                out[name] = round(float(np.clip(val, 0.0, 1.0)), 4)
        except Exception as e:  # noqa: BLE001
            log.debug("essentia head %s inference failed: %s", name, e)
            continue
    return out


def tempo_key(path: str | Path, duration_s: float | None = None) -> dict:
    """Tempo and key of a local file, from 60 s in the middle."""
    y22 = load(path, 22050, duration=60, middle_of=duration_s)
    return {"bpm_est": tempo(y22, 22050), "key_est": key(y22, 22050)}


def analyse(path: str | Path, *, is_preview: bool, duration_s: float | None = None, need_tempo_key: bool = True) -> dict:
    """Embedding, descriptors, plus tempo and key when asked. Local files use 60 s from the middle."""
    if is_preview:
        y22 = load(path, 22050)
    else:
        y22 = load(path, 22050, duration=60, middle_of=duration_s)
    import librosa

    y16 = librosa.resample(y22, orig_sr=22050, target_sr=16000) if y22.size else y22
    emb = embed(y16) if y16.size else None
    descriptors = acoustic_descriptors(y22, 22050)
    if emb is not None:
        descriptors.update(classify_heads(emb))
    out = {"embedding": emb, "descriptors": descriptors}
    if need_tempo_key:
        out["bpm_est"] = tempo(y22, 22050)
        out["key_est"] = key(y22, 22050)
    return out
