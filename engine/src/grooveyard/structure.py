"""Section, beat and tempo detection for full club tracks with a trained model.

The model is All-In-One (Kim & Nam) with the weights its authors trained on Raveform: 1,423 club
tracks whose sections were marked by hand. It listens to separated stems, so each track first goes
through Demucs, which takes most of the time.
"""
from __future__ import annotations

import hashlib
import importlib.util
import logging
import threading
from pathlib import Path
from typing import Any

import numpy as np
import requests

from . import config

log = logging.getLogger(__name__)

WEIGHTS_URL = "https://huggingface.co/taejunkim/allinone/resolve/main/raveform-fold3-mrkbf2f8.pth"
WEIGHTS_SHA = "d7a7024367fab58137ed09600434555d07c7670e7987520644e7dc495d66b8ad"
SAMPLE_RATE = 44100
FPS = 100
STEMS = ("bass", "drums", "other", "vocals")  # the order the model was trained with

# The weights come without label names. This order was worked out from the model's output.
MODEL_LABELS = ("start", "end", "altintro", "altoutro", "intro", "outro",
                "breakdown", "buildup", "cooldown", "bridge", "drop")
APP_LABELS = {"start": "intro", "altintro": "intro", "intro": "intro", "buildup": "build", "drop": "drop",
              "breakdown": "breakdown", "bridge": "breakdown", "cooldown": "cooldown",
              "outro": "outro", "altoutro": "outro", "end": "outro"}

PHRASE_BARS = 8     # phrase marks inside a section, counted from its start
MIN_PROB = 0.10     # boundary probability needed for a cut
MIN_GAP_S = 6.0     # strongest boundary wins within this distance
MAX_SNAP_BEATS = 1.0  # a cut this close to a bar line moves onto it

_lock = threading.Lock()
_models: dict[str, Any] = {}


def _weights() -> Path:
    path = config.cache_dir("models") / "allinone-raveform-fold3.pth"
    if not path.exists():
        r = requests.get(WEIGHTS_URL, timeout=120)
        r.raise_for_status()
        digest = hashlib.sha256(r.content).hexdigest()
        if digest != WEIGHTS_SHA:
            raise RuntimeError(f"section model checksum mismatch: {digest}")
        tmp = path.with_suffix(".part")
        tmp.write_bytes(r.content)
        tmp.replace(path)
    return path


def _load() -> dict[str, Any]:
    if not _models:
        import torch
        from allin1_infer.models.allinone import AllInOne
        from allin1_infer.spectrogram import build_spec_processor
        from demucs_infer.pretrained import get_model
        from omegaconf import OmegaConf

        device = "cuda" if torch.cuda.is_available() else "cpu"
        saved = torch.load(_weights(), map_location="cpu", weights_only=True)
        net = AllInOne(OmegaConf.create(saved["config"]))
        net.load_state_dict(saved["state_dict"])
        demucs = get_model("htdemucs")
        _models.update(net=net.to(device).eval(), demucs=demucs.eval(), spec=build_spec_processor(), device=device)
    return _models


def _spectrograms(stereo: np.ndarray, m: dict[str, Any]) -> np.ndarray:
    """(stem, frame, band) log spectrograms of the four stems of (2, n) audio at 44.1 kHz."""
    import torch
    from demucs_infer.apply import apply_model
    from madmom_infer.audio.signal import Signal

    x = torch.from_numpy(stereo)
    ref = x.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    out = apply_model(m["demucs"], ((x - mean) / std)[None], device=m["device"], shifts=0, overlap=0.1, split=True)[0]
    out = (out * std + mean).mean(1).cpu().numpy()
    names = list(m["demucs"].sources)
    specs = []
    for stem in STEMS:
        pcm = (np.clip(out[names.index(stem)], -1.0, 1.0) * 32767).astype(np.int16)
        specs.append(np.asarray(m["spec"](Signal(pcm, sample_rate=SAMPLE_RATE)), dtype=np.float32))
    return np.stack(specs)


def _load_stereo(path: str | Path) -> np.ndarray:
    import librosa

    y, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=False)
    y = np.atleast_2d(np.asarray(y, dtype=np.float32))
    return np.ascontiguousarray(np.repeat(y, 2, axis=0) if y.shape[0] == 1 else y[:2])


def activations(path: str | Path) -> dict[str, np.ndarray]:
    """Raw model output for a file: boundary probability, label probabilities, beats and bar lines."""
    import torch
    from allin1_infer.postprocessing import postprocess_metrical_structure

    stereo = _load_stereo(path)
    with _lock:
        m = _load()
        with torch.inference_mode():
            spec = torch.from_numpy(_spectrograms(stereo, m))[None].to(m["device"])
            out = m["net"](spec)
            grid = postprocess_metrical_structure(out, m["net"].cfg)
            return {
                "section": torch.sigmoid(out.logits_section[0]).cpu().numpy(),
                "label": torch.softmax(out.logits_function[0], dim=0).cpu().numpy(),
                "beats": np.asarray(grid["beats"], dtype=float),
                "downbeats": np.asarray(grid["downbeats"], dtype=float),
            }


def pick_cuts(prob: np.ndarray, *, min_prob: float = MIN_PROB, min_gap_s: float = MIN_GAP_S) -> list[int]:
    """Frames of the section boundaries, strongest first within `min_gap_s`."""
    cuts: list[int] = []
    gap = int(min_gap_s * FPS)
    for i in np.argsort(-prob, kind="stable"):
        if prob[i] < min_prob:
            break
        if all(abs(int(i) - c) >= gap for c in cuts):
            cuts.append(int(i))
    return sorted(cuts)


def _snap(t: float, downbeats: np.ndarray, beat_s: float) -> float:
    if len(downbeats) == 0:
        return t
    nearest = float(downbeats[np.argmin(np.abs(downbeats - t))])
    return nearest if abs(nearest - t) <= MAX_SNAP_BEATS * beat_s else t


def decode(act: dict[str, np.ndarray], duration_s: float, *, min_prob: float = MIN_PROB,
           min_gap_s: float = MIN_GAP_S) -> dict[str, Any]:
    """Turn raw model output into tempo, bar lines and labelled sections."""
    beats, downbeats, label = act["beats"], act["downbeats"], act["label"]
    beat_s = float(np.median(np.diff(beats))) if len(beats) > 1 else 0.0
    times = [_snap(c / FPS, downbeats, beat_s) for c in pick_cuts(act["section"], min_prob=min_prob, min_gap_s=min_gap_s)]
    edge = 2.0  # the first beat and the final fade are not sections of their own
    times = sorted({round(t, 2) for t in times if edge < t < duration_s - edge})
    edges = [0.0, *times, round(duration_s, 2)]
    segments = []
    for a, b in zip(edges, edges[1:]):
        frames = label[:, int(a * FPS): max(int(b * FPS), int(a * FPS) + 1)]
        name = MODEL_LABELS[int(frames.mean(axis=1).argmax())] if frames.shape[1] else "end"
        lines = downbeats[(downbeats >= a - 0.05) & (downbeats < b - 0.05)]
        segments.append({"start_s": a, "end_s": b, "label": APP_LABELS[name], "bars": len(lines),
                         "phrases": [round(float(t), 2) for t in lines[PHRASE_BARS::PHRASE_BARS]]})
    return {"bpm": round(60.0 / beat_s, 2) if beat_s else None, "segments": segments}


def available() -> bool:
    return all(importlib.util.find_spec(m) for m in ("allin1_infer", "demucs_infer", "madmom_infer"))


def analyse(path: str | Path, duration_s: float) -> dict[str, Any]:
    return decode(activations(path), duration_s)
