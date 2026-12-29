"""Section, beat and tempo detection for full tracks with a trained model.

The model is All-In-One (Kim & Nam) with the weights its authors trained on two hand-marked sets:
Raveform (1,423 club tracks) and Harmonix (912 pop songs). It names sections in both vocabularies,
club (build, drop, breakdown) and song (verse, chorus, bridge), and says which kind the track is.
It listens to separated stems, so each track first goes through Demucs, which takes most of the time.
"""
from __future__ import annotations

import functools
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

WEIGHTS_URL = "https://huggingface.co/taejunkim/allinone/resolve/main/all-fold3-ri1y9ns9.pth"
WEIGHTS_SHA = "5cfb741e884f20518c2d4644bcfdca320af6d2e3d3692d9616e58a889de5b549"
SAMPLE_RATE = 44100
FPS = 100
STEMS = ("bass", "drums", "other", "vocals")  # the order the model was trained with

# (model name, name in the app) per output. The club weights come without names: that order was
# worked out from the model's output.
CLUB = (("start", "intro"), ("end", "outro"), ("altintro", "intro"), ("altoutro", "outro"), ("intro", "intro"),
        ("outro", "outro"), ("breakdown", "breakdown"), ("buildup", "build"), ("cooldown", "cooldown"),
        ("bridge", "breakdown"), ("drop", "drop"))
SONG = (("start", "intro"), ("end", "outro"), ("intro", "intro"), ("outro", "outro"), ("break", "breakdown"),
        ("bridge", "bridge"), ("inst", "instrumental"), ("solo", "instrumental"), ("verse", "verse"),
        ("chorus", "chorus"))

PHRASE_BARS = 8     # phrase marks inside a section, counted from its start
MIN_PROB = 0.10     # boundary probability needed for a cut
MIN_GAP_S = 6.0     # strongest boundary wins within this distance
MAX_SNAP_BEATS = 1.0  # a cut this close to a bar line moves onto it

_lock = threading.Lock()
_models: dict[str, Any] = {}


def _weights() -> Path:
    path = config.cache_dir("models") / "allinone-all-fold3.pth"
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
        from allin1_infer.models.allinone import AllInOne, Head
        from allin1_infer.spectrogram import build_spec_processor
        from demucs_infer.pretrained import get_model
        from omegaconf import OmegaConf

        saved = torch.load(_weights(), map_location="cpu", weights_only=True)
        cfg, state, prefix = saved["config"], saved["state_dict"], "function_classifier."
        net = AllInOne(OmegaConf.create({**cfg, "data": cfg["data"]["raveform"]}))
        song = Head(num_classes=len(SONG), cfg=net.cfg)
        song.load_state_dict({k.removeprefix(prefix + "harmonix."): v for k, v in state.items() if k.startswith(prefix + "harmonix.")})
        kind = Head(num_classes=2, cfg=net.cfg)
        kind.load_state_dict({k.replace("dataset_classifier.", "classifier."): v for k, v in state.items() if k.startswith("dataset_classifier.")})
        net.load_state_dict({k.replace(prefix + "raveform.", prefix): v for k, v in state.items()
                             if not k.startswith((prefix + "harmonix.", "dataset_classifier."))})
        demucs = get_model("htdemucs")
        _models.update(net=net.eval(), song=song.eval(), kind=kind.eval(), demucs=demucs.eval(), spec=build_spec_processor())
    return _models


def _viterbi(hmm: Any, observations: np.ndarray) -> tuple[np.ndarray, float]:
    """The same best path as madmom's decoder, without its 7 GB of tables.

    Inside a beat every state follows from exactly one other, so only the choices at beat starts
    are stored.
    """
    tm = hmm.transition_model
    came_from, first = np.asarray(tm.states, dtype=np.int64), np.asarray(tm.pointers, dtype=np.int64)
    logp, fan_in = np.asarray(tm.log_probabilities, dtype=float), np.diff(first)
    starts = np.flatnonzero(fan_in > 1)
    options = first[starts][:, None] + np.minimum(np.arange(fan_in.max()), fan_in[starts][:, None] - 1)
    option_from, option_p, rows = came_from[options], logp[options], np.arange(len(starts))
    only_from, only_p = came_from[first[:-1]], logp[first[:-1]]
    start_row = np.full(len(fan_in), -1)
    start_row[starts] = rows

    density = np.asarray(hmm.observation_model.log_densities(observations), dtype=float)
    kind = np.asarray(hmm.observation_model.pointers, dtype=np.int64)
    choice = np.empty((len(observations), len(starts)), dtype=np.uint8 if fan_in.max() <= 256 else np.int32)
    score = np.log(hmm.initial_distribution).astype(float)
    for t in range(len(observations)):
        candidates = score[option_from] + option_p
        best = candidates.argmax(axis=1)
        choice[t] = best
        score = score[only_from] + only_p
        score[starts] = candidates[rows, best]
        score += density[t][kind]

    state = int(np.argmax(score))
    total = float(score[state])
    path = np.empty(len(observations), dtype=np.int64)
    for t in range(len(observations) - 1, -1, -1):
        path[t] = state
        row = start_row[state]
        state = int(only_from[state] if row < 0 else option_from[row, choice[t, row]])
    return path, total


def _grid(beat: np.ndarray, downbeat: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """Times of the beats and of the bar lines, from the model's per-frame probabilities."""
    from madmom_infer.features.downbeats import DBNDownBeatTrackingProcessor

    act = np.stack([np.maximum(beat - downbeat, 1e-8), downbeat, 1 - (beat + downbeat) / 2], axis=1)
    act /= act.sum(axis=1, keepdims=True)
    tracker = DBNDownBeatTrackingProcessor(beats_per_bar=[3, 4], threshold=threshold, fps=FPS)
    for hmm in tracker.hmms:
        hmm.viterbi = functools.partial(_viterbi, hmm)
    found = tracker(act[:, :2])
    return found[:, 0], found[found[:, 1] == 1, 0]


def _spectrograms(stereo: np.ndarray, m: dict[str, Any], device: str) -> np.ndarray:
    """(stem, frame, band) log spectrograms of the four stems of (2, n) audio at 44.1 kHz."""
    import torch
    from demucs_infer.apply import apply_model
    from madmom_infer.audio.signal import Signal

    x = torch.from_numpy(stereo)
    ref = x.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    out = apply_model(m["demucs"], ((x - mean) / std)[None], device=device, shifts=0, overlap=0.1, split=True)[0]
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


def _infer(stereo: np.ndarray, m: dict[str, Any], device: str) -> dict[str, np.ndarray]:
    """Per-frame model output, computed on `device`."""
    import torch

    for name in ("net", "song", "kind", "demucs"):
        m[name].to(device)
    with torch.inference_mode():
        spec = torch.from_numpy(_spectrograms(stereo, m, device))[None].to(device)
        hidden: list[Any] = []
        hook = m["net"].function_classifier.register_forward_pre_hook(lambda _, args: hidden.append(args[0]))
        try:
            out = m["net"](spec)
        finally:
            hook.remove()
        song = m["song"](hidden[0])
        kind = m["kind"](hidden[0]).mean(dim=-1)  # (1, 2): pop song, club track
        raw = {
            "section": torch.sigmoid(out.logits_section[0]),
            "club": torch.softmax(out.logits_function[0], dim=0),
            "song": torch.softmax(song[0], dim=0),
            "beat": torch.sigmoid(out.logits_beat[0]),
            "downbeat": torch.sigmoid(out.logits_downbeat[0]),
        }
        act = {k: v.cpu().numpy() for k, v in raw.items()}
        act["club_prob"] = torch.softmax(kind[0], dim=0)[1].cpu().numpy()
    return act


def _infer_anywhere(stereo: np.ndarray, m: dict[str, Any]) -> dict[str, np.ndarray]:
    """Model output from the graphics card, or from the CPU if there is none or it fails on this track."""
    import torch

    if torch.cuda.is_available():
        try:
            return _infer(stereo, m, "cuda")
        except RuntimeError as exc:  # includes running out of graphics memory
            log.warning("section model failed on the graphics card, using the CPU for this track: %s", exc)
        finally:
            torch.cuda.empty_cache()  # leave the memory to other programs between tracks
    return _infer(stereo, m, "cpu")


def activations(path: str | Path) -> dict[str, np.ndarray]:
    """Raw model output for a file: boundary probability, label probabilities, beats and bar lines."""
    stereo = _load_stereo(path)
    with _lock:
        m = _load()
        act = _infer_anywhere(stereo, m)
        act["beats"], act["downbeats"] = _grid(act.pop("beat"), act.pop("downbeat"), m["net"].cfg.best_threshold_downbeat)
    return act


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


def _name(prob: np.ndarray, names: tuple, edges: list[float]) -> list[str]:
    """App label per section."""
    labels = []
    for a, b in zip(edges, edges[1:]):
        frames = prob[:, int(a * FPS): max(int(b * FPS), int(a * FPS) + 1)]
        labels.append(names[int(frames.mean(axis=1).argmax())][1] if frames.shape[1] else "outro")
    return labels


def decode(act: dict[str, np.ndarray], duration_s: float, *, min_prob: float = MIN_PROB,
           min_gap_s: float = MIN_GAP_S) -> dict[str, Any]:
    """Turn raw model output into tempo, bar lines and labelled sections."""
    beats, downbeats = act["beats"], act["downbeats"]
    beat_s = float(np.median(np.diff(beats))) if len(beats) > 1 else 0.0
    times = [_snap(c / FPS, downbeats, beat_s) for c in pick_cuts(act["section"], min_prob=min_prob, min_gap_s=min_gap_s)]
    edge = 2.0  # the first beat and the final fade are not sections of their own
    times = sorted({round(t, 2) for t in times if edge < t < duration_s - edge})
    edges = [0.0, *times, round(duration_s, 2)]
    labels = _name(act["club"], CLUB, edges) if act["club_prob"] >= 0.5 else _name(act["song"], SONG, edges)
    segments = []
    for a, b, label in zip(edges, edges[1:], labels):
        lines = downbeats[(downbeats >= a - 0.05) & (downbeats < b - 0.05)]
        segments.append({"start_s": a, "end_s": b, "label": label, "bars": len(lines),
                         "phrases": [round(float(t), 2) for t in lines[PHRASE_BARS::PHRASE_BARS]]})
    return {"bpm": round(60.0 / beat_s, 2) if beat_s else None, "segments": segments}


def available() -> bool:
    return all(importlib.util.find_spec(m) for m in ("allin1_infer", "demucs_infer", "madmom_infer"))


def analyse(path: str | Path, duration_s: float) -> dict[str, Any]:
    return decode(activations(path), duration_s)
