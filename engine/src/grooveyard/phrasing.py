"""Fast CPU waveform & structural phrasing analysis for preview listening.

Computes a downsampled amplitude envelope (`peaks`) and a quick guess of the sections within
seconds. The trained model in `structure` then replaces the guess in the background. Results are
cached in SQLite (`track_phrasing`).
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage, signal

from . import audio, config, db, discovery, recommend, structure

log = logging.getLogger(__name__)
warnings.filterwarnings("ignore", module="librosa")

SAMPLE_RATE = 22050
DEFAULT_PEAK_BINS = 180
MIN_FULL_TRACK_S = 55.0
BIN_S = 0.5  # 2 Hz structural feature rate

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS track_phrasing (
    track_id INTEGER PRIMARY KEY REFERENCES tracks(id) ON DELETE CASCADE,
    duration_s REAL NOT NULL,
    peaks TEXT NOT NULL,
    segments TEXT NOT NULL,
    is_preview INTEGER NOT NULL DEFAULT 0,
    source TEXT NOT NULL,
    analysed_at REAL NOT NULL
);
"""


def ensure_schema(conn: sqlite3.Connection) -> None:
    """Lazily create the `track_phrasing` table if it does not yet exist."""
    conn.execute(SCHEMA_SQL)


def compute_peaks(y: np.ndarray, n_bins: int = DEFAULT_PEAK_BINS) -> list[float]:
    """Compute a normalized RMS amplitude envelope in [0.0, 1.0] rounded to 3 decimals."""
    if n_bins <= 0:
        return []
    y = np.asarray(y, dtype=np.float32).ravel()
    if y.size == 0:
        return [0.0] * n_bins

    if y.size >= n_bins:
        step = y.size // n_bins
        usable = step * n_bins
        chunks = y[:usable].reshape(n_bins, step)
        vals = np.sqrt(np.mean(chunks * chunks, axis=1, dtype=np.float64))
        # Fold any trailing remainder samples into the last bin so nothing is dropped.
        if usable < y.size:
            tail = y[usable - step :]
            vals[-1] = float(np.sqrt(np.mean(tail * tail, dtype=np.float64)))
    else:
        src_x = np.linspace(0.0, 1.0, y.size, dtype=np.float64)
        dst_x = np.linspace(0.0, 1.0, n_bins, dtype=np.float64)
        vals = np.interp(dst_x, src_x, np.abs(y.astype(np.float64)))

    max_val = float(np.max(vals))
    if not np.isfinite(max_val) or max_val <= 1e-9:
        return [0.0] * n_bins

    norm = np.clip(vals / max_val, 0.0, 1.0)
    return [round(float(v), 3) for v in norm]


def _bin_matrix(mat: np.ndarray, n_bins: int) -> np.ndarray:
    """Downsample a (D, T) feature matrix into `n_bins` evenly spaced time bins."""
    d, t = mat.shape
    if t == 0 or n_bins <= 0:
        return np.zeros((d, max(n_bins, 0)), dtype=np.float64)
    edges = np.linspace(0, t, n_bins + 1, dtype=int)
    out = np.empty((d, n_bins), dtype=np.float64)
    for i in range(n_bins):
        a, b = int(edges[i]), int(edges[i + 1])
        if b <= a:
            idx = min(a, t - 1)
            out[:, i] = mat[:, idx]
        else:
            out[:, i] = np.mean(mat[:, a:b], axis=1)
    return out


def _zscore_block(x: np.ndarray) -> np.ndarray:
    """Z-score each feature dimension across time, handling constant rows safely."""
    mean = np.mean(x, axis=1, keepdims=True)
    std = np.std(x, axis=1, keepdims=True)
    safe_std = np.where(std > 1e-6, std, 1.0)
    z = (x - mean) / safe_std
    # L2-normalize each frame within the block so feature blocks have balanced norms.
    norms = np.linalg.norm(z, axis=0, keepdims=True)
    return z / np.where(norms > 1e-6, norms, 1.0)


def _checkerboard_kernel(half_width: int) -> np.ndarray:
    """Gaussian-tapered zero-mean Foote checkerboard kernel of shape (2L, 2L)."""
    coords = np.arange(-half_width, half_width, dtype=np.float64) + 0.5
    x, y = np.meshgrid(coords, coords)
    sigma = max(half_width / 2.0, 1.0)
    gauss = np.exp(-0.5 * (x * x + y * y) / (sigma * sigma))
    sign = np.where((x * y) >= 0.0, 1.0, -1.0)
    kernel = gauss * sign
    pos = kernel > 0
    neg = kernel < 0
    pos_sum = float(np.sum(kernel[pos]))
    neg_sum = float(-np.sum(kernel[neg]))
    if pos_sum > 0:
        kernel[pos] /= pos_sum
    if neg_sum > 0:
        kernel[neg] /= neg_sum
    return kernel


def _compute_novelty(y: np.ndarray, sr: int, duration_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Return `(novelty, rms_norm)` at `BIN_S` (0.5 s) frame resolution."""
    import librosa

    n_bins = max(2, int(round(duration_s / BIN_S)))
    n_fft = 2048
    hop = 512

    stft_mag = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop))
    rms_raw = librosa.feature.rms(S=stft_mag, frame_length=n_fft)[0]
    rms_bin = _bin_matrix(rms_raw[None, :], n_bins)[0]
    p95 = float(np.percentile(rms_bin, 95))
    rms_ref = p95 if p95 > 1e-7 else float(np.max(rms_bin))
    if rms_ref <= 1e-7:
        return np.zeros(n_bins, dtype=np.float64), np.zeros(n_bins, dtype=np.float64)

    stft_pow = stft_mag * stft_mag
    mel = librosa.feature.melspectrogram(S=stft_pow, sr=sr, n_mels=40, fmax=sr // 2)
    log_mel = librosa.power_to_db(mel, ref=np.max)
    mfcc = librosa.feature.mfcc(S=log_mel, n_mfcc=13)
    chroma = librosa.feature.chroma_stft(S=stft_pow, sr=sr)

    # Spectral flux (positive frame-to-frame log-mel change) captures rhythmic/percussive drive.
    flux = np.maximum(0.0, np.diff(log_mel, axis=1, prepend=log_mel[:, :1])).mean(axis=0)
    # Low-end bass energy (lowest 6 mel bands ~0..280 Hz) strongly separates drops from breakdowns.
    bass = np.sqrt(np.mean(mel[:6, :], axis=0) + 1e-12)

    rms_norm = np.clip(rms_bin / rms_ref, 0.0, 1.0)
    log_rms = np.log1p(10.0 * rms_norm)
    # Local energy slope over +/-3 s distinguishes steady verses from rising builds.
    rms_smooth = ndimage.gaussian_filter1d(rms_norm, sigma=2.0, mode="nearest")
    rms_slope = np.gradient(rms_smooth)

    bass_bin = _bin_matrix(bass[None, :], n_bins)[0]
    bass_p95 = float(np.percentile(bass_bin, 95))
    bass_ref = bass_p95 if bass_p95 > 1e-7 else float(np.max(bass_bin))
    bass_norm = np.clip(bass_bin / bass_ref, 0.0, 1.0) if bass_ref > 1e-7 else np.zeros_like(bass_bin)
    flux_bin = _bin_matrix(flux[None, :], n_bins)[0]
    mfcc_bin = _bin_matrix(mfcc[1:13, :], n_bins)
    chroma_bin = _bin_matrix(chroma, n_bins)

    # Light median filtering (3 frames = 1.5 s) suppresses transient fills while preserving edges.
    mfcc_bin = ndimage.median_filter(mfcc_bin, size=(1, 3), mode="nearest")
    chroma_bin = ndimage.median_filter(chroma_bin, size=(1, 3), mode="nearest")
    dyn_raw = np.vstack([rms_norm, log_rms, rms_slope, bass_norm, flux_bin])
    dyn_bin = ndimage.median_filter(dyn_raw, size=(1, 3), mode="nearest")

    f_timbre = _zscore_block(mfcc_bin)
    f_chroma = _zscore_block(chroma_bin)
    f_dyn = _zscore_block(dyn_bin)

    feat = np.vstack([1.0 * f_timbre, 0.55 * f_chroma, 1.25 * f_dyn]).T  # (n_bins, D)
    norms = np.linalg.norm(feat, axis=1, keepdims=True)
    feat = feat / np.where(norms > 1e-8, norms, 1.0)

    # Cosine self-similarity matrix and Gaussian-tapered Foote checkerboard novelty.
    ssm = feat @ feat.T
    half_w = min(12, max(6, n_bins // 12))
    kernel = _checkerboard_kernel(half_w)
    ssm_pad = np.pad(ssm, ((half_w, half_w), (half_w, half_w)), mode="edge")
    nov_ssm = np.empty(n_bins, dtype=np.float64)
    k_size = 2 * half_w
    for t in range(n_bins):
        nov_ssm[t] = float(np.sum(ssm_pad[t : t + k_size, t : t + k_size] * kernel))
    nov_ssm = np.maximum(nov_ssm, 0.0)

    # Step-energy change novelty across both broadband RMS and sub-bass energy
    # (builds often climb near drop RMS while holding back sub-bass until the drop hits).
    eng_w = min(8, max(4, half_w - 2))
    w_right = np.exp(-0.5 * ((np.arange(eng_w, dtype=np.float64) + 0.5) / (eng_w / 2.0)) ** 2)
    w_right /= w_right.sum()
    w_left = w_right[::-1]

    def _step_change(series: np.ndarray) -> np.ndarray:
        pad = np.pad(series, (eng_w, eng_w), mode="edge")
        diff = np.empty(n_bins, dtype=np.float64)
        for t in range(n_bins):
            diff[t] = abs(float(pad[t + eng_w : t + 2 * eng_w] @ w_right) - float(pad[t : t + eng_w] @ w_left))
        peak = float(np.max(diff))
        return diff / peak if peak > 1e-9 else diff

    nov_rms = _step_change(rms_norm)
    nov_bass = _step_change(bass_norm)
    nov_eng = 0.55 * nov_rms + 0.45 * nov_bass

    # Normalize each novelty curve to [0, 1] and combine.
    max_ssm = float(np.max(nov_ssm))
    if max_ssm > 1e-9:
        nov_ssm = nov_ssm / max_ssm
    max_eng = float(np.max(nov_eng))
    if max_eng > 1e-9:
        nov_eng = nov_eng / max_eng

    novelty = 0.55 * nov_ssm + 0.45 * nov_eng
    novelty = ndimage.gaussian_filter1d(novelty, sigma=1.0, mode="nearest")
    return novelty, rms_norm


def _pick_boundaries(novelty: np.ndarray, duration_s: float) -> list[float]:
    """Pick structural boundary timestamps in seconds (excluding 0 and duration)."""
    n_bins = len(novelty)
    if n_bins < 40:
        return []

    min_seg_s = 12.0
    edge_margin_s = 8.0
    min_dist = max(1, int(round(min_seg_s / BIN_S)))
    edge_bins = max(1, int(round(edge_margin_s / BIN_S)))

    masked = novelty.copy()
    masked[:edge_bins] = 0.0
    masked[max(edge_bins, n_bins - edge_bins) :] = 0.0

    interior = masked[edge_bins : max(edge_bins + 1, n_bins - edge_bins)]
    if interior.size == 0 or float(np.max(interior)) <= 1e-6:
        return []

    iqr = float(np.percentile(interior, 75) - np.percentile(interior, 25))
    prom_thresh = max(0.06, iqr * 0.45)
    peaks, props = signal.find_peaks(masked, distance=min_dist, prominence=prom_thresh, height=0.10)
    if peaks.size == 0:
        return []

    max_segments = min(12, max(4, int(round(duration_s / 18.0)) + 2))
    max_boundaries = max_segments - 1
    if peaks.size > max_boundaries:
        scores = props["prominences"] + 0.5 * masked[peaks]
        keep = np.argsort(scores)[-max_boundaries:]
        peaks = np.sort(peaks[keep])

    return [round(float(p * BIN_S), 2) for p in peaks]


def _segment_stats(rms_norm: np.ndarray, start_s: float, end_s: float, duration_s: float) -> dict[str, float]:
    """Compute mean energy and directional rise for a candidate segment."""
    n = len(rms_norm)
    i0 = max(0, min(n - 1, int(round(start_s / BIN_S))))
    i1 = max(i0 + 1, min(n, int(round(end_s / BIN_S))))
    seg = rms_norm[i0:i1]
    energy = float(np.mean(seg)) if seg.size else 0.0

    if seg.size >= 4:
        third = max(1, seg.size // 3)
        e_start = float(np.mean(seg[:third]))
        e_end = float(np.mean(seg[-third:]))
        x = np.linspace(0.0, 1.0, seg.size, dtype=np.float64)
        slope_total = float(np.polyfit(x, seg, 1)[0])
    else:
        e_start = energy
        e_end = energy
        slope_total = 0.0

    return {
        "start_s": round(start_s, 2),
        "end_s": round(min(end_s, duration_s), 2),
        "energy": round(float(np.clip(energy, 0.0, 1.0)), 3),
        "e_start": e_start,
        "e_end": e_end,
        "rise": slope_total,
    }


def _label_and_merge(raw_segs: list[dict[str, float]], duration_s: float) -> list[dict[str, Any]]:
    """Assign DJ phrase labels and merge adjacent identical labels cleanly."""
    if not raw_segs:
        return []

    n = len(raw_segs)
    energies = [s["energy"] for s in raw_segs]
    max_e = max(energies)
    if max_e <= 1e-6:
        return [{"start_s": 0.0, "end_s": round(duration_s, 2), "label": "intro", "energy": 0.0}]

    labels: list[str] = ["verse"] * n

    # 1. Identify drops (high-energy peak sections).
    for i, s in enumerate(raw_segs):
        rel = s["energy"] / max_e
        if s["energy"] >= 0.72 or (rel >= 0.80 and s["energy"] >= 0.62):
            labels[i] = "drop"

    # 2. Identify builds: rising-energy segments immediately preceding a drop.
    #    Also reclassify a segment initially marked "drop" if it starts notably lower
    #    and ramps strongly into an even louder drop right after it.
    for i in range(n - 1):
        if labels[i + 1] != "drop":
            continue
        s = raw_segs[i]
        nxt = raw_segs[i + 1]
        is_rising = s["rise"] >= 0.14 and (s["e_end"] - s["e_start"]) >= 0.12
        starts_below_drop = s["e_start"] < nxt["energy"] - 0.15
        if is_rising and starts_below_drop:
            if labels[i] != "drop" or (s["energy"] < nxt["energy"] - 0.08 and s["rise"] >= 0.20):
                labels[i] = "build"

    # 3. Intro / outro at the ends if below peak energy.
    if raw_segs[0]["energy"] < 0.72 and (raw_segs[0]["energy"] / max_e) < 0.80:
        labels[0] = "intro"
    if n > 1 and raw_segs[-1]["energy"] < 0.72 and (raw_segs[-1]["energy"] / max_e) < 0.80:
        labels[-1] = "outro"

    # 4. Breakdowns: low-energy dip between earlier and later higher-energy sections.
    for i in range(1, n - 1):
        if labels[i] in ("drop", "build"):
            continue
        e = raw_segs[i]["energy"]
        rel = e / max_e
        if e <= 0.48 or rel <= 0.50:
            has_earlier_peak = any(energies[j] >= max(0.58, e + 0.18) for j in range(0, i))
            has_later_peak = any(energies[k] >= max(0.58, e + 0.18) for k in range(i + 1, n))
            if has_earlier_peak and has_later_peak:
                labels[i] = "breakdown"

    # 5. Merge adjacent segments that share the same label using length-weighted energy.
    merged: list[dict[str, Any]] = []
    for seg, label in zip(raw_segs, labels):
        if seg["end_s"] <= seg["start_s"]:
            continue
        if merged and merged[-1]["label"] == label:
            prev = merged[-1]
            d1 = max(prev["end_s"] - prev["start_s"], 1e-6)
            d2 = max(seg["end_s"] - seg["start_s"], 1e-6)
            prev["end_s"] = seg["end_s"]
            prev["energy"] = round((prev["energy"] * d1 + seg["energy"] * d2) / (d1 + d2), 3)
        else:
            merged.append({
                "start_s": seg["start_s"],
                "end_s": seg["end_s"],
                "label": label,
                "energy": seg["energy"],
            })

    # 6. Guarantee strict contiguity across [0.0, round(duration_s, 2)].
    if not merged:
        return [{"start_s": 0.0, "end_s": round(duration_s, 2), "label": "verse", "energy": round(float(np.mean(energies)), 3)}]
    merged[0]["start_s"] = 0.0
    for i in range(1, len(merged)):
        merged[i]["start_s"] = merged[i - 1]["end_s"]
    merged[-1]["end_s"] = round(duration_s, 2)
    return [s for s in merged if s["end_s"] > s["start_s"]]


def analyse_audio(path: str | Path, *, is_preview: bool = False) -> dict[str, Any]:
    """Compute waveform peaks and (for full tracks) structural DJ phrasing."""
    import librosa

    y, sr = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
    duration_s = float(len(y) / sr) if len(y) > 0 else 0.0
    peaks = compute_peaks(y, DEFAULT_PEAK_BINS)

    if is_preview or duration_s < MIN_FULL_TRACK_S:
        return {
            "duration_s": round(duration_s, 2),
            "peaks": peaks,
            "segments": [],
            "is_preview": True,
            "source": "preview",
        }

    novelty, rms_norm = _compute_novelty(y, sr, duration_s)
    boundaries = _pick_boundaries(novelty, duration_s)
    cuts = [0.0, *boundaries, round(duration_s, 2)]
    raw_segs = [
        _segment_stats(rms_norm, cuts[i], cuts[i + 1], duration_s)
        for i in range(len(cuts) - 1)
        if cuts[i + 1] > cuts[i]
    ]
    segments = _label_and_merge(raw_segs, duration_s)

    return {
        "duration_s": round(duration_s, 2),
        "peaks": peaks,
        "segments": segments,
        "is_preview": False,
        "source": "dsp",
    }


_queue: list[tuple[int, str]] = []  # tracks waiting for the model; the last one asked for goes first
_running: int | None = None
_failed: set[int] = set()  # not tried again until the engine restarts
_worker: threading.Thread | None = None
_queue_lock = threading.Lock()


def _refine(track_id: int, path: str) -> None:
    """Replace the quick sections of a track with the model's."""
    conn = db.connect()
    row = conn.execute("SELECT duration_s, peaks, source FROM track_phrasing WHERE track_id=?", (track_id,)).fetchone()
    if row is None or row["source"] == "model":
        return
    duration_s, peaks = float(row["duration_s"]), json.loads(row["peaks"])
    segments = structure.analyse(path, duration_s)["segments"]
    for s in segments:
        a = int(s["start_s"] / duration_s * len(peaks))
        s["energy"] = round(float(np.mean(peaks[a: max(int(s["end_s"] / duration_s * len(peaks)), a + 1)] or [0.0])), 3)
    conn.execute(
        "UPDATE track_phrasing SET segments=?, source='model', analysed_at=? WHERE track_id=?",
        (json.dumps(segments), time.time(), track_id),
    )


def _work() -> None:
    global _running, _worker
    while True:
        with _queue_lock:
            if not _queue:
                _running = _worker = None
                return
            track_id, path = _queue.pop()
            _running = track_id
        try:
            _refine(track_id, path)
        except Exception as exc:  # noqa: BLE001
            log.warning("section model failed for track %s: %s", track_id, exc)
            _failed.add(track_id)


def _request_refine(track_id: int, path: str) -> bool:
    """Queue a track for the model. False when the model can't run for it."""
    global _worker
    if not structure.available():
        return False
    with _queue_lock:
        if track_id in _failed:
            return False
        if _running != track_id:
            _queue[:] = [q for q in _queue if q[0] != track_id] + [(track_id, path)]
        if _worker is None:
            _worker = threading.Thread(target=_work, name="sections", daemon=True)
            _worker.start()
    return True


def _with_refine(track_id: int, result: dict[str, Any], path: str | None) -> dict[str, Any]:
    wants = path is not None and not result["is_preview"] and result["source"] != "model"
    return {**result, "refining": bool(wants and _request_refine(track_id, path))}


def get_or_analyse(track_id: int, *, force: bool = False) -> dict[str, Any]:
    """Return cached phrasing for `track_id`, computing and storing it on demand."""
    conn = db.connect()
    ensure_schema(conn)

    t = db.one("SELECT * FROM tracks WHERE id=?", (track_id,))
    if not t:
        raise LookupError(f"no such track: {track_id}")

    has_local = bool(t["file_path"] and os.path.exists(t["file_path"]))

    if not force:
        cached = conn.execute(
            "SELECT duration_s, peaks, segments, is_preview, source FROM track_phrasing WHERE track_id=?",
            (track_id,),
        ).fetchone()
        if cached is not None and not (bool(cached["is_preview"]) and has_local):
            return _with_refine(track_id, {
                "duration_s": float(cached["duration_s"]),
                "peaks": json.loads(cached["peaks"]),
                "segments": json.loads(cached["segments"]),
                "is_preview": bool(cached["is_preview"]),
                "source": str(cached["source"]),
            }, t["file_path"] if has_local else None)

    if has_local:
        path: str | Path | None = t["file_path"]
        is_preview = False
    else:
        path = None
        try:
            path = recommend.fetch_preview(t)
        except Exception as exc:  # noqa: BLE001
            log.debug("preview lookup failed for track %s: %s", track_id, exc)
        if not path and t["youtube_id"]:
            try:
                path = discovery.youtube_preview_excerpt(t["youtube_id"], config.cache_dir("previews"))
            except Exception as exc:  # noqa: BLE001
                log.debug("youtube excerpt fallback failed for track %s: %s", track_id, exc)
        if not path:
            raise LookupError(f"no audio available for track {track_id}")
        is_preview = True

    result = analyse_audio(path, is_preview=is_preview)
    conn.execute(
        "INSERT OR REPLACE INTO track_phrasing"
        " (track_id, duration_s, peaks, segments, is_preview, source, analysed_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            track_id,
            result["duration_s"],
            json.dumps(result["peaks"]),
            json.dumps(result["segments"]),
            1 if result["is_preview"] else 0,
            result["source"],
            time.time(),
        ),
    )
    return _with_refine(track_id, result, t["file_path"] if has_local else None)


# Rekordbox PSSI (mood, kind) -> DJ phrase label mapping for optional benchmarking.
_REKORDBOX_PHRASE_MAP: dict[tuple[int, int], str] = {
    # Mood 1 (High)
    (1, 1): "intro",
    (1, 2): "build",
    (1, 3): "breakdown",
    (1, 5): "drop",
    (1, 6): "outro",
    # Mood 2 (Mid)
    (2, 1): "intro",
    (2, 2): "verse",
    (2, 3): "verse",
    (2, 4): "verse",
    (2, 5): "verse",
    (2, 6): "verse",
    (2, 7): "verse",
    (2, 8): "breakdown",
    (2, 9): "drop",
    (2, 10): "outro",
    # Mood 3 (Low)
    (3, 1): "intro",
    (3, 2): "verse",
    (3, 3): "verse",
    (3, 4): "verse",
    (3, 5): "verse",
    (3, 6): "verse",
    (3, 7): "verse",
    (3, 8): "breakdown",
    (3, 9): "drop",
    (3, 10): "outro",
}


def read_rekordbox_pssi(anlz_ext_path: Path) -> list[dict[str, Any]] | None:
    """Optional helper to read rekordbox PSSI phrase structure from an ANLZ `.EXT` file.

    Returns a list of phrase dicts (`beat`, `end_beat`, `label`, plus `start_s`/`end_s`
    when a sibling `.DAT` beatgrid is present), or `None` if unavailable.
    """
    path = Path(anlz_ext_path)
    if not path.exists():
        return None
    try:
        from pyrekordbox.anlz import AnlzFile

        ext_anlz = AnlzFile.parse_file(path)
        if "PSSI" not in ext_anlz:
            return None
        pssi_tag = ext_anlz["PSSI"][0]
        content = pssi_tag.content
        entries = list(content.entries)
        if not entries:
            return None
        mood = int(content.mood)
        end_beat = int(content.end_beat)

        beat_times: np.ndarray | None = None
        dat_path = path.with_suffix(".DAT")
        if dat_path.exists():
            try:
                dat_anlz = AnlzFile.parse_file(dat_path)
                if "PQTZ" in dat_anlz:
                    _, _, beat_times = dat_anlz.get("PQTZ")
            except Exception:  # noqa: BLE001
                beat_times = None

        def _beat_to_s(beat_num: int) -> float | None:
            if beat_times is None or len(beat_times) == 0:
                return None
            idx = max(0, min(len(beat_times) - 1, beat_num - 1))
            return round(float(beat_times[idx]), 2)

        out: list[dict[str, Any]] = []
        for i, entry in enumerate(entries):
            b_start = int(entry.beat)
            b_end = int(entries[i + 1].beat) if i + 1 < len(entries) else end_beat
            kind = int(entry.kind)
            item: dict[str, Any] = {
                "beat": b_start,
                "end_beat": b_end,
                "mood": mood,
                "kind": kind,
                "label": _REKORDBOX_PHRASE_MAP.get((mood, kind), "verse"),
            }
            s0, s1 = _beat_to_s(b_start), _beat_to_s(b_end)
            if s0 is not None and s1 is not None:
                item["start_s"] = s0
                item["end_s"] = s1
            out.append(item)
        return out
    except Exception as exc:  # noqa: BLE001
        log.debug("failed to parse rekordbox PSSI from %s: %s", path, exc)
        return None
