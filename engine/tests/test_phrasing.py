from __future__ import annotations

import importlib
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy.io import wavfile

from grooveyard import audio, db, discovery, phrasing, recommend


def _write_wav(path: Path, y: np.ndarray, sr: int = 22050) -> Path:
    pcm = np.clip(y, -1.0, 1.0)
    wavfile.write(path, sr, (pcm * 32767.0).astype(np.int16))
    return path


def _make_structured_track(path: Path, sr: int = 22050) -> Path:
    """Synthesize a 120 s multi-section DJ track:
    0-20s quiet intro, 20-40s mid verse, 40-55s rising build,
    55-80s loud drop, 80-95s quiet breakdown, 95-110s loud drop, 110-120s quiet outro.
    """
    rng = np.random.default_rng(42)
    duration_s = 120.0
    n = int(duration_s * sr)
    t = np.arange(n, dtype=np.float64) / sr
    y = np.zeros(n, dtype=np.float64)

    def sl(a: float, b: float) -> slice:
        return slice(int(a * sr), int(b * sr))

    def pad(ts: np.ndarray, amp: float) -> np.ndarray:
        return amp * (0.6 * np.sin(2 * np.pi * 220 * ts) + 0.4 * np.sin(2 * np.pi * 330 * ts))

    def kick_train(ts: np.ndarray, bpm: float = 128.0) -> np.ndarray:
        beat = (ts * (bpm / 60.0)) % 1.0
        env = np.exp(-beat * 18.0)
        freq = 50.0 + 95.0 * np.exp(-beat * 30.0)
        return env * np.sin(2 * np.pi * freq * beat / (bpm / 60.0))

    # 0-20s: quiet intro
    s = sl(0, 20)
    y[s] = pad(t[s], 0.12)

    # 20-40s: mid verse (chord + soft bass pulse)
    s = sl(20, 40)
    ts = t[s]
    groove = 0.55 + 0.45 * np.sin(2 * np.pi * (128.0 / 60.0) * ts)
    y[s] = pad(ts, 0.25) + 0.28 * groove * (
        0.7 * np.sin(2 * np.pi * 110 * ts) + 0.3 * np.sin(2 * np.pi * 440 * ts)
    )

    # 40-55s: rising build (ramping energy + ascending pitch + noise snare tension)
    s = sl(40, 55)
    ts = t[s]
    u = np.linspace(0.0, 1.0, ts.size)
    ramp = 0.32 + 0.55 * u
    sweep_phase = 2 * np.pi * np.cumsum(300.0 + 700.0 * u) / sr
    snare_rate = 2.0 + 6.0 * u
    snare_env = np.exp(-((ts * snare_rate) % 1.0) * 14.0)
    noise = rng.normal(0.0, 0.35, ts.size) * snare_env
    y[s] = ramp * (0.55 * np.sin(sweep_phase) + 0.35 * np.sin(2 * np.pi * 146.8 * ts) + noise)

    # Helper for loud energetic drop
    def drop_wave(ts: np.ndarray) -> np.ndarray:
        kick = kick_train(ts, 128.0)
        sub = np.sin(2 * np.pi * 55.0 * ts)
        lead = (
            0.45 * np.sign(np.sin(2 * np.pi * 220.0 * ts))
            + 0.30 * np.sin(2 * np.pi * 440.0 * ts)
            + 0.25 * np.sin(2 * np.pi * 659.25 * ts)
        )
        hihat = rng.normal(0.0, 0.18, ts.size) * np.exp(-(((ts * (256.0 / 60.0)) % 1.0)) * 24.0)
        return 0.92 * np.tanh(0.85 * kick + 0.55 * sub + 0.55 * lead + hihat)

    # 55-80s: loud drop 1
    s = sl(55, 80)
    y[s] = drop_wave(t[s])

    # 80-95s: quiet breakdown
    s = sl(80, 95)
    ts = t[s]
    y[s] = 0.16 * (0.55 * np.sin(2 * np.pi * 261.63 * ts) + 0.45 * np.sin(2 * np.pi * 392.0 * ts))

    # 95-110s: loud drop 2
    s = sl(95, 110)
    y[s] = drop_wave(t[s])

    # 110-120s: quiet outro
    s = sl(110, 120)
    ts = t[s]
    fade = np.linspace(1.0, 0.4, ts.size)
    y[s] = pad(ts, 0.14) * fade

    return _write_wav(path, y, sr)


def _label_at(segments: list[dict], t_s: float) -> str | None:
    for seg in segments:
        if seg["start_s"] <= t_s <= seg["end_s"]:
            return seg["label"]
    return None


def _client(monkeypatch) -> TestClient:
    monkeypatch.setenv("GROOVEYARD_TOKEN", "")
    from grooveyard import api

    importlib.reload(api)
    return TestClient(api.app)


def test_compute_peaks_edge_cases():
    assert phrasing.compute_peaks(np.array([], dtype=np.float32), 180) == [0.0] * 180
    assert phrasing.compute_peaks(np.zeros(1000, dtype=np.float32), 180) == [0.0] * 180
    assert phrasing.compute_peaks(np.array([0.1, 0.5, 1.0], dtype=np.float32), 10) == pytest.approx(
        [0.1, 0.189, 0.278, 0.367, 0.456, 0.556, 0.667, 0.778, 0.889, 1.0], abs=0.01
    )
    assert phrasing.compute_peaks(np.array([0.5, 1.0], dtype=np.float32), 0) == []


def test_analyse_full_structured_track(tmp_path: Path):
    wav = _make_structured_track(tmp_path / "structured.wav")

    t0 = time.perf_counter()
    res = phrasing.analyse_audio(wav, is_preview=False)
    elapsed = time.perf_counter() - t0

    assert elapsed < 10.0, f"phrasing analysis too slow: {elapsed:.2f}s"
    assert res["is_preview"] is False
    assert res["source"] == "dsp"
    assert abs(res["duration_s"] - 120.0) < 0.2

    peaks = res["peaks"]
    assert len(peaks) == 180
    assert all(0.0 <= p <= 1.0 for p in peaks)
    assert max(peaks) == 1.0

    segs = res["segments"]
    assert 4 <= len(segs) <= 12
    assert segs[0]["start_s"] == 0.0
    assert segs[-1]["end_s"] == res["duration_s"]
    valid_labels = {"intro", "verse", "build", "drop", "breakdown", "outro"}
    for i, seg in enumerate(segs):
        assert seg["label"] in valid_labels
        assert 0.0 <= seg["energy"] <= 1.0
        assert seg["end_s"] > seg["start_s"]
        if i > 0:
            assert seg["start_s"] == segs[i - 1]["end_s"]
            assert seg["label"] != segs[i - 1]["label"]

    assert segs[0]["label"] == "intro"
    assert segs[-1]["label"] == "outro"
    assert _label_at(segs, 67.0) == "drop"
    assert _label_at(segs, 102.0) == "drop"
    assert _label_at(segs, 87.0) == "breakdown"
    assert _label_at(segs, 48.0) == "build"


def test_analyse_preview_track(tmp_path: Path):
    sr = 22050
    t = np.arange(30 * sr, dtype=np.float64) / sr
    y = 0.5 * np.sin(2 * np.pi * 220 * t)
    wav = _write_wav(tmp_path / "preview30.wav", y, sr)

    res_flag = phrasing.analyse_audio(wav, is_preview=True)
    assert res_flag["is_preview"] is True
    assert res_flag["source"] == "preview"
    assert res_flag["segments"] == []
    assert len(res_flag["peaks"]) == 180
    assert all(0.0 <= p <= 1.0 for p in res_flag["peaks"])

    # Short clips (< 55s) also return preview result even if is_preview=False.
    res_short = phrasing.analyse_audio(wav, is_preview=False)
    assert res_short["is_preview"] is True
    assert res_short["source"] == "preview"
    assert res_short["segments"] == []


def test_get_or_analyse_sqlite_cache(tmp_path: Path, monkeypatch):
    wav = _make_structured_track(tmp_path / "cached.wav")
    tid = db.upsert_track({"title": "Cached Song", "artist": "DJ Test", "file_path": str(wav)})

    calls = 0
    orig = phrasing.analyse_audio

    def spy(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(phrasing, "analyse_audio", spy)

    first = phrasing.get_or_analyse(tid)
    second = phrasing.get_or_analyse(tid)
    assert calls == 1
    assert first == second
    assert first["is_preview"] is False
    assert len(first["segments"]) >= 4

    # force=True recomputes
    phrasing.get_or_analyse(tid, force=True)
    assert calls == 2


def test_get_or_analyse_preview_fallback(tmp_path: Path, monkeypatch):
    sr = 22050
    t = np.arange(30 * sr, dtype=np.float64) / sr
    wav = _write_wav(tmp_path / "prev.wav", 0.4 * np.sin(2 * np.pi * 330 * t), sr)
    tid = db.upsert_track({"title": "Preview Only", "artist": "Outside", "preview_url": "https://example.invalid/p.mp3"})

    monkeypatch.setattr(recommend, "preview_for", lambda track: track["preview_url"])
    monkeypatch.setattr(audio, "preview_file", lambda url: wav)

    res = phrasing.get_or_analyse(tid)
    assert res["is_preview"] is True
    assert res["source"] == "preview"
    assert res["segments"] == []
    assert len(res["peaks"]) == 180


def test_get_or_analyse_upgrades_preview_cache_when_local_file_acquired(tmp_path: Path, monkeypatch):
    sr = 22050
    t = np.arange(30 * sr, dtype=np.float64) / sr
    preview_wav = _write_wav(tmp_path / "prev.wav", 0.4 * np.sin(2 * np.pi * 330 * t), sr)
    full_wav = _make_structured_track(tmp_path / "acquired.wav", sr)

    tid = db.upsert_track({"title": "Soon Owned", "artist": "DJ Upgrade", "preview_url": "https://example.invalid/p.mp3"})
    monkeypatch.setattr(recommend, "preview_for", lambda track: track["preview_url"])
    monkeypatch.setattr(audio, "preview_file", lambda url: preview_wav)

    calls = 0
    orig = phrasing.analyse_audio

    def spy(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(phrasing, "analyse_audio", spy)

    # First played as an outside preview -> cached with is_preview=True.
    first = phrasing.get_or_analyse(tid)
    assert first["is_preview"] is True
    assert first["source"] == "preview"
    assert first["segments"] == []
    assert calls == 1

    # Second call while still unowned hits the preview cache.
    assert phrasing.get_or_analyse(tid) == first
    assert calls == 1

    # Track is later acquired on disk -> stale preview cache upgrades automatically to full DSP phrasing.
    db.connect().execute("UPDATE tracks SET file_path=? WHERE id=?", (str(full_wav), tid))
    upgraded = phrasing.get_or_analyse(tid)
    assert calls == 2
    assert upgraded["is_preview"] is False
    assert upgraded["source"] == "dsp"
    assert len(upgraded["segments"]) >= 4
    assert _label_at(upgraded["segments"], 67.0) == "drop"

    # Subsequent calls now hit the upgraded full-track cache without re-running analysis.
    assert phrasing.get_or_analyse(tid) == upgraded
    assert calls == 2


def test_get_or_analyse_youtube_excerpt_fallback(tmp_path: Path, monkeypatch):
    sr = 22050
    t = np.arange(30 * sr, dtype=np.float64) / sr
    yt_wav = _write_wav(tmp_path / "yt_excerpt.wav", 0.5 * np.sin(2 * np.pi * 260 * t), sr)
    tid = db.upsert_track({"title": "Cosine Gem", "artist": "Underground", "youtube_id": "dQw4w9WgXcQ"})

    # Simulate preview_for failing/returning None so YouTube excerpt fallback is exercised.
    monkeypatch.setattr(recommend, "preview_for", lambda track: (_ for _ in ()).throw(RuntimeError("offline")))
    seen: list[tuple[str, Path]] = []

    def fake_yt(video_id: str, cache_dir: Path) -> Path:
        seen.append((video_id, cache_dir))
        return yt_wav

    monkeypatch.setattr(discovery, "youtube_preview_excerpt", fake_yt)

    res = phrasing.get_or_analyse(tid)
    assert len(seen) == 1 and seen[0][0] == "dQw4w9WgXcQ"
    assert res["is_preview"] is True
    assert res["source"] == "preview"
    assert res["segments"] == []
    assert len(res["peaks"]) == 180


def test_phrasing_api_endpoint(tmp_path: Path, monkeypatch):
    client = _client(monkeypatch)
    wav = _make_structured_track(tmp_path / "api_track.wav")
    owned_id = db.upsert_track({"title": "Owned", "artist": "Artist", "file_path": str(wav)})
    empty_id = db.upsert_track({"title": "No Audio", "artist": "Ghost"})

    # Prevent any network preview lookup for the audio-less track.
    monkeypatch.setattr(recommend, "preview_for", lambda track: None)

    r_ok = client.get(f"/tracks/{owned_id}/phrasing")
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["is_preview"] is False
    assert body["source"] == "dsp"
    assert len(body["peaks"]) == 180
    assert len(body["segments"]) >= 4

    r_missing = client.get("/tracks/999999/phrasing")
    assert r_missing.status_code == 404

    r_no_audio = client.get(f"/tracks/{empty_id}/phrasing")
    assert r_no_audio.status_code == 404


def test_read_rekordbox_pssi_missing(tmp_path: Path):
    assert phrasing.read_rekordbox_pssi(tmp_path / "ANLZ0000.EXT") is None


def test_analyse_silent_full_track(tmp_path: Path):
    wav = _write_wav(tmp_path / "silent.wav", np.zeros(70 * 22050, dtype=np.float64), 22050)
    res = phrasing.analyse_audio(wav, is_preview=False)
    assert res["is_preview"] is False
    assert res["peaks"] == [0.0] * 180
    assert len(res["segments"]) == 1
    assert res["segments"][0]["start_s"] == 0.0
    assert res["segments"][0]["end_s"] == res["duration_s"]
