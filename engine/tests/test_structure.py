from __future__ import annotations

import time

import numpy as np
import pytest
from test_phrasing import _make_structured_track

from grooveyard import db, phrasing, structure


def _act(duration_s: float, cuts: dict[float, float], labels: list[tuple[float, str]], club: float = 1.0, bpm: float = 120.0) -> dict:
    n = int(duration_s * structure.FPS)
    section = np.zeros(n)
    for t, p in cuts.items():
        section[int(t * structure.FPS)] = p
    out = {}
    for key, names in (("club", structure.CLUB), ("song", structure.SONG)):
        order = [n for n, _ in names]
        out[key] = np.full((len(order), n), 0.05)
        if all(name in order for _, name in labels):
            for (a, name), b in zip(labels, [t for t, _ in labels[1:]] + [duration_s]):
                out[key][order.index(name), int(a * structure.FPS): int(b * structure.FPS)] = 1.0
    beats = np.arange(0, duration_s, 60 / bpm)
    return {"section": section, **out, "club_prob": club, "beats": beats, "downbeats": beats[::4]}


def test_decode_labels_counts_bars_and_marks_phrases():
    act = _act(96, {32: 0.6, 64: 0.8}, [(0, "altintro"), (32, "buildup"), (64, "drop")])
    out = structure.decode(act, 96.0)
    assert out["bpm"] == 120.0
    assert [(s["start_s"], s["end_s"], s["label"], s["bars"]) for s in out["segments"]] == [
        (0.0, 32.0, "intro", 16), (32.0, 64.0, "build", 16), (64.0, 96.0, "drop", 16)]
    assert out["segments"][1]["phrases"] == [48.0]


def test_pop_songs_get_song_names():
    act = _act(90, {30: 0.6, 60: 0.8}, [(0, "intro"), (30, "verse"), (60, "chorus")], club=0.1)
    assert [s["label"] for s in structure.decode(act, 90.0)["segments"]] == ["intro", "verse", "chorus"]


def test_cuts_move_to_a_near_bar_line_only():
    act = _act(96, {32.3: 0.6, 65.0: 0.8}, [(0, "intro")])
    assert [s["start_s"] for s in structure.decode(act, 96.0)["segments"]] == [0.0, 32.0, 65.0]


def test_the_strongest_of_close_cuts_wins_and_weak_ones_are_dropped():
    act = _act(96, {30: 0.3, 32: 0.9, 70: 0.01}, [(0, "intro")])
    assert [s["start_s"] for s in structure.decode(act, 96.0)["segments"]] == [0.0, 32.0]


def test_no_beats_still_gives_sections():
    act = _act(60, {30: 0.9}, [(0, "breakdown")]) | {"beats": np.array([]), "downbeats": np.array([])}
    out = structure.decode(act, 60.0)
    assert out["bpm"] is None
    assert [s["bars"] for s in out["segments"]] == [0, 0]


def _wait(tid: int) -> dict:
    for _ in range(200):
        res = phrasing.get_or_analyse(tid)
        if not res["refining"]:
            return res
        time.sleep(0.02)
    raise AssertionError("still refining")


def test_model_replaces_the_quick_sections_in_the_background(tmp_path, monkeypatch):
    tid = db.upsert_track({"title": "A", "artist": "B", "file_path": str(_make_structured_track(tmp_path / "a.wav"))})
    monkeypatch.setattr(structure, "available", lambda: True)
    monkeypatch.setattr(structure, "analyse", lambda path, dur: {"bpm": 128.0, "segments": [
        {"start_s": 0.0, "end_s": 55.0, "label": "intro", "bars": 29, "phrases": []},
        {"start_s": 55.0, "end_s": dur, "label": "drop", "bars": 35, "phrases": []}]})
    first = phrasing.get_or_analyse(tid)
    assert first["source"] == "dsp" and first["refining"] is True
    done = _wait(tid)
    assert done["source"] == "model"
    assert [s["label"] for s in done["segments"]] == ["intro", "drop"]
    assert 0 < done["segments"][0]["energy"] < done["segments"][1]["energy"] <= 1


def test_a_failing_model_keeps_the_quick_sections_and_is_not_retried(tmp_path, monkeypatch):
    tid = db.upsert_track({"title": "A", "artist": "B", "file_path": str(_make_structured_track(tmp_path / "a.wav"))})
    monkeypatch.setattr(phrasing, "_failed", set())
    monkeypatch.setattr(structure, "available", lambda: True)
    calls = []
    monkeypatch.setattr(structure, "analyse", lambda *a: calls.append(a) or 1 / 0)
    phrasing.get_or_analyse(tid)
    res = _wait(tid)
    assert res["source"] == "dsp" and len(res["segments"]) >= 4
    phrasing.get_or_analyse(tid)
    assert len(calls) == 1


def test_low_memory_beat_decoder_matches_madmom():
    downbeats = pytest.importorskip("madmom_infer.features.downbeats")
    rng = np.random.default_rng(0)
    act = np.full((1500, 2), 0.02) + rng.random((1500, 2)) * 0.1
    act[::47, 0] = 0.6
    act[::188] = (0.05, 0.7)
    tracker = downbeats.DBNDownBeatTrackingProcessor(beats_per_bar=[3, 4], fps=100)
    for hmm in tracker.hmms:
        path, score = hmm.viterbi(act)
        mine, my_score = structure._viterbi(hmm, act)
        assert np.array_equal(path, mine)
        assert my_score == pytest.approx(score)


def test_graphics_card_failure_falls_back_to_cpu(monkeypatch):
    torch = pytest.importorskip("torch")
    used = []

    def infer(stereo, m, device):
        used.append(device)
        if device == "cuda" and len(used) == 1:
            raise torch.cuda.OutOfMemoryError("out of memory")
        return {"device": device}

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(structure, "_infer", infer)
    assert structure._infer_anywhere(None, {}) == {"device": "cpu"}
    assert structure._infer_anywhere(None, {}) == {"device": "cuda"}  # the next track tries the card again
    assert used == ["cuda", "cpu", "cuda"]


def test_without_a_graphics_card_the_cpu_is_used(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(structure, "_infer", lambda stereo, m, device: {"device": device})
    assert structure._infer_anywhere(None, {}) == {"device": "cpu"}
