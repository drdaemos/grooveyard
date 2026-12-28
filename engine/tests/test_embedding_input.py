"""The sound model must get the input it was trained on, and embeddings made from other input must go."""
import time

import numpy as np
import pytest

from grooveyard import audio, config, db, recommend

# log-mel bands above 0.5 in frame 60 of _tone(), from Essentia's own TensorflowInputMusiCNN
ESSENTIA_BANDS = {10: 0.868, 11: 1.982, 12: 5.186, 13: 5.895, 14: 5.481, 15: 4.296, 16: 1.476, 17: 0.59, 65: 3.879, 66: 3.709}


def _tone():
    t = np.arange(16000 * 3) / 16000
    y = 0.4 * np.sin(2 * np.pi * 440 * t) + 0.2 * np.sin(2 * np.pi * 3000 * t) * (1 + np.sin(4 * np.pi * t)) / 2
    return y.astype(np.float32)


def test_model_input_matches_essentia(monkeypatch):
    seen = {}

    class Session:
        def run(self, _outputs, inputs):
            seen.update(inputs)
            return [np.ones((len(inputs["melspectrogram"]), 1280), dtype=np.float32)]

    monkeypatch.setattr(audio, "_effnet", Session)
    audio.embed(_tone())
    frame = seen["melspectrogram"][0, 60]
    assert set(np.flatnonzero(frame > 0.5)) == set(ESSENTIA_BANDS)
    for band, value in ESSENTIA_BANDS.items():
        assert frame[band] == pytest.approx(value, abs=0.1)


def _old_database(tmp_path, monkeypatch):
    """A database written before EMBEDDING_VERSION existed, with one analysed owned track."""
    monkeypatch.setattr(config, "db_path", lambda: tmp_path / "old.db")
    conn = db.connect()
    conn.execute(
        "INSERT INTO tracks (id, title, artist, file_path, added_at, updated_at) VALUES (1, 'T', 'A', 'x.mp3', 0, 0)"
    )
    conn.execute(
        "INSERT INTO analysis (track_id, embedding, emb_source, bpm_est, key_est, descriptors, analysed_at)"
        " VALUES (1, ?, 'file', 124.0, '8A', '{\"mood_party\": 0.9}', ?)",
        (np.ones(1280, dtype=np.float32).tobytes(), time.time()),
    )
    conn.execute("PRAGMA user_version=0")
    _reopen()


def _reopen():
    db.connect().close()
    db._local.conns.pop(str(config.db_path()))
    db._initialized.clear()


def test_old_embeddings_are_dropped_and_analysed_again(tmp_path, monkeypatch):
    _old_database(tmp_path, monkeypatch)
    row = db.one("SELECT * FROM analysis")
    assert row["embedding"] is None and row["descriptors"] is None
    assert (row["bpm_est"], row["key_est"]) == (124.0, "8A")
    assert recommend.library_status()["analysed"] == 0

    new = np.full(1280, 0.5, dtype=np.float32)
    monkeypatch.setattr(audio, "analyse", lambda *a, **k: {"embedding": new, "bpm_est": 124.0, "key_est": "8A"})
    recommend.ensure_analysis([1])
    assert np.array_equal(recommend._features([1])[1]["vec"], new)


def test_new_embeddings_survive_a_restart(tmp_path, monkeypatch):
    _old_database(tmp_path, monkeypatch)
    vec = np.full(1280, 0.5, dtype=np.float32)
    db.connect().execute("UPDATE analysis SET embedding=?", (vec.tobytes(),))
    _reopen()
    assert np.array_equal(recommend._features([1])[1]["vec"], vec)
