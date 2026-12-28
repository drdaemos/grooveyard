import importlib
import sqlite3
from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient


def _client(monkeypatch, token=""):
    monkeypatch.setenv("GROOVEYARD_TOKEN", token)
    from grooveyard import api

    importlib.reload(api)
    return TestClient(api.app)


def test_token_required(monkeypatch):
    c = _client(monkeypatch, "secret")
    assert c.get("/health").status_code == 200
    assert c.get("/crates").status_code == 401
    assert c.get("/crates", headers={"x-grooveyard-token": "secret"}).status_code == 200
    assert c.get("/crates?token=secret").status_code == 200


def test_cors_headers_present_on_401_and_unhandled_500(monkeypatch):
    monkeypatch.setenv("GROOVEYARD_TOKEN", "secret")
    from grooveyard import api

    importlib.reload(api)

    @api.app.get("/_test_boom")
    def _test_boom():
        raise RuntimeError("boom detail")

    c = TestClient(api.app, raise_server_exceptions=False)
    origin = "http://tauri.localhost"

    r401 = c.get("/crates", headers={"Origin": origin})
    assert r401.status_code == 401
    assert r401.headers.get("access-control-allow-origin") == origin

    r500 = c.get("/_test_boom", headers={"Origin": origin, "x-grooveyard-token": "secret"})
    assert r500.status_code == 500
    assert r500.headers.get("access-control-allow-origin") == origin
    assert "boom detail" in r500.json()["detail"]


def test_concurrent_connect_migration_on_legacy_db(tmp_path):
    from grooveyard import db

    p = tmp_path / "legacy_race.db"
    raw = sqlite3.connect(p)
    raw.executescript(
        """
        CREATE TABLE tracks (
            id INTEGER PRIMARY KEY, title TEXT NOT NULL DEFAULT '', artist TEXT NOT NULL DEFAULT '',
            album TEXT, genre TEXT, label TEXT, year INTEGER, comment TEXT, rating INTEGER,
            bpm REAL, key TEXT, duration_ms INTEGER, bitrate INTEGER,
            file_path TEXT UNIQUE, rekordbox_id TEXT UNIQUE, spotify_uri TEXT UNIQUE,
            youtube_id TEXT, cosine_id TEXT, deezer_id TEXT, preview_url TEXT, image_url TEXT,
            song_key TEXT NOT NULL DEFAULT '', added_at REAL NOT NULL, updated_at REAL NOT NULL
        );
        CREATE TABLE analysis (
            track_id INTEGER PRIMARY KEY, embedding BLOB, emb_source TEXT,
            bpm_est REAL, key_est TEXT, error TEXT, analysed_at REAL NOT NULL
        );
        CREATE TABLE crates (id INTEGER PRIMARY KEY, name TEXT NOT NULL, spotify_uri TEXT, created_at REAL NOT NULL, synced_at REAL);
        CREATE TABLE crate_links (
            id INTEGER PRIMARY KEY, crate_id INTEGER NOT NULL, kind TEXT NOT NULL,
            ref TEXT NOT NULL, name TEXT NOT NULL, synced_at REAL, error TEXT,
            UNIQUE (crate_id, kind, ref)
        );
        CREATE TABLE crate_tracks (
            crate_id INTEGER NOT NULL, track_id INTEGER NOT NULL, origin TEXT NOT NULL,
            position INTEGER, added_at REAL NOT NULL, pushed INTEGER NOT NULL DEFAULT 1,
            PRIMARY KEY (crate_id, track_id)
        );
        INSERT INTO tracks (title, artist, file_path, bitrate, song_key, added_at, updated_at)
        VALUES ('Lost In Music', 'Sister Sledge', 'C:\\m\\lost.mp3', 320, 'sister sledge|lost in music', 1, 1);
        """
    )
    raw.commit()
    raw.close()

    def worker(_):
        db._local.conns = {}
        conn = db.connect(p)
        return conn.execute("SELECT version_key FROM tracks").fetchone()[0]

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(worker, range(8)))
    assert results == ["sister sledge|lost in music|original"] * 8


def test_crate_crud_and_decisions(monkeypatch):
    c = _client(monkeypatch)
    r = c.post("/crates", json={"name": "Party Peak"})
    assert r.status_code == 200 and r.json()["job"] is None
    cid = r.json()["crate"]["id"]
    from grooveyard import db

    tid = db.upsert_track({"title": "T", "artist": "A", "file_path": "C:\\x.mp3"})
    assert c.post(f"/crates/{cid}/tracks", json={"track_id": tid}).status_code == 200
    crate = c.get(f"/crates/{cid}").json()
    assert crate["tracks"][0]["owned"] is True and crate["tracks"][0]["origin"] == "manual"
    assert c.get("/crates").json()[0]["tracks"] == 1
    assert c.post(f"/crates/{cid}/decisions", json={"track_id": tid, "decision": "nope"}).status_code == 400
    assert c.get(f"/crates/{cid}/recommendations").json() == []
    assert c.delete(f"/crates/{cid}/tracks/{tid}").json()["ok"]
    assert c.patch(f"/crates/{cid}", json={"name": "Peak"}).json()["name"] == "Peak"


def test_bad_spotify_link_is_rejected(monkeypatch):
    c = _client(monkeypatch)
    cid = c.post("/crates", json={"name": "x"}).json()["crate"]["id"]
    r = c.post(f"/crates/{cid}/links", json={"kind": "spotify", "ref": "https://open.spotify.com/track/2NQhQlcVAcDRN3jf6FDTlm"})
    assert r.status_code == 400
    assert c.post(f"/crates/{cid}/links", json={"kind": "tidal", "ref": "x"}).status_code == 400


def test_suggestions_keep_added_tracks_hide_rejected_and_page(monkeypatch):
    c = _client(monkeypatch)
    from grooveyard import crates, db

    cid = crates.create("C")
    ids = [db.upsert_track({"artist": f"A{i}", "title": f"T{i}"}) for i in range(4)]
    for i, tid in enumerate(ids):
        db.connect().execute(
            "INSERT INTO recommendations (crate_id, track_id, scope, score, created_at) VALUES (?, ?, 'outside', ?, 0)",
            (cid, tid, 1 - i / 10),
        )

    def listed(limit=100):
        return [r["id"] for r in c.get(f"/crates/{cid}/recommendations?limit={limit}").json()]

    def decide(tid, decision):
        assert c.post(f"/crates/{cid}/decisions", json={"track_id": tid, "decision": decision}).status_code == 200

    assert listed(2) == ids[:2]
    decide(ids[0], "keep")
    decide(ids[1], "reject")
    assert listed() == [ids[0], ids[2], ids[3]]
    decide(ids[1], "undo")
    assert listed() == ids
