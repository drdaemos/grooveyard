"""Local HTTP API for the desktop app. Bound to 127.0.0.1; requests carry the app's token."""
from __future__ import annotations

import json
import logging
import mimetypes
import os
import secrets
from contextlib import asynccontextmanager

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from . import config, crates, db, discovery, djapps, downloads, jobs, library, phrasing, recommend, soulseek, spotify, youtube

log = logging.getLogger(__name__)
TOKEN = os.environ.get("GROOVEYARD_TOKEN") or ""


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        db.backup()  # before migrations touch the database
    except Exception:  # noqa: BLE001  a failed backup must not stop the app
        log.exception("database backup failed")
    downloads.clear_cache()
    db.connect()  # run schema & migrations once before accepting concurrent UI requests
    spotify.warm_playlists()  # so the playlist picker opens instantly
    yield


app = FastAPI(title="Grooveyard engine", lifespan=lifespan)


@app.middleware("http")
async def auth(request: Request, call_next):
    if TOKEN and request.method != "OPTIONS" and request.url.path != "/health":
        given = request.headers.get("x-grooveyard-token") or request.query_params.get("token") or ""
        if not secrets.compare_digest(given, TOKEN):
            return JSONResponse({"detail": "bad token"}, status_code=401)
    try:
        return await call_next(request)
    except Exception as e:  # noqa: BLE001  keep 500s inside CORSMiddleware so the UI sees real errors
        log.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse({"detail": f"{type(e).__name__}: {e}"}, status_code=500)


# Added AFTER `auth` so CORSMiddleware is outermost and attaches CORS headers to 401/500 responses too.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["tauri://localhost", "http://tauri.localhost", "https://tauri.localhost", "http://localhost:1420"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(ValueError)
async def value_error(_: Request, e: ValueError):
    return JSONResponse({"detail": str(e)}, status_code=400)


@app.exception_handler(spotify.SpotifyError)
async def spotify_error(_: Request, e: spotify.SpotifyError):
    return JSONResponse({"detail": str(e)}, status_code=409)


TRACK_SQL = """
SELECT t.id, t.title, t.artist, t.album, t.genre, t.year, t.duration_ms, t.spotify_uri, t.youtube_id,
       t.image_url, t.file_path IS NOT NULL AS owned,
       COALESCE(t.bpm, a.bpm_est) AS bpm, COALESCE(t.key, a.key_est) AS key,
       (t.file_path IS NOT NULL OR t.preview_url IS NOT NULL OR t.spotify_uri IS NOT NULL OR t.youtube_id IS NOT NULL) AS playable,
       a.embedding IS NOT NULL AS analysed,
       (SELECT f.quality_status FROM track_files f WHERE f.track_id=t.id AND f.is_primary=1) AS quality,
       CASE WHEN t.file_path IS NOT NULL THEN t.bitrate END AS bitrate
FROM tracks t LEFT JOIN analysis a ON a.track_id = t.id
"""


def _track(r: dict) -> dict:
    r = dict(r)
    r["owned"] = bool(r["owned"])
    r["playable"] = bool(r["playable"])
    r["analysed"] = bool(r.get("analysed"))
    return r


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/status")
def status():
    s = config.Settings.load()
    return {
        "library": recommend.library_status(),
        "settings": {"music_folders": s.music_folders, "use_rekordbox": s.use_rekordbox,
                     "download_folder": s.download_folder, "soulseek_open_port": s.soulseek_open_port},
        "download_folder": str(downloads.folder()),
        "secrets": config.secret_status(),
        "sources": [src.name for src in __import__("grooveyard.sources", fromlist=["all_sources"]).all_sources()],
        "jobs": jobs.active(),
    }


@app.put("/settings")
def put_settings(body: dict = Body(...)):
    s = config.Settings.load()
    if "music_folders" in body:
        s.music_folders = [f for f in body["music_folders"] if f]
    if "use_rekordbox" in body:
        s.use_rekordbox = bool(body["use_rekordbox"])
    if "download_folder" in body:
        chosen = (body["download_folder"] or "").strip()
        if chosen and not os.path.isabs(chosen):
            raise ValueError("The download folder needs a full path, such as E:\\Music\\Grooveyard")
        s.download_folder = chosen
    if "soulseek_open_port" in body:
        s.soulseek_open_port = bool(body["soulseek_open_port"])
    s.save()
    return {"ok": True}


@app.put("/secrets/{name}")
def put_secret(name: str, body: dict = Body(...)):
    config.set_secret(name, (body.get("value") or "").strip() or None)
    if name == "SPOTIFY_COOKIE":
        spotify.warm_playlists()
    if name.startswith("SOULSEEK_"):
        soulseek.disconnect()
    return config.secret_status()


@app.get("/spotify/me")
def spotify_me():
    return spotify.verify_login()


@app.get("/soulseek/me")
def soulseek_me():
    return soulseek.verify_login()


@app.get("/youtube/me")
def youtube_me():
    return youtube.verify_login()


@app.post("/library/import")
def library_import():
    return jobs.start("library-import", library.import_library, key="library-import")


@app.post("/library/analyse")
def library_analyse():
    return jobs.start("library-analyse", recommend.analyse_library, key="library-analyse")


@app.get("/library/search")
def library_search(q: str = "", limit: int = 50):
    like = f"%{q.strip()}%"
    return [_track(r) for r in db.rows(
        TRACK_SQL + " WHERE t.file_path IS NOT NULL AND (t.title LIKE ? OR t.artist LIKE ?) ORDER BY t.artist, t.title LIMIT ?",
        (like, like, limit),
    )]


@app.get("/jobs")
def list_jobs():
    return jobs.active()


@app.get("/jobs/{jid}")
def get_job(jid: int):
    j = jobs.get(jid)
    if not j:
        raise HTTPException(404, "no such job")
    return j


@app.get("/crates")
def list_crates():
    return db.rows(
        "SELECT c.*, COUNT(ct.track_id) AS tracks, SUM(t.file_path IS NOT NULL) AS owned,"
        " (SELECT GROUP_CONCAT(DISTINCT l.kind) FROM crate_links l WHERE l.crate_id=c.id) AS sources"
        " FROM crates c LEFT JOIN crate_tracks ct ON ct.crate_id=c.id LEFT JOIN tracks t ON t.id=ct.track_id"
        " GROUP BY c.id ORDER BY c.name COLLATE NOCASE"
    )


@app.get("/sources/{kind}/playlists")
def source_playlists(kind: str, refresh: bool = False):
    """Playlists that can be linked to a crate. Spotify's come from cache; `refresh` reloads them."""
    if kind == "spotify":
        return [{"ref": p["uri"], "name": p["name"], "folder": p["folder"]} for p in spotify.playlists(refresh)]
    if kind == "rekordbox":
        return djapps.rekordbox_playlists()
    if kind == "serato":
        return djapps.serato_crates()
    raise HTTPException(404, "unknown source")


def _sync_job(cid: int):
    return jobs.start("crate-sync", crates.sync, cid, key=f"sync:{cid}")


@app.post("/crates")
def create_crate(body: dict = Body(...)):
    """Body: name, and optionally links: [{kind, ref, name}]. Linked crates sync right away."""
    cid = crates.create(body.get("name") or "", body.get("links") or [])
    crate = db.one("SELECT * FROM crates WHERE id=?", (cid,))
    return {"crate": crate, "job": _sync_job(cid) if body.get("links") else None}


@app.patch("/crates/{cid}")
def update_crate(cid: int, body: dict = Body(...)):
    if "name" in body:
        crates.rename(cid, body["name"])
    return db.one("SELECT * FROM crates WHERE id=?", (cid,))


@app.post("/crates/{cid}/links")
def add_link(cid: int, body: dict = Body(...)):
    crates.add_link(cid, body["kind"], body["ref"], body.get("name"))
    return {"links": crates.links(cid), "job": _sync_job(cid)}


@app.patch("/crates/{cid}/links/{link_id}")
def update_link(cid: int, link_id: int, body: dict = Body(...)):
    """Body: two_way. Turning it on syncs right away."""
    on = bool(body["two_way"])
    crates.set_two_way(cid, link_id, on)
    return {"links": crates.links(cid), "job": _sync_job(cid) if on else None}


@app.post("/crates/{cid}/playlists")
def create_playlist(cid: int, body: dict = Body(...)):
    """Body: kind. Makes a Spotify playlist or Serato crate with this crate's name and tracks."""
    crates.create_playlist(cid, body["kind"])
    return {"links": crates.links(cid), "job": _sync_job(cid)}


@app.delete("/crates/{cid}/links/{link_id}")
def remove_link(cid: int, link_id: int):
    crates.remove_link(cid, link_id)
    return {"links": crates.links(cid)}


@app.delete("/crates/{cid}")
def delete_crate(cid: int):
    crates.delete(cid)
    return {"ok": True}


@app.get("/links/undecided")
def undecided_links(crate_id: int | None = None):
    return crates.undecided_links(crate_id)


@app.post("/links/decide")
def decide_links(body: dict = Body(...)):
    """Body: ids, two_way. The next sync writes to the links that sync both ways."""
    crates.decide_links([int(i) for i in body["ids"]], bool(body["two_way"]))
    return {"ok": True}


@app.post("/sync")
def sync_all():
    return jobs.start("sync-all", crates.sync_all, key="sync-all")


@app.post("/crates/{cid}/sync")
def sync_crate(cid: int):
    return _sync_job(cid)


@app.get("/crates/{cid}")
def get_crate(cid: int):
    crate = db.one("SELECT * FROM crates WHERE id=?", (cid,))
    if not crate:
        raise HTTPException(404, "no such crate")
    tracks = db.rows(
        TRACK_SQL.replace("SELECT ", "SELECT ct.origin, ct.pushed, ct.position, ", 1)
        + " JOIN crate_tracks ct ON ct.track_id=t.id WHERE ct.crate_id=? ORDER BY ct.position IS NULL, ct.position, ct.added_at",
        (cid,),
    )
    states = downloads.states([t["id"] for t in tracks])
    return {"crate": crate, "links": crates.links(cid), "tracks": [{**_track(t), "download": states.get(t["id"])} for t in tracks]}


@app.post("/crates/{cid}/tracks")
def add_crate_track(cid: int, body: dict = Body(...)):
    crates.add_track(cid, int(body["track_id"]))
    return {"ok": True}


@app.delete("/crates/{cid}/tracks/{tid}")
def remove_crate_track(cid: int, tid: int):
    return crates.remove_track(cid, tid)


@app.post("/crates/{cid}/download")
def download_missing(cid: int):
    """Fetch every crate track that has no file."""
    return {"queued": downloads.start(downloads.missing(cid))}


@app.delete("/crates/{cid}/download")
def stop_crate_downloads(cid: int):
    downloads.cancel([r["track_id"] for r in db.rows("SELECT track_id FROM crate_tracks WHERE crate_id=?", (cid,))])
    return {"ok": True}


@app.post("/tracks/{tid}/download")
def download_track(tid: int):
    """Fetch one track, or a better copy when its file is below the quality standard."""
    return {"queued": downloads.start([tid])}


@app.delete("/tracks/{tid}/download")
def stop_download(tid: int):
    downloads.cancel([tid])
    return {"ok": True}


@app.post("/crates/{cid}/recommend")
def start_recommend(cid: int, body: dict = Body(default={})):
    seed = int(body.get("seed_track_id") or 0)
    return jobs.start("recommend", recommend.recommend, cid, seed, key=f"recommend:{cid}:{seed}")


@app.get("/crates/{cid}/recommendations")
def get_recommendations(cid: int, scope: str = "outside", seed: int = 0, limit: int = 100):
    """Best suggestions first. Tracks added to the crate stay in the list until the next search."""
    recs = db.rows(
        TRACK_SQL.replace("SELECT ", "SELECT r.score, r.sound, r.tempo AS tempo_fit, r.key AS key_fit, r.agreement, r.crate_fit, r.sources, r.created_at, ", 1)
        + " JOIN recommendations r ON r.track_id=t.id"
        " LEFT JOIN decisions d ON d.crate_id=r.crate_id AND d.track_id=r.track_id AND d.decision='reject'"
        " WHERE r.crate_id=? AND r.seed_id=? AND r.scope=? AND d.track_id IS NULL"
        " ORDER BY r.score DESC, r.track_id LIMIT ?",
        (cid, seed, scope, limit),
    )
    for r in recs:
        r["sources"] = json.loads(r["sources"])
    return [_track(r) for r in recs]


@app.post("/crates/{cid}/decisions")
def decide(cid: int, body: dict = Body(...)):
    return crates.decide(cid, int(body["track_id"]), body["decision"])


@app.get("/crates/{cid}/holdout")
def holdout(cid: int):
    return recommend.holdout(cid)


_AUDIO_MIME = {".m4a": "audio/mp4", ".webm": "audio/webm", ".opus": "audio/ogg", ".ogg": "audio/ogg"}


@app.get("/tracks/{tid}/audio")
def track_audio(tid: int):
    t = db.one("SELECT * FROM tracks WHERE id=?", (tid,))
    if not t:
        raise HTTPException(404, "no such track")
    if t["file_path"] and os.path.exists(t["file_path"]):
        path = t["file_path"]
    else:
        path = None
        try:
            preview = recommend.fetch_preview(t)
            if preview:
                path = str(preview)
        except Exception:  # noqa: BLE001
            if not t["youtube_id"]:
                raise
        if not path and t["youtube_id"]:
            excerpt = discovery.youtube_preview_excerpt(t["youtube_id"], config.cache_dir("previews"))
            if excerpt:
                path = str(excerpt)
        if not path:
            raise HTTPException(404, "no preview for this track")
    ext = os.path.splitext(path)[1].lower()
    return FileResponse(path, media_type=_AUDIO_MIME.get(ext) or mimetypes.guess_type(path)[0] or "audio/mpeg")


@app.get("/tracks/{tid}/phrasing")
def track_phrasing(tid: int):
    try:
        return phrasing.get_or_analyse(tid)
    except LookupError as e:
        raise HTTPException(404, str(e)) from e
