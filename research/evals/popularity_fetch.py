"""Fetch popularity for every analysed library track: Deezer rank and Last.fm listeners.

Run with the engine venv. Writes popularity.json next to the given output path.
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from grooveyard import config, db
from grooveyard.music import same_song

sys.stdout.reconfigure(encoding="utf-8")
out = Path(sys.argv[1])
done = json.loads(out.read_text("utf-8")) if out.exists() else {}
key = config.get_secret("LASTFM_API_KEY")
tracks = [r for r in db.rows(
    "SELECT t.id, t.artist, t.title FROM tracks t JOIN analysis a ON a.track_id=t.id"
    " WHERE t.file_path IS NOT NULL AND a.embedding IS NOT NULL"
) if str(r["id"]) not in done]
print("to fetch", len(tracks))


def get(url, params):
    for i in range(4):
        try:
            r = requests.get(url, params=params, timeout=15)
            if r.status_code == 200:
                return r.json()
        except requests.RequestException:
            pass
        time.sleep(1 + 2 * i)
    return None


def one(t):
    artist, title = t["artist"] or "", t["title"] or ""
    res = {"deezer": None, "lastfm": None}
    d = get("https://api.deezer.com/search", {"q": f"{artist} {title}", "limit": 5})
    for hit in (d or {}).get("data", []):
        if same_song(artist, title, hit["artist"]["name"], hit["title"]):
            res["deezer"] = hit["rank"]
            break
    lf = get("https://ws.audioscrobbler.com/2.0/", {
        "method": "track.getInfo", "api_key": key, "artist": artist, "track": title, "autocorrect": 1, "format": "json",
    })
    if lf and "track" in lf:
        res["lastfm"] = int(lf["track"].get("listeners") or 0)
    return str(t["id"]), res


with ThreadPoolExecutor(4) as ex:
    for i, (tid, res) in enumerate(ex.map(one, tracks)):
        done[tid] = res
        if i % 100 == 0:
            out.write_text(json.dumps(done), "utf-8")
            print(i, flush=True)
out.write_text(json.dumps(done), "utf-8")
print("done", len(done))
