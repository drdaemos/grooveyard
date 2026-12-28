"""For every track in the owner's small Serato crates, ask the co-listening sources (Spotify radio,
YouTube Music radio, Last.fm similar) and record which owned tracks come back.

Run with the engine venv. Writes {track_id: {source: [owned track ids]}} to the given path.
"""
import json
import os
import sys
from pathlib import Path

from grooveyard import db, djapps
from grooveyard.library import find_owned
from grooveyard.sources import LastFm, Seed, SpotifyRadio, YouTubeMusicRadio

sys.stdout.reconfigure(encoding="utf-8")
out = Path(sys.argv[1])
lib = {os.path.normcase(r["file_path"]): r["id"] for r in db.rows("SELECT id, file_path FROM tracks WHERE file_path IS NOT NULL")}
ids = set()
for c in djapps.serato_crates():
    if "ALL LOCAL" not in c["name"]:
        ids |= {lib[os.path.normcase(p)] for p in djapps.serato_paths(c["ref"]) if os.path.normcase(p) in lib}
result = json.loads(out.read_text("utf-8")) if out.exists() else {}
sources = [SpotifyRadio(), YouTubeMusicRadio(), LastFm()]
for tid in sorted(ids):
    if str(tid) in result:
        continue
    t = db.one("SELECT artist, title, spotify_uri FROM tracks WHERE id=?", (tid,))
    seed = Seed(tid, t["artist"], t["title"], t["spotify_uri"])
    per = {}
    for s in sources:
        try:
            cands = s.for_seed(seed)
        except Exception as e:  # noqa: BLE001
            print("  fail", s.name, e)
            per[s.name] = None
            continue
        owned = [find_owned(c.artist, c.title, c.duration_ms) for c in cands]
        per[s.name] = {"n": len(cands), "owned": sorted({o for o in owned if o and o != tid})}
    result[str(tid)] = per
    out.write_text(json.dumps(result), "utf-8")
    print(t["artist"], "-", t["title"], {k: (v and (v["n"], len(v["owned"]))) for k, v in per.items()}, flush=True)
