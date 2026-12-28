"""cosine.club: raw shapes for similar / bulk / lookup, then coverage."""
import json
import random
import sys

import requests
from pyrekordbox import MasterDatabase

env = dict(line.strip().split("=", 1) for line in open(sys.argv[1], encoding="utf-8") if "=" in line)
H = {"Authorization": f"Bearer {env['COSINE_CLUB_API_KEY']}", "Accept": "application/json", "User-Agent": "grooveyard-eval/0.1"}
B = "https://cosine.club/api/v1"

for q in ["Massive Attack Silent Spring", "Sister Sledge Lost In Music", "Dua Lipa Training Season", "Bicep Glue"]:
    hits = requests.get(B + "/search", headers=H, params={"q": q, "limit": 3}, timeout=20).json().get("data", [])
    print(f"\n=== {q}: search -> {[h['name'] for h in hits]}")
    if not hits:
        continue
    r = requests.get(f"{B}/tracks/{hits[0]['id']}/similar", headers=H, params={"limit": 10}, timeout=30)
    j = r.json()
    d = j.get("data")
    if q.startswith("Massive"):
        print("raw:", json.dumps(j, ensure_ascii=False)[:1600])
    sims = d.get("similar_tracks") or d.get("similar") or d.get("tracks") if isinstance(d, dict) else d
    for s in (sims or [])[:8]:
        print("   ", json.dumps({k: v for k, v in s.items() if k not in ("id", "artist", "track") and not isinstance(v, (dict, list))}, ensure_ascii=False)[:220])

r = requests.get(B + "/tracks/lookup", headers=H, params={"url": "https://www.youtube.com/watch?v=Jb6gcoR266U"}, timeout=60)
print("\n=== lookup by YouTube URL ->", r.status_code, r.text[:500])

print("\n=== LIBRARY COVERAGE")
random.seed(3)
lib = [t for t in MasterDatabase().get_content() if t.ArtistName and t.Title]
sample = random.sample(lib, 100)
found = 0
for i in range(0, 100, 50):
    chunk = [f"{t.ArtistName} - {t.Title}" for t in sample[i : i + 50]]
    r = requests.post(B + "/search/bulk", headers=H, json={"tracks": chunk}, timeout=120)
    j = r.json()
    if i == 0:
        print("bulk status", r.status_code, "raw:", json.dumps(j, ensure_ascii=False)[:900])
    d = j.get("data")
    items = d if isinstance(d, list) else (d.get("results") or d.get("matches") or d.get("tracks") or []) if isinstance(d, dict) else []
    for it in items:
        if isinstance(it, dict) and (it.get("found") or it.get("match") or it.get("track") or it.get("id") or it.get("similar_tracks")):
            found += 1
print(f"library tracks matched in catalog: {found}/100")
