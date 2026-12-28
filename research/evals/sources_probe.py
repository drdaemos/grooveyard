"""Probe Last.fm and cosine.club with keys from the project .env (keys are never printed)."""
import json
import sys

import requests

env = dict(
    line.strip().split("=", 1) for line in open(sys.argv[1], encoding="utf-8") if "=" in line
)
SEEDS = [("Massive Attack", "Silent Spring"), ("Sister Sledge", "Lost In Music"), ("Dua Lipa", "Training Season"), ("Bicep", "Glue")]


def short(obj, n=900):
    s = json.dumps(obj, ensure_ascii=False)
    return s[:n] + ("..." if len(s) > n else "")


print("##### LAST.FM")
for artist, title in SEEDS:
    r = requests.get(
        "https://ws.audioscrobbler.com/2.0/",
        params={"method": "track.getSimilar", "artist": artist, "track": title, "autocorrect": 1,
                "limit": 50, "api_key": env["LASTFM_API_KEY"], "format": "json"},
        timeout=20,
    )
    j = r.json()
    sims = j.get("similartracks", {}).get("track", [])
    print(f"\n{artist} - {title}: HTTP {r.status_code}, {len(sims)} similar" + (f" | error: {j.get('message')}" if "error" in j else ""))
    for s in sims[:8]:
        print(f"   {float(s.get('match', 0)):.2f}  {s['artist']['name']} - {s['name']}")

print("\n##### COSINE.CLUB")
H = {"Authorization": f"Bearer {env['COSINE_CLUB_API_KEY']}", "Accept": "application/json"}
B = "https://cosine.club/api/v1"
for path in ["", "/openapi.json", "/docs", "/me", "/search?q=bicep glue", "/tracks/search?q=bicep glue", "/search/tracks?q=bicep glue"]:
    r = requests.get(B + path, headers=H, timeout=20)
    limits = {k: v for k, v in r.headers.items() if "ratelimit" in k.lower()}
    print(f"\nGET {path or '/'} -> {r.status_code} {limits}\n   {r.text[:900]}")
r = requests.post(B + "/search/bulk", headers=H, json={"queries": [f"{a} - {t}" for a, t in SEEDS]}, timeout=30)
print(f"\nPOST /search/bulk -> {r.status_code}\n   {r.text[:1500]}")
