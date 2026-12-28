"""Spike: cosine.club coverage of the library using text search + title verification."""
import random
import re
import sys
import time

import requests
from pyrekordbox import MasterDatabase

env = dict(line.strip().split("=", 1) for line in open(sys.argv[1], encoding="utf-8") if "=" in line)
H = {"Authorization": f"Bearer {env['COSINE_CLUB_API_KEY']}", "Accept": "application/json", "User-Agent": "grooveyard-eval/0.1"}
B = "https://cosine.club/api/v1"


def base(s):
    """Title without version info: 'Glue (Extended Mix)' -> 'glue'."""
    s = re.sub(r"\(.*?\)|\[.*?\]| - .*$|feat\..*|ft\..*", "", (s or "").lower())
    return re.sub(r"[^\w]+", " ", s).strip()


def full(s):
    return re.sub(r"[^\w]+", " ", (s or "").lower()).strip()


random.seed(3)
lib = [t for t in MasterDatabase().get_content() if t.ArtistName and t.Title]
sample = random.sample(lib, 100)
exact = same_song = artist_only = none = 0
misses = []
for t in sample:
    for attempt in range(3):
        r = requests.get(B + "/search", headers=H, params={"q": f"{t.ArtistName} {base(t.Title)}", "limit": 10}, timeout=30)
        if r.status_code != 429:
            break
        time.sleep(int(r.headers.get("Retry-After", 5)))
    hits = r.json().get("data") or []
    a = full(t.ArtistName.split(",")[0].split("&")[0])
    ok_artist = [h for h in hits if a and (a in full(h["artist"]) or full(h["artist"]) in a)]
    if any(full(h["track"]) == full(t.Title) for h in ok_artist):
        exact += 1
    elif any(base(h["track"]) == base(t.Title) for h in ok_artist):
        same_song += 1
    elif ok_artist:
        artist_only += 1
        misses.append(f"{t.ArtistName} - {t.Title}")
    else:
        none += 1
        misses.append(f"{t.ArtistName} - {t.Title}")
    time.sleep(0.55)

print(f"exact version found:        {exact}/100")
print(f"same song, other version:   {same_song}/100")
print(f"artist known, song missing: {artist_only}/100")
print(f"artist not found:           {none}/100")
print("sample of misses:")
for m in misses[:15]:
    print("   ", m)
