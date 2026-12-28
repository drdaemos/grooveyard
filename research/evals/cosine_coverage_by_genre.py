"""Spike: cosine.club coverage split by genre bucket (house/disco side vs open-format side)."""
import collections
import random
import re
import sys
import time

import requests
from pyrekordbox import MasterDatabase

env = dict(line.strip().split("=", 1) for line in open(sys.argv[1], encoding="utf-8") if "=" in line)
H = {"Authorization": f"Bearer {env['COSINE_CLUB_API_KEY']}", "Accept": "application/json", "User-Agent": "grooveyard-eval/0.1"}
B = "https://cosine.club/api/v1"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 50

BUCKETS = {
    "house/disco/electro": r"house|disco|electro|funk|garage|techno|dance|edm|club",
    "pop/hiphop/rnb/rock": r"pop|hip|rap|r&b|rnb|soul|rock|latin|reggaeton|indie",
}


def base(s):
    s = re.sub(r"\(.*?\)|\[.*?\]| - .*$|feat\..*|ft\..*", "", (s or "").lower())
    return re.sub(r"[^\w]+", " ", s).strip()


def full(s):
    return re.sub(r"[^\w]+", " ", (s or "").lower()).strip()


lib = [t for t in MasterDatabase().get_content() if t.ArtistName and t.Title]
genres = collections.Counter((t.GenreName or "").strip() or "<none>" for t in lib)
print("tracks:", len(lib), "| top genre tags:", genres.most_common(25))

random.seed(5)
used = set()
for name, pat in BUCKETS.items():
    pool = [t for t in lib if t.ID not in used and re.search(pat, (t.GenreName or "").lower())]
    sample = random.sample(pool, min(N, len(pool)))
    used.update(t.ID for t in pool)
    res = collections.Counter()
    for t in sample:
        for _ in range(3):
            r = requests.get(B + "/search", headers=H, params={"q": f"{t.ArtistName} {base(t.Title)}", "limit": 10}, timeout=30)
            if r.status_code != 429:
                break
            time.sleep(int(r.headers.get("Retry-After", 5)))
        hits = r.json().get("data") or []
        a = full(t.ArtistName.split(",")[0].split("&")[0])
        ok = [h for h in hits if a and (a in full(h["artist"]) or full(h["artist"]) in a)]
        if any(full(h["track"]) == full(t.Title) for h in ok):
            res["exact"] += 1
        elif any(base(h["track"]) == base(t.Title) for h in ok):
            res["other version"] += 1
        elif ok:
            res["artist only"] += 1
        else:
            res["none"] += 1
        time.sleep(0.55)
    print(f"\n{name}: pool {len(pool)}, sampled {len(sample)} -> {dict(res)}")
