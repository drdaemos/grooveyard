"""Spike: is the mir-aidj DJ Mix dataset usable as a 'played together' source?"""
import collections
import json
import re
import sys

from pyrekordbox import MasterDatabase

mixes = json.load(open(sys.argv[1], encoding="utf-8"))


def clean(title):
    t = re.sub(r"^\[[^\]]*\]\s*", "", title or "")  # leading [05] timestamp
    t = re.sub(r"\s*\[[^\]]*\]\s*$", "", t)  # trailing [Label - CAT]
    return t.strip()


def norm(s):
    s = re.sub(r"\(.*?\)|\[.*?\]", "", (s or "").lower())
    s = re.sub(r"\s(feat\.?|ft\.?|featuring)\s[^-]*", " ", s)  # drop the guest, keep ' - title'
    return re.sub(r"[^\w]+", " ", s).strip()


years = collections.Counter()
track_mixes = collections.defaultdict(set)
names = {}
adj = collections.defaultdict(collections.Counter)
n_slots = n_ident = 0
for m in mixes:
    y = re.match(r"(\d{4})", m["title"])
    years[(int(y.group(1)) // 5 * 5) if y else None] += 1
    prev = None
    for t in m["tracklist"]:
        n_slots += 1
        key = norm(clean(t["title"]))
        if not key or "?" in t["title"]:
            prev = None
            continue
        n_ident += 1
        names[key] = clean(t["title"])
        track_mixes[key].add(m["id"])
        if prev and prev != key:
            adj[prev][key] += 1
            adj[key][prev] += 1
        prev = key

print(f"mixes: {len(mixes)} | tracklist slots: {n_slots} | named: {n_ident} | unique tracks: {len(track_mixes)}")
print("with youtube id:", sum(1 for m in mixes for t in m["tracklist"] if t.get("id")))
print("mixes by 5-year period:", dict(sorted((k, v) for k, v in years.items() if k)))
cnt = collections.Counter(len(v) for v in track_mixes.values())
print("tracks in 1 mix:", cnt[1], "| 2-4:", sum(v for k, v in cnt.items() if 2 <= k <= 4), "| 5+:", sum(v for k, v in cnt.items() if k >= 5))
print("most played:", [(names[k], len(v)) for k, v in sorted(track_mixes.items(), key=lambda kv: -len(kv[1]))[:8]])

lib = [t for t in MasterDatabase().get_content() if t.ArtistName and t.Title]
hits = []
for t in lib:
    k = norm(f"{t.ArtistName} - {t.Title}")
    if k in track_mixes:
        hits.append((t, k))
print(f"\nlibrary tracks present in dataset: {len(hits)}/{len(lib)}")
print("of those, with 3+ distinct neighbours:", sum(1 for _, k in hits if len(adj[k]) >= 3))
for t, k in sorted(hits, key=lambda h: -len(adj[h[1]]))[:5]:
    print(f"\n  {t.ArtistName} - {t.Title}  (in {len(track_mixes[k])} mixes, {len(adj[k])} neighbours)")
    for n, c in adj[k].most_common(6):
        print(f"      x{c}  {names[n]}")
