"""Which signals recover the owner's hand-made crates from the library?

Leave-one-out over every track of every Serato crate with 6+ tracks: profile the crate from the
other tracks, rank the analysed library (minus those tracks), and record where the hidden track lands.

Usage: python crate_signals.py popularity.json colisten.json
"""
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

from grooveyard import db, djapps, recommend

sys.stdout.reconfigure(encoding="utf-8")
pop = json.load(open(sys.argv[1], encoding="utf-8"))
co = json.load(open(sys.argv[2], encoding="utf-8"))

lib = {os.path.normcase(r["file_path"]): r["id"] for r in db.rows("SELECT id, file_path FROM tracks WHERE file_path IS NOT NULL")}
rows = db.rows(
    "SELECT t.id, t.artist, t.year, t.bpm, t.key, a.embedding, a.bpm_est, a.key_est FROM tracks t JOIN analysis a ON a.track_id=t.id"
    " WHERE t.file_path IS NOT NULL AND a.embedding IS NOT NULL"
)
ids = np.array([r["id"] for r in rows])
idx = {t: i for i, t in enumerate(ids)}
V = np.stack([recommend._vec(r["embedding"]) for r in rows])
bpm = [r["bpm"] or r["bpm_est"] for r in rows]
key = [r["key"] or r["key_est"] for r in rows]
year = np.array([float(r["year"]) if str(r["year"] or "").isdigit() else np.nan for r in rows])


def logpop(source):
    return np.array([math.log1p((pop.get(str(t)) or {}).get(source) or 0) for t in ids])


deezer, lastfm = logpop("deezer"), logpop("lastfm")
print(f"library {len(ids)}; deezer rank found {np.mean(deezer > 0):.0%}, last.fm listeners found {np.mean(lastfm > 0):.0%}")

crates = {}
for c in djapps.serato_crates():
    if "ALL LOCAL" in c["name"]:
        continue
    tids = [lib[os.path.normcase(p)] for p in djapps.serato_paths(c["ref"]) if os.path.normcase(p) in lib]
    tids = [t for t in dict.fromkeys(tids) if t in idx]
    if len(tids) >= 6:
        crates[c["name"]] = tids


def z(x):
    x = np.where(np.isnan(x), np.nanmean(x), x)
    return (x - x.mean()) / (x.std() or 1)


def scorers(profile_ids):
    P = V[[idx[t] for t in profile_ids]]
    sound = recommend._closeness(P, V)
    p = recommend.profile(profile_ids)
    current = np.array([recommend.score(p, V[i], bpm[i], key[i], None)["score"] for i in range(len(ids))])
    colisten = np.zeros(len(ids))
    for t in profile_ids:
        for src in (co.get(str(t)) or {}).values():
            for o in (src or {}).get("owned", []):
                if o in idx:
                    colisten[idx[o]] += 1
    yrs = year[[idx[t] for t in profile_ids]]
    era = -np.abs(year - np.nanmedian(yrs)) if not np.all(np.isnan(yrs)) else np.zeros(len(ids))
    pop_ = z(deezer) + z(lastfm)
    return {
        "current (sound+tempo+key)": current,
        "sound only": sound,
        "popularity": pop_,
        "co-listening": colisten,
        "era": era,
        "engine: library_fit(current, co-listening)": np.array([recommend.library_fit(c, int(n)) for c, n in zip(current, colisten)]),
        "sound + popularity": z(sound) + z(pop_),
        "sound + co-listening": z(sound) + 2 * (colisten > 0) + colisten,
        "sound + popularity + co-listening": z(sound) + z(pop_) + 2 * (colisten > 0) + colisten,
        "sound + popularity + era + co-listening": z(sound) + z(pop_) + 0.5 * z(era) + 2 * (colisten > 0) + colisten,
    }


ranks = defaultdict(list)
per_crate = defaultdict(lambda: defaultdict(list))
for name, tids in crates.items():
    for h in tids:
        rest = [t for t in tids if t != h]
        excluded = np.isin(ids, rest)
        for s, vals in scorers(rest).items():
            vals = np.where(excluded, -np.inf, vals)
            # ties broken pessimistically: the hidden track ranks after every equal score
            r = int((vals > vals[idx[h]]).sum() + (vals == vals[idx[h]]).sum())
            ranks[s].append(r)
            per_crate[name][s].append(r)

pool = len(ids) - min(len(t) for t in crates.values()) + 1
print(f"crates: {', '.join(f'{n} ({len(t)})' for n, t in crates.items())}; pool ~{pool}; random top-20 = {20 / pool:.1%}\n")
print(f"{'signal':42} {'median rank':>11} {'top 20':>7} {'top 50':>7}")
for s, r in ranks.items():
    r = np.array(r)
    print(f"{s:42} {int(np.median(r)):>11} {np.mean(r <= 20):>7.0%} {np.mean(r <= 50):>7.0%}")
print()
for name, d in per_crate.items():
    print(name, {s: int(np.median(r)) for s, r in d.items()})
