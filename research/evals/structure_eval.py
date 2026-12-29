"""Section detectors against hand-marked sections (Raveform: club, Harmonix: pop), on library files.
Silent, read-only.

Run from engine/: uv run python ../research/evals/structure_eval.py [max_tracks] [out_dir] [music_folder]
The music folder adds files that rekordbox lists under an old drive or does not list at all.
"""
import csv, io, itertools, json, re, shutil, sys, time, urllib.request, zipfile
from pathlib import Path

import numpy as np

from grooveyard import phrasing, structure

URL = "https://huggingface.co/datasets/taejunkim/raveform/resolve/main/raveform.zip"


class Remote(io.RawIOBase):
    """Reads parts of the archive, not all 479 MB."""
    def __init__(self, url):
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as r:
            self.url, self.size = r.url, int(r.headers["Content-Length"])
        self.pos = 0
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, o, w=0):
        self.pos = o if w == 0 else self.pos + o if w == 1 else self.size + o
        return self.pos
    def readinto(self, b):
        if self.pos >= self.size: return 0
        end = min(self.pos + len(b), self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(req) as r: d = r.read()
        b[: len(d)] = d; self.pos += len(d); return len(d)


def words(s):
    s = re.sub(r"\[[^\]]*\]|\(original mix\)", " ", (s or "").lower())
    return frozenset(re.findall(r"[^\W_]+", s)) - {"feat", "ft", "the", "and", "original", "mix", "extended"}


def hits(ref, est, tol):
    """One-to-one matches between two sorted lists of times."""
    n = i = j = 0
    while i < len(ref) and j < len(est):
        if abs(ref[i] - est[j]) <= tol: n += 1; i += 1; j += 1
        elif ref[i] < est[j]: i += 1
        else: j += 1
    return n


def f1(ref, est, tol):
    return 2 * hits(ref, est, tol) / max(len(ref) + len(est), 1)


HARMONIX = "https://raw.githubusercontent.com/urinieto/harmonixset/master/dataset/"
SONG_WORDS = {"intro": "intro", "outro": "outro", "verse": "verse", "prechorus": "verse", "chorus": "chorus", "postchorus": "chorus",
              "break": "breakdown", "breakdown": "breakdown", "bridge": "bridge", "inst": "instrumental", "instrumental": "instrumental",
              "solo": "instrumental"}


def fetch(url):
    with urllib.request.urlopen(url) as r: return r.read().decode("utf-8")


def harmonix(out):
    """The pop set in the same shape as Raveform's; the marks are fetched only for matched songs."""
    f = out / "harmonix.csv"
    if not f.exists(): f.write_text(fetch(HARMONIX + "metadata.csv"), encoding="utf-8")
    for r in csv.DictReader(io.StringIO(f.read_text(encoding="utf-8"))):
        yield {"key": r["File"], "title": f"{r['Artist']} {r['Title']}", "duration": float(r["Duration"]), "genre": r["Genre"],
               "fold": -1, "average_bpm": float(r["BPM"]), "sections": None}


def harmonix_sections(key):
    lines = [l.split(None, 1) for l in fetch(HARMONIX + f"segments/{key}.txt").splitlines() if l.strip()]
    name = lambda n: re.sub(r"[^a-z]", "", n.lower())
    return [{"name": name(n), "start": float(t)} for t, n in lines]


COARSE = {"chorus": "high", "bridge": "low", "instrumental": "mid", "drop": "high", "breakdown": "low", "intro": "edge", "outro": "edge", "build": "mid", "cooldown": "mid", "verse": "mid"}


def score(truth, segs, dur):
    ref = [s["start_s"] for s in truth[1:]]; est = [s["start_s"] for s in segs[1:]]
    grid = np.arange(0.25, dur - 0.25, 0.5)
    at = lambda ss: [next((s["label"] for s in reversed(ss) if s["start_s"] <= t), "") for t in grid]
    a, b = at(truth), at(segs)
    return dict(hr05=f1(ref, est, 0.5), hr3=f1(ref, est, 3), label=np.mean([x == y for x, y in zip(a, b)]),
                coarse=np.mean([COARSE.get(x) == COARSE.get(y) for x, y in zip(a, b)]), n=len(segs))


def best(marks, segs, dur):
    est = [s["start_s"] for s in segs[1:]]
    def fit(c):
        ref = [m["start_s"] + c for m in marks[1:]]
        return f1(ref, est, 0.3) + f1(ref, est, 0.5) + 0.1 * f1(ref, est, 3) - 0.001 * abs(c)
    c = max(np.arange(-4, 4.01, 0.1), key=fit)
    return score([{**m, "start_s": max(0.0, m["start_s"] + c)} for m in marks], segs, dur) | {"shift": c}


AUDIO = {".mp3", ".flac", ".wav", ".aiff", ".aif", ".m4a", ".ogg", ".opus"}


def unlisted(music, seen):
    """Files in the music folder that rekordbox does not list."""
    import mutagen
    for f in sorted(music.rglob("*")):
        if f.suffix.lower() not in AUDIO or f in seen: continue
        try: tags = mutagen.File(f, easy=True); length = tags.info.length
        except Exception: continue  # not readable as audio
        artist, title = ((tags.get(k) or [""])[0] for k in ("artist", "title"))
        yield str(f), f"{artist} {title}" if artist and title else re.sub(r"^[\d\s.\-_]+", "", f.stem), length, None


def library(out, music=None):
    """Library files, read from a copy of the database so that rekordbox's own files stay untouched."""
    from pyrekordbox import MasterDatabase
    from pyrekordbox.config import get_config
    db = Path(get_config("rekordbox7", "db_path"))
    root = db.parent / "share"
    copy = out / "rekordbox" / "master.db"; copy.parent.mkdir(exist_ok=True)
    for ext in ("", "-wal"):
        if Path(f"{db}{ext}").exists(): shutil.copyfile(f"{db}{ext}", f"{copy}{ext}")
    with MasterDatabase(path=copy, db_dir=db.parent) as rb:
        found = {}
        for c in rb.get_content():
            if not c.FolderPath: continue
            f = Path(c.FolderPath)
            if not f.is_file():
                f = music / f.relative_to(f.anchor) if music and f.anchor else None  # the drive moved
                if f is None or not f.is_file() or f in found: continue
            ext = root / c.AnalysisDataPath.lstrip("/\\") if c.AnalysisDataPath else None
            found[f] = str(f), f"{c.ArtistName or ''} {c.Title or ''}", c.Length or 0, ext.with_suffix(".EXT") if ext else None
    yield from found.values()
    if music: yield from unlisted(music, found)


def closest(w, duration, index):
    """The file with the most similar title among those of the right length."""
    sim = lambda x: len(w & x[0]) / max(len(w | x[0]), 1)
    b = max((x for x in index if abs(x[3] - duration) <= 4), key=sim, default=None)
    return b if b and sim(b) >= 0.75 else None


def matches(out, music=None):
    """(hand-marked track, library file) pairs, held-out club tracks first, club and pop in turn."""
    truth_file = out / "segments.json"
    if not truth_file.exists():
        with zipfile.ZipFile(io.BufferedReader(Remote(URL), 1 << 20)) as z:
            truth_file.write_bytes(z.read("raveform/structures/segments.json"))
    marked = json.loads(truth_file.read_text(encoding="utf-8"))
    lib = list(library(out, music))
    n_pssi = sum(bool(e and phrasing.read_rekordbox_pssi(e)) for *_, e in lib[:300])
    print(f"library files {len(lib)}; rekordbox phrases on {n_pssi} of the first {min(300, len(lib))}")
    pairs = []
    index = [(words(n), p, n, d, e) for p, n, d, e in lib]
    for t in marked:
        w = words(re.sub(r"^\[\d+\]", "", t["title"]))
        if b := closest(w, t["duration"], index): pairs.append((t, b))
    raveform = len(pairs)
    for t in harmonix(out):
        w = words(t["title"])
        if b := closest(w, t["duration"], index): pairs.append((t, b))
    print("Raveform matches:", raveform, " Harmonix matches:", len(pairs) - raveform)
    # Fold 3 of Raveform was held out when the weights were trained. The fold of a Harmonix song is unknown.
    club = sorted((p for p in pairs if p[0]["fold"] >= 0), key=lambda p: p[0]["fold"] != 3)
    pop = [p for p in pairs if p[0]["fold"] < 0]
    pairs = [p for two in itertools.zip_longest(club, pop) for p in two if p]
    print("matched to hand-marked tracks:", len(pairs), "of which held out:", sum(p[0]["fold"] == 3 for p in pairs))
    return pairs


def cached_activations(cache, path):
    """Model output and the seconds it took, from the cache if a run already made it."""
    if not cache.exists():
        t0 = time.time(); act = structure.activations(path)
        np.savez_compressed(cache, seconds=time.time() - t0, **act)
    act = dict(np.load(cache))
    return act, float(act.pop("seconds"))


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "structure_eval_out"); out.mkdir(exist_ok=True)
    music = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    rows = []
    for t, (_, path, name, _, ext) in matches(out, music)[:limit]:
        t0 = time.time(); old = phrasing.analyse_audio(path); t_old = time.time() - t0
        dur = old["duration_s"]
        act, t_new = cached_activations(out / f"{t['key']}.npz", path)
        secs = [s for s in (t["sections"] or harmonix_sections(t["key"])) if s["name"] != "end"]
        # The marked audio came from YouTube and may start earlier or later than this file. Every
        # detector gets the shift that suits it best, so none is favoured.
        marks = [{"start_s": s["start"], "label": (dict(structure.CLUB) if t["fold"] >= 0 else SONG_WORDS).get(s["name"], "verse")} for s in secs]
        row = dict(key=t["key"], name=name, fold=t["fold"], genre=t["genre"], t_old=t_old, t_new=t_new)
        dets = {"old": old["segments"], "new": structure.decode(act, dur)["segments"]}
        rb = phrasing.read_rekordbox_pssi(ext) if ext else None
        if rb and "start_s" in rb[0]:
            merged = [s for i, s in enumerate(rb) if i == 0 or s["label"] != rb[i - 1]["label"]]
            dets["rekordbox"] = merged
        for k, segs in dets.items():
            row.update({f"{k}_{m}": round(float(v), 3) for m, v in best(marks, segs, dur).items()})
        for th in (0.03, 0.05, 0.1, 0.15, 0.2, 0.3):
            for gap in (3, 6, 9, 12):
                s = best(marks, structure.decode(act, dur, min_prob=th, min_gap_s=gap)["segments"], dur)
                row[f"sweep_{th}_{gap}"] = round(float(s["hr05"]), 3)
        d = structure.decode(act, dur); conf = d["bpm"]
        row.update(club_sure=d["club_sure"], song_sure=d["song_sure"], club_prob=round(float(act["club_prob"]), 3))
        row["bpm_ok"] = bool(conf and abs(conf / t["average_bpm"] - 1) < 0.02)
        rows.append(row)
        print(f"{name[:46]:46} fold {t['fold']} old {row['old_hr05']:.2f} new {row['new_hr05']:.2f} {t_new:.0f}s", flush=True)
    keys = sorted({k for r in rows for k in r})
    with open(out / "results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)
    for sub, rs in (("all", rows), ("club", [r for r in rows if r["fold"] >= 0]), ("club, held out", [r for r in rows if r["fold"] == 3]),
                    ("pop", [r for r in rows if r["fold"] < 0])):
        print(f"\n{sub}: {len(rs)} tracks")
        for k in keys:
            v = [r[k] for r in rs if k in r and not isinstance(r[k], str)]
            if v and k not in ("fold",): print(f"  {k:24} {np.mean(v):.3f}  ({len(v)})")


if __name__ == "__main__":
    main()
