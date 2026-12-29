"""Section detectors against the hand-marked Raveform sections, on library files. Silent, read-only.

Run from engine/: uv run python ../research/evals/structure_eval.py [max_tracks] [out_dir]
"""
import csv, io, json, re, sys, time, urllib.request, zipfile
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


COARSE = {"drop": "high", "breakdown": "low", "intro": "edge", "outro": "edge", "build": "mid", "cooldown": "mid", "verse": "mid"}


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


def library():
    from pyrekordbox import MasterDatabase
    from pyrekordbox.config import get_config
    root = Path(get_config("rekordbox7", "db_path")).parent / "share"
    with MasterDatabase() as rb:
        for c in rb.get_content():
            if c.FolderPath and Path(c.FolderPath).is_file():
                ext = root / c.AnalysisDataPath.lstrip("/\\") if c.AnalysisDataPath else None
                yield c.FolderPath, f"{c.ArtistName or ''} {c.Title or ''}", c.Length or 0, ext.with_suffix(".EXT") if ext else None


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "structure_eval_out"); out.mkdir(exist_ok=True)
    truth_file = out / "segments.json"
    if not truth_file.exists():
        with zipfile.ZipFile(io.BufferedReader(Remote(URL), 1 << 20)) as z:
            truth_file.write_bytes(z.read("raveform/structures/segments.json"))
    marked = json.loads(truth_file.read_text(encoding="utf-8"))
    lib = list(library())
    n_pssi = sum(bool(e and phrasing.read_rekordbox_pssi(e)) for *_, e in lib[:300])
    print(f"library files {len(lib)}; rekordbox phrases on {n_pssi} of the first {min(300, len(lib))}")
    pairs = []
    index = [(words(n), p, n, d, e) for p, n, d, e in lib]
    for t in marked:
        w = words(re.sub(r"^\[\d+\]", "", t["title"]))
        best = max(index, key=lambda x: len(w & x[0]) / max(len(w | x[0]), 1))
        sim = len(w & best[0]) / max(len(w | best[0]), 1)
        if sim >= 0.75 and abs(best[3] - t["duration"]) <= 4: pairs.append((t, best))
    pairs.sort(key=lambda p: p[0]["fold"] != 3)  # fold 3 was held out when the weights were trained
    print("matched to hand-marked tracks:", len(pairs), "of which held out:", sum(p[0]["fold"] == 3 for p in pairs))
    rows = []
    for t, (_, path, name, _, ext) in pairs[:limit]:
        t0 = time.time(); old = phrasing.analyse_audio(path); t_old = time.time() - t0
        dur = old["duration_s"]
        cache = out / f"{t['key']}.npz"; t0 = time.time()
        if cache.exists(): act = dict(np.load(cache))
        else: act = structure.activations(path); np.savez_compressed(cache, **act)
        t_new = time.time() - t0
        secs = [s for s in t["sections"] if s["name"] != "end"]
        # The marked audio came from YouTube and may start earlier or later than this file. Every
        # detector gets the shift that suits it best, so none is favoured.
        marks = [{"start_s": s["start"], "label": structure.APP_LABELS[s["name"]]} for s in secs]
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
        conf = structure.decode(act, dur)["bpm"]
        row["bpm_ok"] = bool(conf and abs(conf / t["average_bpm"] - 1) < 0.02)
        rows.append(row)
        print(f"{name[:46]:46} fold {t['fold']} old {row['old_hr05']:.2f} new {row['new_hr05']:.2f} {t_new:.0f}s", flush=True)
    keys = sorted({k for r in rows for k in r})
    with open(out / "results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)
    for sub, rs in (("all", rows), ("held out", [r for r in rows if r["fold"] == 3])):
        print(f"\n{sub}: {len(rs)} tracks")
        for k in keys:
            v = [r[k] for r in rs if k in r and not isinstance(r[k], str)]
            if v and k not in ("fold",): print(f"  {k:24} {np.mean(v):.3f}  ({len(v)})")


if __name__ == "__main__":
    main()
