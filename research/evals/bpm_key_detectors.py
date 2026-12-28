"""Spike: BPM/key detectors vs rekordbox, on 60 s excerpts and on 30 s (preview-length) excerpts."""
import collections
import os
import random
import re
import sys
import time
import warnings

import librosa
import numpy as np
import torch

warnings.filterwarnings("ignore")
from beat_this.inference import Audio2Beats  # noqa: E402
from deeprhythm import DeepRhythmPredictor  # noqa: E402
from pyrekordbox import MasterDatabase  # noqa: E402
from skey import key_detection as kd  # noqa: E402

N = int(sys.argv[1])
random.seed(11)

PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
CAM_MAJ = {8: 0, 9: 7, 10: 2, 11: 9, 12: 4, 1: 11, 2: 6, 3: 1, 4: 8, 5: 3, 6: 10, 7: 5}
MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def parse_key(name):
    """-> (pitch class, is_minor) from 'Dbm', 'F#', '10A', 'A minor', 'Bb Major'."""
    name = (name or "").strip()
    m = re.fullmatch(r"(\d{1,2})([ABab])", name)
    if m:
        maj_pc = CAM_MAJ[int(m.group(1))]
        return ((maj_pc + 9) % 12, True) if m.group(2).upper() == "A" else (maj_pc, False)
    m = re.match(r"^([A-G])\s*([#b♯♭]?)\s*(m(?!aj)|min|minor)?", name, re.I)
    if not m:
        return None
    acc = {"#": 1, "♯": 1, "b": -1, "♭": -1, "": 0}[m.group(2)]
    return (PC[m.group(1).upper()] + acc) % 12, bool(m.group(3))


def key_relation(a, b):
    if a is None or b is None:
        return "n/a"
    if a == b:
        return "exact"
    (pa, ma), (pb, mb) = a, b
    if ma != mb and ((not ma and (pa + 9) % 12 == pb) or (ma and (pa + 3) % 12 == pb)):
        return "compatible"  # relative major/minor: same Camelot number
    if ma == mb and (pa - pb) % 12 in (5, 7):
        return "compatible"  # adjacent Camelot number
    return "wrong"


def bpm_class(est, ref):
    if abs(est - ref) / ref < 0.02:
        return "exact"
    if any(abs(est * f - ref) / ref < 0.02 for f in (0.5, 2, 2 / 3, 1.5, 3 / 4, 4 / 3)):
        return "multiple"
    return "wrong"


def ks_key(y, sr):
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr).mean(axis=1)
    best = (-2, None)
    for pc in range(12):
        for minor, prof in ((False, MAJ), (True, MIN)):
            c = np.corrcoef(np.roll(prof, pc), chroma)[0, 1]
            if c > best[0]:
                best = (c, (pc, minor))
    return best[1]


tracks = [
    t for t in MasterDatabase().get_content()
    if t.BPM and t.KeyName and parse_key(t.KeyName) and t.Length and t.Length > 150
    and t.FolderPath and os.path.exists(t.FolderPath)
]
print("usable tracks:", len(tracks))
random.shuffle(tracks)
tracks = tracks[:N]

try:
    a2b = Audio2Beats(checkpoint_path="final0", device="cpu", dbn=False)
except Exception as e:  # noqa: BLE001  (checkpoint host was returning HTTP 500 on 2026-11-15)
    print("beat_this unavailable:", str(e)[:100])
    a2b = None
dr = DeepRhythmPredictor(device="cpu", quiet=True)
ckpt = kd.load_checkpoint(kd.DEFAULT_CHECKPOINT_PATH)
ksr = ckpt["audio"]["sr"]
dev = torch.device("cpu")
hcqt, chromanet, crop_fn = kd.load_model_components(ckpt, dev)

bpm = collections.defaultdict(collections.Counter)
key = collections.defaultdict(collections.Counter)
secs = collections.Counter()
skey_examples = []
done = 0
for t in tracks:
    try:
        mid = t.Length / 2
        y, sr = librosa.load(t.FolderPath, sr=22050, mono=True, offset=max(0, mid - 30), duration=60)
        ya = kd.load_audio(t.FolderPath, ksr)
    except Exception as e:  # noqa: BLE001
        print("load failed:", type(e).__name__, str(e)[:80])
        continue
    ref_bpm, ref_key = t.BPM / 100, parse_key(t.KeyName)
    for label, seg in (("60s", y), ("30s", y[15 * sr : 45 * sr])):
        t0 = time.time(); est = float(np.atleast_1d(librosa.beat.beat_track(y=seg, sr=sr)[0])[0]); secs["librosa"] += time.time() - t0
        bpm[f"librosa {label}"][bpm_class(est, ref_bpm)] += 1
        t0 = time.time(); est = float(dr.predict_from_audio(seg, sr)); secs["deeprhythm"] += time.time() - t0
        bpm[f"deeprhythm {label}"][bpm_class(est, ref_bpm)] += 1
        if a2b is not None:
            t0 = time.time(); beats, _ = a2b(seg, sr); secs["beat_this"] += time.time() - t0
            est = 60 / float(np.median(np.diff(beats))) if len(beats) > 4 else 0.0
            bpm[f"beat_this {label}"][bpm_class(est, ref_bpm) if est else "wrong"] += 1
        key[f"librosa-KS {label}"][key_relation(ks_key(seg, sr), ref_key)] += 1
    n = ya.shape[-1]
    c = n // 2
    for label, seg in (("full", ya), ("30s", ya[..., max(0, c - 15 * ksr) : c + 15 * ksr])):
        t0 = time.time()
        out = kd.infer_key(hcqt, chromanet, crop_fn, seg.to(dev), dev)
        secs[f"skey {label}"] += time.time() - t0
        if len(skey_examples) < 3:
            skey_examples.append((t.KeyName, repr(out)))
        key[f"skey {label}"][key_relation(parse_key(str(out)), ref_key)] += 1
    done += 1

print(f"\nevaluated {done} tracks; skey raw output examples (rekordbox, skey): {skey_examples}")
print("\nBPM vs rekordbox (exact = within 2%; multiple = half/double/3:2 etc.)")
for k in sorted(bpm):
    c = bpm[k]
    print(f"  {k:16} exact {c['exact']:3}  multiple {c['multiple']:3}  wrong {c['wrong']:3}")
print("\nKey vs rekordbox (compatible = same or adjacent Camelot slot)")
for k in sorted(key):
    c = key[k]
    print(f"  {k:16} exact {c['exact']:3}  compatible {c['compatible']:3}  wrong {c['wrong']:3}  n/a {c['n/a']:3}")
print("\nseconds per call (CPU):", {k: round(v / (done * (1 if k.startswith('skey') else 2)), 2) for k, v in secs.items()})
