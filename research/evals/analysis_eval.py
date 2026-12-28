"""Standalone analysis eval on Windows: BPM/key vs rekordbox, and embedding similarity."""
import os
import random
import re
import sys
import time
import warnings

import librosa
import numpy as np
import onnxruntime as ort
from pyrekordbox import MasterDatabase

warnings.filterwarnings("ignore")
model_path = sys.argv[1]
N_BPMKEY = int(sys.argv[2])
N_EMB = int(sys.argv[3])
random.seed(7)

db = MasterDatabase()
tracks = [
    t for t in db.get_content()
    if t.BPM and t.KeyName and t.Length and t.Length > 150 and t.FolderPath and os.path.exists(t.FolderPath)
]
print("usable tracks:", len(tracks))
random.shuffle(tracks)

# ---------- key helpers ----------
PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def parse_key(name):
    m = re.match(r"^([A-G])([#b]?)(m?)", name.strip())
    if not m:
        return None
    pc = (PC[m.group(1)] + {"#": 1, "b": -1, "": 0}[m.group(2)]) % 12
    return pc, bool(m.group(3))


def est_key(y, sr):
    chroma = librosa.feature.chroma_cqt(y=librosa.effects.harmonic(y), sr=sr).mean(axis=1)
    best = (-2, None)
    for pc in range(12):
        for minor, prof in ((False, MAJ), (True, MIN)):
            c = np.corrcoef(np.roll(prof, pc), chroma)[0, 1]
            if c > best[0]:
                best = (c, (pc, minor))
    return best[1]


def key_relation(a, b):
    if a == b:
        return "exact"
    (pa, ma), (pb, mb) = a, b
    if ma != mb and ((not ma and (pa + 9) % 12 == pb) or (ma and (pa + 3) % 12 == pb)):
        return "relative"
    if ma == mb and (pa - pb) % 12 in (5, 7):
        return "fifth"
    return "wrong"


# ---------- BPM / key vs rekordbox ----------
bpm_ok = bpm_oct = 0
rel = {"exact": 0, "relative": 0, "fifth": 0, "wrong": 0}
n = 0
t0 = time.time()
for t in tracks[:N_BPMKEY]:
    try:
        y, sr = librosa.load(t.FolderPath, sr=22050, mono=True, offset=45, duration=60)
    except Exception:
        continue
    ref_bpm = t.BPM / 100
    tempo = float(np.atleast_1d(librosa.beat.beat_track(y=y, sr=sr)[0])[0])
    if abs(tempo - ref_bpm) / ref_bpm < 0.02:
        bpm_ok += 1
    elif any(abs(tempo * f - ref_bpm) / ref_bpm < 0.02 for f in (0.5, 2, 2 / 3, 1.5, 3 / 4, 4 / 3)):
        bpm_oct += 1
    rk = parse_key(t.KeyName)
    if rk:
        rel[key_relation(est_key(y, sr), rk)] += 1
    n += 1
print(f"\nBPM/key on {n} tracks ({(time.time() - t0) / max(n, 1):.1f}s/track, librosa baseline)")
print(f"  BPM within 2%: {bpm_ok}/{n} | off by a tempo multiple: {bpm_oct}/{n} | wrong: {n - bpm_ok - bpm_oct}/{n}")
print(f"  key vs rekordbox: {rel}")

# ---------- embeddings ----------
sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
inp = sess.get_inputs()[0]
print("\nonnx input:", inp.name, inp.shape, "| outputs:", [(o.name, o.shape) for o in sess.get_outputs()])
emb_out = next(o.name for o in sess.get_outputs() if o.shape[-1] == 1280)


def embed(path, length):
    off = max(30, length / 2 - 30)
    y, _ = librosa.load(path, sr=16000, mono=True, offset=off, duration=60)
    mel = librosa.feature.melspectrogram(
        y=y, sr=16000, n_fft=512, hop_length=256, n_mels=96, power=2.0, fmin=0, fmax=8000, center=False
    )
    mel = np.log10(1 + 10000 * mel).T.astype(np.float32)  # frames x 96
    k = mel.shape[0] // 128
    if k == 0:
        return None
    patches = mel[: k * 128].reshape(k, 128, 96)
    out = sess.run([emb_out], {inp.name: patches})[0]
    v = out.mean(axis=0)
    return v / (np.linalg.norm(v) + 1e-9)


sel, vecs = [], []
t0 = time.time()
for t in tracks[:N_EMB]:
    try:
        v = embed(t.FolderPath, t.Length)
    except Exception as e:  # noqa: BLE001
        continue
    if v is not None:
        sel.append(t)
        vecs.append(v)
V = np.stack(vecs)
print(f"embedded {len(sel)} tracks, {(time.time() - t0) / len(sel):.2f}s/track on CPU")

S = V @ V.T
np.fill_diagonal(S, -1)
top = np.argsort(-S, axis=1)[:, :5]


def genre(t):
    return (t.GenreName or "").strip().lower()


def stats(idx_fn):
    same_artist = same_genre = bpm_close = tot = g_tot = 0
    for i, t in enumerate(sel):
        for j in idx_fn(i):
            u = sel[j]
            tot += 1
            same_artist += bool(t.ArtistName) and t.ArtistName == u.ArtistName
            if genre(t) and genre(u):
                g_tot += 1
                same_genre += genre(t) == genre(u)
            bpm_close += abs(t.BPM - u.BPM) / t.BPM < 0.06
    return f"same artist {same_artist / tot:.1%} | same genre tag {same_genre / max(g_tot, 1):.1%} (n={g_tot}) | BPM within 6% {bpm_close / tot:.1%}"


print("top-5 neighbours:", stats(lambda i: top[i]))
print("random pairs:    ", stats(lambda i: random.sample([j for j in range(len(sel)) if j != i], 5)))

print("\nexample neighbour lists:")
for i in random.sample(range(len(sel)), 4):
    t = sel[i]
    print(f"  {t.ArtistName} - {t.Title} [{t.BPM / 100:.0f} {t.KeyName} {t.GenreName}]")
    for j in top[i][:3]:
        u = sel[j]
        print(f"      {S[i, j]:.2f}  {u.ArtistName} - {u.Title} [{u.BPM / 100:.0f} {u.KeyName} {u.GenreName}]")
