"""Outside-library discovery eval: YT Music radio candidates, Deezer previews, embedding rerank."""
import io
import os
import re
import sys
import warnings

import librosa
import numpy as np
import onnxruntime as ort
import requests
from pyrekordbox import MasterDatabase
from ytmusicapi import YTMusic

warnings.filterwarnings("ignore")
model_path, preview_dir = sys.argv[1], sys.argv[2]
SEEDS = ["Silent Spring", "Training Season", "Lost In Music"]

sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
http = requests.Session()
http.headers["User-Agent"] = "music-discovery-eval/0.1"


def embed_audio(y):
    mel = librosa.feature.melspectrogram(
        y=y, sr=16000, n_fft=512, hop_length=256, n_mels=96, power=1.0, fmin=0, fmax=8000, center=False
    )
    mel = np.log10(1 + 10000 * mel).T.astype(np.float32)
    k = mel.shape[0] // 128
    if k == 0:
        return None
    v = sess.run(["embeddings"], {"melspectrogram": mel[: k * 128].reshape(k, 128, 96)})[0].mean(axis=0)
    return v / (np.linalg.norm(v) + 1e-9)


def norm(s):
    s = re.sub(r"\(.*?\)|\[.*?\]|feat\..*|ft\..*", "", (s or "").lower())
    return re.sub(r"[^a-z0-9а-я]+", " ", s).strip()


def deezer(artist, title):
    r = http.get("https://api.deezer.com/search", params={"q": f"{artist} {norm(title)}", "limit": 1}, timeout=15)
    data = r.json().get("data") or []
    if not data or not data[0].get("preview"):
        return None
    d = data[0]
    bpm = http.get(f"https://api.deezer.com/track/{d['id']}", timeout=15).json().get("bpm") or 0
    return d["id"], d["preview"], bpm


def preview_vec(dz):
    path = os.path.join(preview_dir, f"{dz[0]}.mp3")
    if not os.path.exists(path):
        with open(path, "wb") as f:
            f.write(http.get(dz[1], timeout=30).content)
    y, _ = librosa.load(path, sr=16000, mono=True)
    return embed_audio(y)


db = MasterDatabase()
lib = [t for t in db.get_content() if t.FolderPath and os.path.exists(t.FolderPath)]
owned = {(norm(t.ArtistName), norm(t.Title)) for t in lib}
yt = YTMusic()

for seed_title in SEEDS:
    t = next((t for t in lib if seed_title.lower() in (t.Title or "").lower()), None)
    if t is None:
        print("seed not found:", seed_title)
        continue
    print(f"\n=== SEED: {t.ArtistName} - {t.Title} [{t.BPM / 100:.0f} bpm, {t.KeyName}]")
    y, _ = librosa.load(t.FolderPath, sr=16000, mono=True, offset=max(30, t.Length / 2 - 30), duration=60)
    seed_vec = embed_audio(y)

    dz = deezer(t.ArtistName, t.Title)
    if dz:
        pv = preview_vec(dz)
        print(f"  own Deezer preview vs local file similarity: {float(seed_vec @ pv):.2f}")
    else:
        print("  no Deezer preview for the seed itself")

    hit = yt.search(f"{t.ArtistName} {t.Title}", filter="songs", limit=1)
    if not hit:
        print("  no YT Music match")
        continue
    radio = yt.get_watch_playlist(videoId=hit[0]["videoId"], radio=True, limit=40)["tracks"][1:]
    cands = [(c["artists"][0]["name"] if c.get("artists") else "", c["title"]) for c in radio]
    new = [c for c in cands if (norm(c[0]), norm(c[1])) not in owned]
    print(f"  YT Music radio: {len(cands)} candidates, {len(cands) - len(new)} already owned, {len(new)} new")

    scored, no_preview = [], 0
    for artist, title in new:
        try:
            d = deezer(artist, title)
            if not d:
                no_preview += 1
                continue
            v = preview_vec(d)
            if v is not None:
                scored.append((float(seed_vec @ v), artist, title, d[2]))
        except Exception:  # noqa: BLE001
            no_preview += 1
    scored.sort(reverse=True)
    print(f"  previews found for {len(scored)}/{len(new)} new candidates; with Deezer BPM: {sum(1 for s in scored if s[3])}")
    print("  closest by sound:")
    for s, a, ti, bpm in scored[:7]:
        print(f"    {s:.2f}  {a} - {ti}  [{bpm or '?'} bpm]")
    print("  furthest by sound:")
    for s, a, ti, bpm in scored[-3:]:
        print(f"    {s:.2f}  {a} - {ti}  [{bpm or '?'} bpm]")
