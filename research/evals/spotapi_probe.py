"""Probe: SpotAPI anonymous preview coverage on random rekordbox library tracks."""
import asyncio, random, re, time, inspect
import sys; sys.stdout.reconfigure(encoding="utf-8")
from pyrekordbox import MasterDatabase
from spotapi import Public, Media

def norm(s): return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()

async def first_page(agen):
    async for page in agen:
        return page
    return []

async def main():
    db = MasterDatabase()
    tracks = [t for t in db.get_content() if t.Title and t.ArtistName]
    random.seed(7); sample = random.sample(tracks, 40)
    found = preview = 0; times = []; sample_attrs = None; first_uri = None
    for t in sample:
        q = f"{t.ArtistName} {t.Title}"
        t0 = time.time()
        try:
            page = await first_page(Public.search_tracks(q, limit=5))
        except Exception as e:
            print("search err", type(e).__name__, e, getattr(e,"status_code",None), repr(e.__cause__ or e.__context__)[:200]); continue
        if sample_attrs is None and page:
            sample_attrs = [a for a in dir(page[0]) if not a.startswith("_")]
        hit = None
        for tr in page:
            name = getattr(tr, "name", "") or ""
            if norm(t.Title).split(" ")[0] in norm(name):
                hit = tr; break
        if not hit:
            print("MISS  ", q[:60]); continue
        found += 1
        uri = getattr(hit, "uri", None) or f"spotify:track:{getattr(hit,'id','')}"
        first_uri = first_uri or uri
        try:
            emb = Public.get_embed(uri)
            if inspect.isawaitable(emb): emb = await emb
        except Exception as e:
            print("embed err", type(e).__name__, e, getattr(e,"status_code",None), repr(e.__cause__ or e.__context__)[:200]); continue
        times.append(time.time() - t0)
        ok = bool(emb.preview_url); preview += ok
        print("PREV " if ok else "NOPRV", q[:60], "->", getattr(hit, "name", "")[:40])
    print(f"\nfound {found}/40, preview {preview}/{found}, avg {sum(times)/max(len(times),1):.2f}s search+embed")
    print("track attrs:", sample_attrs)
    if first_uri:
        r = Public.get_radio(first_uri)
        if inspect.isawaitable(r): r = await r
        print("radio for", first_uri, "->", type(r).__name__, str(r)[:300])

asyncio.run(main())
