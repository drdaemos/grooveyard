"""Read-only probe of the rekordbox master.db via pyrekordbox."""
import collections
import os

from pyrekordbox import Rekordbox6Database

db = Rekordbox6Database()
print("opened:", db.engine.url.database if hasattr(db, "engine") else "?")

tracks = list(db.get_content())
print("tracks:", len(tracks))
print("playlists:", db.get_playlist().count())
print("my tags:", db.get_my_tag().count())
print("cues:", db.get_cue().count())

ext = collections.Counter(os.path.splitext(t.FolderPath or "")[1].lower() for t in tracks)
print("file types:", dict(ext))
print("with BPM:", sum(1 for t in tracks if t.BPM))
print("with key:", sum(1 for t in tracks if t.Key is not None))
print("with analysis file:", sum(1 for t in tracks if t.AnalysisDataPath))
streaming = collections.Counter(
    (t.FolderPath or "").split(":")[0] if not os.path.isabs(t.FolderPath or "") else "local" for t in tracks
)
print("sources:", dict(streaming))

print("\nsample tracks:")
for t in tracks[:5]:
    print(
        "  ",
        repr(t.Title)[:40],
        "| artist:", t.ArtistName,
        "| bpm:", (t.BPM or 0) / 100,
        "| key:", t.KeyName,
        "| len:", t.Length,
        "| cues:", len(t.Cues) if hasattr(t, "Cues") else "n/a",
        "| tags:", list(t.MyTagNames) if hasattr(t, "MyTagNames") else "n/a",
    )

print("\nplaylists:")
for p in list(db.get_playlist())[:15]:
    print("  ", p.Name, "| attr:", p.Attribute, "| songs:", len(p.Songs))

# Analysis files: beatgrid / waveform access
t = next((t for t in tracks if t.AnalysisDataPath), None)
if t is not None:
    try:
        anlz = db.read_anlz_files(t)
        for path, f in anlz.items():
            print("anlz:", os.path.basename(str(path)), "tags:", sorted(set(f.tag_types))[:12])
    except Exception as e:  # noqa: BLE001
        print("anlz read failed:", type(e).__name__, e)
