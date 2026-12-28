"""Write test against a COPY of master.db (never the live one)."""
import collections
import shutil
import sys
from pathlib import Path

from pyrekordbox import MasterDatabase

scratch = Path(sys.argv[1])
src = Path.home() / "AppData/Roaming/Pioneer/rekordbox/master.db"
dst = scratch / "master_copy.db"
shutil.copy2(src, dst)

db = MasterDatabase(path=dst)
tracks = list(db.get_content())
print("bitrates:", dict(collections.Counter(t.BitRate for t in tracks).most_common(8)))
print("my tags:", [t.Name for t in db.get_my_tag()][:28])

before = db.get_playlist().count()
pl = db.create_playlist("Grooveyard Inbox")
for t in tracks[10:15]:
    db.add_to_playlist(pl, t)
try:
    db.commit(autoinc=True)
except TypeError:
    db.commit()
db.close()

db2 = MasterDatabase(path=dst)
pl2 = db2.get_playlist(Name="Grooveyard Inbox").one()
print("playlists before/after:", before, db2.get_playlist().count())
print("new playlist songs:", len(pl2.Songs))
print("has add_content:", hasattr(db2, "add_content"), "| has create_my_tag:", any("tag" in m.lower() for m in dir(db2) if m.startswith(("create", "add"))))
print("write methods:", [m for m in dir(db2) if m.startswith(("create_", "add_", "delete_", "remove_", "move_", "rename_"))])
