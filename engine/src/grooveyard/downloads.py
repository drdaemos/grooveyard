"""Streaming to disk: fetch the crate tracks that have no file yet.

Soulseek is asked first, YouTube second. A fetched file must be the same track and version as the
crate entry; it is then tagged, filed in the download folder and attached to the track.
"""
from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import config, db, library, soulseek
from .discovery import _ytdlp_command_prefix
from .music import artists_of, base_title, fold, parse_version, same_song
from .soulseek import Cancelled, Progress, RemoteFile, SoulseekError, TransferFailed

log = logging.getLogger(__name__)
WORKERS = 3
DURATION_SLACK_S = 3
LOSSLESS = {".flac", ".wav", ".aiff", ".aif"}
SOULSEEK_EXT = LOSSLESS | {".mp3", ".m4a"}  # what both rekordbox and Serato play
STANDARD_KBPS = 320
MIN_KBPS = 192  # below this YouTube is as good, and more likely the right version
MAX_BYTES = 500_000_000
MAX_TRIES = 6
ACTIVE = ("queued", "running")


class DownloadError(RuntimeError):
    """This source has no usable file for the track."""


class SaveError(RuntimeError):
    """The file cannot be written, so another source would not help."""


# ---------- matching ----------
def _same_length(track: dict, duration_s: float | None) -> bool | None:
    """None when either side does not say how long it is."""
    if not track["duration_ms"] or not duration_s:
        return None
    return abs(track["duration_ms"] / 1000 - duration_s) <= DURATION_SLACK_S


def _same_version(track: dict, title: str, length: bool | None) -> bool:
    """Files often leave out "Radio Edit" or "Extended Mix"; an equal length then settles it."""
    want, got = parse_version(track["title"])[2], parse_version(title)[2]
    if want == got:
        return True
    return length is True and {want, got} in ({"original", "radio"}, {"original", "extended"})


def matches(track: dict, artist: str, title: str, duration_s: float | None) -> bool:
    length = _same_length(track, duration_s)
    return length is not False and same_song(track["artist"], track["title"], artist, title) and _same_version(track, title, length)


_LEAD = re.compile(r"^\s*(?:\(?\d{1,3}\)?[\s.)\]-]+|[A-D]\d{1,2}[\s.)-]+)(?=\S)", re.I)


def _title_in(name: str, wanted: str) -> str | None:
    """The part of a file name from the wanted song title on, with its version, e.g.
    '01 - Artist - Title (X Remix)' -> 'Title (X Remix)'."""
    name = name.replace("_", " ")
    for sep in (r"\s+-\s+", r"-"):
        parts = re.split(sep, name)
        for i, part in enumerate(parts):
            for p in (part, _LEAD.sub("", part, count=1)):
                if base_title(p) == wanted:
                    return " - ".join([p, *parts[i + 1:]])
    return None


def matches_path(track: dict, path: str, duration_s: float | None) -> bool:
    """Whether a shared file's path names this track. The artist may be in a folder name."""
    path = path.replace("/", "\\")
    folders, _, name = path.rpartition("\\")
    stem = os.path.splitext(name)[0]
    title = _title_in(stem, base_title(track["title"]))
    if title is None:
        return False
    where = f" {fold(folders.replace('_', ' '))} {fold(stem.replace('_', ' '))} "
    if not any(f" {a} " in where for a in artists_of(track["artist"])):
        return False
    length = _same_length(track, duration_s)
    return length is not False and _same_version(track, title, length)


# ---------- Soulseek ----------
def _kbps(f: RemoteFile) -> int:
    if f.bitrate:
        return f.bitrate
    return int(f.size * 8 / f.duration_s / 1000) if f.duration_s else 0


def _tier(f: RemoteFile) -> int:
    """0 meets the quality standard; higher is worse."""
    if soulseek.extension(f.path) in LOSSLESS:
        return 0
    k = _kbps(f)
    return 0 if k >= STANDARD_KBPS else 1 if k >= 256 else 2 if k >= MIN_KBPS else 3


def rank(track: dict, files: list[RemoteFile], standard_only: bool = False) -> list[RemoteFile]:
    """The usable files for a track, best first, one per user."""
    fit = [
        f for f in files
        if soulseek.extension(f.path) in SOULSEEK_EXT and 0 < f.size <= MAX_BYTES
        and _tier(f) <= (0 if standard_only else 2) and matches_path(track, f.path, f.duration_s)
    ]
    fit.sort(key=lambda f: (_tier(f), not f.free_slot, f.duration_s is None, f.queue, -f.speed))
    seen: set[str] = set()
    return [f for f in fit if not (f.username in seen or seen.add(f.username))]


def queries(track: dict) -> list[str]:
    """Searches to try in turn. Every word has to be in the path, so only the certain ones are used."""
    def words(text: str) -> str:
        return " ".join(re.sub(r"[^\w]+|_", " ", text.lower()).split())

    title = re.sub(r"\(.*?\)|\[.*?\]", " ", track["title"])
    title = re.sub(r"\s-\s.*$|\b(?:feat|ft|featuring)\b.*$", "", title, flags=re.I)
    who = parse_version(track["title"])[2].partition(":")[2]
    names = artists_of(track["artist"])
    artist = re.split(r"\s*(?:,|&|;|\bfeat\b|\bft\b)", track["artist"], maxsplit=1, flags=re.I)[0]
    base = base_title(track["title"])
    tries = [f"{words(artist)} {words(title)} {who}", f"{names[0] if names else ''} {base} {who}"]
    if len(base.split()) >= 3:  # some artist names are blocked by the server
        tries.append(f"{base} {who}")
    return list(dict.fromkeys(" ".join(q.split()) for q in tries if base))


def from_soulseek(track: dict, upgrade: bool, progress: Progress, cancel: threading.Event) -> Iterator[Path]:
    def enough(files: list[RemoteFile]) -> bool:
        return sum(f.free_slot and _tier(f) == 0 for f in rank(track, files)) >= 5

    ranked: list[RemoteFile] = []
    for q in queries(track):
        ranked = rank(track, soulseek.search(q, enough, progress, cancel), upgrade)
        if ranked:
            break
    problem = None
    for f in ranked[:MAX_TRIES]:
        try:
            path = soulseek.download(f, progress, cancel)
        except TransferFailed as e:
            problem = e
            log.info("Soulseek transfer failed: %s", e)
            continue
        yield path
    if problem:
        raise DownloadError(f"{len(ranked)} found, but none could be downloaded ({problem})")
    if not ranked:
        raise DownloadError("no 320 kbps or lossless copy found" if upgrade else "not found")


# ---------- YouTube ----------
def _seconds(text: str | None) -> int | None:
    try:
        parts = [int(p) for p in (text or "").split(":")]
    except ValueError:
        return None
    return sum(p * 60 ** i for i, p in enumerate(reversed(parts))) or None


def _youtube_ids(track: dict) -> list[str]:
    """Videos that are this track: the one already known for it, then songs, then other uploads."""
    from ytmusicapi import YTMusic

    yt = YTMusic()
    ids: list[str] = []
    if track["youtube_id"]:
        try:
            d = yt.get_song(track["youtube_id"]).get("videoDetails") or {}
            if _video_matches(track, d.get("title") or "", (d.get("author") or "").removesuffix(" - Topic"), int(d.get("lengthSeconds") or 0) or None):
                ids.append(track["youtube_id"])
        except Exception as e:  # noqa: BLE001
            log.info("YouTube video details failed: %s", e)
    for kind in ("songs", "videos"):
        if ids:
            break
        for h in yt.search(f"{track['artist']} {track['title']}", filter=kind, limit=10) or []:
            seconds = h.get("duration_seconds") or _seconds(h.get("duration"))
            artist = ", ".join(a.get("name") or "" for a in h.get("artists") or [])
            if h.get("videoId") and _video_matches(track, h.get("title") or "", artist, seconds):
                ids.append(h["videoId"])
    return list(dict.fromkeys(ids))[:3]


def _video_matches(track: dict, title: str, artist: str, seconds: int | None) -> bool:
    return matches(track, artist, title, seconds) or matches_path(track, f"{artist}\\{title.replace('/', ' ')}.x", seconds)


_PERCENT = re.compile(r"^gy:\s*([\d.]+)%")


def _youtube_audio(video_id: str, progress: Progress, cancel: threading.Event) -> Path:
    """The best AAC stream as .m4a, which DJ apps play; they don't open YouTube's Opus files."""
    prefix = _ytdlp_command_prefix()
    if prefix is None:
        raise DownloadError("yt-dlp is not installed; run `uv sync` in engine")
    if not shutil.which("ffmpeg"):
        raise DownloadError("ffmpeg is not installed; run `winget install ffmpeg` and restart the app")
    if not re.fullmatch(r"[\w-]{11}", video_id):
        raise DownloadError("not a YouTube video")
    out = Path(tempfile.mkdtemp(prefix="yt_", dir=config.cache_dir("downloads")))
    cmd = [
        *prefix, "--ignore-config", "--no-playlist", "--no-warnings", "--newline", "--no-cache-dir",
        "-f", "bestaudio[ext=m4a]/bestaudio", "-x", "--audio-format", "m4a", "--audio-quality", "160K",
        "--progress", "--progress-template", "download:gy:%(progress._percent_str)s",
        "-o", str(out / "audio.%(ext)s"), "--", f"https://www.youtube.com/watch?v={video_id}",
    ]
    try:
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                              text=True, encoding="utf-8", errors="replace") as proc:
            timer = threading.Timer(600, proc.kill)
            watcher = threading.Thread(target=_kill_on_cancel, args=(proc, cancel), daemon=True)
            timer.start()
            watcher.start()
            error = ""
            try:
                for line in proc.stdout:
                    if m := _PERCENT.match(line):
                        progress(float(m.group(1)) / 100, "downloading from YouTube")
                    elif line.startswith("ERROR"):
                        error = line.strip()
            finally:
                proc.wait()
                timer.cancel()
        if cancel.is_set():
            raise Cancelled
        made = out / "audio.m4a"
        if proc.returncode != 0 or not made.exists():
            raise DownloadError(error[:300] or "yt-dlp failed")
        target = config.cache_dir("downloads") / f"{out.name}.m4a"
        os.replace(made, target)
        return target
    finally:
        shutil.rmtree(out, ignore_errors=True)


def _kill_on_cancel(proc: subprocess.Popen, cancel: threading.Event) -> None:
    while proc.poll() is None:
        if cancel.wait(0.3):
            proc.kill()
            return


def from_youtube(track: dict, upgrade: bool, progress: Progress, cancel: threading.Event) -> Iterator[Path]:
    if upgrade:  # YouTube never reaches the quality standard
        return
    progress(0.0, "searching YouTube")
    ids = _youtube_ids(track)
    if not ids:
        raise DownloadError("not found")
    problem = None
    for vid in ids:
        try:
            path = _youtube_audio(vid, progress, cancel)
        except DownloadError as e:
            problem = e
            continue
        yield path
    if problem:
        raise problem


SOURCES: list[tuple[str, Callable[..., Iterator[Path]]]] = [("Soulseek", from_soulseek), ("YouTube", from_youtube)]


# ---------- filing ----------
def folder() -> Path:
    s = config.Settings.load()
    if s.download_folder:
        return Path(s.download_folder)
    return Path(s.music_folders[0] if s.music_folders else Path.home() / "Music") / "Grooveyard"


def _file_name(track: dict) -> str:
    name = f"{track['artist']} - {track['title']}" if track["artist"] else track["title"]
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', " ", name)
    name = " ".join(name.split())[:150].rstrip(". ")
    return f"{name or 'track'}{'_' if '-' not in name else ''}"  # a bare "CON" or "NUL" is reserved on Windows


def _check(track: dict, path: Path) -> dict:
    """Read the file's real length and bitrate, and refuse a file that is not the track."""
    tags = library._tags(path)
    if not tags["duration_ms"]:
        raise DownloadError("the file is not readable audio")
    if _same_length(track, tags["duration_ms"] / 1000) is False:
        raise DownloadError("the file has a different length")
    return tags


def _write_tags(track: dict, path: Path) -> None:
    from mutagen.id3 import TALB, TIT2, TPE1

    f = library._open_tags(path)
    if f is None:
        raise DownloadError("the file is not readable audio")
    if f.tags is None:
        f.add_tags()
    values = {"title": track["title"], "artist": track["artist"], "album": track["album"]}
    if path.suffix.lower() in (".wav", ".aiff", ".aif"):  # no easy tags there
        for frame, value in ((TIT2, values["title"]), (TPE1, values["artist"]), (TALB, values["album"])):
            if value:
                f.tags.setall(frame.__name__, [frame(encoding=3, text=[value])])
    else:
        for name, value in values.items():
            if value:
                f[name] = [value]
    f.save()


def _file(track: dict, path: Path) -> int:
    """Tag a checked file, move it into the download folder and attach it. Returns its bitrate."""
    _write_tags(track, path)
    tags = library._tags(path)
    dest = folder()
    dest.mkdir(parents=True, exist_ok=True)
    name, n = _file_name(track), 1
    while True:
        target = dest / f"{name}{f' ({n})' if n > 1 else ''}{path.suffix.lower()}"
        try:
            target.open("xb").close()  # claims the name, so two workers never pick the same
            break
        except FileExistsError:
            n += 1
    part = target.with_name(target.name + ".part")
    try:
        shutil.move(path, part)
        os.replace(part, target)
        stored = library.norm_path(str(target))
        conn = db.connect()
        with db.tx(conn):
            if not conn.execute("SELECT 1 FROM tracks WHERE id=?", (track["id"],)).fetchone():
                raise DownloadError("the track is no longer in Grooveyard")
            scanned = conn.execute("SELECT track_id FROM track_files WHERE file_path=?", (stored,)).fetchone()
            if scanned and scanned[0] != track["id"]:  # a folder scan got here first
                db.merge_tracks(track["id"], scanned[0], conn)
            db.attach_file(track["id"], stored, bitrate=tags["bitrate"], conn=conn)
            conn.execute("UPDATE tracks SET duration_ms=COALESCE(duration_ms, ?) WHERE id=?", (tags["duration_ms"], track["id"]))
            library._stamp(stored, target, conn)
    except BaseException:
        part.unlink(missing_ok=True)
        target.unlink(missing_ok=True)
        raise
    return tags["bitrate"] or 0


def _save_file(track: dict, path: Path) -> int:
    try:
        return _file(track, path)
    except OSError as e:
        raise SaveError(f"Could not save the file in {folder()}: {e}") from e


# ---------- queue ----------
_pool = ThreadPoolExecutor(max_workers=WORKERS, thread_name_prefix="download")
_lock = threading.Lock()
_live: dict[int, dict] = {}  # downloads queued or running in this process, by track


def _fetch(track: dict, upgrade: bool, progress: Progress, cancel: threading.Event) -> tuple[str, int]:
    """Try each source in turn. Returns (source, bitrate)."""
    problems = []
    for name, source in SOURCES:
        if name == "Soulseek" and not soulseek.configured():
            problems.append("Soulseek: no login in Settings")
            continue
        rejected = None
        try:
            for path in source(track, upgrade, progress, cancel):
                try:
                    tags = _check(track, path)
                    if upgrade and db.quality_status(str(path), tags["bitrate"]) == "low":
                        raise DownloadError("the file is below 320 kbps")
                    progress(1.0, "saving")
                    return name, _save_file(track, path)
                except DownloadError as e:
                    rejected = e
                finally:
                    path.unlink(missing_ok=True)
            if rejected:
                raise rejected
        except Cancelled:
            raise
        except (DownloadError, SoulseekError) as e:
            problems.append(f"{name}: {e}")
        except SaveError:
            raise
        except Exception as e:  # noqa: BLE001  one source must not stop the other
            log.exception("%s failed", name)
            problems.append(f"{name}: {type(e).__name__}: {e}")
    raise DownloadError(". ".join(problems))


def _save(tid: int, status: str, **fields) -> None:
    row = {"source": None, "error": None, **fields}
    db.connect().execute(
        "INSERT OR REPLACE INTO downloads (track_id, status, source, error, updated_at)"
        " SELECT id, ?, ?, ?, ? FROM tracks WHERE id=?",
        (status, row["source"], row["error"], time.time(), tid),
    )


def _run(tid: int, item: dict) -> None:
    def progress(fraction: float, message: str) -> None:
        item["progress"], item["message"] = round(min(max(fraction, 0.0), 1.0), 3), message

    try:
        if item["cancel"].is_set():
            raise Cancelled
        item["status"] = "running"
        track = db.one("SELECT * FROM tracks WHERE id=?", (tid,))
        if not track or (track["file_path"] and not item["upgrade"]):
            db.connect().execute("DELETE FROM downloads WHERE track_id=?", (tid,))
            return
        source, _ = _fetch(track, item["upgrade"], progress, item["cancel"])
        _save(tid, "done", source=source)
    except Cancelled:
        db.connect().execute("DELETE FROM downloads WHERE track_id=?", (tid,))
    except Exception as e:  # noqa: BLE001
        if not isinstance(e, (DownloadError, SaveError)):
            log.exception("download of track %s failed", tid)
        _save(tid, "failed", error=str(e) or type(e).__name__)
    finally:
        with _lock:
            _live.pop(tid, None)


def start(track_ids: list[int]) -> int:
    """Queue tracks. A track that already has a file is looked up again for a better copy."""
    if soulseek.configured():
        soulseek.reset()
    n = 0
    for tid in track_ids:
        track = db.one("SELECT t.id, t.file_path, f.quality_status FROM tracks t"
                       " LEFT JOIN track_files f ON f.track_id=t.id AND f.is_primary=1 WHERE t.id=?", (tid,))
        if not track:
            raise ValueError("no such track")
        upgrade = bool(track["file_path"])
        if upgrade and track["quality_status"] in ("ok", "lossless"):
            continue
        with _lock:
            if tid in _live:
                continue
            item = _live[tid] = {"status": "queued", "progress": 0.0, "message": "queued", "upgrade": upgrade, "cancel": threading.Event()}
        _pool.submit(_run, tid, item)
        n += 1
    return n


def missing(crate_id: int) -> list[int]:
    return [r["id"] for r in db.rows(
        "SELECT t.id FROM crate_tracks ct JOIN tracks t ON t.id=ct.track_id"
        " WHERE ct.crate_id=? AND t.file_path IS NULL ORDER BY ct.position IS NULL, ct.position, ct.added_at",
        (crate_id,),
    )]


def cancel(track_ids: list[int]) -> None:
    with _lock:
        for tid in track_ids:
            if tid in _live:
                _live[tid]["cancel"].set()
                _live[tid]["message"] = "stopping"


def states(track_ids: list[int]) -> dict[int, dict]:
    """Download state per track: what runs now, else how the last download ended."""
    wanted = set(track_ids)
    out = {
        r["track_id"]: {"status": r["status"], "progress": 1.0, "message": None, "source": r["source"], "error": r["error"]}
        for r in db.rows("SELECT * FROM downloads") if r["track_id"] in wanted
    }
    with _lock:
        for tid, item in _live.items():
            if tid in wanted:
                out[tid] = {"status": item["status"], "progress": item["progress"], "message": item["message"], "source": None, "error": None}
    return out


def clear_cache() -> None:
    """Remove files a download left behind when the app was closed."""
    for p in config.cache_dir("downloads").iterdir():
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        else:
            p.unlink(missing_ok=True)
