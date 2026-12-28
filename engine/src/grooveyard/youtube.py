"""Full-length YouTube audio at 256 kbps, which YouTube serves to signed-in Premium members.

The sign-in is the owner's YouTube cookies, captured by the app's sign-in window and kept with the
other secrets. yt-dlp only reads cookies from a file, so each run gets a temporary one. YouTube
renews cookies as they are used, so the renewed ones are stored after the run.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from . import config
from .discovery import _ytdlp_command_prefix
from .soulseek import Cancelled, Progress

SECRET = "YOUTUBE_COOKIES"
FORMATS = "141/774"  # AAC and Opus, both about 256 kbps, only for Premium
MIN_KBPS = 200
GAP_S = 5  # between downloads; yt-dlp advises 5 to 10 s to keep an account out of trouble
TIMEOUT_S = 600
PROBE_ID = "LwkrXybZ1uo"  # a major-label song, to see which formats the account gets

_lock = threading.Lock()  # one signed-in run at a time: runs renew the same cookies
_last_run = 0.0
_PERCENT = re.compile(r"^gy:\s*([\d.]+)%")


class YouTubeError(RuntimeError):
    """YouTube has no usable audio for this, or the sign-in does not work."""


def configured() -> bool:
    return bool(config.get_secret(SECRET))


def _signed_in(cookies: str) -> bool:
    names = {parts[5] for line in cookies.splitlines() if len(parts := line.split("\t")) >= 7}
    return "LOGIN_INFO" in names and bool(names & {"SAPISID", "__Secure-1PAPISID", "__Secure-3PAPISID"})


def _wait_turn(progress: Progress, cancel: threading.Event) -> None:
    progress(0.0, "waiting for YouTube")
    while not _lock.acquire(timeout=0.3):
        if cancel.is_set():
            raise Cancelled
    try:
        if cancel.wait(max(0.0, _last_run + GAP_S - time.monotonic())):
            raise Cancelled
    except BaseException:
        _lock.release()
        raise


def _run(args: list[str], folder: Path, progress: Progress, cancel: threading.Event) -> tuple[int, str]:
    """Run yt-dlp with the owner's sign-in. Returns its exit code and output."""
    global _last_run
    prefix = _ytdlp_command_prefix()
    if prefix is None:
        raise YouTubeError("yt-dlp is not installed; run `uv sync` in engine")
    _wait_turn(progress, cancel)
    try:
        cookies = config.get_secret(SECRET)
        if not cookies:
            raise YouTubeError("sign in with YouTube Premium in Settings to get 256 kbps")
        jar = folder / "cookies.txt"
        fd = os.open(jar, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(f"# Netscape HTTP Cookie File\n{cookies}\n")
        cmd = [*prefix, "--ignore-config", "--no-playlist", "--no-cache-dir", "--newline", "--cookies", str(jar), *args]
        lines = []
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                              text=True, encoding="utf-8", errors="replace") as proc:
            timer = threading.Timer(TIMEOUT_S, proc.kill)
            timer.start()
            threading.Thread(target=_kill_on_cancel, args=(proc, cancel), daemon=True).start()
            try:
                for line in proc.stdout:
                    if m := _PERCENT.match(line):
                        progress(float(m.group(1)) / 100, "downloading from YouTube")
                    else:
                        lines.append(line)
            finally:
                proc.wait()
                timer.cancel()
        _keep_renewed(jar, cookies)
        if cancel.is_set():
            raise Cancelled
        return proc.returncode, "".join(lines)
    finally:
        (folder / "cookies.txt").unlink(missing_ok=True)
        _last_run = time.monotonic()
        _lock.release()


def _keep_renewed(jar: Path, before: str) -> None:
    try:
        after = "\n".join(line for line in jar.read_text(encoding="utf-8").splitlines() if line.count("\t") >= 6)
    except (OSError, UnicodeDecodeError):
        return
    # Not when the owner signed out or in again meanwhile, nor when YouTube ended the session.
    if after != before and _signed_in(after) and config.get_secret(SECRET) == before:
        config.set_secret(SECRET, after)


def _kill_on_cancel(proc: subprocess.Popen, cancel: threading.Event) -> None:
    while proc.poll() is None:
        if cancel.wait(0.3):
            proc.kill()
            return


def _explain(output: str) -> str:
    if "cookies are no longer valid" in output:
        return "the sign-in has expired; sign in again in Settings"
    if "Requested format is not available" in output:
        return "no 256 kbps version offered"
    errors = [line.strip() for line in output.splitlines() if line.startswith("ERROR")]
    return errors[-1][:300] if errors else "yt-dlp failed"


def _url(video_id: str) -> str:
    if not re.fullmatch(r"[\w-]{11}", video_id):
        raise YouTubeError("not a YouTube video")
    return f"https://music.youtube.com/watch?v={video_id}"  # www.youtube.com does not offer 141


def audio(video_id: str, progress: Progress, cancel: threading.Event) -> Path:
    """The 256 kbps audio as .m4a. AAC is kept as it is; Opus is converted, as DJ apps don't play it."""
    url = _url(video_id)
    if not shutil.which("ffmpeg"):
        raise YouTubeError("ffmpeg is not installed; run `winget install ffmpeg` and restart the app")
    out = Path(tempfile.mkdtemp(prefix="yt_", dir=config.cache_dir("downloads")))
    try:
        code, output = _run([
            "-f", FORMATS, "-x", "--audio-format", "m4a", "--audio-quality", "256K",
            "--progress", "--progress-template", "download:gy:%(progress._percent_str)s",
            "-o", str(out / "audio.%(ext)s"), "--", url,
        ], out, progress, cancel)
        made = out / "audio.m4a"
        if code != 0 or not made.exists():
            raise YouTubeError(_explain(output))
        target = config.cache_dir("downloads") / f"{out.name}.m4a"
        os.replace(made, target)
        return target
    finally:
        shutil.rmtree(out, ignore_errors=True)


def verify_login() -> dict:
    """Ask YouTube for a song's formats and say whether 256 kbps is among them."""
    folder = Path(tempfile.mkdtemp(prefix="yt_", dir=config.cache_dir("downloads")))
    try:
        code, output = _run(["--simulate", "-f", FORMATS, "--print", "format_id", "--", _url(PROBE_ID)],
                            folder, lambda f, m: None, threading.Event())
    except YouTubeError as e:
        return {"ok": False, "error": str(e)}
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    if code == 0:
        return {"ok": True}
    reason = _explain(output)
    if reason == "no 256 kbps version offered":
        reason = "Signed in, but YouTube does not offer 256 kbps to this account. Check that it is the one with Premium"
    return {"ok": False, "error": reason}
