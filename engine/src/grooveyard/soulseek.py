"""Soulseek client: search and download over the owner's Soulseek account.

aioslsk runs on its own event loop in a background thread; the functions here are synchronous and
safe to call from worker threads. The app shares no files. It connects when a download needs it and
disconnects after a few idle minutes.
"""
from __future__ import annotations

import asyncio
import logging
import os
import socket
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import config

log = logging.getLogger(__name__)
logging.getLogger("aioslsk").setLevel(logging.ERROR)  # below that it logs every unreachable peer, and the password

SERVER = ("server.slsknet.org", 2242)
PORTS = range(50300, 50310)  # the first free one takes incoming connections from other users
SEARCHES, SEARCH_WINDOW_S = 34, 220  # more than this gets an account banned for 30 minutes
SEARCH_WAIT_S = 10
START_WAIT_S = 45  # how long to stay in another user's queue
NEXT_S = 6  # without a start by then, the next user is asked as well
AT_ONCE = 3  # users asked for the same track at a time
STALL_S = 30
IDLE_S = 300
RETRY_S = 300

Progress = Callable[[float, str], None]


class SoulseekError(RuntimeError):
    """Soulseek cannot be used right now: no login, a refused login or no connection."""


class TransferFailed(RuntimeError):
    """No user sent the file."""


class Cancelled(Exception):
    pass


@dataclass(frozen=True)
class RemoteFile:
    username: str
    path: str
    size: int
    bitrate: int | None
    duration_s: int | None
    free_slot: bool
    queue: int
    speed: int


def configured() -> bool:
    return bool(config.get_secret("SOULSEEK_USERNAME") and config.get_secret("SOULSEEK_PASSWORD"))


# ---------- event loop ----------
_start_lock = threading.Lock()
_loop: asyncio.AbstractEventLoop | None = None


def _call(coro: Coroutine[Any, Any, Any]) -> Any:
    global _loop
    with _start_lock:
        if _loop is None:
            _loop = asyncio.new_event_loop()
            threading.Thread(target=_loop.run_forever, name="soulseek", daemon=True).start()
    return asyncio.run_coroutine_threadsafe(coro, _loop).result()


# ---------- connection; everything below runs on the loop ----------
class _Connection:
    def __init__(self) -> None:
        self.client: Any = None
        self.lock = asyncio.Lock()
        self.users = 0
        self.last_used = 0.0
        self.problem: tuple[str, float] | None = None  # (message, when it may be tried again)
        self.searches: deque[float] = deque()
        self.idle_task: asyncio.Task | None = None
        self.on_kicked: Any = None


_conn: _Connection | None = None


def _connection() -> _Connection:
    global _conn
    if _conn is None:
        _conn = _Connection()
    return _conn


def _free_port() -> int:
    for port in PORTS:
        with socket.socket() as s:
            try:
                s.bind(("0.0.0.0", port))
                return port
            except OSError:
                continue
    raise SoulseekError("no free network port for Soulseek")


class _ScratchName:
    """Names downloads ourselves, because the other user's file name may be invalid here."""

    def should_be_applied(self, local_dir: str, local_filename: str) -> bool:
        return True

    def apply(self, remote_path: str, local_dir: str, local_filename: str) -> tuple[str, str]:
        return local_dir, uuid.uuid4().hex + extension(remote_path)


def extension(remote_path: str) -> str:
    name = remote_path.replace("/", "\\").rsplit("\\", 1)[-1]
    ext = os.path.splitext(name)[1].lower()
    return ext if ext[1:].isalnum() else ""


async def _open(username: str, password: str):
    from aioslsk.client import SoulSeekClient
    from aioslsk.events import KickedEvent
    from aioslsk.exceptions import AuthenticationError
    from aioslsk.settings import CredentialsSettings, Settings

    settings = Settings(credentials=CredentialsSettings(username=username, password=password))
    settings.network.server.hostname, settings.network.server.port = SERVER
    settings.network.listening.port = _free_port()
    settings.network.listening.obfuscated_port = 0
    settings.network.upnp.enabled = config.Settings.load().soulseek_open_port
    settings.network.upnp.lease_duration = 3600
    settings.shares.scan_on_start = False
    settings.shares.download = str(config.cache_dir("downloads"))
    settings.rooms.auto_join = False
    settings.rooms.private_room_invites = False
    settings.debug.search_for_parent = False  # relaying searches only matters to those who share

    client = SoulSeekClient(settings)
    client.shares.naming_strategies = [_ScratchName()]
    conn = _connection()

    async def kicked(_: Any) -> None:
        # Reconnecting would throw the other program out in turn, so wait for the owner.
        conn.problem = ("Another program signed in with the same Soulseek account. Close it, or give"
                        " Grooveyard its own account in Settings", float("inf"))

    conn.on_kicked = kicked  # the client only keeps a weak reference to it
    client.events.register(KickedEvent, kicked)
    try:
        async with asyncio.timeout(45):
            await client.start()
            await client.login()
    except AuthenticationError as e:
        await client.stop()
        reason = (e.reason or "").upper()
        if reason == "INVALIDPASS":
            text = "Soulseek refused the password. If you wanted a new account, that username is already taken"
        elif reason == "INVALIDUSERNAME":
            text = "Soulseek does not accept this username"
        else:
            text = f"Soulseek refused the login ({e.reason or 'no reason given'})"
        raise SoulseekError(text) from e
    except Exception as e:  # noqa: BLE001  timeouts, refused connections, broken replies
        await client.stop()
        raise ConnectionError(str(e) or type(e).__name__) from e
    return client


async def _ensure() -> Any:
    conn = _connection()
    async with conn.lock:
        if conn.problem:
            if time.time() < conn.problem[1]:
                raise SoulseekError(conn.problem[0])
            conn.problem = None
        if conn.client is not None and conn.client.session is not None:
            return conn.client
        await _close(conn)
        username, password = config.get_secret("SOULSEEK_USERNAME"), config.get_secret("SOULSEEK_PASSWORD")
        if not username or not password:
            raise SoulseekError("Add a Soulseek username and password in Settings")
        try:
            conn.client = await _open(username, password)
        except SoulseekError as e:
            conn.problem = (str(e), float("inf"))
            raise
        except ConnectionError as e:
            message = f"Could not connect to Soulseek: {e}"
            conn.problem = (message, time.time() + RETRY_S)
            raise SoulseekError(message) from e
        conn.last_used = time.monotonic()
        conn.idle_task = asyncio.create_task(_close_when_idle(conn))
        return conn.client


async def _close(conn: _Connection) -> None:
    if conn.idle_task and conn.idle_task is not asyncio.current_task():
        conn.idle_task.cancel()
    conn.idle_task = None
    client, conn.client = conn.client, None
    if client is not None:
        try:
            await client.stop()
        except Exception:  # noqa: BLE001
            log.warning("closing the Soulseek connection failed", exc_info=True)


async def _close_when_idle(conn: _Connection) -> None:
    while True:
        await asyncio.sleep(min(IDLE_S, 15))
        async with conn.lock:
            if conn.users == 0 and time.monotonic() - conn.last_used >= IDLE_S:
                await _close(conn)
                return


class _Using:
    """Keeps the connection open while a search or a transfer runs."""

    async def __aenter__(self) -> Any:
        client = await _ensure()
        _connection().users += 1
        return client

    async def __aexit__(self, *_: Any) -> None:
        conn = _connection()
        conn.users -= 1
        conn.last_used = time.monotonic()


async def _search_slot(progress: Progress, cancel: threading.Event) -> None:
    sent = _connection().searches
    while True:
        now = time.monotonic()
        while sent and now - sent[0] >= SEARCH_WINDOW_S:
            sent.popleft()
        if len(sent) < SEARCHES:
            sent.append(now)
            return
        progress(0.0, "waiting for Soulseek's search limit")
        await _pause(1.0, cancel)


async def _pause(seconds: float, cancel: threading.Event) -> None:
    await asyncio.sleep(seconds)
    if cancel.is_set():
        raise Cancelled


async def _search(query: str, enough: Callable[[list[RemoteFile]], bool], progress: Progress, cancel: threading.Event) -> list[RemoteFile]:
    async with _Using() as client:
        await _search_slot(progress, cancel)
        progress(0.0, "searching Soulseek")
        try:
            request = await client.searches.search(query)
        except Exception as e:  # noqa: BLE001  the connection dropped
            raise SoulseekError(f"Soulseek search failed: {e or type(e).__name__}") from e
        try:
            deadline = time.monotonic() + SEARCH_WAIT_S
            seen = 0
            while time.monotonic() < deadline:
                await _pause(0.5, cancel)
                if len(request.results) != seen:
                    seen = len(request.results)
                    if enough(_files(request.results)):
                        break
            return _files(request.results)
        finally:
            client.searches.requests.pop(request.ticket, None)


def _files(results: list) -> list[RemoteFile]:
    from aioslsk.protocol.primitives import AttributeKey

    out = []
    for r in list(results):
        for f in r.shared_items:
            attrs = f.get_attribute_map()
            out.append(RemoteFile(
                username=r.username, path=f.filename, size=f.filesize,
                bitrate=attrs.get(AttributeKey.BITRATE) or None,
                duration_s=attrs.get(AttributeKey.DURATION) or None,
                free_slot=bool(r.has_free_slots), queue=r.queue_size, speed=r.avg_speed,
            ))
    return out


@dataclass
class _Attempt:
    transfer: Any
    added: float
    changed: float
    received: int = 0


async def _drop(client: Any, attempt: _Attempt, keep_file: bool = False) -> None:
    path = attempt.transfer.local_path
    try:
        await client.transfers.remove(attempt.transfer)
    except Exception:  # noqa: BLE001
        log.debug("could not drop a transfer", exc_info=True)
    if path and not keep_file:
        Path(path).unlink(missing_ok=True)


async def _download(files: list[RemoteFile], progress: Progress, cancel: threading.Event) -> tuple[Path, RemoteFile]:
    """Ask the users in order, adding the next one while nobody sends. The first to send wins."""
    from aioslsk.transfer.state import TransferState

    State = TransferState.State
    waiting = deque(files)
    active: dict[RemoteFile, _Attempt] = {}
    done: RemoteFile | None = None
    problem = "nobody offered the file"
    async with _Using() as client:
        try:
            last_added = 0.0
            progress(0.0, "waiting for a Soulseek user")
            while waiting or active:
                now = time.monotonic()
                sending = any(a.received for a in active.values())
                if waiting and not sending and (not active or (len(active) < AT_ONCE and now - last_added >= NEXT_S)):
                    f = waiting.popleft()
                    active[f] = _Attempt(await client.transfers.download(f.username, f.path), now, now)
                    last_added = now
                await _pause(0.3, cancel)
                if client.session is None:
                    raise SoulseekError("The Soulseek connection was lost")
                now = time.monotonic()
                for f, a in list(active.items()):
                    t, failed = a.transfer, None
                    state = t.state.VALUE
                    if t.bytes_transfered != a.received:
                        a.received, a.changed = t.bytes_transfered, now
                    if t.filesize is not None and t.filesize != f.size:
                        failed = "the file is not the one that was offered"
                    elif state == State.COMPLETE and t.local_path:
                        done = f
                        return Path(t.local_path), f
                    elif state in (State.FAILED, State.ABORTED):
                        failed = t.fail_reason or "the other user refused"
                    elif not a.received and now - a.added > START_WAIT_S:
                        failed = "the other user did not start the transfer"
                    elif a.received and now - a.changed > STALL_S:
                        failed = "the transfer stopped"
                    if failed:
                        problem = failed
                        await _drop(client, active.pop(f))
                if started := [f for f, a in active.items() if a.received]:
                    best = max(started, key=lambda f: active[f].received)
                    progress(active[best].received / max(best.size, 1), "downloading from Soulseek")
                    for f in [f for f in active if f is not best]:
                        await _drop(client, active.pop(f))
            raise TransferFailed(problem)
        finally:
            for f, a in active.items():
                await _drop(client, a, keep_file=f is done)


# ---------- public ----------
def search(query: str, enough: Callable[[list[RemoteFile]], bool] = lambda _: False,
           progress: Progress = lambda f, m: None, cancel: threading.Event | None = None) -> list[RemoteFile]:
    """Files other users share for this query. Stops early once `enough` says so."""
    return _call(_search(query, enough, progress, cancel or threading.Event()))


def download(files: list[RemoteFile], progress: Progress = lambda f, m: None,
             cancel: threading.Event | None = None) -> tuple[Path, RemoteFile]:
    """Fetch one of these files into the download cache, whichever user sends first."""
    return _call(_download(files, progress, cancel or threading.Event()))


def reset() -> None:
    """Forget an earlier login problem, so the next use tries again."""
    async def run() -> None:
        _connection().problem = None

    _call(run())


def disconnect() -> None:
    async def run() -> None:
        conn = _connection()
        async with conn.lock:
            await _close(conn)
            conn.problem = None

    _call(run())


def verify_login() -> dict:
    """Sign in now and say whether it worked."""
    async def run() -> None:
        async with _Using():
            pass

    reset()
    try:
        _call(run())
    except SoulseekError as e:
        return {"ok": False, "error": str(e)}
    return {"ok": True, "name": config.get_secret("SOULSEEK_USERNAME")}
