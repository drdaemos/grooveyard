"""The Soulseek client against a small local server and another user, all on this machine."""
import asyncio
import socket
import subprocess
import threading

import pytest

pytest.importorskip("aioslsk")

from aioslsk.client import SoulSeekClient
from aioslsk.protocol import messages as m
from aioslsk.protocol.primitives import UserStats
from aioslsk.settings import CredentialsSettings, Settings, SharedDirectorySettingEntry

from grooveyard import downloads, soulseek


class Server:
    """Enough of the Soulseek server to sign in, search and connect two users."""

    def __init__(self):
        self.users: dict[str, tuple[asyncio.StreamWriter, int]] = {}
        self.logins = 0

    async def start(self) -> int:
        self.server = await asyncio.start_server(self.serve, "127.0.0.1", 0)
        return self.server.sockets[0].getsockname()[1]

    async def serve(self, reader, writer):
        name = None
        try:
            while True:
                head = await reader.readexactly(4)
                raw = head + await reader.readexactly(int.from_bytes(head, "little"))
                try:
                    msg = m.ServerMessage.deserialize_request(raw)
                except Exception:
                    continue
                if isinstance(msg, m.Login.Request):
                    self.logins += 1
                    if msg.password == "wrong":
                        writer.write(m.Login.Response(success=False, reason="INVALIDPASS").serialize())
                        continue
                    name = msg.username
                    if name in self.users:
                        self.users[name][0].write(m.Kicked.Response().serialize())
                    self.users[name] = (writer, 0)
                    writer.write(m.Login.Response(success=True, greeting="", ip="127.0.0.1", md5hash="", privileged=False).serialize())
                elif isinstance(msg, m.SetListenPort.Request):
                    self.users[name] = (writer, msg.port)
                elif isinstance(msg, m.GetPeerAddress.Request):
                    port = self.users.get(msg.username, (None, 0))[1]
                    writer.write(m.GetPeerAddress.Response(username=msg.username, ip="127.0.0.1" if port else "0.0.0.0", port=port).serialize())
                elif isinstance(msg, m.AddUser.Request):
                    writer.write(m.AddUser.Response(username=msg.username, exists=msg.username in self.users, status=2,
                                                    user_stats=UserStats(0, 0, 0, 0), country_code="").serialize())
                elif isinstance(msg, m.FileSearch.Request):
                    for other, (w, _) in self.users.items():
                        if other != name:
                            w.write(m.FileSearch.Response(username=name, ticket=msg.ticket, query=msg.query).serialize())
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()

    async def stop(self):
        self.server.close()
        for w, _ in self.users.values():
            w.close()
        await asyncio.sleep(0.1)


def _port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def network(tmp_path, monkeypatch):
    """A running server plus a user "sharer" who shares tmp_path/shared."""
    shared = tmp_path / "shared"
    shared.mkdir()
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()

    def call(coro):
        return asyncio.run_coroutine_threadsafe(coro, loop).result(30)

    server = Server()
    port = call(server.start())
    monkeypatch.setattr(soulseek, "SERVER", ("127.0.0.1", port))
    monkeypatch.setattr(soulseek, "SEARCH_WAIT_S", 3)
    monkeypatch.setenv("SOULSEEK_USERNAME", "owner")
    monkeypatch.setenv("SOULSEEK_PASSWORD", "secret")
    clients = []

    async def join():
        s = Settings(credentials=CredentialsSettings(username="sharer", password="x"))
        s.network.server.hostname, s.network.server.port = "127.0.0.1", port
        s.network.listening.port, s.network.listening.obfuscated_port = _port(), 0
        s.network.upnp.enabled = False
        s.shares.scan_on_start = False
        s.shares.directories = [SharedDirectorySettingEntry(path=str(shared))]
        c = SoulSeekClient(s)
        await c.start()
        await c.login()
        await c.shares.scan()
        clients.append(c)

    server.share = lambda: call(join())
    server.shared = shared
    yield server
    soulseek.disconnect()
    for c in clients:
        call(c.stop())
    call(server.stop())
    loop.call_soon_threadsafe(loop.stop)


def _tone(path, seconds=6, bitrate="320k"):
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"sine=440:duration={seconds}", "-b:a", bitrate, str(path)], check=True)


def test_a_missing_track_arrives_from_another_user(network, tmp_path):
    import shutil
    import time

    from grooveyard import config, crates, db

    if not shutil.which("ffmpeg"):
        pytest.skip("needs ffmpeg")
    _tone(network.shared / "Some Artist - Album" / "01 - Some Artist - Night Song.mp3")
    _tone(network.shared / "Some Artist - Album" / "02 - Some Artist - Night Song (Dub Mix).mp3")
    network.share()
    s = config.Settings.load()
    s.music_folders = [str(tmp_path / "music")]
    s.save()
    cid = crates.create("c", [])
    tid = db.upsert_track({"title": "Night Song", "artist": "Some Artist", "album": "Album", "duration_ms": 6000})
    crates.add_track(cid, tid)

    assert downloads.start(downloads.missing(cid)) == 1
    for _ in range(100):
        state = downloads.states([tid])[tid]
        if state["status"] not in downloads.ACTIVE:
            break
        time.sleep(0.2)
    assert (state["status"], state["source"], state["error"]) == ("done", "Soulseek", None)
    track = db.one("SELECT * FROM tracks WHERE id=?", (tid,))
    assert track["file_path"].endswith("Some Artist - Night Song.mp3") and track["bitrate"] == 320
    assert list(config.cache_dir("downloads").iterdir()) == []


class _Users:
    """Stands in for the client: 'quick' sends after a moment, 'refuses' fails, everyone else never starts."""

    def __init__(self, folder):
        self.session, self.transfers, self.folder = object(), self, folder
        self.asked, self.dropped = [], []

    async def download(self, user, path):
        from types import SimpleNamespace as N

        from aioslsk.transfer.state import TransferState

        S = TransferState.State
        t = N(user=user, local_path=None, bytes_transfered=0, filesize=None, fail_reason="Banned", state=N(VALUE=S.QUEUED))
        self.asked.append(user)
        if user == "refuses":
            t.state.VALUE = S.FAILED
        if user == "quick":
            f = self.folder / "quick.mp3"
            f.write_bytes(b"x")
            t.local_path, t.bytes_transfered, t.state.VALUE = str(f), 1, S.COMPLETE
        return t

    async def remove(self, t):
        self.dropped.append(t.user)


def _ask(monkeypatch, tmp_path, *users):
    client = _Users(tmp_path)

    class Using:
        async def __aenter__(self):
            return client

        async def __aexit__(self, *_):
            pass

    monkeypatch.setattr(soulseek, "_Using", Using)
    monkeypatch.setattr(soulseek, "NEXT_S", 0.1)
    monkeypatch.setattr(soulseek, "START_WAIT_S", 1)
    files = [soulseek.RemoteFile(u, "a.mp3", 1, 320, 6, True, 0, 1) for u in users]
    return client, lambda: asyncio.run(soulseek._download(files, lambda f, m: None, threading.Event()))


def test_the_next_user_is_asked_while_the_first_does_not_start(monkeypatch, tmp_path):
    client, go = _ask(monkeypatch, tmp_path, "silent", "refuses", "quick", "never asked")
    path, sent = go()
    assert sent.username == "quick" and path.exists()
    assert client.asked == ["silent", "refuses", "quick"] and sorted(client.dropped) == ["quick", "refuses", "silent"]


def test_no_more_than_three_users_at_a_time(monkeypatch, tmp_path):
    client, go = _ask(monkeypatch, tmp_path, "a", "b", "c", "d")
    with pytest.raises(soulseek.TransferFailed, match="did not start"):
        go()
    assert client.asked == ["a", "b", "c", "d"] and client.dropped[0] == "a"


def test_a_refused_password_is_explained_and_not_repeated(network, monkeypatch):
    monkeypatch.setenv("SOULSEEK_PASSWORD", "wrong")
    assert "refused the password" in soulseek.verify_login()["error"]
    with pytest.raises(soulseek.SoulseekError, match="refused the password"):
        soulseek.search("anything")
    assert network.logins == 1


def test_a_second_program_on_the_account_stops_the_app_from_fighting_back(network):
    assert soulseek.verify_login()["ok"]

    async def other():
        r, w = await asyncio.open_connection(*soulseek.SERVER)
        w.write(m.Login.Request("owner", "secret", 1, "", 1).serialize())
        await asyncio.sleep(0.5)
        w.close()

    asyncio.run(other())
    with pytest.raises(soulseek.SoulseekError, match="Another program"):
        soulseek.search("anything")
    assert network.logins == 2


def test_search_limit_waits(monkeypatch):
    monkeypatch.setattr(soulseek, "SEARCHES", 1)
    monkeypatch.setattr(soulseek, "SEARCH_WINDOW_S", 0.2)
    said = []

    async def run():
        soulseek._conn = None
        await soulseek._search_slot(lambda f, msg: said.append(msg), threading.Event())
        await soulseek._search_slot(lambda f, msg: said.append(msg), threading.Event())

    asyncio.run(run())
    soulseek._conn = None
    assert said == ["waiting for Soulseek's search limit"]
