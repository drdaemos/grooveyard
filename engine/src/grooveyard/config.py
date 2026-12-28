"""Paths, settings and secrets.

Data lives in %APPDATA%/Grooveyard (override with GROOVEYARD_DATA). Secrets live in the OS
keyring; the repo-root .env is a fallback for development.
"""
from __future__ import annotations

import json
import os
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path

import keyring

APP = "Grooveyard"
SECRET_NAMES = ("SPOTIFY_COOKIE", "COSINE_CLUB_API_KEY", "LASTFM_API_KEY", "SOULSEEK_USERNAME", "SOULSEEK_PASSWORD", "YOUTUBE_COOKIES")
CHUNK = 1000  # characters; Windows Credential Manager holds 1280 per entry
_lock = threading.Lock()


def data_dir() -> Path:
    base = os.environ.get("GROOVEYARD_DATA") or os.path.join(
        os.environ.get("APPDATA") or Path.home() / ".local/share", APP
    )
    path = Path(base)
    path.mkdir(parents=True, exist_ok=True)
    return path


def cache_dir(name: str) -> Path:
    path = data_dir() / "cache" / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def db_path() -> Path:
    return data_dir() / "grooveyard.db"


@dataclass
class Settings:
    music_folders: list[str] = field(default_factory=list)
    use_rekordbox: bool = True
    download_folder: str = ""         # empty = "Grooveyard" in the first music folder
    soulseek_open_port: bool = False  # ask the router (UPnP) to let other users connect

    @classmethod
    def load(cls) -> "Settings":
        path = data_dir() / "settings.json"
        if not path.exists():
            return cls()
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(**{k: v for k, v in raw.items() if k in cls.__dataclass_fields__})

    def save(self) -> None:
        with _lock:
            (data_dir() / "settings.json").write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")


def _dotenv() -> dict[str, str]:
    candidates = [os.environ.get("GROOVEYARD_ENV_FILE"), Path(__file__).resolve().parents[3] / ".env"]
    for c in candidates:
        if c and Path(c).exists():
            lines = Path(c).read_text(encoding="utf-8").splitlines()
            return dict(line.strip().split("=", 1) for line in lines if "=" in line and not line.startswith("#"))
    return {}


_SPLIT = "split:"  # an entry "split:3" means the value is in name.0 to name.2


def _parts(value: str | None) -> int:
    return int(value[len(_SPLIT):]) if value and value.startswith(_SPLIT) else 0


def _read(name: str) -> str | None:
    value = keyring.get_password(APP, name)
    n = _parts(value)
    return "".join(keyring.get_password(APP, f"{name}.{i}") or "" for i in range(n)) if n else value


def _forget(name: str) -> None:
    try:
        keyring.delete_password(APP, name)
    except keyring.errors.PasswordDeleteError:
        pass


def get_secret(name: str) -> str | None:
    if os.environ.get("GROOVEYARD_NO_KEYRING") != "1":
        try:
            value = _read(name)
            if value:
                return value
        except Exception:  # noqa: BLE001  keyring backend unavailable
            pass
    return os.environ.get(name) or _dotenv().get(name) or None


def set_secret(name: str, value: str | None) -> None:
    if name not in SECRET_NAMES:
        raise ValueError(f"unknown secret {name}")
    old = _parts(keyring.get_password(APP, name))
    if value and len(value) > CHUNK:
        parts = [value[i:i + CHUNK] for i in range(0, len(value), CHUNK)]
        for i, part in enumerate(parts):
            keyring.set_password(APP, f"{name}.{i}", part)
        keyring.set_password(APP, name, f"{_SPLIT}{len(parts)}")
    else:
        parts = []
        if value:
            keyring.set_password(APP, name, value)
        else:
            _forget(name)
    for i in range(len(parts), old):
        _forget(f"{name}.{i}")


def secret_status() -> dict[str, bool]:
    return {name: bool(get_secret(name)) for name in SECRET_NAMES}
