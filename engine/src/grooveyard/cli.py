"""Command line: serve the API, or run library and evaluation tasks directly."""
from __future__ import annotations

import argparse
import json
import logging
import sys


def _print_progress(fraction: float, message: str) -> None:
    print(f"\r[{fraction:5.1%}] {message[:90]:90}", end="", file=sys.stderr, flush=True)


def _watch_parent() -> None:
    """Exit when the desktop app that started us is gone, even if it crashed."""
    import os
    import threading

    pid = int(os.environ.get("GROOVEYARD_PARENT_PID") or 0)
    if not pid or os.name != "nt":
        return
    import ctypes

    SYNCHRONIZE = 0x00100000
    handle = ctypes.windll.kernel32.OpenProcess(SYNCHRONIZE, False, pid)
    if not handle:
        return

    def wait() -> None:
        ctypes.windll.kernel32.WaitForSingleObject(handle, 0xFFFFFFFF)
        os._exit(0)

    threading.Thread(target=wait, daemon=True).start()


def main() -> None:
    parser = argparse.ArgumentParser(prog="grooveyard-engine")
    sub = parser.add_subparsers(dest="cmd", required=True)
    serve = sub.add_parser("serve", help="run the local API")
    serve.add_argument("--port", type=int, default=8765)
    sub.add_parser("import-library", help="read rekordbox and the music folders")
    sub.add_parser("analyse-library", help="compute sound embeddings for owned tracks")
    sync = sub.add_parser("sync", help="sync a crate with its Spotify playlist")
    sync.add_argument("crate_id", type=int)
    rec = sub.add_parser("recommend", help="recommend for a crate")
    rec.add_argument("crate_id", type=int)
    rec.add_argument("--seed", type=int, default=0)
    ho = sub.add_parser("holdout", help="held-out check of library ranking for a crate")
    ho.add_argument("crate_id", type=int)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    if args.cmd == "serve":
        import uvicorn

        from .api import app

        _watch_parent()
        uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="info")
        return

    from . import crates, library, recommend

    result = {
        "import-library": lambda: library.import_library(_print_progress),
        "analyse-library": lambda: recommend.analyse_library(_print_progress),
        "sync": lambda: crates.sync(args.crate_id, _print_progress),
        "recommend": lambda: recommend.recommend(args.crate_id, args.seed, _print_progress),
        "holdout": lambda: recommend.holdout(args.crate_id),
    }[args.cmd]()
    print(file=sys.stderr)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
