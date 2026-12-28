# Grooveyard

Desktop app for a DJ's crates: map Spotify playlists to crates, get tracks that fit them from the
library and from outside it, preview, explore and keep. Scope is in `IDEA.md`, the build plan in
`MVP.md`.

## Layout

- `engine/`: Python engine (library, crates, sources, analysis, ranking) behind a local HTTP API.
- `app/`: Tauri 2 shell and React UI. It starts the engine as a sidecar.

## Run

Requires uv, Node and Rust.

```
cd engine && uv sync
cd app && npm install && npm run tauri dev
```

The app's data is in `%APPDATA%\Grooveyard` (database, caches, `engine.log`). Secrets go to Windows
Credential Manager through Settings; the repo-root `.env` is a fallback for development.

On start, at most once a day, the database is copied to `backups` in that folder; the last five
copies are kept. To restore one, close the app, delete `grooveyard.db`, `grooveyard.db-wal` and
`grooveyard.db-shm`, and copy the backup in as `grooveyard.db`.

## Engine without the app

```
cd engine
uv run grooveyard-engine import-library
uv run grooveyard-engine analyse-library
uv run grooveyard-engine holdout <crate id>
uv run pytest
```
