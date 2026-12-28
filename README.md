# Grooveyard

Desktop app for a DJ's crates: map Spotify playlists to crates, get tracks that fit them from the
library and from outside it, preview, explore and keep. Scope is in `IDEA.md`, the build plan in
`MVP.md`.

## Layout

- `engine/`: Python engine (library, crates, sources, analysis, ranking) behind a local HTTP API.
- `app/`: Tauri 2 shell and React UI. It starts the engine as a sidecar.

## Run

Requires uv, Node and Rust, and ffmpeg for YouTube downloads (`winget install ffmpeg`).

```
cd engine && uv sync
cd app && npm install && npm run tauri dev
```

The app's data is in `%APPDATA%\Grooveyard` (database, caches, `engine.log`). Secrets go to Windows
Credential Manager through Settings; the repo-root `.env` is a fallback for development.

On start, at most once a day, the database is copied to `backups` in that folder; the last five
copies are kept. To restore one, close the app, delete `grooveyard.db`, `grooveyard.db-wal` and
`grooveyard.db-shm`, and copy the backup in as `grooveyard.db`.

## Downloads

"Download missing" in a crate fetches the tracks that have no file: from Soulseek first, then
YouTube. Soulseek needs its own username and password in Settings; the app shares no files there.
YouTube needs a sign-in with a Premium account, for 256 kbps; lower YouTube quality is not saved.
yt-dlp warns that YouTube may suspend accounts used this way, so the app fetches one at a time.
Files go to `Grooveyard` in the first music folder unless Settings says otherwise. Files
below 320 kbps are marked, so a better copy can be fetched later; the old file stays on disk.

## Engine without the app

```
cd engine
uv run grooveyard-engine import-library
uv run grooveyard-engine analyse-library
uv run grooveyard-engine holdout <crate id>
uv run pytest
```
