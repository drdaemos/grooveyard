# MVP

## Goal

Prove the core loop on real crates: a Spotify playlist is mapped to a crate, the app recommends tracks
that fit it, and the owner previews, explores and keeps them.

## In scope

- Link playlists to crates: the owner logs in to Spotify in the app and picks from their Spotify
  playlists, rekordbox playlists and Serato crates. Syncing pulls them all in. A Spotify or Serato
  link can also sync both ways, per link, and a crate can be created in either from the app.
  rekordbox is read-only until DJ-app sync.
- Read the library from rekordbox and the music folders, and match crate tracks to local files.
- Recommend for a crate from outside the library (Spotify radio, YouTube Music radio,
  cosine.club, Last.fm, ListenBrainz) and from inside it. Merge duplicates. Owned tracks the sources name are
  library suggestions; sound fills in the rest.
- Rank by fit: crate-level fit uses sound, acoustic/mood descriptors, contrastive keep/reject and
  sibling-crate feedback, crate tempo distribution, and source agreement (no crate-level key
  penalty). Single-track Explore ranks by mix-next compatibility (sound, smooth Camelot key, tight
  tempo).
- Preview any recommendation and explore from it. Owned full tracks show their
  sections, bar counts and 8-bar marks on the player waveform. They are found on first play and cached.
- Download crate tracks that have no file, from Soulseek first, then YouTube, on request.
- Keep or reject. Rejects are remembered. Kept outside tracks go to the linked Spotify playlist,
  and kept library tracks go into the crate.
- Desktop app.

## Next, in order

1. Two-way DJ-app sync: writing crates back to rekordbox, and track data to both.
2. Suggest crates for a library track.
3. More sources: tracklists, Reddit.
4. Cross-streaming sync.

## Done when

- On three of the owner's crates, the owner finds the top recommendations worth digging.
- With a fifth of a crate's tracks held out, most of them rank among the top library suggestions.
  This check runs before the owner's review.

## Experiments alongside

| Experiment | Unblocks |
|---|---|
| SpotAPI adds and removes playlist tracks with the owner's login | MVP keep |
| rekordbox opens a database with app-written playlists and metadata | DJ-app sync |
| Serato reads crates and tags written by the app | DJ-app sync |
| Soulseek finds the right version at 320 kbps or better for crate tracks | Streaming to disk |
| YouTube Music Premium gives 256 kbps through current yt-dlp, with the app's sign-in | YouTube downloads |
| Tracklists and Reddit: coverage and relevance per crate | More sources |

## Build notes

- Tauri 2 shell with a React + TypeScript UI. The engine is Python, because every evaluated tool
  is Python. It runs as a Tauri sidecar with a local HTTP API, from a uv-managed environment
  until packaging is needed.
- SQLite store with version-aware identity (`composition_key`, `version_key`, `mix_kind`),
  multi-copy `track_files` for quality upgrades, and explicit sync baselines (`crate_removals`,
  `crate_link_baseline`, `track_sync_baseline`, `sync_conflicts`) separate from taste `decisions`.
- Sound, descriptor, tempo, key and phrasing analysis: Discogs-EffNet + acoustic descriptors (and
  optional Essentia ONNX heads), deeprhythm, S-KEY. Sections: a quick
  loudness-based guess first, then All-In-One on Demucs stems in the background.
- Discovery uses PAM k-medoids seeds that move through the crate run by run, per-source candidate quotas, YouTube audio excerpt /
  cosine.club fallbacks for unpreviewed tracks, and lazy Spotify URI resolution on keep/push.
- Downloads run inside the engine: `aioslsk` for Soulseek (GPL-3.0, which matters if the app is ever
  distributed) and yt-dlp for YouTube. Each source has its own queue. YouTube Music supplies the
  Cyrillic spelling of artists that Spotify writes in Latin letters.
- Serato 4 and 5 keep crates in SQLite. The app writes the `.crate` files instead, which Serato
  compares by hash on start and rewrites on exit, so Serato has to be closed. Each write is backed up.
- Two-way sync compares both sides with the last synced state. Written tracks that never show up on
  the other side count as a failed write and are written again, never as a removal.
- Each source sits behind one interface and can fail without breaking the others.
- Cache everything fetched. Sources are slow, rate-limited and sometimes down.
