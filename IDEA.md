# Grooveyard

A local library organization and expansion tool for a DJ, aiming to remove the following time sinks:

1. **Discovery**: finding tracks that *fit* tracks the owner already has, by sound and
   mixability rather than by artist. It must reach outside the owner's library.
2. **Categorization**: finding tracks that *match* a certain grouping principle that may not
   be derived simply from tags / metadata / etc. Done partially in a similar way to 1., aims 
   to put well-matched tracks together - e.g. "Ramp Up" tracks, "Throwback" oldies, "Party Peak" stuff,
   anything that user may desire to bundle together for quick selection during playing.
3. **Sync**: getting tracks the owner likes on a streaming service onto disk and into a
   DJ-app playlist without manual work. Synchronizing playlists across streaming (e.g. matching
   Spotify playlist to Apple Music / Youtube tracks etc.)

### Not building

- A DJ environment. Playback, performance and stems stay in the DJ app.
- Anything multi-user or hosted.

## Functional requirements

Every sync is one action and needs no manual fix-ups.

### Crates

Serves Discovery and Categorization.

- A crate is a named group of tracks that share a genre, vibe or temporary purpose. Crates live
  in the app, which is the source of truth.
- A crate is where playlists from different tools come together: it links any number of Spotify
  playlists, rekordbox playlists and Serato crates, and stays in step with them. A Serato crate
  split across drives is one crate. Tracks can also be added by hand.
- For any crate, recommend tracks that fit it, from the library and from outside it.
- For any library track, suggest the crates it fits.
- Fit is judged by sound and by what people play or listen to alongside the crate's tracks.
  Rank by fit, not obscurity.
- Any recommendation or library track can be previewed (with rough internal phrasing sections
  shown for full tracks so the owner knows where to listen) and explored, which yields its own
  recommendations.
- Track matching distinguishes musical versions (remixes, dubs, extended mixes, radio edits) while
  folding packaging re-releases such as remasters.
- The owner keeps or rejects recommendations. Rejected ones don't return, and decisions feed back
  into crate fit.
- Recommendations work independently of any DJ app.

### Library

- The library is the owner's music folders. Files added there are picked up, whatever their
  source.
- Each track carries its metadata and analysis (tempo, key, sound descriptors, and internal
  phrasing). Cue points and beatgrids stay in the DJ app; playlists/crates and standard metadata
  map to and from rekordbox and Serato without touching DJ-app cues.
- The library syncs both ways with DJ apps: tracks, their data, and crates as playlists. An edit
  made on either side reaches the other.
- When both sides changed the same field since the last sync, the owner chooses.
- Removing a track from a crate leaves its file on disk.
- rekordbox and Serato; other DJ apps may follow.

### Streaming to disk

- Syncing a crate matches its streaming tracks to files already in the library and fetches only
  the missing ones.
- Fetch from the best available source: Soulseek first, then YouTube Music Premium. Sources are
  extensible.
- A fetched file must be the same track and version as the crate entry. It is tagged and filed
  consistently.
- The quality standard is 320 kbps. Files below it are flagged and replaced when a better copy is
  found.
- Later: sync crates across streaming services.