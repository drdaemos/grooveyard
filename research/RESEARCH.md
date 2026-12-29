
The scripts behind these are in `evals/`. They are throwaway evals, not a starting
codebase.

### Prior art

| Finding | Status |
|---|---|
| rekordbox 7 Track Suggestion: Collection Radar finds similar-sounding tracks in the library; Streaming Radar does the same over streaming catalogues | read |
| Lexicon covers cross-DJ-app library management: sync, smart playlists, cleanup, duplicates | read |
| Sound-based discovery outside the library exists for electronic music (cosine.club, DigDeeper). Both start from a single reference track | read |
| DJs group tracks by energy and set phase (warm-up, peak, closing), stored as rekordbox My Tags or comments. There is no shared taxonomy. Mixed In Key's 1–10 energy level is the common commercial measure | read |
| Since Sept 2025 Spotify Premium streams inside rekordbox, Serato and djay. Streamed tracks can't be tagged and lose features such as stems | read |
| Playlist transfer between streaming services is already served by Soundiiz and TuneMyMusic | read |

### rekordbox

| Finding | Status |
|---|---|
| rekordbox 7.2.19 is installed; database at `%APPDATA%\Pioneer\rekordbox\master.db` | tested |
| `pyrekordbox` 0.5.0 opens it with no key setup. 983 tracks, 961 with BPM, 951 with key, 3,771 cues, 28 My Tag entries, analysis files for every track | tested |
| Use `pyrekordbox.MasterDatabase`; `Rekordbox6Database` is deprecated and goes away in 0.6.0 | tested |
| Creating a playlist and adding tracks works on a **copy** of the database | tested |
| rekordbox accepts a database written this way | open: not opened in the app |
| pyrekordbox has write helpers for playlists, content, artist, album, genre, label. None for My Tags or cues | tested |
| rekordbox XML import carries cues, beatgrids and tags but can overwrite existing ones, and reportedly fails to clear old memory cues | read |
| The library grew during the research day from 983 to 2,985 tracks (files under `E:/Music` and `F:/`). Format and bitrate figures below are from the 983-track state | tested |
| `KeyName` is inconsistent across tracks: some musical (`Dbm`), some Camelot (`10A`). Normalise on import | tested |
| `BPM` is stored ×100 | tested |
| Library is 952 MP3 (934 at 320 kbps), 30 WAV, 1 FLAC. Several MP3s have corrupt frames but decode | tested |
| Serato is also installed (`~/Music/_Serato_`) | tested, not explored |

### Audio analysis on Windows

| Finding | Status |
|---|---|
| `essentia` / `essentia-tensorflow` have no Windows wheels. Do not plan on Essentia | tested |
| Discogs-EffNet runs via `onnxruntime` from `discogs-effnet-bsdynamic-1.onnx` (18 MB, sha256 `a280825b…e43c`, from essentia.upf.edu). 0.14 s per track on CPU | tested |
| In-library neighbours are meaningful: top-5 neighbours share an artist 14% of the time vs 3% for random pairs, share a genre tag 33% vs 12%, are within 6% BPM 66% vs 20% (200 tracks) | tested |
| A 30 s Deezer preview embeds close to the full local file of the same track: cosine 0.93–0.96 | tested, 2 tracks |
| Plain `librosa` BPM/key is not good enough: BPM right on 27/40, exact key on 6/16 | tested |
| BPM: `deeprhythm` 0.0.13 (pip, PyTorch) matches rekordbox within 2% on 48/56 tracks; 7 of the 8 misses are tempo multiples (half/double), 1 is wrong. On a 30 s excerpt: 47/56. 0.12 s per call on CPU | tested |
| Key: Deezer S-KEY (`pip install git+https://github.com/deezer/skey`, not on PyPI) matches rekordbox exactly on 40/56 and is exact-or-Camelot-adjacent on 52/56. On a 30 s excerpt: 39/56 exact, 49/56 exact-or-adjacent. 2.7 s per full track, 0.4 s per 30 s on CPU | tested |
| So BPM and key can be estimated from a 30 s preview with little loss. rekordbox is the reference here, not ground truth | tested |
| `beat-this` 1.1.0 installs but its checkpoint host returned HTTP 500, so it was not evaluated | blocked |
| `madmom` does not build on Python 3.12; `torch` from the cu128 index resolved to a CPU build in this env, so the numbers above are CPU-only | tested |
| 4 of 60 files failed to load through S-KEY's torchaudio loader while librosa loaded them; decode with one loader and pass arrays | tested |
| Model weights are CC BY-NC-SA 4.0: personal use only | read |

Preprocessing for the model, matching Essentia's (embedding cosine 1.00 on 10 previews): mono
16 kHz; mel spectrogram with `n_fft=512, hop=256, n_mels=96, fmin=0, fmax=8000, power=2,
center=False`; `log10(1 + 10000·mel)`; split into non-overlapping patches of 128
frames; input tensor `melspectrogram` of shape `[n, 128, 96]`; take output `embeddings`
(1280-d), mean over patches, L2-normalise. For local files the eval used 60 s from the middle
of the track.

Sound results from our own embeddings in this document were measured with `power=1`, wrong input
for the model (cosine 0.44 to Essentia's), and need a new run. On 60 previews in 10 styles, the closest track
shares the style for 73% with `power=1` and 92% with `power=2`.

### Sections and phrases

| Finding | Status |
|---|---|
| All-In-One (MIT), weights `all-fold3` on Hugging Face `taejunkim/allinone`, finds beats, bar lines and sections. Trained on Raveform (1,423 club tracks) and Harmonix (912 pop songs), both marked by hand | tested |
| On 33 pop songs from the library that are in Harmonix, section starts within 0.5 s (F1): old loudness-based detector 0.31, rekordbox's phrases 0.34, All-In-One 0.65. Likely flattering: some of these songs were in its training data | tested |
| Club tracks: 0.835 within 0.5 s on Raveform, reported by its authors. No library file matches the Raveform tracks, so this is unchecked here | read |
| The model's own club-or-pop output is right on all 33 pop songs. Comparing how sure the two label sets are gets 2 wrong | tested, pop only |
| It needs Demucs stems. On the owner's PC: 7 to 9 s per song on the RTX 5070 Ti, 41 to 46 s on the Ryzen 7 7800X3D. Same sections on 5 songs | tested |
| madmom's beat decoder used 7 GB and 43 s on a 6.5-minute track. The engine's version gives the same path in 4 s with under 0.1 GB | tested |
| EDMFormer has club labels too, but needs about 1.7 GB of weights | read |
| No public service with section data per track was found. rekordbox keeps phrases in its analysis files | read |

### Discovery sources

| Source | What was found | Status |
|---|---|---|
| YouTube Music radio (`ytmusicapi`, no login) | 49 candidates per seed, 27–41 not owned. Covers pop and mainstream well; leans popular | tested, 3 seeds |
| Deezer public API (no key) | Preview found for 100 of 107 candidates; BPM present for about half. Related artists and artist radio also work. The `artist:"…" track:"…"` query syntax returned nothing; a plain `artist title` query works | tested |
| cosine.club (`/api/v1`, bearer key, 120 req/min) | Sound-based neighbours from a ~2M-track electronic/underground catalogue, same embedding model as ours. Results include a YouTube video id and Discogs link. Filters for year and Discogs have/want/price. Bulk endpoint takes 50 `Artist - Track` strings | tested |
| cosine.club coverage | Bulk exact-name match: 25 of 100 random library tracks. Text search plus title verification: 33 exact version, 13 same song in another version (46 usable as a seed), 37 artist known but song missing, 17 artist unknown. Misses are mostly pop, rock and Russian-language tracks. Text search returns *a* track even when the wanted one is absent, so verify the title | tested |
| Last.fm `track.getSimilar` | 50 results for two older seeds, zero for two newer ones. Top results are often the seed's own artist | tested, 4 seeds |
| iTunes Search API | Returns preview URLs without a key; fallback for Deezer misses | tested: endpoint only |
| Spotify embed pages (`open.spotify.com/embed/{track\|playlist}/{id}`) | A plain request, no login, returns track ids and 30 s MP3 preview URLs. Previews present for 273 of 275 tracks across three public playlists. Playlist embeds list up to 100 tracks | tested |
| SpotAPI 2.1.3 (unofficial web-player client) | Works anonymously: search by `artist title` found 36 of 40 random library tracks, all 36 with a preview, 2.4 s per track. Track radio (`get_radio`) returns a 50-track Spotify radio playlist, all with previews. It depends on scraping the web player, so Spotify changes can break it | tested |
| SpotAPI outage | One run failed every call for several minutes at the connection level, embed included, while curl reached the same page; it then recovered unchanged. Cause not reproduced. Treat it as intermittent and keep a fallback | tested |
| SpotAPI playlist writes | Create, add, remove and reorder exist behind cookie login | read |
| Discogs API | Label and release neighbours; 60 req/min with a token | read |
| ListenBrainz similar recordings (`labs.api.listenbrainz.org`, no key) | Similar tracks for 17 of 20 sample songs; none for Harlem Shake, Losing It and Sandstorm. Two data sets: the older one is better for pre-2020 tracks and has nothing newer. Raw lists put world-famous tracks next to unrelated ones (Billie Jean for Modjo). Dividing the score by the square root of the artist's total listens removes most of them. Calls take 5–20 s and connections drop often. A labs service, so it may change | tested |
| 1001tracklists | No API; scrapers get blocked quickly | read |
| DJ Mix Dataset (`mir-aidj/djmix-dataset`, one 11.6 MB JSON) | 5,040 MixesDB mixes, 74k unique tracks, ordered tracklists, YouTube id on 80% of slots. 90% of mixes are from 2010–2019; trance, techno, drum and bass and big-room heavy. 82% of tracks appear in only one mix, so "played next to" counts are mostly 1. 313 of 2,985 library tracks appear in it, 142 with three or more distinct neighbours. Verdict: a weak, optional extra source for the tracks it covers; not worth building early | tested |
| Raveform | Not examined beyond its paper | read |
| Beatport API | Partner-gated | read |
| Spotify recommendations / audio features | Unavailable to personal apps | read |

Example of why multiple sources are needed. Seed: Sister Sledge – Lost In Music.
YouTube Music radio gave Bee Gees and Earth, Wind & Fire; cosine.club gave Linda Clifford,
THP Orchestra and Marshall Jefferson. The first is safe, the second is digging.

### Getting files

| Finding | Status |
|---|---|
| `spotdl` 4.6.0 resolves a text query to the right YouTube Music track | tested, 1 query, no download |
| Best YouTube audio is ~165 kbps Opus or ~130 kbps AAC, below the library's 320 kbps | tested |
| `yt-dlp` now needs a JS runtime (Deno) to see all formats | tested |
| Spotify dev-mode apps need a Premium owner and are limited to 5 users; spotdl's shared credentials hit 24 h rate-limit bans. Use the owner's own app | read |
| Sockseek / `sldl` does Spotify playlist → Soulseek with format preference | read |
| `sldl` filters by format and minimum bitrate and can skip files with unknown properties | read |
| YouTube Music Premium offers 256 kbps (AAC itag 141, Opus itag 774) to downloaders given Premium cookies. Whether this still works with current yt-dlp is unconfirmed | read |
### Recommendation quality

| Finding | Status |
|---|---|
| Leave-one-out over the owner's four Serato crates with 6+ tracks (Party Peak, Throwback, Ramp Up, Late Night; 33 tracks), ranking ~2,170 analysed library tracks. Random top 20 is 0.9% | tested |
| Sound alone: median rank 638, 0% in the top 20, 3% in the top 50. Tempo and key don't change it | tested |
| Why: the library is dense with mainstream pop and dance (5.6% of track pairs above 0.9 cosine), so a crate's tracks sit among hundreds of similar-sounding ones. Sound places a crate's genre; it can't pick the anthems within it | tested |
| Co-listening (Spotify radio, YouTube Music radio and Last.fm similar for the crate's other tracks, matched to owned files) plus sound: median rank 176, 15% in the top 20, 33% in the top 50. Each seed returns up to 30 owned tracks, few for niche ones (Harlem Shake, Inna, Russian-language) | tested |
| Popularity (Deezer rank, Last.fm listeners) alone: median 403, 9% in the top 20. It adds nothing on top of co-listening. Release year doesn't help | tested |
| The crates overlap: Party Peak shares 5 tracks with Throwback and 4 with Ramp Up. What separates them is the owner's judgment, which no tested signal captures. Keep/reject feedback is the remaining candidate | tested |
| The engine's library ranking now blends sound with how often the sources name an owned track (`library_fit`, share and decay tuned here): median rank 200, 18% in the top 20, 33% in the top 50. On Party Peak its top picks are Call On Me, Satisfaction, Break My Heart, Digital Love, Lady | tested |
