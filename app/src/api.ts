import { invoke } from "@tauri-apps/api/core";

export type Download = {
  status: "queued" | "running" | "done" | "failed";
  progress: number;
  message: string | null;
  source: string | null;
  error: string | null;
};

export type Track = {
  id: number;
  title: string;
  artist: string;
  album: string | null;
  genre?: string | null;
  year?: number | null;
  duration_ms: number | null;
  spotify_uri: string | null;
  youtube_id: string | null;
  image_url: string | null;
  owned: boolean;
  bpm: number | null;
  key: string | null;
  playable: boolean;
  analysed: boolean;
  origin?: string;
  pushed?: number;
  quality?: "lossless" | "ok" | "low" | "unknown" | null;
  bitrate?: number | null;
  download?: Download | null;
};

export const isDownloading = (t: Track) => t.download?.status === "queued" || t.download?.status === "running";

export type Rec = Track & {
  score: number;
  sound: number | null;
  tempo_fit: number | null;
  key_fit: number | null;
  agreement: number | null;
  crate_fit: number | null;
  sources: string[];
  created_at: number;
};

export type PhraseSegment = {
  start_s: number;
  end_s: number;
  label: "intro" | "verse" | "build" | "drop" | "breakdown" | "cooldown" | "chorus" | "bridge" | "instrumental" | "outro" | string;
  energy: number;
  bars?: number;
  phrases?: number[]; // times of the 8-bar marks inside the section
};

export type TrackPhrasing = {
  duration_s: number;
  peaks: number[];
  segments: PhraseSegment[];
  is_preview: boolean;
  source: string;
  refining: boolean; // the section model is still working on this track
};

export type Crate = {
  id: number;
  name: string;
  created_at: number;
  synced_at: number | null;
  tracks?: number;
  owned?: number;
  sources?: string | null;
};

export type SourceKind = "spotify" | "rekordbox" | "serato";

export type Link = {
  id: number;
  kind: SourceKind;
  ref: string;
  name: string;
  synced_at: number | null;
  error: string | null;
  tracks: number;
  two_way: number; // 1 = sync also writes the crate's changes to it
};

/** What a sync wrote to each playlist that syncs both ways, by the playlist's name. */
export type Written = Record<string, { added: number; removed: number; left_out: number }>;

export type SourcePlaylist = { ref: string; name: string; folder?: string };

export const SOURCE_LABEL: Record<SourceKind, string> = { spotify: "Spotify", rekordbox: "rekordbox", serato: "Serato" };

export type Job = {
  id: number;
  kind: string;
  key: string | null;
  status: "running" | "done" | "failed";
  progress: number;
  message: string;
  result: unknown;
  error: string | null;
};

export type Status = {
  library: { owned: number; analysed: number; missing: number; failed: number };
  settings: { music_folders: string[]; use_rekordbox: boolean; download_folder: string; soulseek_open_port: boolean };
  download_folder: string;
  secrets: Record<string, boolean>;
  sources: string[];
  jobs: Job[];
};

let engine: Promise<{ url: string; token: string }> | null = null;

function info() {
  // Outside Tauri (UI development in a browser) the engine is started by hand.
  const inTauri = "__TAURI_INTERNALS__" in window;
  engine ??= inTauri
    ? invoke<{ url: string; token: string }>("engine_info")
    : Promise.resolve({ url: import.meta.env.VITE_ENGINE_URL ?? "http://127.0.0.1:8765", token: import.meta.env.VITE_ENGINE_TOKEN ?? "" });
  return engine;
}

export async function waitForEngine(timeoutMs = 60000): Promise<void> {
  const { url } = await info();
  const start = Date.now();
  for (;;) {
    try {
      const r = await fetch(`${url}/health`);
      if (r.ok) return;
    } catch {
      /* not up yet */
    }
    if (Date.now() - start > timeoutMs) throw new Error("The engine did not start. See engine.log in %APPDATA%\\Grooveyard.");
    await new Promise((r) => setTimeout(r, 500));
  }
}

export async function api<T>(path: string, init: RequestInit & { json?: unknown } = {}): Promise<T> {
  const { url, token } = await info();
  const headers: Record<string, string> = { "x-grooveyard-token": token };
  let body = init.body;
  if (init.json !== undefined) {
    headers["content-type"] = "application/json";
    body = JSON.stringify(init.json);
  }
  const r = await fetch(url + path, { ...init, body, headers: { ...headers, ...(init.headers as object) } });
  if (!r.ok) {
    let detail = r.statusText;
    try {
      detail = (await r.json()).detail ?? detail;
    } catch {
      /* no body */
    }
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return r.json() as Promise<T>;
}

export async function audioUrl(trackId: number): Promise<string> {
  const { url, token } = await info();
  return `${url}/tracks/${trackId}/audio?token=${token}`;
}

export async function waitForJob(job: Job, onProgress?: (j: Job) => void): Promise<Job> {
  let j = job;
  while (j.status === "running") {
    onProgress?.(j);
    await new Promise((r) => setTimeout(r, 800));
    j = await api<Job>(`/jobs/${j.id}`);
  }
  onProgress?.(j);
  if (j.status === "failed") throw new Error(j.error ?? "job failed");
  return j;
}

export async function spotifyLogin(): Promise<void> {
  const cookie = await invoke<string>("spotify_login");
  await api(`/secrets/SPOTIFY_COOKIE`, { method: "PUT", json: { value: cookie } });
}

export async function youtubeLogin(): Promise<void> {
  const cookies = await invoke<string>("youtube_login");
  await api(`/secrets/YOUTUBE_COOKIES`, { method: "PUT", json: { value: cookies } });
}

export function spotifyLink(uri: string | null): string | null {
  if (!uri) return null;
  const [, kind, id] = uri.split(":");
  return `https://open.spotify.com/${kind}/${id}`;
}
