import { useCallback, useEffect, useState } from "react";
import { api, waitForEngine, type Crate, type Status } from "./api";
import { CrateView } from "./CrateView";
import { PlayerProvider } from "./Player";
import { Settings } from "./Settings";
import { Sidebar } from "./Sidebar";
import { Toaster } from "@/components/ui/sonner";
import { TooltipProvider } from "@/components/ui/tooltip";

function Splash({ children, error }: { children: string; error?: boolean }) {
  return <div className={`grid h-screen place-items-center p-8 text-sm ${error ? "selectable text-destructive" : "text-muted-foreground"}`}>{children}</div>;
}

export default function App() {
  const [ready, setReady] = useState(false);
  const [fatal, setFatal] = useState<string | null>(null);
  const [crates, setCrates] = useState<Crate[]>([]);
  const [selected, setSelected] = useState<number | null>(null);
  const [status, setStatus] = useState<Status | null>(null);
  const [settings, setSettings] = useState(false);

  const refresh = useCallback(async () => {
    const [c, s] = await Promise.all([api<Crate[]>("/crates"), api<Status>("/status")]);
    setCrates(c);
    setStatus(s);
    setSelected((cur) => (cur && c.some((x) => x.id === cur) ? cur : c[0]?.id ?? null));
  }, []);

  useEffect(() => {
    waitForEngine()
      .then(() => setReady(true))
      .then(refresh)
      .catch((e) => setFatal(String(e)));
  }, [refresh]);

  // Keep library and job status fresh while background work runs.
  useEffect(() => {
    if (!ready) return;
    const t = setInterval(() => api<Status>("/status").then(setStatus).catch(() => {}), 3000);
    return () => clearInterval(t);
  }, [ready]);

  if (fatal) return <Splash error>{fatal}</Splash>;
  if (!ready) return <Splash>Starting the engine…</Splash>;

  return (
    <TooltipProvider delay={400}>
      <PlayerProvider>
        <div className="grid min-h-0 flex-1 grid-cols-[248px_1fr]">
          <Sidebar crates={crates} selected={selected} onSelect={setSelected} status={status} onChanged={refresh} onSettings={() => setSettings(true)} />
          {selected ? (
            <CrateView key={selected} crateId={selected} loggedIn={!!status?.secrets.SPOTIFY_COOKIE} onChanged={refresh} />
          ) : (
            <main className="max-w-xl space-y-3 px-6 py-5 text-sm leading-relaxed">
              <h1 className="text-xl font-semibold tracking-tight">Welcome</h1>
              <p>A crate gathers playlists from Spotify, rekordbox and Serato in one place. Grooveyard then finds tracks that fit it, from your library and from outside it.</p>
              <ol className="list-decimal space-y-1 pl-5 text-muted-foreground">
                <li>Click “New crate”, then “From a playlist…”, and pick a Spotify playlist, rekordbox playlist or Serato crate.</li>
                <li>Link more playlists to the same crate with “Link a playlist”. “Sync” pulls them all in again.</li>
                <li>Press “Find tracks that fit”, listen, keep or reject, and explore from any track.</li>
              </ol>
            </main>
          )}
        </div>
      </PlayerProvider>
      {settings && status && <Settings status={status} onClose={() => setSettings(false)} onChanged={refresh} />}
      <Toaster position="bottom-right" offset={{ bottom: 76 }} />
    </TooltipProvider>
  );
}
