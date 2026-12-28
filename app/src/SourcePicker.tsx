import { useEffect, useState } from "react";
import { api, SOURCE_LABEL, spotifyLogin, type SourceKind, type SourcePlaylist } from "./api";
import { RefreshIcon } from "@hugeicons/core-free-icons";
import { ErrorText, Icon, TipButton } from "@/components/common";
import { Button } from "@/components/ui/button";
import { Command, CommandEmpty, CommandInput, CommandItem, CommandList } from "@/components/ui/command";
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";

export type Picked = { kind: SourceKind; ref: string; name: string };

/** Pick a playlist from Spotify, rekordbox or Serato. */
export function SourcePicker({
  title,
  loggedIn,
  onLoggedIn,
  onPick,
  onClose,
  exclude = [],
}: {
  title: string;
  loggedIn: boolean;
  onLoggedIn: () => void;
  onPick: (p: Picked) => void;
  onClose: () => void;
  exclude?: string[];
}) {
  const [kind, setKind] = useState<SourceKind>(loggedIn ? "spotify" : "serato");
  const [lists, setLists] = useState<Partial<Record<SourceKind, SourcePlaylist[]>>>({});
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const [reloading, setReloading] = useState(false);

  useEffect(() => {
    if (lists[kind] || (kind === "spotify" && !loggedIn)) return;
    setError(null);
    api<SourcePlaylist[]>(`/sources/${kind}/playlists`)
      .then((l) => setLists((cur) => ({ ...cur, [kind]: l })))
      .catch((e) => setError(String(e)));
  }, [kind, loggedIn, lists]);

  // Spotify's list is cached by the engine; this fetches it again, e.g. after making a playlist.
  const reload = async () => {
    setReloading(true);
    setError(null);
    try {
      const l = await api<SourcePlaylist[]>(`/sources/${kind}/playlists?refresh=true`);
      setLists((cur) => ({ ...cur, [kind]: l }));
    } catch (e) {
      setError(String(e));
    } finally {
      setReloading(false);
    }
  };

  const login = async () => {
    setBusy(true);
    setError(null);
    try {
      await spotifyLogin();
      onLoggedIn();
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  };

  const items = (lists[kind] ?? []).filter((p) => !exclude.includes(p.ref));

  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="sm:max-w-xl">
        <DialogHeader>
          <DialogTitle>{title}</DialogTitle>
          <DialogDescription>Spotify playlists, rekordbox playlists and Serato crates.</DialogDescription>
        </DialogHeader>
        <div className="flex items-center gap-2">
          <Tabs value={kind} onValueChange={(v) => setKind(v as SourceKind)}>
            <TabsList>
              {(Object.keys(SOURCE_LABEL) as SourceKind[]).map((k) => (
                <TabsTrigger key={k} value={k}>
                  {SOURCE_LABEL[k]}
                </TabsTrigger>
              ))}
            </TabsList>
          </Tabs>
          {kind === "spotify" && loggedIn && (
            <TipButton tip="Reload playlists from Spotify" variant="ghost" size="icon" onClick={reload} disabled={reloading}>
              <Icon icon={RefreshIcon} className={reloading ? "animate-spin" : undefined} />
            </TipButton>
          )}
        </div>
        {kind === "spotify" && !loggedIn ? (
          <div className="flex flex-col items-start gap-3 py-2">
            <p className="text-muted-foreground">
              Log in to list your Spotify playlists. Spotify's own login page opens in a window; the app keeps only the session.
            </p>
            <Button onClick={login} disabled={busy}>
              {busy ? "Waiting for login…" : "Log in with Spotify"}
            </Button>
          </div>
        ) : (
          <Command key={kind} className="rounded-lg border" filter={(value, search) => (value.toLowerCase().includes(search.toLowerCase()) ? 1 : 0)}>
            <CommandInput placeholder="Filter" autoFocus />
            <CommandList className="max-h-[50vh]">
              {lists[kind] === undefined && !error ? (
                <div className="p-3 text-muted-foreground">Loading…</div>
              ) : (
                <CommandEmpty>Nothing to link here.</CommandEmpty>
              )}
              {items.map((p) => (
                <CommandItem key={p.ref} value={`${p.folder ?? ""} ${p.name} ${p.ref}`} onSelect={() => onPick({ kind, ref: p.ref, name: p.name })}>
                  <span className="truncate">
                    {p.folder && <span className="text-muted-foreground">{p.folder} › </span>}
                    {p.name}
                  </span>
                </CommandItem>
              ))}
            </CommandList>
          </Command>
        )}
        <ErrorText>{error}</ErrorText>
      </DialogContent>
    </Dialog>
  );
}
