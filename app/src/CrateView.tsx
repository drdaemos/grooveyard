import { useCallback, useEffect, useState } from "react";
import { toast } from "sonner";
import { openUrl } from "@tauri-apps/plugin-opener";
import { Add01Icon, ArrowDown01Icon, ArrowLeftRightIcon, ArrowRight01Icon, Cancel01Icon, Download01Icon, RefreshIcon, Search01Icon, SparklesIcon, StopIcon, Tick02Icon } from "@hugeicons/core-free-icons";
import { api, isDownloading, SOURCE_LABEL, spotifyLink, waitForJob, type Crate, type Job, type Link, type Rec, type SourceKind, type Track, type Written } from "./api";
import { askTwoWay } from "./askTwoWay";
import { SourcePicker, type Picked } from "./SourcePicker";
import { TrackRow } from "./TrackList";
import { CRATE_CHANGED } from "./Sidebar";
import { ErrorText, Icon, JobProgress, Tip, TipButton, useConfirm } from "@/components/common";
import { Button } from "@/components/ui/button";
import { Empty, EmptyDescription } from "@/components/ui/empty";
import { InputGroup, InputGroupAddon, InputGroupInput } from "@/components/ui/input-group";
import { Input } from "@/components/ui/input";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { cn } from "@/lib/utils";

type Scope = "outside" | "library";
type Tab = Scope | "crate";

const PAGE = 150;

function useRecs(crateId: number, seed: number, scope: Scope) {
  const [recs, setRecs] = useState<Rec[]>([]);
  const [limit, setLimit] = useState(PAGE);
  const [hasMore, setHasMore] = useState(false);
  const load = useCallback(async () => {
    // One extra row tells whether there is more to load.
    const rows = await api<Rec[]>(`/crates/${crateId}/recommendations?scope=${scope}&seed=${seed}&limit=${limit + 1}`);
    setRecs(rows.slice(0, limit));
    setHasMore(rows.length > limit);
  }, [crateId, seed, scope, limit]);
  useEffect(() => {
    void load();
  }, [load]);
  return { recs, setRecs, load, hasMore, loadMore: () => setLimit((n) => n + PAGE) };
}

type Recs = ReturnType<typeof useRecs>;
type OnDecide = (r: Rec, decision: "keep" | "reject", list: Recs) => Promise<void>;

function LoadMore({ list }: { list: Recs }) {
  if (!list.hasMore) return null;
  return (
    <div className="flex justify-center py-3">
      <Button variant="outline" onClick={list.loadMore}>
        Load more
      </Button>
    </div>
  );
}

function Count({ n, more }: { n: number; more?: boolean }) {
  return (
    <span className="text-muted-foreground tabular-nums">
      {n}
      {more && "+"}
    </span>
  );
}

/** Keep, reject and explore buttons for a recommendation. A track already in the crate can only be explored. */
function Decide({ added, onKeep, onReject, onExplore }: { added: boolean; onKeep: () => void; onReject: () => void; onExplore: () => void }) {
  const hidden = added && "invisible";
  return (
    <>
      <TipButton tip="Keep in this crate" variant="ghost" size="icon" className={cn("text-success hover:text-success", hidden)} onClick={onKeep}>
        <Icon icon={Tick02Icon} />
      </TipButton>
      <TipButton tip="Not for this crate" variant="ghost" size="icon" className={cn("text-destructive hover:text-destructive", hidden)} onClick={onReject}>
        <Icon icon={Cancel01Icon} />
      </TipButton>
      <TipButton tip="Explore from here" variant="ghost" size="icon" onClick={onExplore}>
        <Icon icon={ArrowRight01Icon} />
      </TipButton>
    </>
  );
}

/** What a finished recommend run has to say about sources that did not answer. */
function failedSources(j: Job): string | null {
  const failed = (j.result as { failed_sources?: string[] } | null)?.failed_sources ?? [];
  return failed.length ? `No answer from ${failed.join(", ")}; suggestions come from the other sources.` : null;
}

/** What a sync wrote to the playlists that sync both ways, one line each. */
function writtenLines(j: Job): string[] {
  const written = (j.result as { written?: Written } | null)?.written ?? {};
  return Object.entries(written).flatMap(([name, w]) => {
    const parts = [
      w.added && `${w.added} added`,
      w.removed && `${w.removed} removed`,
      w.left_out && `${w.left_out} left out (${name.startsWith("Serato") ? "no file yet" : "not found there"})`,
    ].filter(Boolean);
    return parts.length ? [`${name}: ${parts.join(", ")}`] : [];
  });
}

function Explore({
  crateId,
  trail,
  setTrail,
  inCrate,
  onDecide,
}: {
  crateId: number;
  trail: Track[];
  setTrail: (t: Track[]) => void;
  inCrate: Set<number>;
  onDecide: OnDecide;
}) {
  const seed = trail[trail.length - 1];
  const [scope, setScope] = useState<Scope>("outside");
  const [job, setJob] = useState<Job | null>(null);
  const [error, setError] = useState<string | null>(null);
  const list = useRecs(crateId, seed.id, scope);
  const { recs, load } = list;

  const run = useCallback(async () => {
    setError(null);
    try {
      const j = await api<Job>(`/crates/${crateId}/recommend`, { method: "POST", json: { seed_track_id: seed.id } });
      setError(failedSources(await waitForJob(j, setJob)));
      await load();
    } catch (e) {
      setError(String(e));
    }
  }, [crateId, seed.id, load]);

  useEffect(() => {
    let cancelled = false;
    api<Rec[]>(`/crates/${crateId}/recommendations?scope=outside&seed=${seed.id}&limit=1`).then((r) => {
      if (!cancelled && r.length === 0) void run();
    });
    return () => {
      cancelled = true;
    };
  }, [crateId, seed.id, run]);

  return (
    <aside className="flex w-[min(440px,42%)] shrink-0 flex-col gap-2 border-l pl-4">
      <div className="flex items-center justify-between gap-2">
        <div className="flex min-w-0 flex-wrap items-center gap-0.5 text-xs">
          {trail.map((t, i) => (
            <span key={t.id} className="flex min-w-0 items-center">
              {i > 0 && <span className="px-0.5 text-muted-foreground">›</span>}
              <Tip tip={`${t.artist} – ${t.title}`}>
                <button
                  className={cn("max-w-36 truncate rounded-sm px-1 py-0.5 hover:bg-muted", i < trail.length - 1 && "text-muted-foreground")}
                  onClick={() => setTrail(trail.slice(0, i + 1))}
                >
                  {t.title}
                </button>
              </Tip>
            </span>
          ))}
        </div>
        <TipButton tip="Close" variant="ghost" size="icon" onClick={() => setTrail([])}>
          <Icon icon={Cancel01Icon} />
        </TipButton>
      </div>
      <TrackRow t={seed} compact />
      <div className="flex items-center gap-2">
        <Tabs value={scope} onValueChange={(v) => setScope(v as Scope)}>
          <TabsList>
            <TabsTrigger value="outside">Outside</TabsTrigger>
            <TabsTrigger value="library">Your library</TabsTrigger>
          </TabsList>
        </Tabs>
        <TipButton tip="Ask the sources again" variant="ghost" size="icon" onClick={run} disabled={job?.status === "running"}>
          <Icon icon={RefreshIcon} />
        </TipButton>
      </div>
      <JobProgress job={job} />
      <ErrorText>{error}</ErrorText>
      <ScrollArea className="min-h-0 flex-1">
        <div className="pb-4">
          {recs.map((r) => (
            <TrackRow
              key={r.id}
              t={r}
              compact
              added={inCrate.has(r.id)}
              actions={
                <Decide
                  added={inCrate.has(r.id)}
                  onKeep={() => onDecide(r, "keep", list)}
                  onReject={() => onDecide(r, "reject", list)}
                  onExplore={() => setTrail([...trail, r])}
                />
              }
            />
          ))}
          <LoadMore list={list} />
          {job?.status !== "running" && recs.length === 0 && <div className="p-4 text-xs text-muted-foreground">Nothing yet.</div>}
        </div>
      </ScrollArea>
    </aside>
  );
}

/** Download a track, look for a better copy of a low-quality one, or stop a running download. */
function DownloadButton({ t, onChanged }: { t: Track; onChanged: () => Promise<unknown> }) {
  const running = isDownloading(t);
  const better = t.owned && t.quality === "low";
  const call = async () => {
    try {
      await api(`/tracks/${t.id}/download`, { method: running ? "DELETE" : "POST" });
      await onChanged();
    } catch (e) {
      toast.error(String(e));
    }
  };
  return (
    <TipButton
      tip={running ? "Stop the download" : better ? "Look for a better copy" : "Download"}
      variant="ghost"
      size="icon"
      className={cn(!running && t.owned && !better && "invisible")}
      onClick={call}
    >
      <Icon icon={running ? StopIcon : Download01Icon} />
    </TipButton>
  );
}

function AddFromLibrary({ crateId, onAdded }: { crateId: number; onAdded: () => void }) {
  const [q, setQ] = useState("");
  const [hits, setHits] = useState<Track[]>([]);
  useEffect(() => {
    if (q.trim().length < 2) {
      setHits([]);
      return;
    }
    const t = setTimeout(() => api<Track[]>(`/library/search?q=${encodeURIComponent(q)}&limit=20`).then(setHits), 250);
    return () => clearTimeout(t);
  }, [q]);
  const add = async (t: Track) => {
    await api(`/crates/${crateId}/tracks`, { method: "POST", json: { track_id: t.id } });
    setHits((h) => h.filter((x) => x.id !== t.id));
    onAdded();
  };
  return (
    <div className="mb-2 flex flex-col gap-0.5 border-b pb-2">
      <InputGroup>
        <InputGroupAddon>
          <Icon icon={Search01Icon} />
        </InputGroupAddon>
        <InputGroupInput placeholder="Add from your library: type an artist or title" value={q} onChange={(e) => setQ(e.target.value)} />
      </InputGroup>
      {hits.map((t) => (
        <TrackRow
          key={t.id}
          t={t}
          actions={
            <TipButton tip="Add to this crate" variant="ghost" size="icon" className="text-success hover:text-success" onClick={() => add(t)}>
              <Icon icon={Add01Icon} />
            </TipButton>
          }
        />
      ))}
    </div>
  );
}

export function CrateView({ crateId, loggedIn, onChanged }: { crateId: number; loggedIn: boolean; onChanged: () => void }) {
  const [crate, setCrate] = useState<Crate | null>(null);
  const [links, setLinks] = useState<Link[]>([]);
  const [picking, setPicking] = useState(false);
  const [creating, setCreating] = useState(false);
  const [tracks, setTracks] = useState<Track[]>([]);
  const [tab, setTab] = useState<Tab>("outside");
  const [job, setJob] = useState<Job | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [trail, setTrail] = useState<Track[]>([]);
  const [editing, setEditing] = useState(false);
  const outside = useRecs(crateId, 0, "outside");
  const library = useRecs(crateId, 0, "library");
  const { confirm, dialog } = useConfirm();

  const loadCrate = useCallback(async () => {
    const d = await api<{ crate: Crate; links: Link[]; tracks: Track[] }>(`/crates/${crateId}`);
    setCrate(d.crate);
    setLinks(d.links);
    setTracks(d.tracks);
    return d.links;
  }, [crateId]);

  useEffect(() => {
    setTrail([]);
    setError(null);
    setJob(null);
    void loadCrate();
    // Pick up a sync or recommend job that is already running for this crate.
    api<Job[]>("/jobs").then((jobs) => {
      const j = jobs.find((x) => x.status === "running" && (x.key === `sync:${crateId}` || x.key === `recommend:${crateId}:0`));
      if (j) void track(j);
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [crateId]);

  useEffect(() => {
    const onChange = (e: Event) => (e as CustomEvent<number>).detail === crateId && void loadCrate();
    window.addEventListener(CRATE_CHANGED, onChange);
    return () => window.removeEventListener(CRATE_CHANGED, onChange);
  }, [crateId, loadCrate]);

  // Follow downloads until the last one ends.
  const downloading = tracks.filter(isDownloading).length;
  useEffect(() => {
    if (!downloading) return;
    const t = setInterval(() => void loadCrate().catch(() => {}), 1500);
    return () => {
      clearInterval(t);
      onChanged(); // a download ended or was added; the sidebar counts files
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [downloading, loadCrate]);

  const downloadMissing = async () => {
    setError(null);
    try {
      await api(`/crates/${crateId}/download`, { method: downloading ? "DELETE" : "POST" });
      if (!downloading) setTab("crate");
      await loadCrate();
    } catch (e) {
      setError(String(e));
    }
  };

  const track = async (j: Job) => {
    setError(null);
    try {
      const done = await waitForJob(j, setJob);
      setError(failedSources(done));
      const lines = writtenLines(done);
      if (lines.length) toast.success("Synced", { description: lines.join("\n"), descriptionClassName: "whitespace-pre-line", duration: 10000 });
    } catch (e) {
      setError(String(e));
    }
    const [fresh] = await Promise.all([loadCrate(), outside.load(), library.load()]);
    const problems = j.kind === "crate-sync" ? fresh.filter((l) => l.error) : [];
    if (problems.length)
      toast.warning("Some playlists need attention", {
        description: problems.map((l) => `${SOURCE_LABEL[l.kind]} “${l.name}”: ${l.error}`).join("\n"),
        descriptionClassName: "whitespace-pre-line",
        duration: 20000,
      });
    onChanged();
  };

  const start = async (path: string) => {
    try {
      await track(await api<Job>(path, { method: "POST", json: {} }));
    } catch (e) {
      setError(String(e));
    }
  };

  const undoReject = async (r: Rec, list: Recs) => {
    try {
      await api(`/crates/${crateId}/decisions`, { method: "POST", json: { track_id: r.id, decision: "undo" } });
      await list.load();
    } catch (e) {
      toast.error(String(e));
    }
  };

  const decide: OnDecide = async (r, decision, list) => {
    // A kept track stays in the list, marked as added; a rejected one leaves it.
    if (decision === "keep") setTracks((ts) => (ts.some((t) => t.id === r.id) ? ts : [...ts, r]));
    else list.setRecs((rs) => rs.filter((x) => x.id !== r.id));
    try {
      const res = await api<{ push_error?: string }>(`/crates/${crateId}/decisions`, { method: "POST", json: { track_id: r.id, decision } });
      if (res.push_error) setError(`Kept, but not added to Spotify yet: ${res.push_error}`);
      if (decision === "reject")
        toast(`Rejected “${r.title}”`, { duration: 10000, action: { label: "Undo", onClick: () => void undoReject(r, list) } });
    } catch (e) {
      setError(String(e));
      await list.load().catch(() => {});
    }
    if (decision === "keep") {
      await loadCrate();
      onChanged();
    }
  };

  const remove = async (t: Track) => {
    try {
      const r = await api<{ note?: string }>(`/crates/${crateId}/tracks/${t.id}`, { method: "DELETE" });
      if (r.note) setError(r.note);
      await loadCrate();
      onChanged();
    } catch (e) {
      setError(String(e));
    }
  };

  const rename = async (name: string) => {
    setEditing(false);
    if (name && name !== crate?.name) {
      await api(`/crates/${crateId}`, { method: "PATCH", json: { name } });
      await loadCrate();
      onChanged();
    }
  };

  const addLink = async (p: Picked) => {
    setPicking(false);
    try {
      const r = await api<{ job: Job }>(`/crates/${crateId}/links`, { method: "POST", json: p });
      await loadCrate();
      await track(r.job);
    } catch (e) {
      setError(String(e));
    }
  };

  const sync = async () => {
    try {
      if (await askTwoWay(confirm, crateId)) await start(`/crates/${crateId}/sync`);
    } catch (e) {
      setError(String(e));
    }
  };

  const setTwoWay = async (l: Link) => {
    const on = !l.two_way;
    if (
      on &&
      !(await confirm({
        title: `Sync “${l.name}” both ways?`,
        body: `Each sync will add this crate's tracks to the ${SOURCE_LABEL[l.kind]} ${l.kind === "serato" ? "crate" : "playlist"}, and a removal on one side will also remove the track on the other. Tracks you removed from this crate earlier are removed there now.${l.kind === "serato" ? " Serato has to be closed." : ""}`,
        action: "Sync both ways",
        safe: true,
      }))
    )
      return;
    try {
      const r = await api<{ job: Job | null }>(`/crates/${crateId}/links/${l.id}`, { method: "PATCH", json: { two_way: on } });
      await loadCrate();
      if (r.job) await track(r.job);
    } catch (e) {
      setError(String(e));
    }
  };

  const createIn = async (kind: SourceKind) => {
    setCreating(true);
    setError(null);
    try {
      const r = await api<{ job: Job }>(`/crates/${crateId}/playlists`, { method: "POST", json: { kind } });
      await loadCrate();
      await track(r.job);
    } catch (e) {
      setError(String(e));
    } finally {
      setCreating(false);
    }
  };

  const unlink = async (l: Link) => {
    const ok = await confirm({
      title: `Unlink “${l.name}”?`,
      body: l.two_way
        ? "Its tracks stay in this crate. The playlist itself is untouched."
        : "Tracks that came only from it leave the crate. The playlist itself is untouched.",
      action: "Unlink",
    });
    if (!ok) return;
    await api(`/crates/${crateId}/links/${l.id}`, { method: "DELETE" });
    await loadCrate();
    onChanged();
  };

  const del = async () => {
    const ok = await confirm({
      title: `Delete the crate “${crate?.name}”?`,
      body: "Tracks, files and linked playlists stay as they are.",
      action: "Delete crate",
    });
    if (!ok) return;
    await api(`/crates/${crateId}`, { method: "DELETE" });
    onChanged();
  };

  if (!crate) return <main className="min-h-0" />;
  const busy = job?.status === "running";
  const list = tab === "outside" ? outside : library;
  const missing = tracks.filter((t) => !t.owned).length;
  const inCrate = new Set(tracks.map((t) => t.id));

  return (
    <main className="flex min-h-0 min-w-0 flex-col gap-3 px-5 pt-4">
      <header className="flex items-start justify-between gap-4">
        <div className="min-w-0">
          {editing ? (
            <Input
              className="h-9 w-96 text-lg font-semibold"
              autoFocus
              defaultValue={crate.name}
              onBlur={(e) => rename(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && rename(e.currentTarget.value)}
            />
          ) : (
            <Tip tip="Double-click to rename">
              <h1 className="truncate text-xl font-semibold tracking-tight" onDoubleClick={() => setEditing(true)}>
                {crate.name}
              </h1>
            </Tip>
          )}
          <div className="mt-1 flex items-center gap-1 text-xs text-muted-foreground">
            {tracks.length} tracks · {tracks.filter((t) => t.owned).length} in library ·
            <Button variant="link" size="xs" className="px-0 text-muted-foreground hover:text-destructive" onClick={del}>
              delete crate
            </Button>
          </div>
          <div className="mt-2 flex flex-wrap items-center gap-1.5">
            {links.map((l) => (
              <Tip key={l.id} tip={l.error ?? `${l.tracks} tracks`}>
                <span className={cn("inline-flex h-6 items-center gap-1.5 rounded-full border bg-card pr-0.5 pl-2.5 text-xs", l.error && "border-destructive")}>
                  <span className="font-medium text-muted-foreground">{SOURCE_LABEL[l.kind]}</span>
                  {l.kind === "spotify" ? (
                    <button className="hover:text-primary hover:underline" onClick={() => openUrl(spotifyLink(l.ref)!)}>
                      {l.name}
                    </button>
                  ) : (
                    <span>{l.name}</span>
                  )}
                  {l.kind !== "rekordbox" && (
                    <TipButton
                      tip={l.two_way ? "Syncs both ways. Click to only read from it" : "Only read from. Click to sync both ways"}
                      variant="ghost"
                      size="xs"
                      className={cn("rounded-full px-1.5 font-normal", l.two_way ? "text-success hover:text-success" : "text-muted-foreground")}
                      onClick={() => setTwoWay(l)}
                      disabled={busy}
                    >
                      <Icon icon={l.two_way ? ArrowLeftRightIcon : ArrowDown01Icon} />
                      {l.two_way ? "both ways" : "read only"}
                    </TipButton>
                  )}
                  <Button variant="ghost" size="icon-xs" className="rounded-full" onClick={() => unlink(l)} aria-label="Unlink">
                    <Icon icon={Cancel01Icon} />
                  </Button>
                </span>
              </Tip>
            ))}
            <Button variant="ghost" size="sm" className="text-primary" onClick={() => setPicking(true)}>
              <Icon icon={Add01Icon} /> Link a playlist
            </Button>
            {(["spotify", "serato"] as const)
              .filter((k) => !links.some((l) => l.kind === k) && (k !== "spotify" || loggedIn))
              .map((k) => (
                <Tip key={k} tip={`Make a ${SOURCE_LABEL[k]} ${k === "serato" ? "crate" : "playlist"} from this crate and keep both in sync`}>
                  <Button variant="ghost" size="sm" className="text-primary" onClick={() => createIn(k)} disabled={busy || creating}>
                    <Icon icon={Add01Icon} /> Create in {SOURCE_LABEL[k]}
                  </Button>
                </Tip>
              ))}
          </div>
        </div>
        <div className="flex shrink-0 gap-2">
          {links.length > 0 && (
            <Tip tip="Bring this crate and its linked playlists to the same tracks. Close Serato first">
              <Button variant="outline" size="lg" onClick={sync} disabled={busy}>
                <Icon icon={RefreshIcon} /> Sync
              </Button>
            </Tip>
          )}
          {(missing > 0 || downloading > 0) && (
            <Tip tip={downloading ? "Stop the downloads of this crate" : "Fetch the tracks that have no file, from Soulseek first, then YouTube"}>
              <Button variant="outline" size="lg" onClick={downloadMissing}>
                <Icon icon={downloading ? StopIcon : Download01Icon} /> {downloading ? `Stop ${downloading} downloads` : `Download ${missing} missing`}
              </Button>
            </Tip>
          )}
          <Button size="lg" onClick={() => start(`/crates/${crateId}/recommend`)} disabled={busy || tracks.length === 0}>
            <Icon icon={SparklesIcon} /> Find tracks that fit
          </Button>
        </div>
      </header>
      <JobProgress job={job} />
      <ErrorText>{error}</ErrorText>
      <div className="flex min-h-0 flex-1 gap-4">
        <section className="flex min-h-0 min-w-0 flex-1 flex-col gap-2">
          <Tabs value={tab} onValueChange={(v) => setTab(v as Tab)}>
            <TabsList>
              <TabsTrigger value="outside">
                From outside <Count n={outside.recs.length} more={outside.hasMore} />
              </TabsTrigger>
              <TabsTrigger value="library">
                From your library <Count n={library.recs.length} more={library.hasMore} />
              </TabsTrigger>
              <TabsTrigger value="crate">
                In this crate <Count n={tracks.length} />
              </TabsTrigger>
            </TabsList>
          </Tabs>
          <ScrollArea className="min-h-0 flex-1">
            <div className="@container pb-4">
              {tab === "crate" && (
                <AddFromLibrary
                  crateId={crateId}
                  onAdded={() => {
                    void loadCrate();
                    onChanged();
                  }}
                />
              )}
              {tab === "crate"
                ? tracks.map((t) => (
                    <TrackRow
                      key={t.id}
                      t={t}
                      actions={
                        <>
                          <DownloadButton t={t} onChanged={loadCrate} />
                          <TipButton tip="Explore from here" variant="ghost" size="icon" onClick={() => setTrail([t])}>
                            <Icon icon={ArrowRight01Icon} />
                          </TipButton>
                          <TipButton tip="Remove from crate" variant="ghost" size="icon" onClick={() => remove(t)}>
                            <Icon icon={Cancel01Icon} />
                          </TipButton>
                        </>
                      }
                    />
                  ))
                : list.recs.map((r) => (
                    <TrackRow
                      key={r.id}
                      t={r}
                      added={inCrate.has(r.id)}
                      actions={
                        <Decide
                          added={inCrate.has(r.id)}
                          onKeep={() => decide(r, "keep", list)}
                          onReject={() => decide(r, "reject", list)}
                          onExplore={() => setTrail([r])}
                        />
                      }
                    />
                  ))}
              {tab !== "crate" && <LoadMore list={list} />}
              {tab !== "crate" && list.recs.length === 0 && !busy && (
                <Empty className="py-16">
                  <EmptyDescription>
                    {tracks.length === 0
                      ? "This crate is empty. Link a playlist above, or add tracks from your library under “In this crate”."
                      : "Press “Find tracks that fit” to get recommendations."}
                  </EmptyDescription>
                </Empty>
              )}
            </div>
          </ScrollArea>
        </section>
        {trail.length > 0 && (
          <Explore
            crateId={crateId}
            trail={trail}
            setTrail={setTrail}
            inCrate={inCrate}
            onDecide={decide}
          />
        )}
      </div>
      {picking && (
        <SourcePicker
          title="Link a playlist to this crate"
          loggedIn={loggedIn}
          onLoggedIn={onChanged}
          onPick={addLink}
          onClose={() => setPicking(false)}
          exclude={links.map((l) => l.ref)}
        />
      )}
      {dialog}
    </main>
  );
}
