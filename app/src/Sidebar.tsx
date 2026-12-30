import { useState, type DragEvent } from "react";
import { Add01Icon, RefreshIcon, Settings01Icon } from "@hugeicons/core-free-icons";
import { toast } from "sonner";
import { api, SOURCE_LABEL, waitForJob, type Crate, type Job, type SourceKind, type Status } from "./api";
import { askTwoWay } from "./askTwoWay";
import { SourcePicker, type Picked } from "./SourcePicker";
import { TRACK_MIME } from "./TrackList";
import { ErrorText, Icon, JobProgress, Tip, useConfirm } from "@/components/common";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { ScrollArea } from "@/components/ui/scroll-area";
import { cn } from "@/lib/utils";

/** Tells an open crate that tracks were added to it from elsewhere. */
export const CRATE_CHANGED = "grooveyard:crate-changed";

function SectionTitle({ children }: { children: string }) {
  return <div className="px-2 pt-2 pb-1 text-[0.625rem] font-medium tracking-wider text-muted-foreground uppercase">{children}</div>;
}

function NewCrate({ loggedIn, onChanged, onCreated }: { loggedIn: boolean; onChanged: () => void; onCreated: (id: number) => void }) {
  const [open, setOpen] = useState(false);
  const [picking, setPicking] = useState(false);
  const [name, setName] = useState("");
  const [error, setError] = useState<string | null>(null);

  const create = async (links: Picked[]) => {
    setError(null);
    try {
      const r = await api<{ crate: Crate; job: Job | null }>("/crates", { method: "POST", json: { name, links } });
      setOpen(false);
      setPicking(false);
      setName("");
      onCreated(r.crate.id);
    } catch (e) {
      setError(String(e));
    }
  };

  if (!open)
    return (
      <Button variant="ghost" className="mt-1 justify-start text-muted-foreground" onClick={() => setOpen(true)}>
        <Icon icon={Add01Icon} /> New crate
      </Button>
    );
  return (
    <div className="mt-1 flex flex-col gap-2 rounded-lg border bg-card p-2">
      <Input placeholder="Name" value={name} autoFocus onChange={(e) => setName(e.target.value)} onKeyDown={(e) => e.key === "Enter" && name && create([])} />
      <div className="flex flex-wrap gap-1">
        <Tip tip="Create the crate from a Spotify, rekordbox or Serato playlist">
          <Button size="sm" onClick={() => setPicking(true)}>
            From a playlist…
          </Button>
        </Tip>
        <Button size="sm" variant="outline" disabled={!name} onClick={() => create([])}>
          Empty
        </Button>
        <Button size="sm" variant="ghost" onClick={() => setOpen(false)}>
          Cancel
        </Button>
      </div>
      <ErrorText>{error}</ErrorText>
      {picking && (
        <SourcePicker
          title="Start the crate from a playlist"
          loggedIn={loggedIn}
          onLoggedIn={onChanged}
          onPick={(p) => create([p])}
          onClose={() => setPicking(false)}
        />
      )}
    </div>
  );
}

export function Sidebar({
  crates,
  selected,
  onSelect,
  status,
  onChanged,
  onSettings,
}: {
  crates: Crate[];
  selected: number | null;
  onSelect: (id: number) => void;
  status: Status | null;
  onChanged: () => void;
  onSettings: () => void;
}) {
  const [libJob, setLibJob] = useState<Job | null>(null);
  const { confirm, dialog } = useConfirm();
  const [allJob, setAllJob] = useState<Job | null>(null);
  const running = status?.jobs.find((j) => j.status === "running" && j.kind.startsWith("library"));
  const job = libJob?.status === "running" ? libJob : running ?? null;
  const lib = status?.library;
  const [over, setOver] = useState<number | null>(null);

  const accepts = (e: DragEvent) => e.dataTransfer.types.includes(TRACK_MIME);
  const drop = async (e: DragEvent, c: Crate) => {
    e.preventDefault();
    setOver(null);
    const t = JSON.parse(e.dataTransfer.getData(TRACK_MIME)) as { id: number; title: string };
    try {
      await api(`/crates/${c.id}/decisions`, { method: "POST", json: { track_id: t.id, decision: "keep" } });
      toast.success(`Added “${t.title}” to ${c.name}`);
      window.dispatchEvent(new CustomEvent(CRATE_CHANGED, { detail: c.id }));
      onChanged();
    } catch (err) {
      toast.error(String(err));
    }
  };

  const linked = crates.some((c) => c.sources);
  const syncJob = allJob?.status === "running" ? allJob : (status?.jobs.find((j) => j.status === "running" && j.kind === "sync-all") ?? null);
  const syncAll = async () => {
    try {
      if (!(await askTwoWay(confirm))) return;
      const j = await waitForJob(await api<Job>("/sync", { method: "POST" }), setAllJob);
      const { crates: n, problems } = j.result as { crates: number; problems: string[] };
      if (problems.length) toast.warning(`Synced ${n} crates, with problems`, { description: problems.join("\n"), descriptionClassName: "whitespace-pre-line", duration: 20000 });
      else toast.success(n === 1 ? "Synced 1 crate" : `Synced ${n} crates`);
    } catch (e) {
      toast.error(String(e));
    }
    if (selected !== null) window.dispatchEvent(new CustomEvent(CRATE_CHANGED, { detail: selected }));
    onChanged();
  };

  const runLibrary = async (path: string) => {
    const j = await api<Job>(path, { method: "POST" });
    await waitForJob(j, setLibJob).catch(() => {});
    onChanged();
  };

  return (
    <nav className="flex min-h-0 flex-col gap-1 border-r bg-sidebar p-2.5">
      {dialog}
      <div className="px-2 pt-1 pb-2 text-base font-semibold tracking-tight">Grooveyard</div>
      <SectionTitle>Crates</SectionTitle>
      <ScrollArea className="min-h-0 shrink">
        <div className="flex flex-col gap-0.5">
          {crates.map((c) => (
            <button
              key={c.id}
              className={cn(
                "flex h-8 items-center gap-2 rounded-md px-2 text-left text-sm outline-none hover:bg-sidebar-accent focus-visible:ring-2 focus-visible:ring-ring/50",
                c.id === selected && "bg-sidebar-accent font-medium",
                c.id === over && "bg-sidebar-accent outline-2 -outline-offset-2 outline-primary outline-dashed",
              )}
              onClick={() => onSelect(c.id)}
              onDragOver={(e) => {
                if (!accepts(e)) return;
                e.preventDefault();
                e.dataTransfer.dropEffect = "copy";
                setOver(c.id);
              }}
              onDragLeave={() => setOver((o) => (o === c.id ? null : o))}
              onDrop={(e) => accepts(e) && drop(e, c)}
            >
              <span className="flex-1 truncate">{c.name}</span>
              <span className="text-xs text-muted-foreground tabular-nums">{c.tracks ?? 0}</span>
              {c.sources && (
                <Tip tip={`Linked: ${c.sources.split(",").map((k) => SOURCE_LABEL[k as SourceKind] ?? k).join(", ")}`}>
                  <span className="size-1.5 rounded-full bg-success" />
                </Tip>
              )}
            </button>
          ))}
        </div>
      </ScrollArea>
      <NewCrate
        loggedIn={!!status?.secrets.SPOTIFY_COOKIE}
        onChanged={onChanged}
        onCreated={(id) => {
          onChanged();
          onSelect(id);
        }}
      />
      {syncJob ? (
        <JobProgress job={syncJob} className="px-2 py-1" barClassName="w-16" />
      ) : (
        linked && (
          <Tip tip="Bring every crate and its linked playlists to the same tracks. Close Serato first">
            <Button variant="ghost" className="justify-start text-muted-foreground" onClick={syncAll}>
              <Icon icon={RefreshIcon} /> Sync all crates
            </Button>
          </Tip>
        )
      )}
      <div className="flex-1" />
      <div className="flex flex-col gap-2 border-t pt-2">
        <SectionTitle>Library</SectionTitle>
        {lib && (
          <div className="px-2 text-xs text-muted-foreground">
            {lib.owned} tracks · {lib.analysed} analysed
            {lib.missing ? ` · ${lib.missing} files missing` : ""}
          </div>
        )}
        {job ? (
          <JobProgress job={job} className="px-2" barClassName="w-16" />
        ) : (
          <div className="flex gap-1 px-1">
            <Tip tip="Read rekordbox and the music folders">
              <Button size="sm" variant="outline" onClick={() => runLibrary("/library/import")}>
                Import
              </Button>
            </Tip>
            <Tip tip="Listen to tracks not analysed yet">
              <Button size="sm" variant="outline" onClick={() => runLibrary("/library/analyse")}>
                Analyse
              </Button>
            </Tip>
          </div>
        )}
        <Button variant="ghost" className="justify-start text-muted-foreground" onClick={onSettings}>
          <Icon icon={Settings01Icon} /> Settings
        </Button>
      </div>
    </nav>
  );
}
