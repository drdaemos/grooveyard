import type { DragEvent, ReactNode } from "react";
import { PauseIcon, PlayIcon } from "@hugeicons/core-free-icons";
import { isDownloading, type Rec, type Track } from "./api";
import { usePlayer } from "./Player";
import { Icon, Tip } from "@/components/common";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

export const TRACK_MIME = "application/x-grooveyard-track";

/** Start dragging a track; drop it on a crate in the sidebar to add it there. */
export function dragTrack(e: DragEvent, t: Track) {
  e.dataTransfer.setData(TRACK_MIME, JSON.stringify({ id: t.id, title: t.title, artist: t.artist }));
  e.dataTransfer.setData("text/plain", `${t.artist} - ${t.title}`);
  e.dataTransfer.effectAllowed = "copy";
}

const pct = (v: number | null | undefined) => (v == null ? "–" : `${Math.round(v * 100)}`);

function FitBar({ r }: { r: Rec }) {
  const tip = [
    `fit ${pct(r.score)}`,
    r.sound != null ? `sound ${pct(r.sound)}` : null,
    r.tempo_fit != null ? `tempo ${pct(r.tempo_fit)}` : null,
    r.key_fit != null ? `key ${pct(r.key_fit)}` : null,
    r.agreement != null ? `sources agree ${pct(r.agreement)}` : null,
    r.crate_fit != null && r.crate_fit !== r.score ? `fit to crate ${pct(r.crate_fit)}` : null,
  ]
    .filter(Boolean)
    .join(" · ");
  return (
    <Tip tip={tip}>
      <div className="flex items-center gap-2 text-xs text-muted-foreground tabular-nums">
        <div className="h-1 flex-1 overflow-hidden rounded-full bg-muted">
          <div className="h-full bg-linear-to-r from-chart-2 to-primary" style={{ width: `${Math.round(r.score * 100)}%` }} />
        </div>
        <span className="w-5 text-right">{pct(r.score)}</span>
      </div>
    </Tip>
  );
}

export function Cover({ src, className }: { src: string | null; className?: string }) {
  return src ? (
    <img className={cn("size-10 rounded-sm bg-muted object-cover", className)} src={src} alt="" draggable={false} />
  ) : (
    <div className={cn("size-10 rounded-sm bg-muted", className)} />
  );
}

/** What happens to a track's file: a running download, a failed one, or a file below 320 kbps. */
function FileState({ t }: { t: Track }) {
  const d = t.download;
  if (d && isDownloading(t))
    return (
      <Badge variant="outline" className="tabular-nums">
        {d.message ?? d.status}
        {d.progress > 0 && ` ${Math.round(d.progress * 100)}%`}
      </Badge>
    );
  if (d?.status === "failed")
    return (
      <Tip tip={d.error}>
        <Badge variant="outline" className="border-destructive/40 text-destructive">
          {t.owned ? "no better copy" : "not downloaded"}
        </Badge>
      </Tip>
    );
  if (t.owned && t.quality === "low")
    return (
      <Tip tip={`Below 320 kbps${d?.source ? `, from ${d.source}` : ""}`}>
        <Badge variant="outline" className="border-warning/40 text-warning tabular-nums">
          {t.bitrate} kbps
        </Badge>
      </Tip>
    );
  return null;
}

/** `added` marks a suggestion that is in the crate now; it stays draggable to other crates. */
export function TrackRow({ t, actions, compact, added }: { t: Track | Rec; actions?: ReactNode; compact?: boolean; added?: boolean }) {
  const { current, playing, toggle } = usePlayer();
  const isCurrent = current?.id === t.id;
  const rec = "score" in t ? (t as Rec) : null;
  return (
    <div
      className={cn(
        "group grid cursor-grab items-center gap-2.5 rounded-md px-1.5 py-1 hover:bg-card",
        compact ? "grid-cols-[28px_40px_minmax(0,1fr)_64px_auto]" : "grid-cols-[28px_40px_minmax(160px,1fr)_96px_auto] @3xl:grid-cols-[28px_40px_minmax(160px,1fr)_auto_96px_auto]",
        isCurrent && "bg-accent hover:bg-accent",
      )}
      draggable
      onDragStart={(e) => dragTrack(e, t)}
      title="Drag onto a crate to add it there"
    >
      <Button
        variant={isCurrent ? "default" : "secondary"}
        size="icon"
        className="rounded-full"
        disabled={!t.playable}
        onClick={() => toggle(t)}
        aria-label={t.playable ? "Preview" : "No preview"}
      >
        <Icon icon={isCurrent && playing ? PauseIcon : PlayIcon} />
      </Button>
      <Cover src={t.image_url} />
      <div className="min-w-0">
        <div className="truncate text-sm">{t.title}</div>
        <div className="flex min-w-0 items-center gap-1.5 text-xs text-muted-foreground">
          <span className="truncate">{t.artist}</span>
          {added && (
            <Badge variant="outline" className="h-4 shrink-0 border-success/40 px-1.5 text-success">
              added
            </Badge>
          )}
        </div>
      </div>
      {!compact && (
        <div className="hidden justify-end gap-1 @3xl:flex">
          {t.bpm || t.key ? (
            <Badge variant="outline" className="tabular-nums">
              {[t.bpm ? Math.round(t.bpm) : null, t.key].filter(Boolean).join(" · ")}
            </Badge>
          ) : null}
          <FileState t={t} />
          {t.owned ? (
            <Badge variant="outline" className="border-success/40 text-success">
              in library
            </Badge>
          ) : null}
          {t.origin === "kept" && t.pushed === 0 ? (
            <Tip tip="Will be added to the Spotify playlist once you log in">
              <Badge variant="outline" className="border-warning/40 text-warning">
                not on Spotify yet
              </Badge>
            </Tip>
          ) : null}
          {rec && rec.sources.length > 0 ? (
            <Tip tip={rec.sources.join(", ")}>
              <Badge variant="outline" className="border-source/40 text-source">
                {rec.sources.length === 1 ? rec.sources[0] : `${rec.sources.length} sources`}
              </Badge>
            </Tip>
          ) : null}
        </div>
      )}
      {rec ? <FitBar r={rec} /> : <div />}
      <div className="flex gap-0.5">{actions}</div>
    </div>
  );
}
