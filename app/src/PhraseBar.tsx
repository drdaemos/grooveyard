import { useEffect, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";
import type { PhraseSegment, TrackPhrasing } from "./api";
import { Badge } from "@/components/ui/badge";
import { cn } from "@/lib/utils";

type PhraseStyle = {
  short: string;
  full: string;
  color: string;
  text: string;
};

const PHRASE_STYLES: Record<string, PhraseStyle> = {
  intro: { short: "Intro", full: "Intro", color: "#38bdf8", text: "#bae6fd" },
  verse: { short: "Verse", full: "Verse", color: "#a78bfa", text: "#ddd6fe" },
  build: { short: "Build", full: "Build", color: "#f59e0b", text: "#fde68a" },
  drop: { short: "Drop", full: "Drop", color: "#f43f5e", text: "#fecdd3" },
  breakdown: { short: "Break", full: "Breakdown", color: "#2dd4bf", text: "#99f6e4" },
  chorus: { short: "Chorus", full: "Chorus", color: "#f43f5e", text: "#fecdd3" },
  bridge: { short: "Bridge", full: "Bridge", color: "#2dd4bf", text: "#99f6e4" },
  instrumental: { short: "Inst", full: "Instrumental", color: "#f59e0b", text: "#fde68a" },
  cooldown: { short: "Cool", full: "Cooldown", color: "#a3e635", text: "#d9f99d" },
  outro: { short: "Outro", full: "Outro", color: "#94a3b8", text: "#e2e8f0" },
};

export function phraseMeta(label: string): PhraseStyle {
  const key = label.toLowerCase();
  if (key in PHRASE_STYLES) return PHRASE_STYLES[key];
  const cap = label ? label[0].toUpperCase() + label.slice(1) : "Section";
  return { short: cap, full: cap, color: "#94a3b8", text: "#e2e8f0" };
}

export function formatPhraseTime(seconds: number): string {
  if (!isFinite(seconds) || seconds < 0) return "–";
  const whole = Math.floor(seconds);
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}`;
}

export function findSegmentAt(segments: PhraseSegment[], timeSec: number): PhraseSegment | null {
  if (segments.length === 0) return null;
  for (let i = 0; i < segments.length; i++) {
    const seg = segments[i];
    const isLast = i === segments.length - 1;
    if (timeSec >= seg.start_s && (isLast ? timeSec <= seg.end_s + 0.5 : timeSec < seg.end_s)) {
      return seg;
    }
  }
  return timeSec < segments[0].start_s ? segments[0] : segments[segments.length - 1];
}

export function PhraseBadge({ label, className }: { label: string; className?: string }) {
  const style = phraseMeta(label);
  return (
    <Badge
      variant="outline"
      className={cn("gap-1 px-1.5", className)}
      style={{ borderColor: `${style.color}66`, color: style.text, backgroundColor: `${style.color}1a` }}
    >
      <span className="size-1.5 shrink-0 rounded-full" style={{ backgroundColor: style.color }} />
      {style.short}
    </Badge>
  );
}

type PhraseBarProps = {
  phrasing: TrackPhrasing;
  time: number;
  duration: number;
  onSeek: (timeSec: number) => void;
};

export function PhraseBar({ phrasing, time, duration, onSeek }: PhraseBarProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(0);
  const [hoverFrac, setHoverFrac] = useState<number | null>(null);
  const [dragFrac, setDragFrac] = useState<number | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const update = () => setWidth(el.clientWidth);
    update();
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const effectiveDuration = duration > 0 && isFinite(duration) ? duration : phrasing.duration_s || 1;
  const phrasingDuration = phrasing.duration_s > 0 ? phrasing.duration_s : effectiveDuration;
  const segments = phrasing.segments;
  const hasSegments = segments.length > 0;
  const peaks = phrasing.peaks.length > 0 ? phrasing.peaks : [0.2];

  const progressFrac = dragFrac ?? Math.min(1, Math.max(0, time / effectiveDuration));
  const displayTime = progressFrac * effectiveDuration;
  const activeSegment = useMemo(
    () => findSegmentAt(segments, progressFrac * phrasingDuration),
    [segments, progressFrac, phrasingDuration],
  );
  const hoverTime = hoverFrac !== null ? hoverFrac * effectiveDuration : null;
  const hoverSegment = useMemo(
    () => (hoverFrac !== null ? findSegmentAt(segments, hoverFrac * phrasingDuration) : null),
    [segments, hoverFrac, phrasingDuration],
  );

  // Precompute per-bar colors once per track phrasing payload.
  const barColors = useMemo(() => {
    if (!hasSegments) return null;
    const n = peaks.length;
    return peaks.map((_, i) => {
      const t = ((i + 0.5) / n) * phrasingDuration;
      const seg = findSegmentAt(segments, t);
      return seg ? phraseMeta(seg.label).color : "var(--primary)";
    });
  }, [hasSegments, peaks, segments, phrasingDuration]);

  const fracFromClientX = (clientX: number): number => {
    const rect = containerRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0) return 0;
    return Math.min(1, Math.max(0, (clientX - rect.left) / rect.width));
  };

  const handlePointerDown = (e: PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    const f = fracFromClientX(e.clientX);
    setDragFrac(f);
    setHoverFrac(f);
    onSeek(f * effectiveDuration);
  };

  const handlePointerMove = (e: PointerEvent<HTMLDivElement>) => {
    const f = fracFromClientX(e.clientX);
    setHoverFrac(f);
    if (dragFrac !== null) {
      setDragFrac(f);
      onSeek(f * effectiveDuration);
    }
  };

  const handlePointerUp = (e: PointerEvent<HTMLDivElement>) => {
    if (dragFrac === null) return;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    setDragFrac(null);
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      onSeek(Math.max(0, time - 5));
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      onSeek(Math.min(effectiveDuration, time + 5));
    } else if (e.key === "Home") {
      e.preventDefault();
      onSeek(0);
    } else if (e.key === "End") {
      e.preventDefault();
      onSeek(effectiveDuration);
    }
  };

  const waveHeight = hasSegments ? 28 : 36;
  const hoverMeta = hoverSegment ? phraseMeta(hoverSegment.label) : null;
  // Clamp tooltip anchor inside container width so it never clips off the left or right edge.
  const tooltipLeftPx =
    hoverFrac !== null && width > 0 ? Math.min(Math.max(hoverFrac * width, 72), Math.max(72, width - 72)) : null;

  return (
    <div
      ref={containerRef}
      role="slider"
      tabIndex={0}
      aria-label="Position"
      aria-valuemin={0}
      aria-valuemax={Math.round(effectiveDuration)}
      aria-valuenow={Math.round(displayTime)}
      aria-valuetext={
        activeSegment
          ? `${phraseMeta(activeSegment.label).full}, ${formatPhraseTime(displayTime)}`
          : formatPhraseTime(displayTime)
      }
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      onPointerCancel={handlePointerUp}
      onPointerLeave={() => {
        if (dragFrac === null) setHoverFrac(null);
      }}
      onKeyDown={handleKeyDown}
      className="group/phrase relative flex w-full cursor-pointer flex-col justify-center rounded-sm py-0.5 select-none focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/60"
    >
      {/* Floating hover readout */}
      {hoverFrac !== null && hoverTime !== null && (
        <div
          className="pointer-events-none absolute bottom-[calc(100%+6px)] z-50 -translate-x-1/2 rounded-md border border-border bg-popover px-2 py-0.5 text-[11px] leading-tight whitespace-nowrap text-popover-foreground shadow-md tabular-nums"
          style={tooltipLeftPx !== null ? { left: `${tooltipLeftPx}px` } : { left: `${hoverFrac * 100}%` }}
        >
          {hoverSegment && hoverMeta ? (
            <span className="inline-flex items-center gap-1.5">
              <span className="size-1.5 shrink-0 rounded-full" style={{ backgroundColor: hoverMeta.color }} />
              <span className="font-medium" style={{ color: hoverMeta.text }}>
                {hoverMeta.full}
              </span>
              <span className="text-muted-foreground">
                · {formatPhraseTime(hoverSegment.start_s)}–{formatPhraseTime(hoverSegment.end_s)}
                {hoverSegment.bars ? ` · ${hoverSegment.bars} bars` : ""}
              </span>
              <span className="text-muted-foreground/75">({formatPhraseTime(hoverTime)})</span>
            </span>
          ) : (
            <span className="inline-flex items-center gap-1.5">
              <span className="font-medium">{formatPhraseTime(hoverTime)}</span>
              {phrasing.is_preview && <span className="text-muted-foreground">· preview</span>}
            </span>
          )}
        </div>
      )}

      {/* Waveform + Phrase bar wrapper with shared playhead and hover cursor */}
      <div className="relative w-full">
        {/* Waveform SVG */}
        <svg
          viewBox={`0 0 ${peaks.length} ${waveHeight}`}
          preserveAspectRatio="none"
          className="block w-full overflow-visible"
          style={{ height: `${waveHeight}px` }}
          aria-hidden="true"
        >
          {peaks.map((amp, i) => {
            const barFrac = (i + 0.5) / peaks.length;
            const played = barFrac <= progressFrac;
            const inHoverRange =
              hoverFrac !== null && !played && barFrac <= hoverFrac && hoverFrac > progressFrac;
            const h = Math.max(2.5, amp * (waveHeight - 2));
            const y = waveHeight - h;
            const fill = barColors
              ? barColors[i]
              : played
                ? "var(--primary)"
                : inHoverRange
                  ? "var(--primary)"
                  : "var(--muted-foreground)";
            const opacity = played ? 0.94 : inHoverRange ? 0.6 : barColors ? 0.34 : 0.32;
            return (
              <rect
                key={i}
                x={i + 0.16}
                y={y}
                width={0.68}
                height={h}
                fill={fill}
                fillOpacity={opacity}
              />
            );
          })}
        </svg>

        {/* Color-coded proportional phrase strip */}
        {hasSegments && (
          <div className="mt-0.5 flex h-[18px] w-full overflow-hidden rounded-[3px] bg-muted/40">
            {segments.map((seg, i) => {
              const segDur = Math.max(0, seg.end_s - seg.start_s);
              const frac = segDur / phrasingDuration;
              const segPx = width > 0 ? frac * width : 0;
              const showLabel = width > 0 ? segPx >= 36 : frac >= 0.075;
              const meta = phraseMeta(seg.label);
              const isActive = activeSegment === seg;
              const isHovered = hoverSegment === seg;
              const bgAlpha = isActive ? "4d" : isHovered ? "40" : "29";
              return (
                <div
                  key={`${seg.start_s}-${i}`}
                  className={cn(
                    "relative flex h-full min-w-0 items-center justify-center overflow-hidden border-r border-sidebar/80 transition-colors last:border-r-0",
                  )}
                  style={{
                    width: `${frac * 100}%`,
                    backgroundColor: `${meta.color}${bgAlpha}`,
                    boxShadow: isActive ? `inset 0 2px 0 ${meta.color}` : `inset 0 1.5px 0 ${meta.color}99`,
                  }}
                >
                  {seg.phrases?.map((t) => (
                    <span
                      key={t}
                      className="absolute bottom-0 h-1 w-px bg-foreground/40"
                      style={{ left: `${((t - seg.start_s) / segDur) * 100}%` }}
                    />
                  ))}
                  {showLabel && (
                    <span
                      className="truncate px-1 text-[10px] leading-none font-medium tracking-tight"
                      style={{ color: isActive || isHovered ? "#ffffff" : meta.text }}
                    >
                      {meta.short}
                    </span>
                  )}
                </div>
              );
            })}
          </div>
        )}

        {phrasing.refining && (
          <span className="pointer-events-none absolute top-0 right-0 animate-pulse rounded-sm bg-sidebar px-1 py-0.5 text-[10px] leading-none text-muted-foreground">
            Finding sections…
          </span>
        )}

        {/* Hover hairline */}
        {hoverFrac !== null && (
          <div
            className="pointer-events-none absolute inset-y-0 w-px -translate-x-1/2 bg-foreground/50"
            style={{ left: `${hoverFrac * 100}%` }}
          />
        )}

        {/* Playhead */}
        <div
          className="pointer-events-none absolute inset-y-0 w-[2px] -translate-x-1/2 rounded-full bg-foreground shadow-[0_0_6px_rgba(0,0,0,0.75)]"
          style={{ left: `${progressFrac * 100}%` }}
        />
      </div>
    </div>
  );
}
