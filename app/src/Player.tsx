import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { PauseIcon, PlayIcon, VolumeHighIcon, VolumeLowIcon, VolumeMute01Icon } from "@hugeicons/core-free-icons";
import { api, audioUrl, type Track, type TrackPhrasing } from "./api";
import { findSegmentAt, PhraseBadge, PhraseBar } from "./PhraseBar";
import { Cover, dragTrack } from "./TrackList";
import { Icon, TipButton } from "@/components/common";
import { Badge } from "@/components/ui/badge";
import { Slider } from "@/components/ui/slider";

type PlayerState = {
  current: Track | null;
  playing: boolean;
  toggle: (t: Track) => void;
};

const Ctx = createContext<PlayerState>({ current: null, playing: false, toggle: () => {} });
export const usePlayer = () => useContext(Ctx);

const one = (v: number | readonly number[]) => (Array.isArray(v) ? v[0] : (v as number));

export function PlayerProvider({ children }: { children: ReactNode }) {
  const audio = useRef<HTMLAudioElement>(null);
  const [current, setCurrent] = useState<Track | null>(null);
  const [playing, setPlaying] = useState(false);
  const [time, setTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [volume, setVolume] = useState(() => Number(localStorage.getItem("volume") ?? 0.8));
  const [muted, setMuted] = useState(false);
  const [phrasing, setPhrasing] = useState<TrackPhrasing | null>(null);
  const [phrasingLoading, setPhrasingLoading] = useState(false);

  useEffect(() => {
    if (!current) {
      setPhrasing(null);
      setPhrasingLoading(false);
      return;
    }
    const ctrl = new AbortController();
    setPhrasing(null);
    setPhrasingLoading(true);
    api<TrackPhrasing>(`/tracks/${current.id}/phrasing`, { signal: ctrl.signal })
      .then((data) => {
        if (!ctrl.signal.aborted) {
          setPhrasing(data);
          setPhrasingLoading(false);
        }
      })
      .catch(() => {
        if (!ctrl.signal.aborted) {
          setPhrasing(null);
          setPhrasingLoading(false);
        }
      });
    return () => ctrl.abort();
  }, [current?.id, current?.owned]);

  // The quick sections show first; the model's replace them when it is done.
  useEffect(() => {
    if (!current || !phrasing?.refining) return;
    const ctrl = new AbortController();
    const timer = setTimeout(() => {
      api<TrackPhrasing>(`/tracks/${current.id}/phrasing`, { signal: ctrl.signal })
        .then((data) => !ctrl.signal.aborted && setPhrasing(data))
        .catch(() => !ctrl.signal.aborted && setPhrasing((p) => p && { ...p, refining: false }));
    }, 3000);
    return () => {
      clearTimeout(timer);
      ctrl.abort();
    };
  }, [current?.id, phrasing]);

  useEffect(() => {
    if (audio.current) {
      audio.current.volume = volume;
      audio.current.muted = muted;
    }
    localStorage.setItem("volume", String(volume));
  }, [volume, muted]);

  const toggle = useCallback(
    async (t: Track) => {
      const el = audio.current;
      if (!el) return;
      if (current?.id === t.id) {
        if (el.paused) void el.play();
        else el.pause();
        return;
      }
      setError(null);
      setTime(0);
      setDuration(0);
      setCurrent(t);
      el.src = await audioUrl(t.id);
      // Owned files are full tracks: start a third in, where the groove usually is.
      el.onloadedmetadata = () => {
        if (t.owned && el.duration > 90) el.currentTime = el.duration / 3;
      };
      el.play().catch((e) => setError(String(e)));
    },
    [current],
  );

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement;
      const typing = el.tagName === "INPUT" || el.tagName === "TEXTAREA" || el.isContentEditable;
      if (e.code === "Space" && !typing && audio.current?.src) {
        e.preventDefault();
        if (audio.current.paused) void audio.current.play();
        else audio.current.pause();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const seek = useCallback((sec: number) => {
    if (!audio.current) return;
    audio.current.currentTime = sec;
    setTime(sec);
  }, []);

  const fmt = (s: number) => (isFinite(s) && s >= 0 ? `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}` : "–");
  const level = muted ? 0 : volume;
  const effectiveDuration = duration > 0 && isFinite(duration) ? duration : phrasing?.duration_s ?? 0;

  const activePhrase = useMemo(() => {
    if (!phrasing || phrasing.segments.length === 0) return null;
    const phrDur = phrasing.duration_s > 0 ? phrasing.duration_s : effectiveDuration || 1;
    const frac = effectiveDuration > 0 ? Math.min(1, Math.max(0, time / effectiveDuration)) : 0;
    return findSegmentAt(phrasing.segments, frac * phrDur);
  }, [phrasing, time, effectiveDuration]);

  return (
    <Ctx.Provider value={{ current, playing, toggle }}>
      {children}
      <footer className="flex h-[72px] shrink-0 items-center gap-3 border-t bg-sidebar px-4">
        <audio
          ref={audio}
          onPlay={() => setPlaying(true)}
          onPause={() => setPlaying(false)}
          onTimeUpdate={(e) => setTime(e.currentTarget.currentTime)}
          onDurationChange={(e) => setDuration(e.currentTarget.duration)}
          onError={() => setError("Could not play this track")}
        />
        {current ? (
          <>
            <TipButton tip="Play / pause (Space)" size="icon-lg" className="size-9 rounded-full" onClick={() => toggle(current)}>
              <Icon icon={playing ? PauseIcon : PlayIcon} />
            </TipButton>
            <Cover src={current.image_url} />
            <div className="w-72 min-w-0 cursor-grab" draggable onDragStart={(e) => dragTrack(e, current)} title="Drag onto a crate to add it there">
              <div className="truncate text-sm">{current.title}</div>
              <div className="flex items-center gap-1.5 text-xs text-muted-foreground">
                <span className="truncate">{current.artist}</span>
                {current.owned ? (
                  <Badge variant="outline" className="border-success/40 text-success">
                    in library
                  </Badge>
                ) : (
                  <Badge variant="outline">preview</Badge>
                )}
                {activePhrase && <PhraseBadge label={activePhrase.label} />}
              </div>
            </div>
            <span className="w-10 text-center text-xs text-muted-foreground tabular-nums">{fmt(time)}</span>
            <div className="min-w-0 flex-1">
              {phrasing ? (
                <PhraseBar phrasing={phrasing} time={time} duration={effectiveDuration} onSeek={seek} />
              ) : (
                <div className="flex flex-col gap-1.5">
                  <Slider
                    min={0}
                    max={effectiveDuration || 1}
                    step={0.5}
                    value={[time]}
                    onValueChange={(v) => seek(one(v))}
                    aria-label="Position"
                  />
                  {phrasingLoading && (
                    <div className="flex items-center gap-2 text-[10px] leading-none text-muted-foreground">
                      <div className="h-1 flex-1 animate-pulse rounded-full bg-muted" />
                      <span className="shrink-0">Analysing…</span>
                    </div>
                  )}
                </div>
              )}
            </div>
            <span className="w-10 text-center text-xs text-muted-foreground tabular-nums">{fmt(effectiveDuration)}</span>
            <TipButton tip={muted ? "Unmute" : "Mute"} variant="ghost" size="icon" onClick={() => setMuted(!muted)}>
              <Icon icon={level === 0 ? VolumeMute01Icon : level < 0.5 ? VolumeLowIcon : VolumeHighIcon} />
            </TipButton>
            <div className="w-24 shrink-0">
              <Slider
                min={0}
                max={1}
                step={0.01}
                value={[level]}
                onValueChange={(v) => {
                  setMuted(false);
                  setVolume(one(v));
                }}
                aria-label={`Volume ${Math.round(level * 100)}%`}
              />
            </div>
            {error && <span className="text-xs text-destructive">{error}</span>}
          </>
        ) : (
          <span className="text-xs text-muted-foreground">Press play on any track to listen.</span>
        )}
      </footer>
    </Ctx.Provider>
  );
}
