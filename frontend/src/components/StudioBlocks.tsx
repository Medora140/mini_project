import { useEffect, useRef, useState } from "react"
import { AudioLines, Check, Clock3, FileVideo2, Gauge, Pause, Play } from "lucide-react"
import type { LucideIcon } from "lucide-react"
import { Badge } from "@/components/ui/badge"
import { EqualizerBars } from "@/components/ui/equalizer"
import { Slider } from "@/components/ui/slider"
import { api } from "@/lib/api"
import { formatNumber, formatTime, toCamelotKey } from "@/lib/utils"
import type { Chapter, SoundtrackMode, Track } from "@/types"

export function Metric({ label, value, detail, kind }: { label: string; value: string; detail: string; kind: "time" | "speech" | "chapters" | "pace" }) {
  const icons: Record<typeof kind, LucideIcon> = { time: Clock3, speech: AudioLines, chapters: FileVideo2, pace: Gauge }
  const Icon = icons[kind]
  return (
    <div className="metric-tile rounded-xl border border-border/80 p-4">
      <div className="flex items-center justify-between"><span className="eyebrow">{label}</span><Icon size={14} className="text-muted" /></div>
      <div className="mono-value mt-3 text-2xl font-medium text-ink">{value}</div>
      <div className="mt-1 text-[10px] text-muted">{detail}</div>
    </div>
  )
}

const chapterColors = ["#3B82F6", "#14B8A6", "#8B5CF6", "#F59E0B", "#EC4899", "#22C55E"]

export function ChapterTimeline({ chapters, duration, activeChapter, mode, trackMap, speechIntervals, onSelect }: {
  chapters: Chapter[]
  duration: number
  activeChapter: number
  mode: SoundtrackMode
  trackMap: Record<string, string>
  speechIntervals: [number, number][]
  onSelect: (chapterId: number) => void
}) {
  const total = Math.max(duration, 1)
  return (
    <div className="space-y-4">
      <div className="relative h-3 overflow-hidden rounded-full border border-border bg-control" aria-label="Chapter timeline">
        {chapters.map((chapter, index) => {
          const left = Math.max(0, chapter.start_sec / total * 100)
          const width = Math.max(0.5, (chapter.end_sec - chapter.start_sec) / total * 100)
          return <button key={chapter.chapter_id} type="button" className="absolute inset-y-0 border-r border-background/80 transition-opacity hover:opacity-100" style={{ left: `${left}%`, width: `${width}%`, background: chapterColors[index % chapterColors.length], opacity: chapter.chapter_id === activeChapter && mode === "multi_song" ? 1 : 0.64 }} onClick={() => onSelect(chapter.chapter_id)} aria-label={`Select chapter ${chapter.chapter_id + 1}`} />
        })}
      </div>
      <div className="relative h-2 overflow-hidden rounded-full bg-control" aria-label="Detected speech intervals">
        {speechIntervals.map(([start, end], index) => {
          const left = Math.max(0, Math.min(100, start / total * 100))
          const width = Math.max(0.5, Math.min(100 - left, (end - start) / total * 100))
          return <span key={`${start}-${index}`} className="absolute inset-y-0 rounded-full bg-speech" style={{ left: `${left}%`, width: `${width}%` }} title={`Voice activity ${formatTime(start)}–${formatTime(end)}`} />
        })}
      </div>
      <div className="flex items-center justify-between text-[10px] text-muted"><span className="inline-flex items-center gap-1.5"><span className="h-1.5 w-1.5 rounded-full bg-speech" /> Voice activity</span><span>0:00 <span className="px-1 text-border">/</span> {formatTime(duration)}</span></div>
      <div className="grid gap-2 sm:grid-cols-2 xl:grid-cols-3">
        {chapters.map((chapter, index) => {
          const assigned = chapter.top_k_tracks.find((track) => track.track_id === trackMap[String(chapter.chapter_id)])
          const active = mode === "multi_song" && chapter.chapter_id === activeChapter
          return <button key={chapter.chapter_id} type="button" onClick={() => onSelect(chapter.chapter_id)} aria-pressed={active} className={`timeline-segment rounded-xl border bg-control/50 p-3 text-left ${active ? "is-active border-blue-400/70" : "border-border hover:border-slate-600"}`}>
            <div className="flex items-center justify-between gap-3"><span className="font-mono text-[10px] font-semibold text-secondary">CH {String(index + 1).padStart(2, "0")}</span><span className="font-mono text-[10px] text-muted">{formatTime(chapter.start_sec)}–{formatTime(chapter.end_sec)}</span></div>
            <p className="mt-2 truncate text-xs font-semibold capitalize text-ink">{chapter.detected_mood || "Scene shift"}</p>
            <p className="mt-1 truncate text-[10px] text-secondary">{assigned?.title ?? "No track assigned"}</p>
            <div className="mt-2 flex flex-wrap gap-1.5"><span className="rounded-md border border-border px-1.5 py-1 font-mono text-[9px] text-muted">{formatNumber(chapter.target_bpm, 0)} BPM</span>{chapter.occasion_lock && <Badge variant="default" className="capitalize">{chapter.occasion_lock.replaceAll("_", " ")}</Badge>}{chapter.has_suspense_hold && <Badge variant="amber">Suspense hold</Badge>}</div>
          </button>
        })}
      </div>
    </div>
  )
}

function TrackPreview({ track }: { track: Track }) {
  const audioRef = useRef<HTMLAudioElement>(null)
  const [playing, setPlaying] = useState(false)
  const [currentTime, setCurrentTime] = useState(0)
  const [duration, setDuration] = useState(0)
  const [unavailable, setUnavailable] = useState(false)

  useEffect(() => () => audioRef.current?.pause(), [])

  async function togglePlayback() {
    const audio = audioRef.current
    if (!audio || unavailable) return
    if (audio.paused) {
      document.querySelectorAll<HTMLAudioElement>("audio[data-track-preview]").forEach((other) => {
        if (other !== audio) other.pause()
      })
      try { await audio.play() }
      catch { setUnavailable(true) }
    } else audio.pause()
  }

  function seek(value: number) {
    const audio = audioRef.current
    if (!audio) return
    audio.currentTime = value
    setCurrentTime(value)
  }

  return <div className="mt-3 rounded-xl border border-border/80 bg-panel/85 p-3">
    <audio
      ref={audioRef}
      data-track-preview
      src={api.audioUrl(track.track_id)}
      preload="metadata"
      className="sr-only"
      onLoadedMetadata={(event) => setDuration(Number.isFinite(event.currentTarget.duration) ? event.currentTarget.duration : 0)}
      onDurationChange={(event) => setDuration(Number.isFinite(event.currentTarget.duration) ? event.currentTarget.duration : 0)}
      onTimeUpdate={(event) => setCurrentTime(event.currentTarget.currentTime)}
      onPlay={() => setPlaying(true)}
      onPause={() => setPlaying(false)}
      onEnded={() => { setPlaying(false); setCurrentTime(0) }}
      onError={() => setUnavailable(true)}
      aria-label={`Audio preview for ${track.title}`}
    />
    <div className="flex items-center gap-3">
      <span className={`vinyl-disc h-9 w-9 shrink-0 text-slate-400 ${playing ? "is-playing" : ""}`} aria-hidden="true"><span className="h-[3px] w-[3px] rounded-full bg-blue-100" /></span>
      <button type="button" onClick={togglePlayback} disabled={unavailable} aria-label={`${playing ? "Pause" : "Play"} ${track.title}`} className="grid h-8 w-8 shrink-0 place-items-center rounded-full border border-blue-300/20 bg-blue-300/10 text-blue-200 transition hover:bg-blue-300/20 disabled:cursor-not-allowed disabled:opacity-40">
        {playing ? <Pause size={13} fill="currentColor" /> : <Play size={13} fill="currentColor" />}
      </button>
      <input
        className="range-input h-1 min-w-0 flex-1 cursor-pointer"
        type="range"
        min={0}
        max={Math.max(duration, 0.1)}
        step={0.1}
        value={Math.min(currentTime, duration || 0)}
        onChange={(event) => seek(Number(event.currentTarget.value))}
        disabled={!duration || unavailable}
        aria-label={`Seek ${track.title} preview`}
      />
      <span className="min-w-[66px] text-right font-mono text-[9px] tabular-nums text-muted">{formatTime(currentTime)} / {formatTime(duration)}</span>
      <EqualizerBars active={playing} className="hidden text-blue-300 sm:inline-flex" />
    </div>
    {unavailable && <p className="mt-2 text-[9px] text-amber-200">Preview audio is unavailable from the local catalog.</p>}
  </div>
}

export function TrackRecommendation({ track, selected, onSelect }: { track: Track; selected: boolean; onSelect: () => void }) {
  return (
    <article className={`track-card rounded-xl border p-4 ${selected ? "is-selected" : "border-border bg-control/45"}`}>
      <div className="flex flex-wrap items-start justify-between gap-3">
        <button type="button" onClick={onSelect} aria-pressed={selected} className="flex min-w-0 flex-1 items-start gap-3 text-left">
          <span className={`mt-0.5 grid h-8 w-8 shrink-0 place-items-center rounded-lg border font-mono text-xs ${selected ? "border-accent/45 bg-accent text-white" : "border-border bg-panel text-secondary"}`}>{selected ? <Check size={15} /> : String(track.rank).padStart(2, "0")}</span>
          <span className="min-w-0"><span className="block truncate text-sm font-semibold text-ink">{track.title}</span></span>
        </button>
        <Badge variant={selected ? "default" : "secondary"}>MATCH {formatNumber(Number(track.score) * 100, 0)}%</Badge>
      </div>
      <div className="mt-3 flex flex-wrap gap-1.5">
        <span className="rounded-md border border-blue-300/20 bg-blue-300/[.06] px-2 py-1 font-mono text-[9px] text-blue-100">{formatNumber(track.bpm, 1)} BPM</span>
        <span className="rounded-md border border-violet-300/20 bg-violet-300/[.06] px-2 py-1 font-mono text-[9px] text-violet-100">CAMELOT {toCamelotKey(track.key)}</span>
        {track.key && toCamelotKey(track.key) !== track.key && <span className="rounded-md border border-border bg-panel/70 px-2 py-1 text-[9px] text-muted">{track.key}</span>}
      </div>
      <div className="mt-3 flex flex-wrap items-center gap-1.5"><span className="mr-1 text-[9px] uppercase tracking-[.12em] text-muted">Tags</span>{(track.top_tags ?? []).slice(0, 4).map((tag) => <span key={tag} className="rounded-md border border-border bg-panel/70 px-2 py-1 text-[9px] text-secondary">{tag.replaceAll("_", " ")}</span>)}{track.vocal_ratio !== undefined && <span className="ml-auto text-[9px] text-muted">Vocals {formatNumber(track.vocal_ratio * 100, 0)}%</span>}</div>
      <TrackPreview track={track} />
    </article>
  )
}

export function SettingSlider({ label, value, min, max, step, suffix = "", disabled = false, onChange, ariaLabel }: {
  label: string; value: number; min: number; max: number; step: number; suffix?: string; disabled?: boolean; onChange: (value: number) => void; ariaLabel: string
}) {
  return <div className={disabled ? "opacity-50" : ""}>
    <div className="mb-2 flex items-center justify-between gap-3"><span className="text-xs text-secondary">{label}</span><span className="font-mono text-xs tabular-nums text-ink">{formatNumber(value, step < 1 ? 1 : 0)}{suffix}</span></div>
    <Slider min={min} max={max} step={step} value={value} onValueChange={onChange} ariaLabel={ariaLabel} disabled={disabled} />
  </div>
}
