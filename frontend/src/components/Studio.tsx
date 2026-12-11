import { useEffect, useMemo, useRef, useState, type ChangeEvent, type DragEvent } from "react"
import { Activity, ArrowRight, Check, ChevronRight, CircleAlert, Clock3, Download, FileAudio2, FileVideo2, LoaderCircle, Music2, RotateCcw, Sparkles, Volume2, WandSparkles } from "lucide-react"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Card } from "@/components/ui/card"
import { Progress } from "@/components/ui/progress"
import { Switch } from "@/components/ui/switch"
import { EqualizerBars } from "@/components/ui/equalizer"
import { ChapterTimeline, Metric, SettingSlider, TrackRecommendation } from "@/components/StudioBlocks"
import { api } from "@/lib/api"
import { formatNumber, formatTime } from "@/lib/utils"
import type { MixSettings, SoundtrackMode, StudioSession } from "@/types"

interface StudioProps {
  session: StudioSession | null
  loading: boolean
  busy: boolean
  error: string | null
  onUpload: (file: File) => void
  onAnalyze: (useCache: boolean) => void
  onModeChange: (mode: SoundtrackMode) => void
  onMoodApply: (valence: number, arousal: number) => void
  onChapterSelect: (chapterId: number) => void
  onTrackSelect: (trackId: string, chapterId?: number) => void
  onGenerate: (duration: number, hint: string) => void
  onExport: (filename: string, mix: MixSettings) => void
}

export function Studio({ session, loading, busy, error, onUpload, onAnalyze, onModeChange, onMoodApply, onChapterSelect, onTrackSelect, onGenerate, onExport }: StudioProps) {
  const inputRef = useRef<HTMLInputElement>(null)
  const sourceVideoRef = useRef<HTMLVideoElement>(null)
  const [dragging, setDragging] = useState(false)
  const [useCache, setUseCache] = useState(true)
  const [valence, setValence] = useState(0)
  const [arousal, setArousal] = useState(0)
  const [prompt, setPrompt] = useState("")
  const [duration, setDuration] = useState(12)
  const [filename, setFilename] = useState("")
  const [mix, setMix] = useState<MixSettings>({
    keep_original_audio: false, bgm_gain_db: 0, speech_ducking: true, speech_duck_strength: 1,
    crossfade_sec: 1.5, clean_fade_sec: 0.8, crossfade_max_bpm_diff_pct: 0.12,
  })

  useEffect(() => {
    setValence(session?.recommendations?.slider_offsets?.valence ?? 0)
    setArousal(session?.recommendations?.slider_offsets?.arousal ?? 0)
  }, [session?.recommendations?.slider_offsets?.valence, session?.recommendations?.slider_offsets?.arousal])

  useEffect(() => {
    sourceVideoRef.current?.load()
  }, [session?.video_url])

  const analysis = session?.analysis ?? null
  const recommendations = session?.recommendations ?? null
  const chapters = recommendations?.chapters ?? []
  const activeChapter = chapters.find((item) => item.chapter_id === session?.active_chapter) ?? chapters[0]
  const tracks = useMemo(() => {
    if (!recommendations) return []
    return session?.mode === "multi_song" ? (activeChapter?.top_k_tracks ?? []) : recommendations.single_song_top_k
  }, [activeChapter, recommendations, session?.mode])
  const selectedTrackId = session?.mode === "multi_song" ? session?.chapter_track_map[String(session.active_chapter)] : session?.single_track_id
  const selectedTrack = tracks.find((item) => item.track_id === selectedTrackId)
  const speechIntervals = analysis?.speech?.speech_activity_intervals ?? analysis?.speech?.speech_intervals ?? []
  const metadata = analysis?.metadata
  const tags = analysis?.single_song_profile?.visual_cues ?? recommendations?.single_song_query_tags ?? []
  const activeJob = session?.job.status === "queued" || session?.job.status === "running"
  const anyBusy = busy || loading || activeJob
  const hasVideo = Boolean(session?.video_url)

  function handleFiles(files: FileList | null) {
    const file = files?.[0]
    if (file && !anyBusy) onUpload(file)
  }
  function onFileInput(event: ChangeEvent<HTMLInputElement>) {
    handleFiles(event.target.files)
    event.target.value = ""
  }
  function onDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault()
    setDragging(false)
    handleFiles(event.dataTransfer.files)
  }
  function patchMix<K extends keyof MixSettings>(key: K, value: MixSettings[K]) {
    setMix((current) => ({ ...current, [key]: value }))
  }

  return (
    <section id="studio" className="page-shell section-space scroll-mt-8">
      <div className="mb-8 flex flex-col justify-between gap-5 sm:mb-10 sm:flex-row sm:items-end">
        <div className="max-w-2xl"><Badge variant="secondary" className="mb-4"><span className="mr-1.5 h-1.5 w-1.5 rounded-full bg-success" /> WORKSPACE · LOCAL ENGINE <EqualizerBars className="ml-2 text-blue-300" /></Badge><p className="eyebrow">Video studio</p><h2 className="mt-3 text-3xl font-semibold tracking-[-.05em] text-ink sm:text-4xl">Build the soundtrack.</h2></div>
        <p className="max-w-md text-sm leading-6 text-secondary">Analyze a cut, shape a global score or chapter timeline, then render a mastered video you can review and download.</p>
      </div>
      {error && <div role="alert" className="mb-5 flex items-start gap-3 rounded-xl border border-red-400/25 bg-red-500/[.08] p-4 text-sm text-red-200"><CircleAlert size={17} className="mt-0.5 shrink-0" />{error}</div>}

      <div className="grid gap-4 xl:grid-cols-[minmax(0,.94fr)_minmax(0,1.06fr)]">
        <div className="space-y-4">
          <Card className="overflow-hidden">
            <div className="flex items-center justify-between gap-4 border-b border-border px-5 py-4 sm:px-6"><div className="flex items-center gap-3"><span className="grid h-9 w-9 place-items-center rounded-xl border border-accent/25 bg-accent/10 text-blue-300"><FileVideo2 size={17} /></span><div><p className="eyebrow">01 · Source</p><h3 className="mt-1 text-sm font-semibold">Video input</h3></div></div>{hasVideo && <Badge variant="success">READY</Badge>}</div>
            <div className="p-5 sm:p-6">
              {!hasVideo ? <div role="button" tabIndex={0} onClick={() => inputRef.current?.click()} onKeyDown={(event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); inputRef.current?.click() } }} onDragEnter={(event) => { event.preventDefault(); setDragging(true) }} onDragOver={(event) => { event.preventDefault(); setDragging(true) }} onDragLeave={(event) => { if (event.currentTarget === event.target) setDragging(false) }} onDrop={onDrop} className={`dropzone ${dragging ? "is-dragging" : ""} flex min-h-[245px] cursor-pointer flex-col items-center justify-center rounded-2xl border border-dashed border-slate-600/80 px-5 text-center`} aria-label="Choose or drop a video file">
                <input ref={inputRef} type="file" accept=".mp4,.mov,.mkv,.avi,video/mp4,video/quicktime,video/x-matroska,video/x-msvideo" className="sr-only" onChange={onFileInput} disabled={anyBusy} />
                <span className="grid h-14 w-14 place-items-center rounded-2xl border border-border bg-panel text-blue-300 shadow-glow"><FileVideo2 size={22} /></span><p className="mt-4 text-sm font-semibold text-ink">Drop your video here</p><p className="mt-1.5 text-xs text-secondary">or choose a file from your computer</p><span className="mt-4 rounded-lg border border-border bg-panel px-3 py-2 font-mono text-[9px] uppercase tracking-[.1em] text-muted">MP4 · MOV · MKV · AVI</span>
              </div> : <div className="overflow-hidden rounded-2xl border border-border bg-black">
                <video ref={sourceVideoRef} key={session?.video_url} src={session?.video_url ?? undefined} controls playsInline preload="metadata" className="aspect-video max-h-[380px] w-full bg-black object-contain" aria-label="Uploaded source video preview" />
                <div className="flex flex-wrap items-center justify-between gap-3 border-t border-white/10 bg-panel px-4 py-3"><span className="flex min-w-0 items-center gap-2 text-xs text-secondary"><FileVideo2 size={14} className="shrink-0 text-blue-300" /><span className="truncate">{session?.video_name}</span></span><button type="button" onClick={() => inputRef.current?.click()} disabled={anyBusy} className="text-[10px] font-semibold text-blue-300 transition hover:text-blue-200 disabled:cursor-not-allowed disabled:opacity-50">Replace video</button><input ref={inputRef} type="file" accept=".mp4,.mov,.mkv,.avi,video/mp4,video/quicktime,video/x-matroska,video/x-msvideo" className="sr-only" onChange={onFileInput} disabled={anyBusy} /></div>
              </div>}
              <div className="mt-4 flex flex-wrap items-center justify-between gap-4"><label className="flex cursor-pointer items-center gap-2.5 text-xs text-secondary"><Switch checked={useCache} onCheckedChange={setUseCache} aria-label="Use SHA-256 analysis cache" />Use SHA-256 cache</label><Button size="sm" onClick={() => onAnalyze(useCache)} disabled={!hasVideo || anyBusy}>{activeJob && session?.job.kind === "analysis" ? <LoaderCircle size={15} className="animate-spin" /> : <Sparkles size={14} />}{analysis ? "Re-analyze video" : "Analyze video"}</Button></div>
            </div>
          </Card>

          {activeJob && <Card className="border-accent/30 p-5" role="status" aria-live="polite"><div className="flex items-center justify-between gap-4"><div className="flex items-center gap-2.5 text-xs font-semibold text-ink"><LoaderCircle size={15} className="animate-spin text-blue-300" />{session?.job.message}</div><span className="font-mono text-[10px] text-secondary">{Math.round((session?.job.progress ?? 0) * 100)}%</span></div><Progress value={session?.job.progress ?? 0} className="mt-3" /></Card>}

          {analysis && recommendations && metadata && <Card className="overflow-hidden">
            <div className="flex items-center justify-between gap-4 border-b border-border px-5 py-4 sm:px-6"><div className="flex items-center gap-3"><span className="grid h-9 w-9 place-items-center rounded-xl border border-emerald-400/20 bg-emerald-400/[.08] text-emerald-300"><Activity size={17} /></span><div><p className="eyebrow">02 · Analysis</p><h3 className="mt-1 text-sm font-semibold">Story signals</h3></div></div><Badge variant={analysis.cache_hit ? "success" : "secondary"}>{analysis.cache_hit ? "SHA-256 CACHE" : "ANALYZED"}</Badge></div>
            <div className="space-y-5 p-5 sm:p-6">
              <div className="grid grid-cols-2 gap-2 sm:grid-cols-4"><Metric label="Duration" value={formatTime(metadata.duration_sec)} detail={`${formatNumber(metadata.width, 0)} × ${formatNumber(metadata.height, 0)}`} kind="time" /><Metric label="Speech" value={metadata.has_audio ? `${formatNumber(recommendations.speech_ratio * 100, 0)}%` : "None"} detail={metadata.has_audio ? `${speechIntervals.length} voice interval(s)` : "Silent source video"} kind="speech" /><Metric label="Chapters" value={String(chapters.length)} detail="Scene & mood segments" kind="chapters" /><Metric label="Target pace" value={formatNumber(analysis.single_song_profile.target_bpm, 0)} detail="BPM · global profile" kind="pace" /></div>
              {session?.narrative_summary && <div className="rounded-xl border border-border bg-control/40 p-4"><p className="eyebrow">Narrative summary</p><p className="mt-2 text-xs leading-6 text-slate-300">{session.narrative_summary}</p></div>}
              <div><div className="mb-2 flex flex-wrap items-center justify-between gap-2"><span className="eyebrow">Detected mood & occasion cues</span><Badge variant="default">Suggested: {recommendations.recommended_mode === "multi_song" ? "Chapter timeline" : "Global score"}</Badge></div><div className="flex flex-wrap gap-1.5">{tags.slice(0, 8).map((tag) => <Badge key={tag} variant="secondary" className="capitalize">{tag.replaceAll("_", " ")}</Badge>)}{chapters.map((chapter) => chapter.occasion_lock && <Badge key={`occasion-${chapter.chapter_id}`} variant="amber">{chapter.occasion_lock.replaceAll("_", " ")}</Badge>)}{!tags.length && !chapters.some((chapter) => chapter.occasion_lock) && <span className="text-xs text-muted">No corroborated visual cues in this cut.</span>}</div></div>
              {analysis.telemetry && <div className="flex flex-wrap gap-x-5 gap-y-2 border-t border-border/70 pt-4 text-[10px] text-muted">{analysis.telemetry.timings_sec?.total !== undefined && <span>Analysis {formatNumber(analysis.telemetry.timings_sec.total, 2)}s</span>}{analysis.telemetry.branch_a_backend && <span>Vision {analysis.telemetry.branch_a_backend}</span>}{analysis.telemetry.vram_allocated_gb !== undefined && <span>VRAM {formatNumber(analysis.telemetry.vram_allocated_gb, 2)} GB</span>}{recommendations.retrieval_latency_ms !== undefined && <span>Retrieval {formatNumber(recommendations.retrieval_latency_ms, 1)} ms</span>}</div>}
            </div>
          </Card>}

          {analysis && recommendations && chapters.length > 0 && <Card className="overflow-hidden">
            <div className="flex items-center justify-between gap-3 border-b border-border px-5 py-4 sm:px-6"><div className="flex items-center gap-3"><span className="grid h-9 w-9 place-items-center rounded-xl border border-amber-300/20 bg-amber-300/[.08] text-amber-300"><Clock3 size={17} /></span><div><p className="eyebrow">03 · Timeline</p><h3 className="mt-1 text-sm font-semibold">Chapters & voice activity</h3></div></div><span className="font-mono text-[10px] text-muted">{chapters.length} CHAPTER{chapters.length === 1 ? "" : "S"}</span></div>
            <div className="p-5 sm:p-6"><ChapterTimeline chapters={chapters} duration={metadata?.duration_sec ?? recommendations.duration_sec} activeChapter={session?.active_chapter ?? 0} mode={session?.mode ?? "single_song"} trackMap={session?.chapter_track_map ?? {}} speechIntervals={speechIntervals} onSelect={onChapterSelect} /></div>
          </Card>}
        </div>        <div className="space-y-4">
          <Card className="overflow-hidden">
            <div className="flex items-center gap-3 border-b border-border px-5 py-4 sm:px-6"><span className="grid h-9 w-9 place-items-center rounded-xl border border-blue-300/20 bg-blue-300/[.08] text-blue-300"><Music2 size={17} /></span><div><p className="eyebrow">04 · Soundtrack</p><h3 className="mt-1 text-sm font-semibold">Recommendations & preview</h3></div></div>
            {!recommendations ? <div className="flex min-h-[320px] flex-col items-center justify-center px-8 text-center"><span className="grid h-14 w-14 place-items-center rounded-2xl border border-border bg-control text-muted"><FileAudio2 size={22} /></span><p className="mt-4 text-sm font-semibold text-secondary">Your soundtrack starts with a video.</p><p className="mt-2 max-w-sm text-xs leading-5 text-muted">Upload and analyze a cut to see global and chapter-specific music matches.</p></div> : <div className="p-5 sm:p-6">
              <div className="flex flex-wrap items-center justify-between gap-3"><div className="inline-flex rounded-xl border border-border bg-control/80 p-1" role="group" aria-label="Soundtrack mode"><button type="button" onClick={() => onModeChange("single_song")} className={`rounded-lg px-3 py-2 text-[11px] font-semibold transition ${session?.mode === "single_song" ? "bg-panel text-ink shadow" : "text-secondary hover:text-ink"}`}>Global score</button><button type="button" onClick={() => onModeChange("multi_song")} disabled={!chapters.length} className={`rounded-lg px-3 py-2 text-[11px] font-semibold transition disabled:opacity-45 ${session?.mode === "multi_song" ? "bg-panel text-ink shadow" : "text-secondary hover:text-ink"}`}>Chapter timeline</button></div><Badge variant="secondary">TOP {tracks.length} MATCH{tracks.length === 1 ? "" : "ES"}</Badge></div>
              {session?.mode === "multi_song" && activeChapter && <div className="mt-4 flex items-start justify-between gap-3 rounded-xl border border-border bg-control/45 p-3.5"><div><p className="eyebrow">Chapter {activeChapter.chapter_id + 1} · {formatTime(activeChapter.start_sec)}–{formatTime(activeChapter.end_sec)}</p><p className="mt-1.5 text-xs font-medium capitalize text-ink">{activeChapter.detected_mood}</p></div><span className="shrink-0 font-mono text-[10px] text-secondary">Target {formatNumber(activeChapter.target_bpm, 0)} BPM</span></div>}
              <div className="mt-4 space-y-2.5">{tracks.length ? tracks.map((track) => <TrackRecommendation key={track.track_id} track={track} selected={track.track_id === selectedTrackId} onSelect={() => onTrackSelect(track.track_id, session?.mode === "multi_song" ? activeChapter?.chapter_id : undefined)} />) : <div className="rounded-xl border border-amber-500/20 bg-amber-500/[.06] p-4 text-xs leading-5 text-amber-200">No catalog match is available for this mode. Try the other mode or generate a custom track.</div>}</div>
              {selectedTrack && <div className="mt-4 flex items-center gap-2 rounded-xl border border-accent/25 bg-accent/[.08] px-3.5 py-3 text-xs text-blue-100"><Check size={14} className="shrink-0" /><span className="truncate">Selected: <strong>{selectedTrack.title}</strong></span><span className="ml-auto shrink-0 font-mono text-[10px]">{formatNumber(selectedTrack.bpm, 0)} BPM</span></div>}
              <div className="mt-5 border-t border-border pt-5"><div className="flex items-center justify-between gap-3"><div><p className="eyebrow">Mood steering</p><p className="mt-1 text-[10px] text-muted">Re-ranks from cached video features.</p></div><Button variant="ghost" size="sm" onClick={() => { setValence(0); setArousal(0); onMoodApply(0, 0) }} disabled={anyBusy}><RotateCcw size={12} /> Reset</Button></div>
                <div className="mt-4 space-y-4"><SettingSlider label="Valence · dark to uplifting" value={valence} min={-1} max={1} step={0.05} onChange={setValence} ariaLabel="Valence shift" /><SettingSlider label="Arousal · calm to intense" value={arousal} min={-1} max={1} step={0.05} onChange={setArousal} ariaLabel="Arousal shift" /><div className="flex items-center justify-between gap-3"><span className="text-[10px] text-muted">Valence {valence > 0 ? "+" : ""}{formatNumber(valence, 2)} <span className="px-1 text-border">·</span> Arousal {arousal > 0 ? "+" : ""}{formatNumber(arousal, 2)}</span><Button size="sm" variant="secondary" onClick={() => onMoodApply(valence, arousal)} disabled={anyBusy}>Apply shifts <ArrowRight size={12} /></Button></div></div>
              </div>
            </div>}
          </Card>

          <Card className="overflow-hidden">
            <div className="flex items-center gap-3 border-b border-border px-5 py-4 sm:px-6"><span className="grid h-9 w-9 place-items-center rounded-xl border border-violet-300/20 bg-violet-300/[.08] text-violet-300"><WandSparkles size={17} /></span><div><p className="eyebrow">Optional · MusicGen-Small</p><h3 className="mt-1 text-sm font-semibold">Generate a custom track</h3></div></div>
            <div className="p-5 sm:p-6"><p className="text-xs leading-5 text-secondary">Create a cue conditioned on this video’s detected tags and target pacing. The generated WAV is registered in the track catalog for preview and mastering.</p>
              <label className="field-label mt-4" htmlFor="musicgen-hint">Style or instrument hint</label><input id="musicgen-hint" value={prompt} onChange={(event) => setPrompt(event.target.value)} maxLength={400} placeholder="e.g. warm acoustic piano, restrained strings" className="h-10 w-full rounded-lg border border-border bg-control px-3 text-xs text-ink placeholder:text-muted focus:border-blue-400 focus:outline-none focus:ring-2 focus:ring-blue-500/15" />
              <div className="mt-4 grid grid-cols-[1fr_auto] items-end gap-4"><div><label className="field-label" htmlFor="musicgen-duration">Duration</label><select id="musicgen-duration" value={duration} onChange={(event) => setDuration(Number(event.target.value))} className="h-10 w-full rounded-lg border border-border bg-control px-3 text-xs text-ink">{[6, 8, 10, 12, 14, 16, 18, 20].map((seconds) => <option key={seconds} value={seconds}>{seconds} seconds</option>)}</select></div><Button onClick={() => onGenerate(duration, prompt)} disabled={!analysis || anyBusy}>{activeJob && session?.job.kind === "musicgen" ? <LoaderCircle size={14} className="animate-spin" /> : <Sparkles size={14} />}Generate</Button></div>
            </div>
          </Card>          <Card className="overflow-hidden">
            <div className="flex items-center gap-3 border-b border-border px-5 py-4 sm:px-6"><span className="grid h-9 w-9 place-items-center rounded-xl border border-cyan-300/20 bg-cyan-300/[.08] text-cyan-300"><Volume2 size={17} /></span><div><p className="eyebrow">05 · Deliver</p><h3 className="mt-1 text-sm font-semibold">Mix & master export</h3></div></div>
            <div className="space-y-5 p-5 sm:p-6">
              <div className="grid gap-4 sm:grid-cols-2"><div><label className="field-label" htmlFor="export-filename">Output name</label><input id="export-filename" value={filename} onChange={(event) => setFilename(event.target.value)} placeholder="Auto-name from source video" className="h-10 w-full rounded-lg border border-border bg-control px-3 text-xs text-ink placeholder:text-muted focus:border-blue-400 focus:outline-none" /></div>
                <label className="flex cursor-pointer items-center justify-between gap-3 rounded-xl border border-border bg-control/45 px-3 py-2.5"><span><span className="block text-xs font-medium text-ink">Keep source audio</span><span className="mt-1 block text-[9px] text-muted">Mix BGM under original sound</span></span><Switch checked={mix.keep_original_audio} onCheckedChange={(checked) => patchMix("keep_original_audio", checked)} aria-label="Keep source audio in export" /></label></div>
              <SettingSlider label="BGM gain" value={mix.bgm_gain_db} min={-12} max={6} step={0.5} suffix=" dB" onChange={(value) => patchMix("bgm_gain_db", value)} ariaLabel="Background music gain in decibels" />
              <div className="rounded-xl border border-border bg-control/35 p-4"><label className="flex cursor-pointer items-center justify-between gap-3"><span><span className="block text-xs font-medium text-ink">Speech ducking</span><span className="mt-1 block text-[10px] text-muted">Lower music under detected speech and prominent sound.</span></span><Switch checked={mix.speech_ducking} onCheckedChange={(checked) => patchMix("speech_ducking", checked)} disabled={!mix.keep_original_audio} aria-label="Enable speech ducking" /></label><div className="mt-4"><SettingSlider label="Ducking strength" value={mix.speech_duck_strength} min={0} max={1.5} step={0.05} suffix="×" disabled={!mix.keep_original_audio || !mix.speech_ducking} onChange={(value) => patchMix("speech_duck_strength", value)} ariaLabel="Speech ducking strength" /></div></div>
              <details className="group rounded-xl border border-border bg-control/25"><summary className="flex cursor-pointer list-none items-center justify-between gap-3 px-4 py-3 text-xs font-semibold text-secondary hover:text-ink">Transition settings <ChevronRight size={14} className="transition group-open:rotate-90" /></summary><div className="space-y-5 border-t border-border/75 px-4 py-4"><SettingSlider label="Beat-matched crossfade" value={mix.crossfade_sec} min={0.1} max={4} step={0.1} suffix=" s" onChange={(value) => patchMix("crossfade_sec", value)} ariaLabel="Crossfade duration in seconds" /><SettingSlider label="Clean fade" value={mix.clean_fade_sec} min={0} max={4} step={0.1} suffix=" s" onChange={(value) => patchMix("clean_fade_sec", value)} ariaLabel="Clean fade duration in seconds" /><SettingSlider label="Maximum BPM difference for crossfade" value={mix.crossfade_max_bpm_diff_pct * 100} min={1} max={50} step={1} suffix="%" onChange={(value) => patchMix("crossfade_max_bpm_diff_pct", value / 100)} ariaLabel="Maximum BPM difference percentage for crossfade" /></div></details>
              <Button className="w-full" size="lg" onClick={() => onExport(filename, mix)} disabled={!analysis || !selectedTrack || anyBusy}>{activeJob && session?.job.kind === "export" ? <LoaderCircle size={15} className="animate-spin" /> : <FileAudio2 size={15} />}Master & export video<ArrowRight size={15} /></Button>

              {session?.export_url && session.export_result && <div className="mt-2 rounded-xl border border-success/20 bg-success/[.06] p-4"><div className="flex flex-wrap items-start justify-between gap-3"><div><div className="flex items-center gap-2 text-xs font-semibold text-emerald-200"><Check size={14} /> Master complete</div><p className="mt-1 text-[10px] text-secondary">{session.export_result.has_original_audio ? `Source audio kept · up to ${formatNumber(session.export_result.max_duck_db, 1)} dB ducking` : "Original audio replaced with the soundtrack"}</p></div><a href={api.downloadUrl(session.session_id)} className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-success/25 bg-success/10 px-3 text-[10px] font-semibold text-emerald-200 transition hover:bg-success/20"><Download size={12} /> Download MP4</a></div>
                {session.export_result.program_lufs !== undefined && <div className="mt-3 flex flex-wrap gap-x-4 gap-y-1 text-[9px] text-muted"><span>Program {formatNumber(session.export_result.program_lufs, 1)} LUFS</span><span>Target {formatNumber(session.export_result.program_target_lufs, 1)} LUFS</span><span>Peak {formatNumber(session.export_result.program_true_peak_dbtp, 1)} dBTP</span>{session.export_result.transitions?.length ? <span>{session.export_result.transitions.map((item) => `${item.type} ${item.duration_sec}s`).join(" · ")}</span> : <span>Single continuous track</span>}</div>}
                <video key={session.export_url} src={session.export_url} controls playsInline className="mt-4 aspect-video max-h-[360px] w-full rounded-lg border border-border bg-black object-contain" aria-label="Mastered video preview" />
              </div>}
            </div>
          </Card>
        </div>
      </div>
      {analysis && <div className="mt-5 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-border bg-panel/60 px-4 py-3 text-[10px] text-muted"><span className="flex items-center gap-2"><span className="pulse-dot h-1.5 w-1.5 rounded-full bg-success" /> Source video and generated assets stay in the local project cache.</span><span className="font-mono">SESSION {session?.session_id.slice(0, 8).toUpperCase()}</span></div>}
    </section>
  )
}
