import { useCallback, useEffect, useRef, useState } from "react"
import { AudioWaveform, MoveUpRight } from "lucide-react"
import { Hero } from "@/components/Hero"
import { HowItWorks } from "@/components/HowItWorks"
import { Studio } from "@/components/Studio"
import { api, waitForJob } from "@/lib/api"
import type { MixSettings, SoundtrackMode, StudioSession } from "@/types"

export default function App() {
  const [session, setSession] = useState<StudioSession | null>(null)
  const [loading, setLoading] = useState(true)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const sessionRef = useRef<StudioSession | null>(null)

  const receive = useCallback((next: StudioSession) => {
    sessionStorage.setItem("bgm-session", next.session_id)
    sessionRef.current = next
    setSession(next)
  }, [])

  useEffect(() => {
    let active = true
    const saved = sessionStorage.getItem("bgm-session")
    const initial = saved ? api.getState(saved).catch(() => api.createSession()) : api.createSession()
    initial.then(async (next) => {
      if (active && (next.job.status === "running" || next.job.status === "queued")) {
        await waitForJob(next.session_id, state => { if (active) receive(state) })
        return
      }
      if (active) receive(next)
    }).catch((cause: unknown) => {
      if (active) setError(cause instanceof Error ? cause.message : "The local API is unavailable.")
    }).finally(() => {
      if (active) setLoading(false)
    })
    return () => { active = false }
  }, [receive])

  async function getCurrentSession() {
    let current = sessionRef.current
    if (!current) {
      current = await api.createSession()
      receive(current)
    }
    return current
  }

  async function handleUpload(file: File) {
    setError(null)
    setBusy(true)
    let current: StudioSession | null = null
    try {
      current = await getCurrentSession()
      receive({
        ...current,
        video_name: file.name,
        video_url: null,
        analysis: null,
        narrative_summary: null,
        recommendations: null,
        single_track_id: null,
        chapter_track_map: {},
        active_chapter: 0,
        job: {
          id: null,
          kind: null,
          status: "running",
          progress: 0,
          message: "Uploading replacement video",
        },
        export_url: null,
        download_url: null,
        export_result: null,
      })
      receive(await api.uploadVideo(current.session_id, file))
    } catch (cause) {
      if (current) receive(current)
      setError(cause instanceof Error ? cause.message : "Video upload failed.")
    } finally {
      setBusy(false)
    }
  }

  async function runJob(start: (sessionId: string) => Promise<{ job: StudioSession["job"] }>, kind: string) {
    setError(null)
    setBusy(true)
    try {
      const current = await getCurrentSession()
      const started = await start(current.session_id)
      receive({ ...current, job: started.job })
      const finished = await waitForJob(current.session_id, receive)
      receive(finished)
      if (kind === "analysis" && !finished.recommendations?.single_song_top_k?.length && !finished.recommendations?.chapters?.some((chapter) => chapter.top_k_tracks.length)) {
        setError("Analysis finished, but the catalog returned no soundtrack matches for this video.")
      }
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : `${kind} failed.`)
    } finally {
      setBusy(false)
    }
  }

  async function handleAnalyze(useCache: boolean, keep: boolean) {
    if (!sessionRef.current?.video_url) return
    await runJob((id) => api.analyze(id, useCache, keep), "analysis")
  }

  async function handleMode(mode: SoundtrackMode) {
    const current = sessionRef.current
    if (!current?.recommendations) return
    setError(null)
    try { receive(await api.setMode(current.session_id, mode, current.active_chapter)) }
    catch (cause) { setError(cause instanceof Error ? cause.message : "Could not change soundtrack mode.") }
  }

  async function handleChapter(chapterId: number) {
    const current = sessionRef.current
    if (!current?.recommendations) return
    try { receive(await api.setMode(current.session_id, current.mode, chapterId)) }
    catch (cause) { setError(cause instanceof Error ? cause.message : "Could not open this chapter.") }
  }

  async function handleTrack(trackId: string, chapterId?: number) {
    const current = sessionRef.current
    if (!current?.recommendations) return
    setError(null)
    try { receive(await api.selectTrack(current.session_id, trackId, chapterId)) }
    catch (cause) { setError(cause instanceof Error ? cause.message : "Could not assign this track.") }
  }

  async function handleGenerate(duration: number, hint: string) {
    await runJob((id) => api.generateCustom(id, duration, hint), "musicgen")
  }

  async function handleExport(filename: string, mix: MixSettings) {
    await runJob((id) => api.exportVideo(id, filename, mix), "export")
  }

  return (
    <div id="top" className="min-h-screen overflow-hidden">
      <Hero />
      <main>
        <HowItWorks />
        <div className="section-rule" />
        <Studio
          session={session}
          loading={loading}
          busy={busy}
          error={error}
          onUpload={handleUpload}
          onDiscard={async () => {
            if (!session || !window.confirm("Clear this session and its uploaded copy? Exported videos will be kept.")) return
            setBusy(true)
            try {
              await api.discard(session.session_id)
              sessionStorage.removeItem("bgm-session")
              sessionRef.current = null
              setSession(null)
              setError(null)
            } catch (cause) { setError(cause instanceof Error ? cause.message : "Cannot clear session.") }
            finally { setBusy(false) }
          }}
          onAnalyze={handleAnalyze}
          onMixChange={async (keep) => {
            const current = sessionRef.current
            if (!current?.analysis) return
            setBusy(true)
            try { receive(await api.rerank(current.session_id, 0, 0, keep)) }
            catch (cause) { setError(cause instanceof Error ? cause.message : "Could not update matches.") }
            finally { setBusy(false) }
          }}
          onModeChange={handleMode}
          onChapterSelect={handleChapter}
          onTrackSelect={handleTrack}
          onGenerate={handleGenerate}
          onExport={handleExport}
        />
      </main>
      <footer className="border-t border-border bg-[#090C11]">
        <div className="page-shell flex flex-col gap-5 py-7 sm:flex-row sm:items-center sm:justify-between">
          <a href="#top" className="inline-flex items-center gap-2.5 text-[10px] font-bold uppercase tracking-[.15em] text-secondary"><span className="grid h-8 w-8 place-items-center rounded-lg border border-border bg-control text-blue-300"><AudioWaveform size={15} /></span>Video BGM Engine</a>
          <p className="max-w-lg text-xs leading-5 text-muted">Scene-aware recommendations, beat-locked transitions and a mastered video export—all from your local project.</p>
          <a href="#studio" className="inline-flex items-center gap-1.5 text-xs font-semibold text-secondary transition hover:text-ink">Back to the studio <MoveUpRight size={13} /></a>
        </div>
      </footer>
    </div>
  )
}
