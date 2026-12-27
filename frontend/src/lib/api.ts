import type { MixSettings, SoundtrackMode, StudioSession } from "@/types"

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init)
  if (!response.ok) {
    let message = `Request failed (${response.status})`
    try {
      const body = await response.json()
      message = body.detail ?? body.message ?? message
    } catch { /* Keep the HTTP status message when there is no JSON body. */ }
    throw new Error(String(message))
  }
  return response.json() as Promise<T>
}

const json = (value: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(value),
})

export const api = {
  createSession: () => request<StudioSession>("/api/sessions", { method: "POST" }),
  discard: (id: string) => request<{ discarded: boolean }>(`/api/sessions/${id}`, { method: "DELETE" }),
  getState: (sessionId: string) => request<StudioSession>(`/api/sessions/${sessionId}/state`),
  uploadVideo: async (sessionId: string, file: File) => {
    const form = new FormData()
    form.append("file", file)
    return request<StudioSession>(`/api/sessions/${sessionId}/upload`, { method: "POST", body: form })
  },
  analyze: (sessionId: string, useCache: boolean, keep = false) =>
    request<{ job: StudioSession["job"] }>(`/api/sessions/${sessionId}/analyze`, json({ use_cache: useCache, keep_original_audio: keep })),
  rerank: (sessionId: string, valence: number, arousal: number, keep = false) =>
    request<StudioSession>(`/api/sessions/${sessionId}/recommendations`, json({ valence_offset: valence, arousal_offset: arousal, keep_original_audio: keep })),
  setMode: (sessionId: string, mode: SoundtrackMode, activeChapter?: number) =>
    request<StudioSession>(`/api/sessions/${sessionId}/mode`, json({ mode, active_chapter: activeChapter })),
  selectTrack: (sessionId: string, trackId: string, chapterId?: number) =>
    request<StudioSession>(`/api/sessions/${sessionId}/selection`, json({ track_id: trackId, chapter_id: chapterId })),
  generateCustom: (sessionId: string, durationSec: number, hint: string) =>
    request<{ job: StudioSession["job"] }>(`/api/sessions/${sessionId}/custom-track`, json({ duration_sec: durationSec, hint })),
  exportVideo: (sessionId: string, filename: string, mix: MixSettings) =>
    request<{ job: StudioSession["job"] }>(`/api/sessions/${sessionId}/export`, json({ filename: filename || null, mix })),
  videoUrl: (sessionId: string) => `/api/sessions/${sessionId}/video`,
  exportUrl: (sessionId: string) => `/api/sessions/${sessionId}/export`,
  downloadUrl: (sessionId: string) => `/api/sessions/${sessionId}/export/download`,
  audioUrl: (trackId: string) => `/api/tracks/${encodeURIComponent(trackId)}/audio`,
}

export async function waitForJob(
  sessionId: string,
  onUpdate: (session: StudioSession) => void,
): Promise<StudioSession> {
  for (;;) {
    const state = await api.getState(sessionId)
    onUpdate(state)
    if (state.job.status === "complete" || state.job.status === "idle") return state
    if (state.job.status === "failed") throw new Error(state.job.message || "The operation failed.")
    await new Promise((resolve) => window.setTimeout(resolve, 900))
  }
}