export type SoundtrackMode = "single_song" | "multi_song"

export interface Track {
  rank: number
  track_id: string
  title: string
  score: number
  bpm: number
  key: string
  valence?: number
  arousal?: number
  vocal_ratio?: number
  occasion?: string | null
  top_tags?: string[]
  prompt?: string
}

export interface Chapter {
  chapter_id: number
  start_sec: number
  end_sec: number
  detected_mood: string
  occasion_lock?: string | null
  target_bpm: number
  has_suspense_hold?: boolean
  visual_cues?: string[]
  occasion_context?: string | null
  speech_ratio?: number
  top_k_tracks: Track[]
}

export interface Recommendations {
  video_id: string
  duration_sec: number
  has_audio: boolean
  speech_ratio: number
  recommended_mode: SoundtrackMode
  slider_offsets?: { valence: number; arousal: number }
  single_song_visual_cues?: string[]
  single_song_occasion_context?: string | null
  single_song_query_tags: string[]
  single_song_top_k: Track[]
  chapters: Chapter[]
  suspense_events?: Array<Record<string, number>>
  retrieval_latency_ms?: number
}

export interface VideoAnalysis {
  video_id: string
  cache_hit: boolean
  metadata: {
    duration_sec: number
    width?: number
    height?: number
    has_audio: boolean
  }
  speech: {
    has_audio?: boolean
    speech_ratio: number
    speech_intervals?: [number, number][]
    speech_activity_intervals?: [number, number][]
  }
  recommended_mode: SoundtrackMode
  single_song_profile: {
    target_bpm: number
    valence?: number
    arousal?: number
    occasion_lock?: string | null
    visual_cues?: string[]
    retrieval_tags?: string[]
  }
  chapters: Chapter[]
  suspense_events?: Array<Record<string, number>>
  telemetry?: {
    branch_a_backend?: string
    branch_a_model?: string
    videomae_model?: string
    vram_allocated_gb?: number
    timings_sec?: Record<string, number>
  }
}

export interface ExportResult {
  output_video: string
  target_lufs?: number
  measured_pre_duck_lufs?: number | null
  program_target_lufs?: number
  program_lufs?: number | null
  program_true_peak_dbtp?: number | null
  program_gain_db?: number
  program_peak_limited?: boolean
  max_duck_db?: number
  ducking_seconds?: number
  suspense_accent_seconds?: number
  has_original_audio?: boolean
  replace_original_audio?: boolean
  bgm_gain_db?: number
  speech_ducking_enabled?: boolean
  speech_duck_strength?: number
  transitions?: Array<{ type: string; duration_sec: number }>
  mastering_latency_ms?: number
}

export interface JobStatus {
  id: string | null
  kind: "analysis" | "musicgen" | "export" | null
  status: "idle" | "queued" | "running" | "complete" | "failed"
  progress: number
  message: string
}

export interface StudioSession {
  session_id: string
  video_name: string | null
  video_url: string | null
  analysis: VideoAnalysis | null
  narrative_summary: string | null
  recommendations: Recommendations | null
  mode: SoundtrackMode
  single_track_id: string | null
  chapter_track_map: Record<string, string>
  active_chapter: number
  job: JobStatus
  export_url: string | null
  download_url: string | null
  export_result: ExportResult | null
}

export interface MixSettings {
  keep_original_audio: boolean
  bgm_gain_db: number
  speech_ducking: boolean
  speech_duck_strength: number
  crossfade_sec: number
  clean_fade_sec: number
  crossfade_max_bpm_diff_pct: number
}