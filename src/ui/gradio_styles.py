# Studio palette CSS variables, dark Gradio theme, Hero banner, real-data summary cards, and the visual Chapter & Speech Presence Timeline.

import html
from typing import Any

import gradio as gr


STUDIO_CSS = """
:root, .gradio-container {
    --bg-canvas: #0B0E14;
    --bg-panel: #121721;
    --bg-control: #1A212F;
    --border-subtle: #263042;
    --accent-primary: #3B82F6;
    --accent-muted: #1E3A5F;
    --text-primary: #F1F5F9;
    --text-secondary: #94A3B8;
    --text-muted: #64748B;
    --status-speech: #D97706;
    --status-success: #10B981;
    --status-error: #EF4444;

    --body-background-fill: var(--bg-canvas) !important;
    --background-fill-primary: var(--bg-panel) !important;
    --background-fill-secondary: var(--bg-control) !important;
    --block-background-fill: var(--bg-panel) !important;
    --block-border-color: var(--border-subtle) !important;
    --border-color-primary: var(--border-subtle) !important;
    --body-text-color: var(--text-primary) !important;
    --body-text-color-subdued: var(--text-secondary) !important;
    --block-label-text-color: var(--text-secondary) !important;
    --block-title-text-color: var(--text-primary) !important;
    --input-background-fill: var(--bg-control) !important;
    --input-border-color: var(--border-subtle) !important;
    --button-primary-background-fill: var(--accent-primary) !important;
    --button-primary-background-fill-hover: #2563EB !important;
    --button-primary-text-color: #FFFFFF !important;
    --button-secondary-background-fill: var(--bg-control) !important;
    --button-secondary-background-fill-hover: var(--accent-muted) !important;
    --button-secondary-border-color: var(--border-subtle) !important;
    --button-secondary-text-color: var(--text-primary) !important;
    --slider-color: var(--accent-primary) !important;
    --checkbox-background-color-selected: var(--accent-primary) !important;
    --checkbox-border-color-selected: var(--accent-primary) !important;
}

body, .gradio-container {
    background-color: var(--bg-canvas) !important;
    color: var(--text-primary) !important;
    font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif !important;
}

.gradio-container {
    max-width: 1440px !important;
    margin: 0 auto !important;
    padding: 18px 24px 40px 24px !important;
}

/* Hero Banner */
.studio-hero {
    background: linear-gradient(135deg, #121721 0%, #0F1729 65%, #121721 100%);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 26px 28px 22px 28px;
    margin-bottom: 16px;
}

.studio-hero-eyebrow {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-bottom: 8px;
}

.studio-hero-headline {
    font-size: 30px;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--text-primary);
    line-height: 1.15;
    margin: 0 0 10px 0;
}

.studio-hero-desc {
    font-size: 14px;
    line-height: 1.6;
    color: var(--text-secondary);
    max-width: 780px;
    margin: 0;
}

.hero-action-row {
    margin-top: -4px;
    margin-bottom: 18px;
    align-items: center !important;
}

.hero-cta button, button.hero-cta {
    background: var(--accent-primary) !important;
    border: 1px solid #60A5FA !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
    border-radius: 8px !important;
    padding: 10px 18px !important;
}

.hero-cta button:hover, button.hero-cta:hover {
    background: #2563EB !important;
}

/* Panels & Step Headers */
.studio-panel {
    background: var(--bg-panel) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 12px !important;
    padding: 16px !important;
}

.step-heading {
    display: flex;
    align-items: center;
    gap: 10px;
    padding-bottom: 10px;
    margin-bottom: 10px;
    border-bottom: 1px solid var(--border-subtle);
}

.step-num {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 22px;
    height: 22px;
    border-radius: 6px;
    background: var(--accent-muted);
    border: 1px solid var(--accent-primary);
    color: var(--text-primary);
    font-size: 11px;
    font-weight: 700;
}

.step-title {
    font-size: 14px;
    font-weight: 600;
    color: var(--text-primary);
}

.step-sub {
    font-size: 12px;
    color: var(--text-muted);
    margin-left: auto;
}

/* Real-Data Metric Grid */
.metric-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 10px;
    margin: 10px 0;
}

.metric-card {
    background: var(--bg-control);
    border: 1px solid var(--border-subtle);
    border-radius: 9px;
    padding: 11px 13px;
}

.metric-label {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--text-muted);
    margin-bottom: 4px;
}

.metric-value {
    font-size: 18px;
    font-weight: 700;
    color: var(--text-primary);
    font-variant-numeric: tabular-nums;
}

.metric-hint {
    font-size: 11px;
    color: var(--text-secondary);
    margin-top: 2px;
}

.summary-box {
    background: var(--bg-control);
    border: 1px solid var(--border-subtle);
    border-radius: 9px;
    padding: 12px 14px;
    font-size: 13px;
    line-height: 1.55;
    color: var(--text-secondary);
}

/* Status Banners */
.status-banner {
    border-radius: 8px;
    padding: 10px 14px;
    font-size: 13px;
    line-height: 1.45;
    border: 1px solid var(--border-subtle);
    background: var(--bg-control);
    color: var(--text-secondary);
}

.status-banner.success {
    border-color: rgba(16, 185, 129, 0.45);
    background: rgba(16, 185, 129, 0.10);
    color: var(--text-primary);
}

.status-banner.warn {
    border-color: rgba(217, 119, 6, 0.50);
    background: rgba(217, 119, 6, 0.12);
    color: #FDE68A;
}

.status-banner.error {
    border-color: rgba(239, 68, 68, 0.55);
    background: rgba(239, 68, 68, 0.12);
    color: #FECACA;
}

.badge-pill {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    margin-right: 6px;
    margin-top: 4px;
}

.badge-blue { background: var(--accent-muted); color: #93C5FD; border: 1px solid rgba(59, 130, 246, 0.45); }
.badge-amber { background: rgba(217, 119, 6, 0.18); color: #FCD34D; border: 1px solid rgba(217, 119, 6, 0.5); }
.badge-emerald { background: rgba(16, 185, 129, 0.16); color: #6EE7B7; border: 1px solid rgba(16, 185, 129, 0.45); }

/* Visual Chapter & Speech Timeline */
.timeline-wrap {
    background: var(--bg-control);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    padding: 12px 14px;
    margin-bottom: 10px;
}

.timeline-track-label {
    display: flex;
    justify-content: space-between;
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--text-muted);
    margin-bottom: 6px;
}

.chapter-bar {
    display: flex;
    gap: 4px;
    width: 100%;
    min-height: 54px;
    margin-bottom: 10px;
}

.chapter-seg {
    background: var(--bg-panel);
    border: 1px solid var(--border-subtle);
    border-radius: 7px;
    padding: 6px 8px;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    justify-content: center;
    min-width: 72px;
}

.chapter-seg.active {
    background: var(--accent-muted);
    border-color: var(--accent-primary);
}

.chapter-seg-time {
    font-size: 11px;
    font-weight: 700;
    color: var(--text-primary);
    font-variant-numeric: tabular-nums;
}

.chapter-seg-mood {
    font-size: 11px;
    color: var(--text-secondary);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.chapter-seg-track {
    font-size: 11px;
    color: #93C5FD;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    margin-top: 2px;
}

.speech-lane {
    position: relative;
    height: 10px;
    width: 100%;
    border-radius: 5px;
    background: var(--bg-panel);
    border: 1px solid var(--border-subtle);
    overflow: hidden;
}

.speech-block {
    position: absolute;
    top: 0;
    bottom: 0;
    background: var(--status-speech);
    opacity: 0.9;
    border-radius: 3px;
}

/* Dataframe & Tables */
.studio-table table {
    background: var(--bg-panel) !important;
    border-color: var(--border-subtle) !important;
}

.studio-table th {
    background: var(--bg-control) !important;
    color: var(--text-secondary) !important;
    border-color: var(--border-subtle) !important;
    font-size: 12px !important;
}

.studio-table td {
    color: var(--text-primary) !important;
    border-color: var(--border-subtle) !important;
    font-size: 13px !important;
}

.studio-table tr:hover td {
    background: var(--accent-muted) !important;
}

/* Remove footer noise */
footer { opacity: 0.55; }
"""


def build_studio_theme() -> gr.Theme:
    return gr.themes.Base(
        primary_hue=gr.themes.colors.blue,
        secondary_hue=gr.themes.colors.slate,
        neutral_hue=gr.themes.colors.slate,
    ).set(
        body_background_fill="#0B0E14",
        body_background_fill_dark="#0B0E14",
        block_background_fill="#121721",
        block_background_fill_dark="#121721",
        block_border_color="#263042",
        block_border_color_dark="#263042",
        input_background_fill="#1A212F",
        input_background_fill_dark="#1A212F",
        body_text_color="#F1F5F9",
        body_text_color_dark="#F1F5F9",
        body_text_color_subdued="#94A3B8",
        body_text_color_subdued_dark="#94A3B8",
        button_primary_background_fill="#3B82F6",
        button_primary_background_fill_dark="#3B82F6",
        button_primary_text_color="#FFFFFF",
        button_primary_text_color_dark="#FFFFFF",
    )


def fmt_time(sec: float) -> str:
    sec = max(0.0, float(sec))
    mins = int(sec // 60)
    rem = sec - mins * 60
    return f"{mins}:{rem:04.1f}"


def render_hero_html() -> str:
    return """
    <div class="studio-hero">
        <div class="studio-hero-eyebrow">LOCAL-FIRST VIDEO SOUNDTRACK STUDIO</div>
        <h1 class="studio-hero-headline">Sound that follows the story.</h1>
        <p class="studio-hero-desc">
            Analyze your video’s visuals, motion, pacing and speech presence. Match one soundtrack
            to the full cut or choose music chapter by chapter, then steer the mood, preview tracks
            and export a mastered video.
        </p>
    </div>
    """


def render_step_header(step_num: str, title: str, subtitle: str = "") -> str:
    sub_html = f'<span class="step-sub">{html.escape(subtitle)}</span>' if subtitle else ""
    return (
        f'<div class="step-heading">'
        f'<span class="step-num">{html.escape(step_num)}</span>'
        f'<span class="step-title">{html.escape(title)}</span>'
        f'{sub_html}'
        f'</div>'
    )


def render_status_html(message: str, level: str = "neutral") -> str:
    cls = level if level in ("success", "warn", "error") else ""
    return f'<div class="status-banner {cls}">{html.escape(message)}</div>'


def render_summary_html(
    analysis: dict[str, Any] | None,
    recs: dict[str, Any] | None,
) -> str:
    if not analysis or not recs:
        return """
        <div class="metric-grid">
            <div class="metric-card">
                <div class="metric-label">Duration</div>
                <div class="metric-value">—</div>
                <div class="metric-hint">Upload a video to inspect</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Speech Presence</div>
                <div class="metric-value">—</div>
                <div class="metric-hint">Voice activity timing only</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Detected Chapters</div>
                <div class="metric-value">—</div>
                <div class="metric-hint">Scene &amp; mood segments</div>
            </div>
        </div>
        <div class="summary-box">
            Select a local video file (<code>.mp4</code>, <code>.mov</code>, <code>.mkv</code>,
            <code>.avi</code>) and click <strong>Analyze video</strong> to inspect visuals,
            motion pacing, speech presence timing, and soundtrack matches.
        </div>
        """

    meta = analysis.get("metadata", {})
    speech = analysis.get("speech", {})
    dur = float(meta.get("duration_sec", 0.0))
    has_audio = bool(meta.get("has_audio", False))
    speech_ratio = float(speech.get("speech_ratio", 0.0))
    speech_intervals = speech.get("speech_intervals", [])
    chapters = recs.get("chapters", [])
    rec_mode = recs.get("recommended_mode", "single_song")
    sp = analysis.get("single_song_profile", {})
    query_tags = sp.get("visual_cues", [])
    suspense_events = analysis.get("suspense_events", [])
    tel = analysis.get("telemetry", {})
    total_sec = tel.get("timings_sec", {}).get("total")
    cache_hit = bool(analysis.get("cache_hit", False))

    speech_pct = f"{speech_ratio * 100:.0f}%" if has_audio else "No audio"
    speech_hint = (
        f"{len(speech_intervals)} voice interval(s) detected"
        if has_audio
        else "Silent input video"
    )
    mode_label = (
        "Multi-Song Chapter Timeline" if rec_mode == "multi_song" else "Single Song"
    )
    tags_html = "".join(
        f'<span class="badge-pill badge-blue">{html.escape(t.replace("_", " "))}</span>'
        for t in query_tags
    ) or '<span class="metric-hint">No corroborated visual cues</span>'
    badges = [f'<span class="badge-pill badge-emerald">Recommended: {mode_label}</span>']
    if sp.get("occasion_lock"):
        badges.append(
            f'<span class="badge-pill badge-blue">Occasion: {html.escape(str(sp["occasion_lock"]))}</span>'
        )
    if suspense_events:
        badges.append(
            f'<span class="badge-pill badge-amber">{len(suspense_events)} suspense hold(s) protected</span>'
        )
    if cache_hit:
        badges.append('<span class="badge-pill badge-emerald">Loaded from SHA-256 cache</span>')
    elif total_sec is not None:
        badges.append(f'<span class="badge-pill badge-emerald">Analyzed in {float(total_sec):.2f}s</span>')

    target_bpm = float(sp.get("target_bpm", 0.0))
    res_str = f"{meta.get('width', '—')}×{meta.get('height', '—')}"

    return f"""
    <div class="metric-grid">
        <div class="metric-card">
            <div class="metric-label">Duration</div>
            <div class="metric-value">{fmt_time(dur)}</div>
            <div class="metric-hint">{dur:.1f}s · {html.escape(res_str)}</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Speech Presence</div>
            <div class="metric-value">{speech_pct}</div>
            <div class="metric-hint">{html.escape(speech_hint)}</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Detected Chapters</div>
            <div class="metric-value">{len(chapters)}</div>
            <div class="metric-hint">Target pacing ~{target_bpm:.0f} BPM</div>
        </div>
    </div>
    <div class="summary-box">
        <div>{"".join(badges)}</div>
        <div style="margin-top:8px;">
            <strong style="color: var(--text-primary);">Top visual &amp; pacing cues:</strong>
            {tags_html or '<span style="color: var(--text-muted);">None</span>'}
        </div>
    </div>
    """


def render_chapter_timeline_html(
    analysis: dict[str, Any] | None,
    recs: dict[str, Any] | None,
    chapter_track_map: dict[int, str],
    active_chapter_id: int,
) -> str:
    if not analysis or not recs or not recs.get("chapters"):
        return '<div class="summary-box">Analyze a video to inspect detected chapters and speech presence intervals.</div>'

    total_dur = max(0.1, float(analysis["metadata"].get("duration_sec", 1.0)))
    chapters = recs["chapters"]
    speech_intervals = analysis.get("speech", {}).get("speech_intervals", [])

    seg_html = []
    for ch in chapters:
        cid = int(ch["chapter_id"])
        s = float(ch["start_sec"])
        e = float(ch["end_sec"])
        width_pct = max(8.0, ((e - s) / total_dur) * 100.0)
        chosen_id = chapter_track_map.get(cid)
        chosen_title = next(
            (t["title"] for t in ch.get("top_k_tracks", []) if t["track_id"] == chosen_id),
            "Unassigned",
        )
        active_cls = "active" if cid == int(active_chapter_id) else ""
        extra = []
        if ch.get("occasion_lock"):
            extra.append(f"Lock: {ch['occasion_lock']}")
        if ch.get("has_suspense_hold"):
            extra.append("Suspense")
        extra_str = f" · {' | '.join(extra)}" if extra else ""

        seg_html.append(
            f'<div class="chapter-seg {active_cls}" style="flex: {width_pct:.2f} 1 0;">'
            f'<div class="chapter-seg-time">Ch {cid + 1} · {fmt_time(s)}–{fmt_time(e)}</div>'
            f'<div class="chapter-seg-mood">{html.escape(str(ch.get("detected_mood", "—")))}{html.escape(extra_str)}</div>'
            f'<div class="chapter-seg-track">♪ {html.escape(str(chosen_title))}</div>'
            f'</div>'
        )

    speech_blocks = []
    for s_iv, e_iv in speech_intervals:
        left_pct = max(0.0, min(100.0, (float(s_iv) / total_dur) * 100.0))
        w_pct = max(0.6, min(100.0 - left_pct, ((float(e_iv) - float(s_iv)) / total_dur) * 100.0))
        speech_blocks.append(
            f'<div class="speech-block" style="left:{left_pct:.2f}%; width:{w_pct:.2f}%;" '
            f'title="Speech presence {fmt_time(s_iv)}–{fmt_time(e_iv)}"></div>'
        )

    speech_label = (
        f"Detected speech presence timing ({len(speech_intervals)} interval(s))"
        if speech_intervals
        else "No speech presence intervals detected"
    )

    return f"""
    <div class="timeline-wrap">
        <div class="timeline-track-label">
            <span>Chapter Timeline ({len(chapters)} segment(s))</span>
            <span>0:00 → {fmt_time(total_dur)}</span>
        </div>
        <div class="chapter-bar">{"".join(seg_html)}</div>
        <div class="timeline-track-label" style="margin-bottom:4px;">
            <span style="color: var(--status-speech);">{html.escape(speech_label)}</span>
            <span>Amber markers indicate voice activity only</span>
        </div>
        <div class="speech-lane">{"".join(speech_blocks)}</div>
    </div>
    """


def render_export_confirmation_html(res: dict[str, Any] | None) -> str:
    if not res:
        return ""
    audio_mode = (
        "Replaced original audio (BGM only)"
        if not res.get("has_original_audio", False)
        else f"Retained original audio · up to {res.get('max_duck_db', 0):g} dB of ducking"
    )
    loudness = res.get("program_lufs")
    target = res.get("program_target_lufs")
    loudness_text = f"{loudness:g} LUFS (target {target:g} LUFS)" if loudness is not None and target is not None else "Unavailable"
    if res.get("program_peak_limited"):
        loudness_text += " · true-peak headroom preserved"
    transitions = res.get("transitions", [])
    tr_text = (
        ", ".join(f"{t['type']} ({t['duration_sec']}s)" for t in transitions)
        if transitions
        else "Single continuous track"
    )
    return f"""
    <div class="status-banner success">
        <div style="font-weight:700; margin-bottom:4px; color: var(--status-success);">
            Mastered video exported
        </div>
        <div><strong>File:</strong> <code>{html.escape(str(res.get("output_video", "")))}</code></div>
        <div>
            <strong>Audio mix:</strong> {html.escape(audio_mode)} ·
            <strong>Program loudness:</strong> {html.escape(loudness_text)}
        </div>
        <div>
            <strong>Transitions:</strong> {html.escape(tr_text)} ·
            <strong>Mastering time:</strong> {float(res.get("mastering_latency_ms", 0.0)) / 1000.0:.2f}s
        </div>
    </div>
    """