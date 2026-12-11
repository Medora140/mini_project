import atexit
import inspect
from pathlib import Path
from typing import Any

import gradio as gr

from src.common.config import PROJECT_ROOT
from src.ui.controller import EngineController
from src.ui.gradio_styles import (
    STUDIO_CSS,
    build_studio_theme,
    fmt_time,
    render_chapter_timeline_html,
    render_export_confirmation_html,
    render_hero_html,
    render_status_html,
    render_step_header,
    render_summary_html,
)

MODE_SINGLE_LABEL = "Single Song"
MODE_MULTI_LABEL = "Multi-Song Chapter Timeline"

TOP_K_RECOMMENDATIONS = 3
SUPPORTED_VIDEO_EXTS = [".mp4", ".mov", ".mkv", ".avi"]
TRACK_TABLE_HEADERS = ["Rank", "Title", "Score", "BPM", "Key", "Vocal Ratio", "Top Tags"]


def normalize_video_path(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, (str, Path)):
        s = str(val).strip()
        return s or None
    if isinstance(val, dict):
        for key in ("video", "path", "name"):
            if val.get(key):
                return str(val[key])
        return None
    if hasattr(val, "name") and val.name:
        return str(val.name)
    return None


def _active_track_list(
    recs: dict[str, Any] | None, mode_label: str, active_chapter_id: int
) -> list[dict[str, Any]]:
    if not recs:
        return []
    if mode_label == MODE_MULTI_LABEL and recs.get("chapters"):
        idx = max(0, min(int(active_chapter_id), len(recs["chapters"]) - 1))
        return list(recs["chapters"][idx].get("top_k_tracks", []))[:TOP_K_RECOMMENDATIONS]
    return list(recs.get("single_song_top_k", []))[:TOP_K_RECOMMENDATIONS]


def _tracks_to_table_rows(tracks: list[dict[str, Any]]) -> list[list[Any]]:
    rows: list[list[Any]] = []
    for idx, tr in enumerate(tracks[:TOP_K_RECOMMENDATIONS], start=1):
        tags = ", ".join(str(t).replace("_", " ") for t in tr.get("top_tags", [])[:5])
        rows.append(
            [
                int(tr.get("rank", idx)),
                str(tr.get("title", tr.get("track_id", ""))),
                round(float(tr.get("score", 0.0)), 3),
                round(float(tr.get("bpm", 0.0)), 1),
                str(tr.get("key", "—")),
                round(float(tr.get("vocal_ratio", 0.0)), 2),
                tags,
            ]
        )
    return rows


def _tracks_to_dropdown_choices(tracks: list[dict[str, Any]]) -> list[tuple[str, str]]:
    choices: list[tuple[str, str]] = []
    for idx, tr in enumerate(tracks[:TOP_K_RECOMMENDATIONS], start=1):
        rank = tr.get("rank", idx)
        title = str(tr.get("title", tr.get("track_id", "")))
        bpm = float(tr.get("bpm", 0.0))
        key = str(tr.get("key", "—"))
        score = float(tr.get("score", 0.0))
        label = f"#{rank} · {title}  ({bpm:.1f} BPM · {key} · score {score:.3f})"
        choices.append((label, str(tr["track_id"])))
    return choices


def _chapters_to_dropdown_choices(
    recs: dict[str, Any] | None, chapter_track_map: dict[int, str]
) -> list[tuple[str, int]]:
    if not recs or not recs.get("chapters"):
        return []
    choices: list[tuple[str, int]] = []
    for ch in recs["chapters"]:
        cid = int(ch["chapter_id"])
        s = fmt_time(ch["start_sec"])
        e = fmt_time(ch["end_sec"])
        mood = str(ch.get("detected_mood", "—"))
        chosen_id = chapter_track_map.get(cid)
        chosen_title = next(
            (t["title"] for t in ch.get("top_k_tracks", []) if t["track_id"] == chosen_id),
            "Unassigned",
        )
        occ = f" · Lock: {ch['occasion_lock']}" if ch.get("occasion_lock") else ""
        label = f"Chapter {cid + 1} ({s} – {e}) · {mood}{occ} → {chosen_title}"
        choices.append((label, cid))
    return choices


def _default_track_id(
    tracks: list[dict[str, Any]], preferred_id: str | None
) -> str | None:
    if not tracks:
        return None
    valid_ids = {str(t["track_id"]) for t in tracks}
    if preferred_id and str(preferred_id) in valid_ids:
        return str(preferred_id)
    return str(tracks[0]["track_id"])


def build_gradio_studio(
    controller: EngineController | None = None,
) -> tuple[gr.Blocks, EngineController]:
    ctrl = controller or EngineController()
    theme = build_studio_theme()

    blocks_kwargs: dict[str, Any] = {"title": "Video BGM Engine — Local-First Studio"}
    blocks_sig = inspect.signature(gr.Blocks.__init__)
    if "css" in blocks_sig.parameters:
        blocks_kwargs["css"] = STUDIO_CSS
    if "theme" in blocks_sig.parameters:
        blocks_kwargs["theme"] = theme

    with gr.Blocks(**blocks_kwargs) as demo:
        # Application States
        st_video_path = gr.State(None)
        st_analysis = gr.State(None)
        st_recs = gr.State(None)
        st_single_tid = gr.State(None)
        st_chapter_map = gr.State({})
        st_active_chapter = gr.State(0)

        # ---------------- HERO HEADER ----------------
        gr.HTML(render_hero_html())
        with gr.Row(elem_classes=["hero-action-row"]):
            btn_choose_video = gr.UploadButton(
                "Choose a video",
                file_types=SUPPORTED_VIDEO_EXTS,
                variant="primary",
                scale=0,
                elem_classes=["hero-cta"],
            )
            status_banner = gr.HTML(
                render_status_html(
                    "Ready. Choose a local video (.mp4, .mov, .mkv, .avi) to begin."
                ),
                scale=1,
            )

        # ---------------- MAIN TWO-COLUMN STUDIO ----------------
        with gr.Row(equal_height=False):
            # ===== LEFT COLUMN: VIDEO STAGE, SUMMARY & EXPORT =====
            with gr.Column(scale=5):
                with gr.Group(elem_classes=["studio-panel"]):
                    gr.HTML(
                        render_step_header(
                            "1", "Video Input & Analysis", ".mp4 · .mov · .mkv · .avi"
                        )
                    )
                    video_input = gr.Video(
                        label="Source Video",
                        sources=["upload"],
                        interactive=True,
                        height=310,
                    )
                    with gr.Row():
                        btn_analyze = gr.Button(
                            "Analyze video", variant="primary", interactive=False, scale=2
                        )
                        chk_use_cache = gr.Checkbox(
                            label="Use SHA-256 cache", value=True, scale=1
                        )
                    summary_html = gr.HTML(render_summary_html(None, None))

                with gr.Group(elem_classes=["studio-panel"]):
                    gr.HTML(
                        render_step_header(
                            "5",
                            "Master & Export Video",
                            "Beat-locked soundtrack and audio mix",
                        )
                    )
                    txt_export_name = gr.Textbox(
                        label="Output filename (optional)",
                        placeholder="Leave blank to auto-name in data/exports/",
                    )
                    keep_original_audio = gr.Checkbox(
                        label="Keep original audio", value=False,
                        info="Lower the soundtrack under speech and prominent foreground sounds.",
                    )
                    btn_export = gr.Button(
                        "Master & Export Video", variant="primary", interactive=False
                    )
                    export_status_html = gr.HTML("")
                    video_output = gr.Video(
                        label="Mastered Output Video",
                        interactive=False,
                        height=280,
                        visible=False,
                    )
                    file_download = gr.File(
                        label="Download Exported MP4",
                        interactive=False,
                        visible=False,
                    )

            # ===== RIGHT COLUMN: MODE, MOOD STEERING, CHAPTERS & TRACKS =====
            with gr.Column(scale=7):
                with gr.Group(elem_classes=["studio-panel"]):
                    gr.HTML(render_step_header("2", "Soundtrack Mode & Mood Steering"))
                    radio_mode = gr.Radio(
                        label="Playback Mode",
                        choices=[MODE_SINGLE_LABEL, MODE_MULTI_LABEL],
                        value=MODE_SINGLE_LABEL,
                    )
                    with gr.Row():
                        sl_valence = gr.Slider(
                            minimum=-1.0,
                            maximum=1.0,
                            value=0.0,
                            step=0.05,
                            label="Valence Shift  (Dark ← → Uplifting)",
                        )
                        sl_arousal = gr.Slider(
                            minimum=-1.0,
                            maximum=1.0,
                            value=0.0,
                            step=0.05,
                            label="Arousal Shift  (Calm ← → Intense)",
                        )
                    with gr.Row():
                        btn_reset_mood = gr.Button(
                            "Reset mood sliders", variant="secondary", scale=0
                        )
                        gr.HTML(
                            '<span style="color:var(--text-muted); font-size:12px;">'
                            "Drag sliders after analysis to re-rank instantly without re-running video models."
                            "</span>"
                        )

                # Chapter Timeline Panel (shown in Multi-Song Chapter mode)
                with gr.Group(elem_classes=["studio-panel"], visible=False) as grp_chapters:
                    gr.HTML(render_step_header("3", "Chapter Timeline & Speech Presence"))
                    chapter_timeline_html = gr.HTML(
                        render_chapter_timeline_html(None, None, {}, 0)
                    )
                    dd_chapter = gr.Dropdown(
                        label="Select chapter to assign its soundtrack",
                        choices=[],
                        value=None,
                        interactive=True,
                    )

                # Top-3 Recommendations & Audio Preview
                with gr.Group(elem_classes=["studio-panel"]):
                    gr.HTML(
                        render_step_header(
                            "4",
                            "Top-3 Recommended Soundtracks & Preview",
                            "Click any row or choose from dropdown",
                        )
                    )
                    dd_track = gr.Dropdown(
                        label="Selected Track",
                        choices=[],
                        value=None,
                        interactive=True,
                    )
                    tbl_tracks = gr.Dataframe(
                        headers=TRACK_TABLE_HEADERS,
                        value=[],
                        datatype=["number", "str", "number", "number", "str", "number", "str"],
                        interactive=False,
                        wrap=True,
                        elem_classes=["studio-table"],
                    )
                    audio_preview = gr.Audio(
                        label="Track Preview",
                        type="filepath",
                        interactive=False,
                    )

                # Optional Tier-2 Custom MusicGen Generation
                with gr.Accordion(
                    "Optional: Generate Custom AI Track (MusicGen-Small)",
                    open=False,
                ):
                    gr.HTML(
                        '<p style="color:var(--text-secondary); font-size:13px; margin:0 0 8px 0;">'
                        "Temporarily offloads video encoders from GPU VRAM, synthesizes a custom track "
                        "conditioned on your video’s detected cues and pacing, then restores vision models."
                        "</p>"
                    )
                    with gr.Row():
                        txt_musicgen_hint = gr.Textbox(
                            label="Optional style or instrument hint",
                            placeholder="e.g., warm solo acoustic piano, subtle strings",
                            scale=3,
                        )
                        sl_musicgen_dur = gr.Slider(
                            minimum=6,
                            maximum=20,
                            value=12,
                            step=2,
                            label="Duration (sec)",
                            scale=1,
                        )
                    btn_generate_custom = gr.Button(
                        "Generate Custom Track", variant="secondary", interactive=False
                    )
                    musicgen_status_html = gr.HTML("")

        # ---------------- INTERNAL VIEW SYNCHRONIZATION HELPER ----------------
        def _build_track_view_outputs(
            analysis: dict[str, Any] | None,
            recs: dict[str, Any] | None,
            mode_label: str,
            single_tid: str | None,
            chapter_map: dict[int, str],
            active_ch: int,
        ):
            is_multi = mode_label == MODE_MULTI_LABEL
            tracks = _active_track_list(recs, mode_label, active_ch)

            if is_multi:
                chosen_tid = _default_track_id(tracks, chapter_map.get(active_ch))
                if chosen_tid:
                    chapter_map = {**chapter_map, int(active_ch): chosen_tid}
            else:
                chosen_tid = _default_track_id(tracks, single_tid)
                single_tid = chosen_tid

            table_rows = _tracks_to_table_rows(tracks)
            dd_choices = _tracks_to_dropdown_choices(tracks)
            ch_choices = _chapters_to_dropdown_choices(recs, chapter_map)
            timeline_html = render_chapter_timeline_html(analysis, recs, chapter_map, active_ch)

            preview_path = ctrl.get_track_filepath(chosen_tid) if chosen_tid else None
            if preview_path and not Path(preview_path).exists():
                preview_path = None

            return (
                single_tid,
                chapter_map,
                gr.update(visible=is_multi),
                timeline_html,
                gr.update(choices=ch_choices, value=int(active_ch) if ch_choices else None),
                gr.update(choices=dd_choices, value=chosen_tid),
                table_rows,
                preview_path,
            )

        # ---------------- EVENT HANDLERS ----------------
        def on_video_selected(file_val: Any):
            vpath = normalize_video_path(file_val)
            if not vpath:
                return (
                    None,
                    None,
                    None,
                    None,
                    {},
                    0,
                    gr.update(value=None),
                    gr.update(interactive=False),
                    gr.update(interactive=False),
                    gr.update(interactive=False),
                    render_summary_html(None, None),
                    render_status_html("No video selected. Choose a local video file to begin."),
                    gr.update(visible=False),
                    render_chapter_timeline_html(None, None, {}, 0),
                    gr.update(choices=[], value=None),
                    gr.update(choices=[], value=None),
                    [],
                    None,
                    "",
                    gr.update(value=None, visible=False),
                    gr.update(value=None, visible=False),
                )

            name = Path(vpath).name
            return (
                vpath,
                None,
                None,
                None,
                {},
                0,
                gr.update(value=vpath),
                gr.update(interactive=True),
                gr.update(interactive=False),
                gr.update(interactive=False),
                render_summary_html(None, None),
                render_status_html(
                    f"Loaded '{name}'. Click 'Analyze video' to inspect visuals, pacing, and speech presence."
                ),
                gr.update(visible=False),
                render_chapter_timeline_html(None, None, {}, 0),
                gr.update(choices=[], value=None),
                gr.update(choices=[], value=None),
                [],
                None,
                "",
                gr.update(value=None, visible=False),
                gr.update(value=None, visible=False),
            )

        def on_video_player_uploaded(file_val: Any):
            """Syncs drag-and-drop directly onto gr.Video without re-setting video_input."""
            res = list(on_video_selected(file_val))
            res[6] = gr.update()
            return tuple(res)

        def on_analyze_video(
            vpath: str | None,
            valence_off: float,
            arousal_off: float,
            use_cache: bool,
            progress=gr.Progress(),
        ):
            if not vpath or not Path(vpath).exists():
                return (
                    None,
                    None,
                    None,
                    {},
                    0,
                    MODE_SINGLE_LABEL,
                    render_summary_html(None, None),
                    render_status_html("Choose a valid local video file first.", "warn"),
                    gr.update(visible=False),
                    render_chapter_timeline_html(None, None, {}, 0),
                    gr.update(choices=[], value=None),
                    gr.update(choices=[], value=None),
                    [],
                    None,
                    gr.update(interactive=False),
                    gr.update(interactive=False),
                )

            try:
                progress(0.15, desc="Probing stream, speech presence & motion pacing...")
                analysis, recs = ctrl.analyze_video(
                    vpath,
                    valence_offset=float(valence_off),
                    arousal_offset=float(arousal_off),
                    top_k=TOP_K_RECOMMENDATIONS,
                    use_cache=bool(use_cache),
                )
                progress(0.85, desc="Preparing Top-3 Single-Song and Chapter recommendations...")

                rec_mode = (
                    MODE_MULTI_LABEL
                    if (
                        recs.get("recommended_mode") == "multi_song"
                        and len(recs.get("chapters", [])) > 1
                    )
                    else MODE_SINGLE_LABEL
                )
                single_tid = (
                    str(recs["single_song_top_k"][0]["track_id"])
                    if recs.get("single_song_top_k")
                    else None
                )
                chapter_map = {
                    int(ch["chapter_id"]): str(ch["top_k_tracks"][0]["track_id"])
                    for ch in recs.get("chapters", [])
                    if ch.get("top_k_tracks")
                }
                active_ch = 0

                view_out = _build_track_view_outputs(
                    analysis, recs, rec_mode, single_tid, chapter_map, active_ch
                )
                progress(1.0, desc="Analysis complete")

                has_tracks = bool(
                    chapter_map and len(chapter_map) == len(recs.get("chapters", []))
                    if rec_mode == MODE_MULTI_LABEL else single_tid
                )
                status_msg = (
                    f"Analysis complete ({len(recs.get('chapters', []))} chapter(s), "
                    f"retrieval {recs.get('retrieval_latency_ms', 0.0):.1f} ms). "
                    f"Defaulted to {rec_mode}."
                )
                if not has_tracks:
                    status_msg = "No matching catalog soundtrack for this mode. Select another mode or generate a track."
                return (
                    analysis,
                    recs,
                    view_out[0],
                    view_out[1],
                    active_ch,
                    rec_mode,
                    render_summary_html(analysis, recs),
                    render_status_html(status_msg, "success" if has_tracks else "warn"),
                    view_out[2],
                    view_out[3],
                    view_out[4],
                    view_out[5],
                    view_out[6],
                    view_out[7],
                    gr.update(interactive=True),
                    gr.update(interactive=True),
                )
            except Exception as exc:
                return (
                    None,
                    None,
                    None,
                    {},
                    0,
                    MODE_SINGLE_LABEL,
                    render_summary_html(None, None),
                    render_status_html(f"Analysis failed: {exc}", "error"),
                    gr.update(visible=False),
                    render_chapter_timeline_html(None, None, {}, 0),
                    gr.update(choices=[], value=None),
                    gr.update(choices=[], value=None),
                    [],
                    None,
                    gr.update(interactive=False),
                    gr.update(interactive=False),
                )

        def on_mode_change(
            mode_label: str,
            analysis: dict[str, Any] | None,
            recs: dict[str, Any] | None,
            single_tid: str | None,
            chapter_map: dict[int, str],
            active_ch: int,
        ):
            if not analysis or not recs:
                return (
                    single_tid,
                    chapter_map,
                    gr.update(visible=(mode_label == MODE_MULTI_LABEL)),
                    render_chapter_timeline_html(None, None, {}, 0),
                    gr.update(choices=[], value=None),
                    gr.update(choices=[], value=None),
                    [],
                    None,
                )
            return _build_track_view_outputs(
                analysis, recs, mode_label, single_tid, chapter_map, active_ch
            )

        def on_mood_rerank(
            valence_off: float,
            arousal_off: float,
            analysis: dict[str, Any] | None,
            mode_label: str,
            single_tid: str | None,
            chapter_map: dict[int, str],
            active_ch: int,
        ):
            if not analysis:
                return (
                    None,
                    single_tid,
                    chapter_map,
                    gr.update(visible=(mode_label == MODE_MULTI_LABEL)),
                    render_chapter_timeline_html(None, None, {}, 0),
                    gr.update(choices=[], value=None),
                    gr.update(choices=[], value=None),
                    [],
                    None,
                    render_status_html("Analyze a video before steering mood.", "warn"),
                )

            try:
                recs = ctrl.rerank_with_sliders(
                    analysis,
                    valence_offset=float(valence_off),
                    arousal_offset=float(arousal_off),
                    top_k=TOP_K_RECOMMENDATIONS,
                )
                new_single = (
                    _default_track_id(recs.get("single_song_top_k", []), single_tid)
                )
                new_ch_map = {
                    int(ch["chapter_id"]): _default_track_id(
                        ch["top_k_tracks"], chapter_map.get(int(ch["chapter_id"]))
                    )
                    for ch in recs.get("chapters", [])
                    if ch.get("top_k_tracks")
                }
                view_out = _build_track_view_outputs(
                    analysis, recs, mode_label, new_single, new_ch_map, active_ch
                )
                msg = (
                    f"Re-ranked Top-{TOP_K_RECOMMENDATIONS} recommendations for Valence "
                    f"{valence_off:+.2f}, Arousal {arousal_off:+.2f} "
                    f"({recs.get('retrieval_latency_ms', 0.0):.1f} ms)."
                )
                return (
                    recs,
                    view_out[0],
                    view_out[1],
                    view_out[2],
                    view_out[3],
                    view_out[4],
                    view_out[5],
                    view_out[6],
                    view_out[7],
                    render_status_html(msg, "success"),
                )
            except Exception as exc:
                return (
                    None,
                    single_tid,
                    chapter_map,
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    render_status_html(f"Mood re-ranking failed: {exc}", "error"),
                )

        def on_reset_mood(
            analysis: dict[str, Any] | None,
            mode_label: str,
            single_tid: str | None,
            chapter_map: dict[int, str],
            active_ch: int,
        ):
            rerank_out = on_mood_rerank(
                0.0, 0.0, analysis, mode_label, single_tid, chapter_map, active_ch
            )
            return (0.0, 0.0, *rerank_out)

        def on_chapter_selected(
            selected_ch: int | None,
            analysis: dict[str, Any] | None,
            recs: dict[str, Any] | None,
            mode_label: str,
            single_tid: str | None,
            chapter_map: dict[int, str],
        ):
            ch_id = int(selected_ch) if selected_ch is not None else 0
            view_out = _build_track_view_outputs(
                analysis, recs, mode_label, single_tid, chapter_map, ch_id
            )
            return (ch_id, *view_out)

        def _assign_track(
            chosen_tid: str | None,
            analysis: dict[str, Any] | None,
            recs: dict[str, Any] | None,
            mode_label: str,
            single_tid: str | None,
            chapter_map: dict[int, str],
            active_ch: int,
        ):
            if not chosen_tid:
                return single_tid, chapter_map, gr.update(), gr.update(), gr.update(), None

            if mode_label == MODE_MULTI_LABEL:
                chapter_map = {**chapter_map, int(active_ch): str(chosen_tid)}
            else:
                single_tid = str(chosen_tid)

            ch_choices = _chapters_to_dropdown_choices(recs, chapter_map)
            timeline_html = render_chapter_timeline_html(analysis, recs, chapter_map, active_ch)
            preview_path = ctrl.get_track_filepath(str(chosen_tid))
            if preview_path and not Path(preview_path).exists():
                preview_path = None

            return (
                single_tid,
                chapter_map,
                timeline_html,
                gr.update(choices=ch_choices, value=int(active_ch) if ch_choices else None),
                gr.update(value=str(chosen_tid)),
                preview_path,
            )

        def on_track_dropdown_pick(
            chosen_tid: str | None,
            analysis: dict[str, Any] | None,
            recs: dict[str, Any] | None,
            mode_label: str,
            single_tid: str | None,
            chapter_map: dict[int, str],
            active_ch: int,
        ):
            return _assign_track(
                chosen_tid, analysis, recs, mode_label, single_tid, chapter_map, active_ch
            )

        def on_table_row_click(
            evt: gr.SelectData,
            analysis: dict[str, Any] | None,
            recs: dict[str, Any] | None,
            mode_label: str,
            single_tid: str | None,
            chapter_map: dict[int, str],
            active_ch: int,
        ):
            tracks = _active_track_list(recs, mode_label, active_ch)
            row_idx = evt.index[0] if isinstance(evt.index, (list, tuple)) else int(evt.index)
            if row_idx < 0 or row_idx >= len(tracks):
                return single_tid, chapter_map, gr.update(), gr.update(), gr.update(), gr.update()
            chosen_tid = str(tracks[row_idx]["track_id"])
            return _assign_track(
                chosen_tid, analysis, recs, mode_label, single_tid, chapter_map, active_ch
            )

        def on_generate_custom(
            extra_hint: str,
            dur_sec: float,
            analysis: dict[str, Any] | None,
            recs: dict[str, Any] | None,
            mode_label: str,
            single_tid: str | None,
            chapter_map: dict[int, str],
            active_ch: int,
            progress=gr.Progress(),
        ):
            if not analysis or not recs:
                return (
                    recs,
                    single_tid,
                    chapter_map,
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    render_status_html("Analyze a video before generating a custom track.", "warn"),
                )

            try:
                def _cb(msg: str, frac: float) -> None:
                    progress(float(frac), desc=msg)

                custom_track = ctrl.generate_custom_track(
                    analysis=analysis,
                    recommendations=recs,
                    duration_sec=float(dur_sec),
                    user_extra_prompt=str(extra_hint or ""),
                    progress_cb=_cb,
                )

                updated_recs = {
                    **recs,
                    "single_song_top_k": [
                        custom_track,
                        *recs.get("single_song_top_k", []),
                    ][:TOP_K_RECOMMENDATIONS],
                    "chapters": [dict(c) for c in recs.get("chapters", [])],
                }

                if mode_label == MODE_MULTI_LABEL and updated_recs["chapters"]:
                    idx = max(0, min(int(active_ch), len(updated_recs["chapters"]) - 1))
                    ch_tracks = [
                        custom_track,
                        *updated_recs["chapters"][idx].get("top_k_tracks", []),
                    ][:TOP_K_RECOMMENDATIONS]
                    updated_recs["chapters"][idx]["top_k_tracks"] = ch_tracks
                    chapter_map = {**chapter_map, int(idx): str(custom_track["track_id"])}
                else:
                    single_tid = str(custom_track["track_id"])

                view_out = _build_track_view_outputs(
                    analysis, updated_recs, mode_label, single_tid, chapter_map, active_ch
                )
                msg = f"Custom track ready and selected: {custom_track['title']} ({custom_track['bpm']} BPM)."
                return (
                    updated_recs,
                    view_out[0],
                    view_out[1],
                    view_out[2],
                    view_out[3],
                    view_out[4],
                    view_out[5],
                    view_out[6],
                    view_out[7],
                    render_status_html(msg, "success"),
                )
            except Exception as exc:
                return (
                    recs,
                    single_tid,
                    chapter_map,
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    render_status_html(
                        f"Custom track generation failed: {exc}. "
                        "Your catalog recommendations remain ready to use.",
                        "error",
                    ),
                )

        def on_export_video(
            vpath: str | None,
            analysis: dict[str, Any] | None,
            mode_label: str,
            single_tid: str | None,
            chapter_map: dict[int, str],
            custom_filename: str,
            keep_original: bool = False,
            progress=gr.Progress(),
        ):
            if not vpath or not analysis:
                return (
                    render_status_html("Upload and analyze a video before exporting.", "warn"),
                    gr.update(value=None, visible=False),
                    gr.update(value=None, visible=False),
                )

            try:
                progress(0.20, desc="Building beat-locked mastering timeline...")
                mode_key = "single_song" if mode_label == MODE_SINGLE_LABEL else "multi_song"

                export_dir = PROJECT_ROOT / "data" / "exports"
                export_dir.mkdir(parents=True, exist_ok=True)
                raw_name = (custom_filename or "").strip()
                if raw_name:
                    safe_stem = Path(raw_name).stem
                    out_path = export_dir / f"{safe_stem}.mp4"
                else:
                    out_path = export_dir / f"{Path(vpath).stem}_bgm.mp4"

                progress(0.55, desc="Normalizing loudness and muxing via FFmpeg...")
                res = ctrl.export_mastered_video(
                    video_path=vpath,
                    analysis=analysis,
                    mode=mode_key,
                    selected_single_track_id=single_tid,
                    chapter_track_map=chapter_map,
                    output_video_path=out_path,
                    replace_original_audio=not keep_original,
                )
                progress(1.0, desc="Export complete")

                final_file = res["output_video"]
                return (
                    render_export_confirmation_html(res),
                    gr.update(value=final_file, visible=True),
                    gr.update(value=final_file, visible=True),
                )
            except Exception as exc:
                return (
                    render_status_html(f"Export failed: {exc}", "error"),
                    gr.update(value=None, visible=False),
                    gr.update(value=None, visible=False),
                )

        # ---------------- WIRING ----------------
        video_select_outputs = [
            st_video_path,
            st_analysis,
            st_recs,
            st_single_tid,
            st_chapter_map,
            st_active_chapter,
            video_input,
            btn_analyze,
            btn_export,
            btn_generate_custom,
            summary_html,
            status_banner,
            grp_chapters,
            chapter_timeline_html,
            dd_chapter,
            dd_track,
            tbl_tracks,
            audio_preview,
            export_status_html,
            video_output,
            file_download,
        ]

        btn_choose_video.upload(
            on_video_selected,
            inputs=[btn_choose_video],
            outputs=video_select_outputs,
        )
        video_input.upload(
            on_video_player_uploaded,
            inputs=[video_input],
            outputs=video_select_outputs,
        )
        video_input.clear(
            lambda: on_video_selected(None),
            inputs=[],
            outputs=video_select_outputs,
        )

        btn_analyze.click(
            on_analyze_video,
            inputs=[st_video_path, sl_valence, sl_arousal, chk_use_cache],
            outputs=[
                st_analysis,
                st_recs,
                st_single_tid,
                st_chapter_map,
                st_active_chapter,
                radio_mode,
                summary_html,
                status_banner,
                grp_chapters,
                chapter_timeline_html,
                dd_chapter,
                dd_track,
                tbl_tracks,
                audio_preview,
                btn_export,
                btn_generate_custom,
            ],
            concurrency_limit=1,
            concurrency_id="engine",
        )

        radio_mode.input(
            on_mode_change,
            inputs=[
                radio_mode,
                st_analysis,
                st_recs,
                st_single_tid,
                st_chapter_map,
                st_active_chapter,
            ],
            outputs=[
                st_single_tid,
                st_chapter_map,
                grp_chapters,
                chapter_timeline_html,
                dd_chapter,
                dd_track,
                tbl_tracks,
                audio_preview,
            ],
        )

        rerank_inputs = [
            sl_valence,
            sl_arousal,
            st_analysis,
            radio_mode,
            st_single_tid,
            st_chapter_map,
            st_active_chapter,
        ]
        rerank_outputs = [
            st_recs,
            st_single_tid,
            st_chapter_map,
            grp_chapters,
            chapter_timeline_html,
            dd_chapter,
            dd_track,
            tbl_tracks,
            audio_preview,
            status_banner,
        ]
        sl_valence.release(
            on_mood_rerank, inputs=rerank_inputs, outputs=rerank_outputs, concurrency_id="engine",
        )
        sl_arousal.release(
            on_mood_rerank, inputs=rerank_inputs, outputs=rerank_outputs, concurrency_id="engine",
        )

        btn_reset_mood.click(
            on_reset_mood,
            inputs=[st_analysis, radio_mode, st_single_tid, st_chapter_map, st_active_chapter],
            outputs=[sl_valence, sl_arousal, *rerank_outputs],
            concurrency_id="engine",
        )

        dd_chapter.input(
            on_chapter_selected,
            inputs=[dd_chapter, st_analysis, st_recs, radio_mode, st_single_tid, st_chapter_map],
            outputs=[
                st_active_chapter,
                st_single_tid,
                st_chapter_map,
                grp_chapters,
                chapter_timeline_html,
                dd_chapter,
                dd_track,
                tbl_tracks,
                audio_preview,
            ],
        )

        track_assign_outputs = [
            st_single_tid,
            st_chapter_map,
            chapter_timeline_html,
            dd_chapter,
            dd_track,
            audio_preview,
        ]
        dd_track.input(
            on_track_dropdown_pick,
            inputs=[
                dd_track,
                st_analysis,
                st_recs,
                radio_mode,
                st_single_tid,
                st_chapter_map,
                st_active_chapter,
            ],
            outputs=track_assign_outputs,
        )
        tbl_tracks.select(
            on_table_row_click,
            inputs=[
                st_analysis,
                st_recs,
                radio_mode,
                st_single_tid,
                st_chapter_map,
                st_active_chapter,
            ],
            outputs=track_assign_outputs,
        )

        btn_generate_custom.click(
            on_generate_custom,
            inputs=[
                txt_musicgen_hint,
                sl_musicgen_dur,
                st_analysis,
                st_recs,
                radio_mode,
                st_single_tid,
                st_chapter_map,
                st_active_chapter,
            ],
            outputs=[
                st_recs,
                st_single_tid,
                st_chapter_map,
                grp_chapters,
                chapter_timeline_html,
                dd_chapter,
                dd_track,
                tbl_tracks,
                audio_preview,
                musicgen_status_html,
            ],
            concurrency_limit=1,
            concurrency_id="engine",
        )

        btn_export.click(
            on_export_video,
            inputs=[
                st_video_path,
                st_analysis,
                radio_mode,
                st_single_tid,
                st_chapter_map,
                txt_export_name,
                keep_original_audio,
            ],
            outputs=[export_status_html, video_output, file_download],
            concurrency_limit=1,
            concurrency_id="engine",
        )

        # Expose handlers for unit testing without changing UI behavior
        demo._studio_handlers = {  # type: ignore[attr-defined]
            "on_video_selected": on_video_selected,
            "on_analyze_video": on_analyze_video,
            "on_mode_change": on_mode_change,
            "on_mood_rerank": on_mood_rerank,
            "on_chapter_selected": on_chapter_selected,
            "on_track_dropdown_pick": on_track_dropdown_pick,
            "on_generate_custom": on_generate_custom,
            "on_export_video": on_export_video,
        }

    return demo, ctrl


def launch_gradio_studio(
    server_name: str = "127.0.0.1",
    server_port: int = 7860,
    inbrowser: bool = True,
) -> None:
    demo, ctrl = build_gradio_studio()
    atexit.register(ctrl.close)

    data_dir = PROJECT_ROOT / "data"
    (data_dir / "exports").mkdir(parents=True, exist_ok=True)

    launch_kwargs: dict[str, Any] = {
        "server_name": server_name,
        "server_port": server_port,
        "inbrowser": inbrowser,
        "allowed_paths": [str(data_dir)],
    }
    # Support Gradio 6.x where theme/css moved to launch()
    launch_sig = inspect.signature(demo.launch)
    if "css" in launch_sig.parameters:
        launch_kwargs["css"] = STUDIO_CSS
    if "theme" in launch_sig.parameters:
        launch_kwargs["theme"] = build_studio_theme()

    demo.queue(default_concurrency_limit=2).launch(**launch_kwargs)


if __name__ == "__main__":
    launch_gradio_studio()