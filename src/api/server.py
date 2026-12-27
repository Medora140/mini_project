from __future__ import annotations

import mimetypes
import asyncio
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.common.config import PROJECT_ROOT, load_config
from src.ui.controller import EngineController
from src.video_engine.media_loader import probe_video

SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi"}
TOP_K = 3
CONFIG = load_config()
CACHE_ROOT = Path(CONFIG["resolved_paths"]["cache_dir"]).resolve()
SESSION_ROOT = CACHE_ROOT / "web_sessions"
EXPORT_ROOT = PROJECT_ROOT / "data" / "exports"


@dataclass
class StudioSession:
    session_id: str
    video_path: Path | None = None
    video_name: str | None = None
    video_revision: str | None = None
    analysis: dict[str, Any] | None = None
    recommendations: dict[str, Any] | None = None
    mode: Literal["single_song", "multi_song"] = "single_song"
    recent_ids: tuple[str, ...] = ()
    single_track_id: str | None = None
    chapter_track_map: dict[int, str] = field(default_factory=dict)
    active_chapter: int = 0
    job: dict[str, Any] = field(default_factory=lambda: {
        "id": None, "kind": None, "status": "idle", "progress": 0.0, "message": "Ready"
    })
    export_path: Path | None = None
    export_result: dict[str, Any] | None = None


class AnalyzeRequest(BaseModel):
    keep_original_audio: bool = False
    use_cache: bool = True


class RecommendationRequest(BaseModel):
    keep_original_audio: bool = False
    valence_offset: float = Field(default=0.0, ge=-1.0, le=1.0)
    arousal_offset: float = Field(default=0.0, ge=-1.0, le=1.0)


class ModeRequest(BaseModel):
    mode: Literal["single_song", "multi_song"]
    active_chapter: int | None = Field(default=None, ge=0)


class TrackSelectionRequest(BaseModel):
    track_id: str
    chapter_id: int | None = Field(default=None, ge=0)


class MusicGenRequest(BaseModel):
    duration_sec: float = Field(default=12.0, ge=6.0, le=20.0)
    hint: str = Field(default="", max_length=400)


class MixSettings(BaseModel):
    keep_original_audio: bool = False
    bgm_gain_db: float = Field(default=0.0, ge=-12.0, le=6.0)
    speech_ducking: bool = True
    speech_duck_strength: float = Field(default=1.0, ge=0.0, le=1.5)
    crossfade_sec: float = Field(default=1.5, ge=0.1, le=4.0)
    clean_fade_sec: float = Field(default=0.8, ge=0.0, le=4.0)
    crossfade_max_bpm_diff_pct: float = Field(default=0.12, ge=0.01, le=0.5)


class ExportRequest(BaseModel):
    filename: str | None = Field(default=None, max_length=120)
    mix: MixSettings = Field(default_factory=MixSettings)


_sessions: dict[str, StudioSession] = {}
_session_lock = threading.RLock()
_controller: EngineController | None = None
_controller_lock = threading.Lock()
_jobs = ThreadPoolExecutor(max_workers=1, thread_name_prefix="video-bgm-api")

app = FastAPI(
    title="Video BGM Engine API",
    version="1.0.0",
    description="HTTP bridge to the existing video analysis, recommendation, MusicGen and mastering controller.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173", "http://127.0.0.1:5173",
        "http://localhost:4173", "http://127.0.0.1:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


if (PROJECT_ROOT / "frontend" / "public" / "images").is_dir():
    app.mount(
        "/images",
        StaticFiles(directory=str(PROJECT_ROOT / "frontend" / "public" / "images")),
        name="hero-media",
    )


@app.on_event("shutdown")
def shutdown_resources() -> None:
    _jobs.shutdown(wait=False, cancel_futures=True)
    if _controller is not None:
        _controller.close()


def _get_controller() -> EngineController:
    global _controller
    with _controller_lock:
        if _controller is None:
            _controller = EngineController()
        return _controller


def _get_session(session_id: str) -> StudioSession:
    with _session_lock:
        state = _sessions.get(session_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Studio session not found. Create a new session.")
    return state


def _job_is_running(state: StudioSession) -> bool:
    return state.job.get("status") in {"queued", "running"}


def _invalidate_export(state: StudioSession) -> None:
    if _job_is_running(state):
        raise HTTPException(status_code=409, detail="Wait for the current operation to finish.")
    state.export_path = None
    state.export_result = None


def _update_job(
    session_id: str,
    job_id: str,
    *,
    progress: float | None = None,
    message: str | None = None,
    status: str | None = None,
) -> None:
    with _session_lock:
        state = _sessions.get(session_id)
        if state is None or state.job.get("id") != job_id:
            return
        if progress is not None:
            state.job["progress"] = max(0.0, min(1.0, float(progress)))
        if message is not None:
            state.job["message"] = message
        if status is not None:
            state.job["status"] = status


def _launch_job(
    state: StudioSession,
    kind: str,
    task: Callable[[StudioSession, str], None],
) -> dict[str, Any]:
    with _session_lock:
        if _job_is_running(state):
            raise HTTPException(status_code=409, detail="Another engine operation is already running for this session.")
        job_id = uuid4().hex
        state.job = {
            "id": job_id,
            "kind": kind,
            "status": "queued",
            "progress": 0.0,
            "message": "Queued for the local engine",
        }

    def runner() -> None:
        _update_job(state.session_id, job_id, status="running")
        try:
            task(state, job_id)
            _update_job(state.session_id, job_id, progress=1.0, status="complete")
        except Exception as exc:  # Keep failures visible to the browser without killing the API worker.
            _update_job(state.session_id, job_id, message=str(exc), status="failed")

    _jobs.submit(runner)
    return dict(state.job)


def _initial_mode(recommendations: dict[str, Any]) -> Literal["single_song", "multi_song"]:
    if recommendations.get("recommended_mode") == "multi_song" and len(recommendations.get("chapters", [])) > 1:
        return "multi_song"
    return "single_song"


def _recommended_track_ids(recommendations: dict[str, Any], mode: str, chapter_id: int) -> set[str]:
    if mode == "multi_song":
        chapters = recommendations.get("chapters", [])
        if 0 <= chapter_id < len(chapters):
            return {str(item["track_id"]) for item in chapters[chapter_id].get("top_k_tracks", [])}
        return set()
    return {str(item["track_id"]) for item in recommendations.get("single_song_top_k", [])}


def _narrative_summary(analysis: dict[str, Any] | None, recommendations: dict[str, Any] | None) -> str | None:
    if not analysis or not recommendations:
        return None
    profile = analysis.get("single_song_profile", {})
    chapters = recommendations.get("chapters", [])
    moods = list(dict.fromkeys(str(ch.get("detected_mood", "")).strip() for ch in chapters if ch.get("detected_mood")))
    cues = profile.get("visual_cues") or recommendations.get("single_song_query_tags", [])
    cue_text = ", ".join(str(tag).replace("_", " ") for tag in list(cues)[:3])
    speech = float(recommendations.get("speech_ratio", 0.0))
    sections = []
    if moods:
        sections.append("The cut moves through " + ", ".join(moods[:3]) + ".")
    if cue_text:
        sections.append("Visual and pacing cues include " + cue_text + ".")
    if recommendations.get("has_audio", analysis.get("metadata", {}).get("has_audio", False)):
        sections.append(f"Voice activity spans about {speech * 100:.0f}% of the runtime.")
    else:
        sections.append("The source video has no audio track.")
    return " ".join(sections)


def _snapshot(state: StudioSession) -> dict[str, Any]:
    with _session_lock:
        video_path = state.video_path
        export_path = state.export_path
        analysis = state.analysis
        recommendations = state.recommendations
        return {
            "session_id": state.session_id,
            "video_name": state.video_name or (video_path.name if video_path else None),
            "video_url": (
                f"/api/sessions/{state.session_id}/video?v={state.video_revision or video_path.stat().st_mtime_ns}"
                if video_path and video_path.is_file() else None
            ),
            "analysis": analysis,
            "narrative_summary": _narrative_summary(analysis, recommendations),
            "recommendations": recommendations,
            "mode": state.mode,
            "single_track_id": state.single_track_id,
            "chapter_track_map": {str(k): v for k, v in state.chapter_track_map.items()},
            "active_chapter": state.active_chapter,
            "job": dict(state.job),
            "export_url": (
                f"/api/sessions/{state.session_id}/export?v={export_path.stat().st_mtime_ns}"
                if export_path and export_path.is_file() else None
            ),
            "download_url": (
                f"/api/sessions/{state.session_id}/export/download?v={export_path.stat().st_mtime_ns}"
                if export_path and export_path.is_file() else None
            ),
            "export_result": state.export_result,
        }


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "engine_initialized": _controller is not None}


@app.post("/api/sessions")
def create_session() -> dict[str, Any]:
    session_id = uuid4().hex
    state = StudioSession(session_id=session_id)
    with _session_lock:
        _sessions[session_id] = state
    (SESSION_ROOT / session_id / "uploads").mkdir(parents=True, exist_ok=True)
    return _snapshot(state)


@app.delete("/api/sessions/{session_id}")
def discard_session(session_id: str) -> dict[str, bool]:
    with _session_lock:
        state = _get_session(session_id)
        if _job_is_running(state):
            raise HTTPException(status_code=409, detail="Wait for the current operation to finish.")
        uploads = SESSION_ROOT / session_id / "uploads"
        if state.video_path and state.video_path.parent == uploads and state.video_path.name.startswith("source-"):
            try:
                state.video_path.unlink(missing_ok=True)
            except OSError as exc:
                raise HTTPException(status_code=409, detail="Close the video preview and retry.") from exc
        del _sessions[session_id]
        for folder in (uploads, uploads.parent):
            try:
                folder.rmdir()  # Remove empty folders only.
            except OSError:
                pass
    return {"discarded": True}


@app.get("/api/sessions/{session_id}/state")
def get_state(session_id: str) -> dict[str, Any]:
    return _snapshot(_get_session(session_id))


@app.post("/api/sessions/{session_id}/upload")
async def upload_video(session_id: str, file: UploadFile = File(...)) -> dict[str, Any]:
    state = _get_session(session_id)
    extension = Path(file.filename or "").suffix.lower()
    if extension not in SUPPORTED_VIDEO_EXTENSIONS:
        raise HTTPException(status_code=415, detail="Supported video types: MP4, MOV, MKV and AVI.")

    revision = uuid4().hex
    dest_dir = SESSION_ROOT / session_id / "uploads"
    dest_dir.mkdir(parents=True, exist_ok=True)
    staged_path = dest_dir / f".upload-{revision}.part"
    dest_path = dest_dir / f"source-{revision}{extension}"
    with _session_lock:
        if _job_is_running(state):
            raise HTTPException(status_code=409, detail="Wait for the current engine operation to finish before replacing the video.")
        previous_job = dict(state.job)
        state.job = {
            "id": revision,
            "kind": None,
            "status": "running",
            "progress": 0.0,
            "message": "Uploading video",
        }

    byte_count = 0
    try:
        with staged_path.open("wb") as target:
            while chunk := await file.read(1024 * 1024):
                target.write(chunk)
                byte_count += len(chunk)
        if byte_count == 0:
            raise HTTPException(status_code=400, detail="The uploaded video is empty.")
        try:
            await asyncio.to_thread(probe_video, staged_path)
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=422, detail="Invalid video. Previous upload retained.") from exc
        os.replace(staged_path, dest_path)
    except Exception:
        staged_path.unlink(missing_ok=True)
        with _session_lock:
            if state.job.get("id") == revision:
                state.job = previous_job
        raise
    finally:
        await file.close()

    old_path: Path | None
    with _session_lock:
        old_path = state.video_path
        state.video_path = dest_path.resolve()
        state.video_name = Path(file.filename or "").name or dest_path.name
        state.video_revision = revision
        previous = [state.single_track_id, *state.chapter_track_map.values(), *state.recent_ids]
        state.recent_ids = tuple(dict.fromkeys(t for t in previous if t))[:8]
        state.analysis = None
        state.recommendations = None
        state.mode = "single_song"
        state.single_track_id = None
        state.chapter_track_map.clear()
        state.active_chapter = 0
        state.export_path = None
        state.export_result = None
        state.job = {"id": None, "kind": None, "status": "idle", "progress": 0.0, "message": "Video uploaded"}

    # Versioned filenames prevent a browser from reusing bytes from an earlier upload.
    # Remove prior source files when possible; an active Windows media handle may defer cleanup.
    for stale_path in dest_dir.glob("source*"):
        if stale_path != dest_path:
            try:
                stale_path.unlink(missing_ok=True)
            except OSError:
                pass
    if old_path and old_path.parent == dest_dir and old_path != dest_path:
        try:
            old_path.unlink(missing_ok=True)
        except OSError:
            pass
    return _snapshot(state)


@app.get("/api/sessions/{session_id}/video")
def source_video(session_id: str, v: str | None = None) -> FileResponse:
    state = _get_session(session_id)
    if v and state.video_revision and v != state.video_revision:
        raise HTTPException(status_code=410, detail="This uploaded video has been replaced.")
    if not state.video_path or not state.video_path.is_file():
        raise HTTPException(status_code=404, detail="Upload a video first.")
    return FileResponse(
        state.video_path,
        media_type=mimetypes.guess_type(state.video_path.name)[0] or "video/mp4",
        headers={
            "Content-Disposition": f'inline; filename="{state.video_path.name}"',
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


@app.post("/api/sessions/{session_id}/analyze", status_code=202)
def analyze_video(session_id: str, request: AnalyzeRequest) -> dict[str, Any]:
    state = _get_session(session_id)
    if not state.video_path or not state.video_path.is_file():
        raise HTTPException(status_code=400, detail="Upload a video before analysis.")

    def task(target: StudioSession, job_id: str) -> None:
        _update_job(session_id, job_id, progress=0.08, message="Checking the video and SHA-256 analysis cache")
        controller = _get_controller()
        _update_job(session_id, job_id, progress=0.18, message="Analyzing speech, scene changes, color and motion")
        analysis, recommendations = controller.analyze_video(
            target.video_path,
            top_k=TOP_K,
            use_cache=request.use_cache, keep_original_audio=request.keep_original_audio,
            recent_ids=target.recent_ids,
        )
        _update_job(session_id, job_id, progress=0.92, message="Preparing global and chapter soundtrack matches")
        mode = _initial_mode(recommendations)
        single = recommendations.get("single_song_top_k", [])
        chapter_map = {
            int(chapter["chapter_id"]): str(chapter["top_k_tracks"][0]["track_id"])
            for chapter in recommendations.get("chapters", [])
            if chapter.get("top_k_tracks")
        }
        with _session_lock:
            target.export_path = target.export_result = None
            target.analysis = analysis
            target.recommendations = recommendations
            target.mode = mode
            target.single_track_id = str(single[0]["track_id"]) if single else None
            target.chapter_track_map = chapter_map
            target.active_chapter = 0
        _update_job(session_id, job_id, message="Analysis and recommendations are ready")

    job = _launch_job(state, "analysis", task)
    return {"job": job}


@app.post("/api/sessions/{session_id}/recommendations")
def rerank_recommendations(session_id: str, request: RecommendationRequest) -> dict[str, Any]:
    state = _get_session(session_id)
    if not state.analysis:
        raise HTTPException(status_code=400, detail="Analyze a video before steering recommendations.")
    analysis = state.analysis
    recommendations = _get_controller().rerank_with_sliders(
        analysis,
        valence_offset=request.valence_offset,
        arousal_offset=request.arousal_offset,
        keep_original_audio=request.keep_original_audio, recent_ids=state.recent_ids,
        top_k=TOP_K,
    )
    with _session_lock:
        if state.analysis is not analysis:
            raise HTTPException(status_code=409, detail="The video changed. Try again.")
        _invalidate_export(state)
        # A mix change should not discard a selected custom score.
        old = state.recommendations or {}
        def retain_custom(previous, current, selected):
            for track in previous:
                if track.get("rank") == 0 and track["track_id"] == selected:
                    current[:] = [track, *current[:TOP_K - 1]]
                    break
        retain_custom(old.get("single_song_top_k", []), recommendations["single_song_top_k"], state.single_track_id)
        for prev, new in zip(old.get("chapters", []), recommendations["chapters"]):
            retain_custom(prev["top_k_tracks"], new["top_k_tracks"], state.chapter_track_map.get(new["chapter_id"]))
        state.recommendations = recommendations
        global_ids = _recommended_track_ids(recommendations, "single_song", 0)
        if state.single_track_id not in global_ids:
            state.single_track_id = next(iter(recommendations.get("single_song_top_k", [])), {}).get("track_id")
        for chapter in recommendations.get("chapters", []):
            cid = int(chapter["chapter_id"])
            ids = _recommended_track_ids(recommendations, "multi_song", cid)
            if state.chapter_track_map.get(cid) not in ids and chapter.get("top_k_tracks"):
                state.chapter_track_map[cid] = str(chapter["top_k_tracks"][0]["track_id"])
    return _snapshot(state)


@app.post("/api/sessions/{session_id}/mode")
def set_mode(session_id: str, request: ModeRequest) -> dict[str, Any]:
    state = _get_session(session_id)
    if not state.recommendations:
        raise HTTPException(status_code=400, detail="Analyze a video before choosing a soundtrack mode.")
    chapter_count = len(state.recommendations.get("chapters", []))
    with _session_lock:
        if _job_is_running(state):
            raise HTTPException(status_code=409, detail="Wait for the current operation to finish.")
        if state.mode != request.mode:
            _invalidate_export(state)
        state.mode = request.mode
        if request.active_chapter is not None and chapter_count:
            state.active_chapter = min(request.active_chapter, chapter_count - 1)
        if request.mode == "multi_song" and chapter_count:
            state.active_chapter = min(state.active_chapter, chapter_count - 1)
            chapter = state.recommendations["chapters"][state.active_chapter]
            if not state.chapter_track_map.get(state.active_chapter) and chapter.get("top_k_tracks"):
                state.chapter_track_map[state.active_chapter] = str(chapter["top_k_tracks"][0]["track_id"])
        elif state.single_track_id is None and state.recommendations.get("single_song_top_k"):
            state.single_track_id = str(state.recommendations["single_song_top_k"][0]["track_id"])
    return _snapshot(state)


@app.post("/api/sessions/{session_id}/selection")
def select_track(session_id: str, request: TrackSelectionRequest) -> dict[str, Any]:
    state = _get_session(session_id)
    if not state.recommendations:
        raise HTTPException(status_code=400, detail="Analyze a video before selecting a track.")
    if state.mode == "single_song":
        valid = _recommended_track_ids(state.recommendations, "single_song", 0)
        if request.track_id not in valid:
            raise HTTPException(status_code=400, detail="Choose a track from the current global recommendations.")
        with _session_lock:
            _invalidate_export(state)
            state.single_track_id = request.track_id
    else:
        chapter_id = request.chapter_id if request.chapter_id is not None else state.active_chapter
        valid = _recommended_track_ids(state.recommendations, "multi_song", chapter_id)
        if request.track_id not in valid:
            raise HTTPException(status_code=400, detail="Choose a track recommended for the selected chapter.")
        with _session_lock:
            _invalidate_export(state)
            state.active_chapter = chapter_id
            state.chapter_track_map[chapter_id] = request.track_id
    return _snapshot(state)


@app.post("/api/sessions/{session_id}/custom-track", status_code=202)
def generate_custom_track(session_id: str, request: MusicGenRequest) -> dict[str, Any]:
    state = _get_session(session_id)
    if not state.analysis or not state.recommendations:
        raise HTTPException(status_code=400, detail="Analyze a video before generating a custom track.")

    def task(target: StudioSession, job_id: str) -> None:
        def report(message: str, progress: float) -> None:
            _update_job(session_id, job_id, progress=progress, message=message)

        profile = target.analysis
        cues = target.recommendations
        if target.mode == "multi_song" and cues["chapters"]:
            chapter = cues["chapters"][target.active_chapter]
            profile = {**profile, "single_song_profile": chapter}
            cues = {**cues, "single_song_query_tags": chapter["query_tags"],
                    "speech_ratio": chapter["speech_ratio"]}
        custom = _get_controller().generate_custom_track(
            analysis=profile,
            recommendations=cues,
            duration_sec=request.duration_sec,
            user_extra_prompt=request.hint,
            progress_cb=report,
        )
        with _session_lock:
            recommendations = target.recommendations
            if not recommendations:
                raise RuntimeError("Recommendations were cleared while MusicGen was running.")
            updated = {
                **recommendations,
                "single_song_top_k": [custom, *recommendations.get("single_song_top_k", [])][:TOP_K],
                "chapters": [dict(ch) for ch in recommendations.get("chapters", [])],
            }
            if target.mode == "multi_song" and updated["chapters"]:
                index = min(max(target.active_chapter, 0), len(updated["chapters"]) - 1)
                tracks = [custom, *updated["chapters"][index].get("top_k_tracks", [])][:TOP_K]
                updated["chapters"][index]["top_k_tracks"] = tracks
                target.chapter_track_map[index] = str(custom["track_id"])
            else:
                target.single_track_id = str(custom["track_id"])
            target.export_path = target.export_result = None
            target.recommendations = updated
        _update_job(session_id, job_id, message=f"Custom track ready: {custom['title']}")

    return {"job": _launch_job(state, "musicgen", task)}


@app.post("/api/sessions/{session_id}/export", status_code=202)
def export_video(session_id: str, request: ExportRequest) -> dict[str, Any]:
    state = _get_session(session_id)
    if not state.video_path or not state.video_path.is_file() or not state.analysis:
        raise HTTPException(status_code=400, detail="Upload and analyze a video before exporting.")
    if not state.recommendations:
        raise HTTPException(status_code=400, detail="Recommendations are unavailable. Analyze the video again.")
    if state.mode == "single_song" and not state.single_track_id:
        raise HTTPException(status_code=400, detail="Select a global soundtrack before exporting.")
    if state.mode == "multi_song":
        missing = [int(ch["chapter_id"]) for ch in state.recommendations.get("chapters", []) if not state.chapter_track_map.get(int(ch["chapter_id"]))]
        if missing:
            raise HTTPException(status_code=400, detail=f"Choose a soundtrack for chapter(s): {', '.join(str(i + 1) for i in missing)}.")

    source_stem = Path(state.video_name or state.video_path.stem).stem
    filename_stem = Path(request.filename or f"{source_stem}_bgm").stem
    filename_stem = re.sub(r"[^A-Za-z0-9._-]+", "-", filename_stem).strip(".-_")[:100] or "mastered-video"
    output_dir = EXPORT_ROOT

    mode = state.mode
    single_id = state.single_track_id
    chapter_map = dict(state.chapter_track_map)
    analysis = state.analysis
    video_path = state.video_path
    mix = request.mix.model_dump(exclude={"keep_original_audio"})

    def task(target: StudioSession, job_id: str) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"{filename_stem}.mp4"
        if output_path.exists():
            output_path = output_dir / f"{filename_stem}-{job_id}.mp4"
        _update_job(session_id, job_id, progress=0.12, message="Building the beat-locked chapter timeline")
        _update_job(session_id, job_id, progress=0.3, message="Mastering the soundtrack and muxing video with FFmpeg")
        result = _get_controller().export_mastered_video(
            video_path=video_path,
            analysis=analysis,
            mode=mode,
            selected_single_track_id=single_id,
            chapter_track_map=chapter_map,
            output_video_path=output_path,
            replace_original_audio=not request.mix.keep_original_audio,
            mastering_options=mix,
        )
        with _session_lock:
            target.export_path = Path(result["output_video"])
            target.export_result = result
        _update_job(session_id, job_id, progress=0.96, message="Export ready for preview and download")

    return {"job": _launch_job(state, "export", task)}


@app.get("/api/sessions/{session_id}/export")
def preview_export(session_id: str) -> FileResponse:
    state = _get_session(session_id)
    if not state.export_path or not state.export_path.is_file():
        raise HTTPException(status_code=404, detail="No mastered export is available yet.")
    return FileResponse(
        state.export_path,
        media_type="video/mp4",
        headers={
            "Content-Disposition": f'inline; filename="{state.export_path.name}"',
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


@app.get("/api/sessions/{session_id}/export/download")
def download_export(session_id: str) -> FileResponse:
    state = _get_session(session_id)
    if not state.export_path or not state.export_path.is_file():
        raise HTTPException(status_code=404, detail="No mastered export is available yet.")
    return FileResponse(
        state.export_path,
        media_type="video/mp4",
        filename=state.export_path.name,
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


@app.get("/api/tracks/{track_id}/audio")
def track_audio(track_id: str) -> FileResponse:
    path = _get_controller().get_track_filepath(track_id)
    if not path or not Path(path).is_file():
        raise HTTPException(status_code=404, detail="Audio preview for this track is unavailable.")
    audio_path = Path(path)
    media_type = mimetypes.guess_type(audio_path.name)[0] or "audio/wav"
    return FileResponse(
        audio_path,
        media_type=media_type,
        headers={"Content-Disposition": f'inline; filename="{audio_path.name}"'},
    )


frontend_dist = PROJECT_ROOT / "frontend" / "dist"
if frontend_dist.is_dir():
    app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")
