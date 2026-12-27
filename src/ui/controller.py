# Keeps the PySide6 UI completely decoupled from PyTorch/Qdrant/FFmpeg internals and registers any custom MusicGen WAV into SQLite under indexed_status = 'CUSTOM' so Phase 5's build_mastering_plan masters it identically to catalog tracks without interfering with Qdrant reconciliation

import json
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from uuid import uuid4
from typing import Any, Callable

import librosa

from src.audio_worker.structure_analyzer import analyze_track_structure
from src.common.config import load_config
from src.common.db import TrackDB
from src.common.hashing import compute_sha256, track_id_from_sha256
from src.mastering.ffmpeg_master import render_mastered_video
from src.mastering.timeline_planner import build_mastering_plan
from src.retrieval.generative_fallback import build_musicgen_prompt
from src.retrieval.recommender import BGMRecommender
from src.video_engine.pipeline import VideoAnalysisPipeline


class EngineController:
    """Single facade for the UI and evaluation scripts across Pipelines A & B."""

    def __init__(self, config_path: Path | str | None = None):
        self.cfg = load_config(config_path)
        self.config_path = config_path
        self.video_pipeline: VideoAnalysisPipeline | None = None
        self._vision_lock = RLock()
        self._catalog_file = Path(self.cfg["resolved_paths"]["calibration_json"])
        self._catalog_revision = self._revision()
        self.recommender = BGMRecommender(config_path)
        self.db = TrackDB(self.cfg["resolved_paths"]["sqlite_db"])

    def _revision(self) -> int:
        try:
            return self._catalog_file.stat().st_mtime_ns
        except FileNotFoundError:
            return 0

    def _recommend(self, analysis: dict[str, Any], **options: Any) -> dict[str, Any]:
        # The importer publishes calibration atomically after both stores are ready.
        with self._vision_lock:
            revision = self._revision()
            if revision and revision != self._catalog_revision:
                try:
                    updated = BGMRecommender(self.config_path)
                except RuntimeError as exc:
                    if "Catalog busy" not in str(exc):
                        raise
                    # Keep serving the last snapshot until the writer releases its lock.
                else:
                    old, self.recommender = self.recommender, updated
                    self._catalog_revision = revision
                    old.close()
            return self.recommender.recommend_from_analysis(analysis, **options)

    def _ensure_vision_loaded(self) -> VideoAnalysisPipeline:
        if self.video_pipeline is None:
            self.video_pipeline = VideoAnalysisPipeline(self.config_path)
        return self.video_pipeline

    def close(self) -> None:
        self.recommender.close()
        self.db.close()

    def analyze_video(
        self,
        video_path: Path | str,
        valence_offset: float = 0.0,
        arousal_offset: float = 0.0,
        top_k: int = 10,
        use_cache: bool = True,
        keep_original_audio: bool = False,
        recent_ids: tuple[str, ...] = (),
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        with self._vision_lock:
            pipe = self._ensure_vision_loaded()
            analysis = pipe.analyze_video(video_path, use_cache=use_cache)
        recommendations = self._recommend(
            analysis,
            valence_slider_offset=valence_offset,
            arousal_slider_offset=arousal_offset,
            top_k=top_k, keep_original_audio=keep_original_audio, recent_ids=recent_ids,
        )
        return analysis, recommendations

    def rerank_with_sliders(
        self,
        analysis: dict[str, Any],
        valence_offset: float,
        arousal_offset: float,
        top_k: int = 10,
        keep_original_audio: bool = False,
        recent_ids: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        """Re-rank cached video features against the latest completed catalog."""
        return self._recommend(
            analysis,
            valence_slider_offset=valence_offset,
            arousal_slider_offset=arousal_offset,
            top_k=top_k, keep_original_audio=keep_original_audio, recent_ids=recent_ids,
        )

    def get_track_filepath(self, track_id: str) -> str | None:
        row = self.db.get_by_id(track_id)
        return row["filepath"] if row else None

    def _register_custom_wav(self, wav_path: Path, title: str, prompt: str) -> dict[str, Any]:
        sr = int(self.cfg["audio_worker"]["sample_rate"])
        y_mono, _ = librosa.load(str(wav_path), sr=sr, mono=True)
        struct = analyze_track_structure(y_mono, sr)
        sha = compute_sha256(wav_path)
        tid = track_id_from_sha256(sha)
        now = datetime.now(timezone.utc).isoformat()

        # Stored with indexed_status='CUSTOM' so Qdrant reconciler ignores it while mastering resolves it cleanly
        self.db.write(
            """
            INSERT INTO tracks (
                track_id, sha256, filepath, title, duration_sec, bpm, camelot_key,
                valence, arousal, vocal_ratio, integrated_lufs, energy_std, energy_arc_json,
                active_start_sec, active_end_sec, loop_body_start_sec, loop_body_end_sec,
                downbeats_json, top_tags_json, tag_scores_json, occasion,
                indexed_status, error_message, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'CUSTOM', NULL, ?)
            ON CONFLICT(track_id) DO UPDATE SET
                filepath = excluded.filepath,
                title = excluded.title,
                updated_at = excluded.updated_at
            """,
            (
                tid,
                sha,
                str(wav_path.resolve()),
                title,
                struct["duration_sec"],
                struct["bpm"],
                struct["camelot_key"],
                struct["valence"],
                struct["arousal"],
                0.0,
                struct["integrated_lufs"],
                struct["energy_std"],
                json.dumps(struct["energy_arc"]),
                struct["active_start_sec"],
                struct["active_end_sec"],
                struct["loop_body_start_sec"],
                struct["loop_body_end_sec"],
                json.dumps(struct["downbeats"]),
                json.dumps(["custom_ai", "instrumental"]),
                json.dumps({}),
                None,
                now,
            ),
        )
        return {
            "rank": 0,
            "track_id": tid,
            "title": title,
            "score": 1.0,
            "bpm": struct["bpm"],
            "key": struct["camelot_key"],
            "valence": struct["valence"],
            "arousal": struct["arousal"],
            "vocal_ratio": 0.0,
            "occasion": None,
            "top_tags": ["custom_ai", "musicgen"],
            "prompt": prompt,
        }

    def generate_custom_track(
        self,
        analysis: dict[str, Any],
        recommendations: dict[str, Any],
        duration_sec: float = 12.0,
        user_extra_prompt: str = "",
        progress_cb: Callable[[str, float], None] | None = None,
    ) -> dict[str, Any]:
        sp = analysis["single_song_profile"]
        prompt = build_musicgen_prompt(
            top_tags=recommendations.get("single_song_query_tags", []),
            target_bpm=float(sp["target_bpm"]),
            prefer_instrumental=(float(recommendations.get("speech_ratio", 0.0)) > 0.2),
            user_extra_prompt=user_extra_prompt,
        )
        out_dir = Path(self.cfg["resolved_paths"]["cache_dir"]) / "generated"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_wav = out_dir / f"{analysis['video_id']}_custom_{uuid4().hex}.wav"

        with self._vision_lock:
            vision_mgr = self.video_pipeline.loaded_vision if self.video_pipeline is not None else None
            try:
                self.recommender.musicgen.generate_custom_track(
                    prompt=prompt,
                    output_wav_path=out_wav,
                    duration_sec=duration_sec,
                    vision_manager=vision_mgr,
                    progress_cb=progress_cb,
                )
                return self._register_custom_wav(
                    out_wav, title=f"[AI Custom] {analysis['video_id']}", prompt=prompt
                )
            except Exception:
                out_wav.unlink(missing_ok=True)
                raise

    def export_mastered_video(
        self,
        video_path: Path | str,
        analysis: dict[str, Any],
        mode: str,
        selected_single_track_id: str | None,
        chapter_track_map: dict[int, str],
        output_video_path: Path | str,
        replace_original_audio: bool = True,
        mastering_options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        meta = analysis["metadata"]
        speech = analysis["speech"]

        if mode == "single_song":
            if not selected_single_track_id:
                raise ValueError("Please select a track for Single-Song mode.")
            selections = [
                {
                    "chapter_id": 0,
                    "start_sec": 0.0,
                    "end_sec": float(meta["duration_sec"]),
                    "track_id": selected_single_track_id,
                }
            ]
        elif mode == "multi_song":
            selections = []
            for ch in analysis["chapters"]:
                cid = int(ch["chapter_id"])
                tid = chapter_track_map.get(cid)
                if not tid:
                    raise ValueError(f"Missing track selection for Chapter {cid}.")
                selections.append(
                    {
                        "chapter_id": cid,
                        "start_sec": float(ch["start_sec"]),
                        "end_sec": float(ch["end_sec"]),
                        "track_id": tid,
                    }
                )

        else:
            raise ValueError(f"Unknown soundtrack mode: {mode}")

        plan = build_mastering_plan(
            video_duration_sec=float(meta["duration_sec"]),
            has_audio=bool(meta["has_audio"]),
            speech_ratio=float(speech.get("speech_ratio", 0.0)),
            speech_intervals=list(speech.get("speech_activity_intervals", speech.get("speech_intervals", []))),
            suspense_events=list(analysis.get("suspense_events", [])),
            chapter_selections=selections,
            db=self.db,
            cfg=self.cfg,
            replace_original_audio=replace_original_audio,
            mix_options=mastering_options,
        )
        return render_mastered_video(
            video_path=video_path,
            plan=plan,
            output_video_path=output_video_path,
            cfg=self.cfg,
        )