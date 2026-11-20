import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from src.common.config import load_config
from src.video_engine.media_loader import probe_video
from src.video_engine.motion_analyzer import analyze_video_motion
from src.video_engine.narrative_router import build_narrative_plan
from src.video_engine.vad_gatekeeper import analyze_speech
from src.video_engine.vision_models import WarmVisionManager


class VideoAnalysisPipeline:
    def __init__(self, config_path: Path | str | None = None):
        self.cfg = load_config(config_path)
        self.vision = WarmVisionManager(self.cfg)
        self.occasion_tags = [
            t for t, c in zip(self.vision.tags, self.vision.categories) if c == "occasion"
        ]
        self.cache_dir = Path(self.cfg["resolved_paths"]["cache_dir"])
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def analyze_video(
        self, video_path: Path | str, use_cache: bool = True
    ) -> dict[str, Any]:
        t_total = time.perf_counter()
        meta = probe_video(video_path)
        cache_file = self.cache_dir / f"{meta.sha256}.json"

        if use_cache and cache_file.exists():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            cached["cache_hit"] = True
            return cached

        t0 = time.perf_counter()
        vad = analyze_speech(
            video_path,
            meta.has_audio,
            meta.duration_sec,
            sr=int(self.cfg["video_engine"]["vad_sample_rate"]),
            closing_gap_sec=float(self.cfg["video_engine"]["vad_closing_gap_sec"]),
        )
        t_vad = time.perf_counter() - t0

        t1 = time.perf_counter()
        motion = analyze_video_motion(video_path, meta, self.cfg)
        t_motion = time.perf_counter() - t1

        t2 = time.perf_counter()
        enriched_windows = self.vision.extract_window_features(
            video_path, meta, motion["windows"]
        )
        t_vision = time.perf_counter() - t2

        t3 = time.perf_counter()
        narrative = build_narrative_plan(
            duration_sec=meta.duration_sec,
            enriched_windows=enriched_windows,
            motion_summary=motion,
            tag_order=self.vision.tags,
            occasion_tags=self.occasion_tags,
            cfg=self.cfg,
        )
        t_router = time.perf_counter() - t3

        result: dict[str, Any] = {
            "video_id": f"vid_{meta.sha256[:12]}",
            "cache_hit": False,
            "metadata": asdict(meta),
            "speech": vad,
            "recommended_mode": narrative["recommended_mode"],
            "single_song_profile": narrative["single_song_profile"],
            "chapters": narrative["chapters"],
            "suspense_events": narrative["suspense_events"],
            "telemetry": {
                "branch_a_backend": self.vision.branch_a_backend,
                "branch_a_model": self.vision.branch_a_model_id,
                "videomae_model": self.vision.videomae_id,
                "vram_allocated_gb": self.vision.vram_allocated_gb(),
                "timings_sec": {
                    "vad": round(t_vad, 3),
                    "decode_and_motion": round(t_motion, 3),
                    "vision_gpu": round(t_vision, 3),
                    "narrative_router": round(t_router, 3),
                    "total": round(time.perf_counter() - t_total, 3),
                },
            },
        }

        cache_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Pipeline B Stages 1-5 on an input video.")
    parser.add_argument("--video", required=True, help="Path to input video file")
    parser.add_argument("--no-cache", action="store_true", help="Ignore SHA-256 feature cache")
    args = parser.parse_args()

    pipe = VideoAnalysisPipeline()
    out = pipe.analyze_video(args.video, use_cache=not args.no_cache)
    print(json.dumps(
        {
            "video_id": out["video_id"],
            "cache_hit": out["cache_hit"],
            "recommended_mode": out["recommended_mode"],
            "chapters": [
                {
                    "id": c["chapter_id"],
                    "span": [c["start_sec"], c["end_sec"]],
                    "mood": c["detected_mood"],
                    "occasion_lock": c["occasion_lock"],
                    "target_bpm": c["target_bpm"],
                    "suspense_hold": c["has_suspense_hold"],
                }
                for c in out["chapters"]
            ],
            "suspense_events": out["suspense_events"],
            "telemetry": out["telemetry"],
        },
        indent=2,
    ))