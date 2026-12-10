import argparse
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from src.common.artifacts import write_json_atomic
from src.common.config import load_config
from src.video_engine.media_loader import probe_video
from src.video_engine.motion_analyzer import analyze_video_motion
from src.video_engine.narrative_router import build_narrative_plan
from src.video_engine.vad_gatekeeper import analyze_speech
from src.video_engine.vision_models import WarmVisionManager


class VideoAnalysisPipeline:
    def __init__(self, config_path: Path | str | None = None):
        self.cfg = load_config(config_path)
        self._vision: WarmVisionManager | None = None
        self.cache_dir = Path(self.cfg["resolved_paths"]["cache_dir"])
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @property
    def vision(self) -> WarmVisionManager:
        if self._vision is None:
            self._vision = WarmVisionManager(self.cfg)
        return self._vision

    @property
    def loaded_vision(self) -> WarmVisionManager | None:
        return self._vision

    def _cache_signature(self) -> str:
        inputs = {
            "version": 5,
            "hardware": self.cfg["hardware"],
            "vision": self.cfg["video_engine"],
            "router": self.cfg["router"],
        }
        digest = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode())
        for key in ("canonical_tags_yaml", "kinetics_tag_map_json"):
            path = Path(self.cfg["resolved_paths"][key])
            if path.is_file():
                digest.update(path.read_bytes())
        return digest.hexdigest()

    def analyze_video(
        self, video_path: Path | str, use_cache: bool = True
    ) -> dict[str, Any]:
        t_total = time.perf_counter()
        meta = probe_video(video_path)
        cache_file = self.cache_dir / f"{meta.sha256}.json"

        if use_cache and cache_file.exists():
            try:
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                cached = None
            if isinstance(cached, dict) and cached.get("cache_signature") == self._cache_signature():
                cached["cache_hit"] = True
                cached["metadata"] = asdict(meta)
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
            occasion_tags=[
                tag for tag, cat in zip(self.vision.tags, self.vision.categories, strict=True)
                if cat == "occasion"
            ],
            cfg=self.cfg,
            tag_categories=dict(zip(self.vision.tags, self.vision.categories, strict=True)),
        )
        t_router = time.perf_counter() - t3

        result: dict[str, Any] = {
            "video_id": f"vid_{meta.sha256[:12]}",
            "cache_hit": False,
            "cache_signature": self._cache_signature(),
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

        write_json_atomic(cache_file, result)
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