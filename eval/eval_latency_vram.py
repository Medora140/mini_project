import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import psutil
import torch

from src.ui.controller import EngineController
from src.video_engine.media_loader import probe_video


def run_latency_vram_benchmark(
    video_path: Path | str | None = None,
    duration_sec: int = 30,
    out_path: Path | str = "eval/benchmark_report.json",
) -> dict[str, Any]:
    ctrl = EngineController()
    try:
        # Warm up GPU vision models once before timing
        _ = ctrl._ensure_vision_loaded().vision
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(0)

        with tempfile.TemporaryDirectory() as tmpdir:
            if video_path is None:
                test_vid = Path(tmpdir) / f"bench_{duration_sec}s_1080p.mp4"
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-v", "error",
                        "-f", "lavfi", "-i", f"testsrc2=size=1920x1080:rate=30:duration={duration_sec}",
                        "-f", "lavfi", "-i", f"sine=frequency=440:duration={duration_sec}",
                        "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest",
                        str(test_vid),
                    ],
                    check=True,
                )
            else:
                test_vid = Path(video_path)

            # Warm end-to-end uncached analysis + retrieval
            analysis, recs = ctrl.analyze_video(test_vid, use_cache=False)

            # Export mastered output
            out_mp4 = Path(tmpdir) / "bench_mastered.mp4"
            if not recs["single_song_top_k"]:
                raise ValueError("Benchmark input has no suitable catalog soundtrack.")
            top_tid = recs["single_song_top_k"][0]["track_id"]
            master_res = ctrl.export_mastered_video(
                video_path=test_vid,
                analysis=analysis,
                mode="single_song",
                selected_single_track_id=top_tid,
                chapter_track_map={},
                output_video_path=out_mp4,
            )

            out_meta = probe_video(out_mp4)
            drift_ms = round(abs(out_meta.duration_sec - analysis["metadata"]["duration_sec"]) * 1000.0, 2)

            peak_vram_gb = (
                round(torch.cuda.max_memory_allocated(0) / (1024**3), 3)
                if torch.cuda.is_available()
                else 0.0
            )
            ram_gb = round(psutil.Process().memory_info().rss / (1024**3), 3)

            timings = analysis["telemetry"]["timings_sec"]
            report = {
                "video_duration_sec": analysis["metadata"]["duration_sec"],
                "resolution": f"{analysis['metadata']['width']}x{analysis['metadata']['height']}",
                "branch_a_model": analysis["telemetry"]["branch_a_model"],
                "videomae_model": analysis["telemetry"]["videomae_model"],
                "peak_vram_gb": peak_vram_gb,
                "process_ram_gb": ram_gb,
                "stage_timings_sec": {
                    **timings,
                    "retrieval_sec": round(recs["retrieval_latency_ms"] / 1000.0, 4),
                    "mastering_sec": round(master_res["mastering_latency_ms"] / 1000.0, 3),
                },
                "mastering_qa": {
                    "duration_drift_ms": drift_ms,
                    "target_lufs": master_res["target_lufs"],
                    "measured_pre_duck_lufs": master_res["measured_pre_duck_lufs"],
                },
            }

        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    finally:
        ctrl.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark warm end-to-end latency & RTX 5060 VRAM.")
    parser.add_argument("--video", default=None, help="Optional video path (defaults to 30s 1080p synthetic)")
    parser.add_argument("--duration", type=int, default=30)
    parser.add_argument("--out", default="eval/benchmark_report.json")
    args = parser.parse_args()

    rep = run_latency_vram_benchmark(video_path=args.video, duration_sec=args.duration, out_path=args.out)
    print(json.dumps(rep, indent=2))