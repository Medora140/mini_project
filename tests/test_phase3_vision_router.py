import subprocess
from pathlib import Path

import numpy as np

from src.common.config import load_config
from src.video_engine.color_mood import compute_log_chroma_features
from src.video_engine.narrative_router import build_narrative_plan
from src.video_engine.pipeline import VideoAnalysisPipeline
from src.video_engine.vision_models import compute_peak_burst_timestamps


def test_color_mood_and_peak_burst_bounds():
    warm_bright = np.full((4, 64, 64, 3), [240, 180, 90], dtype=np.uint8)
    dark_cool = np.full((4, 64, 64, 3), [20, 30, 75], dtype=np.uint8)

    w_res = compute_log_chroma_features(warm_bright)
    d_res = compute_log_chroma_features(dark_cool)
    assert w_res["color_valence"] > d_res["color_valence"]
    assert w_res["warmth"] > d_res["warmth"]

    # Peak burst must stay strictly inside [w_start, w_end] even when peak is near edge
    ts = compute_peak_burst_timestamps(10.0, 18.0, peak_flow_sec=17.8, burst_sec=2.5, n_frames=16)
    assert len(ts) == 16
    assert ts[0] >= 10.0 and ts[-1] <= 18.0
    assert (ts[-1] - ts[0]) <= 2.51


def test_chapter_scoped_occasion_and_suspense_hold_guard():
    cfg = load_config()
    tag_order = ["happy", "sad", "tense", "suspenseful", "horror_thriller", "birthday", "wedding", "travel_vlog"]
    occasion_tags = ["birthday", "wedding", "travel_vlog"]

    # Scenario A: 60s vlog (0-20s travel, 20-40s birthday cake, 40-60s calm travel)
    windows_vlog = []
    for i in range(6):
        s, e = i * 10.0, (i + 1) * 10.0
        if i in (2, 3):  # 20s-40s birthday chapter
            scores = {"happy": 0.35, "birthday": 0.42, "wedding": 0.20, "travel_vlog": 0.18, "sad": 0.05}
            val, aro = 0.85, 0.70
        else:
            scores = {"happy": 0.25, "travel_vlog": 0.24, "birthday": 0.18, "wedding": 0.18, "sad": 0.10}
            val, aro = 0.10, -0.20
        windows_vlog.append(
            {
                "window_id": i,
                "start_sec": s,
                "end_sec": e,
                "mean_flow": 2.0,
                "peak_flow_sec": s + 5.0,
                "target_bpm": 115.0,
                "has_blackout": False,
                "has_hard_cut_start": False,
                "top_tags": scores,
                "all_tag_scores": scores,
                "valence": val,
                "arousal": aro,
            }
        )

    plan_vlog = build_narrative_plan(
        duration_sec=60.0,
        enriched_windows=windows_vlog,
        motion_summary={"global_mean_flow": 2.0, "global_target_bpm": 115.0, "energy_std": 0.2, "energy_arc": [0.5, 0.8, 0.5], "timeline": {}},
        tag_order=tag_order,
        occasion_tags=occasion_tags,
        cfg=cfg,
    )
    assert plan_vlog["recommended_mode"] == "multi_song"
    assert len(plan_vlog["chapters"]) == 3
    assert plan_vlog["chapters"][0]["occasion_lock"] is None
    assert plan_vlog["chapters"][1]["occasion_lock"] == "birthday"
    assert plan_vlog["chapters"][2]["occasion_lock"] is None

    # Scenario B: Thriller clip with blackout freeze in window 2 must set SUSPENSE_HOLD & block split
    windows_thriller = []
    for i in range(4):
        s, e = i * 10.0, (i + 1) * 10.0
        is_blackout = i == 2
        scores = {"tense": 0.40, "suspenseful": 0.38, "horror_thriller": 0.35, "sad": 0.10} if not is_blackout else {"sad": 0.35, "tense": 0.10}
        windows_thriller.append(
            {
                "window_id": i,
                "start_sec": s,
                "end_sec": e,
                "mean_flow": 0.05 if is_blackout else 3.0,
                "peak_flow_sec": s + 5.0,
                "target_bpm": 130.0,
                "has_blackout": is_blackout,
                "has_hard_cut_start": is_blackout,
                "top_tags": scores,
                "all_tag_scores": scores,
                "valence": -0.75,
                "arousal": -0.60 if is_blackout else 0.80,
            }
        )

    timeline_thriller = {
        "timestamps": [20.0, 21.0, 22.0, 23.0, 24.0],
        "flow": [0.02, 0.01, 0.01, 0.02, 4.5],
        "luma": [2.0, 1.0, 1.0, 2.0, 140.0],
    }
    plan_thriller = build_narrative_plan(
        duration_sec=40.0,
        enriched_windows=windows_thriller,
        motion_summary={"global_mean_flow": 2.3, "global_target_bpm": 130.0, "energy_std": 0.3, "energy_arc": [0.8, 0.2, 0.9], "timeline": timeline_thriller},
        tag_order=tag_order,
        occasion_tags=occasion_tags,
        cfg=cfg,
    )
    assert plan_thriller["windows"][2]["suspense_hold"] is True
    assert len(plan_thriller["chapters"]) == 1  # Split blocked by SUSPENSE_HOLD
    assert len(plan_thriller["suspense_events"]) == 1
    assert plan_thriller["suspense_events"][0]["reveal_sec"] == 24.0


def test_gpu_vision_pipeline_vram_and_caching(tmp_path: Path):
    vid = tmp_path / "phase3_test_12s.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=640x360:rate=24:duration=12",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            str(vid),
        ],
        check=True,
    )

    pipe = VideoAnalysisPipeline()
    out1 = pipe.analyze_video(vid, use_cache=False)
    out2 = pipe.analyze_video(vid, use_cache=True)

    tel = out1["telemetry"]
    print(f"\n[Phase 3 GPU Telemetry] {tel}")

    assert out1["cache_hit"] is False
    assert out2["cache_hit"] is True
    assert tel["vram_allocated_gb"] <= 4.8
    assert len(out1["chapters"]) >= 1
    assert len(out1["single_song_profile"]["top_tags"]) == 10

    # Verify clean CPU offload + GPU restore hook for Phase 4 lazy MusicGen
    pipe.vision.offload_to_cpu()
    vram_offloaded = pipe.vision.vram_allocated_gb()
    pipe.vision.restore_to_gpu()
    print(f"[Phase 3 Offload] VRAM offloaded={vram_offloaded:.3f} GB | restored={pipe.vision.vram_allocated_gb():.3f} GB")
    assert vram_offloaded < 0.25