# This generates synthetic MP4 fixtures locally (a 60s 1080p multi-scene clip, a silent clip, and a thriller blackout clip) so you can benchmark real latency, RAM usage, window clamping, blackout detection, and VAD morphological closing right now

import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import psutil

from src.common.config import load_config
from src.video_engine.media_loader import probe_video, sample_frames_at_timestamps
from src.video_engine.motion_analyzer import (
    analyze_video_motion,
    build_clamped_windows,
    iucvae_quantize_shifts,
)
from src.video_engine.vad_gatekeeper import analyze_speech, morphological_close_intervals


def _write_synthetic_video(
    out_path: Path,
    duration_sec: int = 12,
    fps: int = 24,
    size: tuple[int, int] = (640, 360),
    with_blackout: bool = False,
    with_audio: bool = False,
) -> Path:
    """Writes an H.264 MP4 via OpenCV + optional silent/tone audio track via FFmpeg."""
    raw_mp4 = out_path.with_suffix(".raw.mp4") if with_audio else out_path
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(raw_mp4), fourcc, fps, size)
    w, h = size
    total = duration_sec * fps

    for i in range(total):
        t = i / float(fps)
        frame = np.zeros((h, w, 3), dtype=np.uint8)

        if with_blackout and 4.0 <= t < 6.0:
            # Pure blackout tension pause
            pass
        elif t < duration_sec / 2.0:
            # Scene 1: slow warm background + gentle moving box
            frame[:, :] = (40, 120, 210)  # BGR warm orange
            x = int(40 + (t * 25) % (w - 120))
            cv2.rectangle(frame, (x, h // 3), (x + 70, h // 3 + 70), (255, 255, 255), -1)
        else:
            # Scene 2: fast cool blue scene + rapid high-speed stripes
            frame[:, :] = (210, 80, 30)  # BGR blue
            x = int((t * 320) % (w - 100))
            cv2.circle(frame, (x + 50, h // 2), 45, (30, 240, 240), -1)

        writer.write(frame)
    writer.release()

    if with_audio:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(raw_mp4),
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency=440:duration={duration_sec}",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-shortest",
                str(out_path),
            ],
            check=True,
        )
        raw_mp4.unlink(missing_ok=True)
    return out_path


def test_morphological_closing_and_clamped_windows():
    # Pause of 0.9s <= 1.2s merges; pause of 2.0s stays separate
    merged = morphological_close_intervals(
        [(1.0, 3.0), (3.9, 6.0), (8.0, 10.5)], max_gap_sec=1.2, duration_sec=12.0
    )
    assert merged == [[1.0, 6.0], [8.0, 10.5]]

    # Every clamped window on a 60s video must stay strictly within [4.5s, 10.0s]
    windows = build_clamped_windows([2.1, 18.5, 20.0, 44.2, 58.1], duration_sec=60.0)
    assert len(windows) >= 6
    assert windows[0][0] == 0.0
    assert abs(windows[-1][1] - 60.0) < 0.05
    for s, e in windows:
        assert 4.49 <= (e - s) <= 10.01

    shifts = iucvae_quantize_shifts([0.5, 1.0, 3.0, 5.5])
    assert all(-2 <= s <= 2 for s in shifts)
    assert shifts[0] < shifts[-1]


def test_silent_video_and_blackout_detection(tmp_path: Path):
    cfg = load_config()
    vid = _write_synthetic_video(
        tmp_path / "thriller_silent.mp4",
        duration_sec=12,
        fps=24,
        size=(640, 360),
        with_blackout=True,
        with_audio=False,
    )

    meta = probe_video(vid)
    assert meta.has_audio is False
    assert abs(meta.duration_sec - 12.0) < 0.5

    vad = analyze_speech(vid, meta.has_audio, meta.duration_sec)
    assert vad["speech_ratio"] == 0.0
    assert vad["speech_intervals"] == []

    motion = analyze_video_motion(vid, meta, cfg)
    assert len(motion["blackout_cut_times"]) >= 1
    assert any(w["has_blackout"] for w in motion["windows"])
    assert len(motion["energy_arc"]) == 3

    # Verify targeted frame sampling works cleanly for Phase 3
    burst = sample_frames_at_timestamps(vid, meta, [1.0, 5.0, 9.0], resize=(224, 224))
    assert burst.shape == (3, 224, 224, 3)


def test_60s_1080p_latency_and_memory_budget(tmp_path: Path):
    cfg = load_config()
    # Generate a fast 60s 1080p H.264 clip directly via FFmpeg lavfi
    vid = tmp_path / "bench_60s_1080p.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=1920x1080:rate=30:duration=60",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=16000:cl=mono",
            "-t",
            "60",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-c:a",
            "aac",
            str(vid),
        ],
        check=True,
    )

    proc = psutil.Process()
    ram_before_mb = proc.memory_info().rss / (1024**2)

    t0 = time.perf_counter()
    meta = probe_video(vid)
    vad = analyze_speech(
        vid,
        meta.has_audio,
        meta.duration_sec,
        sr=int(cfg["video_engine"]["vad_sample_rate"]),
        closing_gap_sec=float(cfg["video_engine"]["vad_closing_gap_sec"]),
    )
    motion = analyze_video_motion(vid, meta, cfg)
    elapsed = time.perf_counter() - t0
    ram_after_mb = proc.memory_info().rss / (1024**2)

    print(
        f"\n[Phase 2 60s 1080p Benchmark] elapsed={elapsed:.2f}s | "
        f"windows={len(motion['windows'])} | target_bpm={motion['global_target_bpm']} | "
        f"speech_ratio={vad['speech_ratio']} | RAM={ram_after_mb:.1f} MB "
        f"(delta={ram_after_mb - ram_before_mb:+.1f} MB)"
    )

    assert meta.has_audio is True
    assert len(motion["windows"]) >= 6
    assert ram_after_mb < 2048.0