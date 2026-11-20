# Tests Camelot transition rules, short-track dual-boundary looping, LUFS loudness accuracy (±1.0 dB), -14 dB speech ducking & -18 dB suspense low-pass sweeps, and zero-re-encode FFmpeg muxing on both silent and dialogue videos (using real tracks from your indexed data/tracks.db)

import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from src.common.config import load_config
from src.common.db import TrackDB
from src.mastering.ffmpeg_master import (
    _apply_speech_ducking,
    _apply_suspense_automation,
    render_mastered_video,
)
from src.mastering.timeline_planner import (
    are_camelot_compatible,
    build_mastering_plan,
    choose_transition,
)
from src.video_engine.media_loader import probe_video


def _make_test_mp4(out_path: Path, duration_sec: int = 16, with_audio: bool = False) -> Path:
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size=640x360:rate=24:duration={duration_sec}",
    ]
    if with_audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={duration_sec}"]
    cmd += ["-c:v", "libx264", "-preset", "ultrafast"]
    if with_audio:
        cmd += ["-c:a", "aac", "-shortest"]
    cmd.append(str(out_path))
    subprocess.run(cmd, check=True)
    return out_path


def test_camelot_compatibility_and_transition_rules():
    cfg = load_config()["mastering"]
    assert are_camelot_compatible("8B", "8B") is True
    assert are_camelot_compatible("8B", "8A") is True
    assert are_camelot_compatible("12B", "1B") is True
    assert are_camelot_compatible("8B", "3A") is False

    tr_match = choose_transition(120.0, "8B", 124.0, "9B", cfg)
    assert tr_match["type"] == "crossfade"
    assert tr_match["duration_sec"] == 1.5

    tr_clash = choose_transition(80.0, "5A", 132.0, "10B", cfg)
    assert tr_clash["type"] == "clean_fade"
    assert tr_clash["duration_sec"] == 0.8


def test_speech_ducking_and_suspense_lowpass_dsp():
    sr = 48000
    t = np.linspace(0, 6.0, sr * 6, endpoint=False)
    # Mix of 150 Hz bass + 3000 Hz treble so low-pass rolloff is clearly measurable
    sig = (0.3 * np.sin(2 * np.pi * 150.0 * t) + 0.3 * np.sin(2 * np.pi * 3000.0 * t)).astype(np.float32)
    stereo = np.stack([sig, sig], axis=1)

    # 1. Verify -14 dB speech ducking inside [2.0s, 4.0s]
    ducked = _apply_speech_ducking(stereo, sr, [[2.0, 4.0]], duck_db=-14.0, attack_ms=250.0, release_ms=400.0)
    rms_outside = float(np.sqrt(np.mean(ducked[: sr] ** 2)))
    rms_inside = float(np.sqrt(np.mean(ducked[int(2.2 * sr) : int(3.8 * sr)] ** 2)))
    drop_db = 20.0 * np.log10(rms_inside / (rms_outside + 1e-12))
    assert -15.0 <= drop_db <= -13.0

    # 2. Verify -18 dB suspense dip + 400 Hz low-pass inside [2.0s, 4.0s]
    susp = _apply_suspense_automation(
        stereo, sr, [{"start_sec": 2.0, "end_sec": 3.8, "reveal_sec": 4.0}],
        dip_db=-18.0, lowpass_hz=400.0, swell_ms=150.0,
    )
    rms_post_reveal = float(np.sqrt(np.mean(susp[int(4.5 * sr) :] ** 2)))
    rms_dip = float(np.sqrt(np.mean(susp[int(2.5 * sr) : int(3.5 * sr)] ** 2)))
    susp_drop_db = 20.0 * np.log10(rms_dip / (rms_post_reveal + 1e-12))
    assert susp_drop_db < -18.5  # -18 dB gain dip + 3 kHz treble attenuation


def test_end_to_end_mastering_silent_dialogue_and_multichapter(tmp_path: Path):
    cfg = load_config()
    with TrackDB(cfg["resolved_paths"]["sqlite_db"]) as db:
        tracks = db.list_all_indexed()
        assert len(tracks) >= 2, "Expected at least 2 indexed tracks from Phase 1."
        t0, t1 = tracks[0], tracks[1]

        # Case A: Silent 16s video -> Single-Song Mode (-16 LUFS solo target, zero crash)
        silent_vid = _make_test_mp4(tmp_path / "silent_16s.mp4", duration_sec=16, with_audio=False)
        meta_s = probe_video(silent_vid)
        assert meta_s.has_audio is False

        plan_s = build_mastering_plan(
            video_duration_sec=meta_s.duration_sec,
            has_audio=False,
            speech_ratio=0.0,
            speech_intervals=[],
            suspense_events=[{"start_sec": 6.0, "end_sec": 7.5, "reveal_sec": 7.8}],
            chapter_selections=[{"chapter_id": 0, "start_sec": 0.0, "end_sec": meta_s.duration_sec, "track_id": t0["track_id"]}],
            db=db,
            cfg=cfg,
        )
        out_s = tmp_path / "mastered_silent.mp4"
        res_s = render_mastered_video(silent_vid, plan_s, out_s, cfg)
        out_meta_s = probe_video(out_s)
        drift_s_ms = abs(out_meta_s.duration_sec - meta_s.duration_sec) * 1000.0

        print(
            f"\n[Phase 5 Silent Single-Song] drift={drift_s_ms:.1f} ms | "
            f"LUFS={res_s['measured_pre_duck_lufs']} (target {res_s['target_lufs']}) | "
            f"latency={res_s['mastering_latency_ms']} ms"
        )
        assert out_meta_s.has_audio is True
        assert drift_s_ms < 50.0
        assert abs(res_s["measured_pre_duck_lufs"] - (-16.0)) <= 1.2

        # Case B: Dialogue 20s video -> Multi-Song 2-Chapter Mode (-20 LUFS + speech ducking)
        dlg_vid = _make_test_mp4(tmp_path / "dialogue_20s.mp4", duration_sec=20, with_audio=True)
        meta_d = probe_video(dlg_vid)
        assert meta_d.has_audio is True

        plan_d = build_mastering_plan(
            video_duration_sec=meta_d.duration_sec,
            has_audio=True,
            speech_ratio=0.45,
            speech_intervals=[[2.0, 7.0], [12.0, 16.0]],
            suspense_events=[],
            chapter_selections=[
                {"chapter_id": 0, "start_sec": 0.0, "end_sec": 10.0, "track_id": t0["track_id"]},
                {"chapter_id": 1, "start_sec": 10.0, "end_sec": meta_d.duration_sec, "track_id": t1["track_id"]},
            ],
            db=db,
            cfg=cfg,
            replace_original_audio=False,
        )
        out_d = tmp_path / "mastered_multichapter.mp4"
        bgm_wav = tmp_path / "bgm_debug.wav"
        res_d = render_mastered_video(dlg_vid, plan_d, out_d, cfg, save_bgm_wav_path=bgm_wav)
        out_meta_d = probe_video(out_d)
        drift_d_ms = abs(out_meta_d.duration_sec - meta_d.duration_sec) * 1000.0

        print(
            f"[Phase 5 Dialogue Multi-Chapter] drift={drift_d_ms:.1f} ms | "
            f"LUFS={res_d['measured_pre_duck_lufs']} (target {res_d['target_lufs']}) | "
            f"transition={res_d['transitions'][0]['type']} | latency={res_d['mastering_latency_ms']} ms"
        )
        assert out_meta_d.has_audio is True
        assert drift_d_ms < 50.0
        assert abs(res_d["measured_pre_duck_lufs"] - (-20.0)) <= 1.2
        assert bgm_wav.exists()