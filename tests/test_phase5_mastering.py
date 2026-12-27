
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from src.common.config import load_config
from src.common.db import TrackDB
from src.mastering.ffmpeg_master import (
    _apply_gain_curve,
    _foreground_reduction_db,
    _static_master,
    _suspense_reduction_db,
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


def test_speech_and_foreground_ducking_preserves_bgm_spectrum():
    sr = 48000
    cfg = load_config()["mastering"]
    t = np.arange(6 * sr) / sr
    sig = (0.15 * np.sin(2 * np.pi * 150.0 * t) + 0.15 * np.sin(2 * np.pi * 3000.0 * t)).astype(np.float32)
    stereo = np.stack([sig, sig], axis=1)
    foreground = np.zeros_like(stereo)
    foreground[sr:2 * sr] = 0.2 * stereo[sr:2 * sr]
    foreground[3 * sr:4 * sr] = 0.5 * stereo[3 * sr:4 * sr]
    foreground[5 * sr:5 * sr + 48] = 0.8
    duck = _foreground_reduction_db(foreground, sr, [[1.0, 3.0]], cfg)
    assert np.all((duck[110:190] >= 6) & (duck[110:190] <= 9))
    assert np.max(duck[225:295]) == 0  # Silence inside the coarse speech interval
    assert np.max(duck[320:380]) == 0  # Sustained non-speech floor
    assert 6 <= duck[500] <= 9  # Audible isolated foreground transient
    assert duck[530] == 0

    suspense = _suspense_reduction_db(
        len(duck), 0.01, [{"start_sec": 0.0, "reveal_sec": 4.0}], cfg,
    )
    assert np.count_nonzero(suspense) <= 75
    assert np.isclose(suspense[396], 3.0)
    assert suspense[400] == 3.0
    assert not np.any(suspense[:340]) and not np.any(suspense[415:])

    mixed = stereo.copy()
    _apply_gain_curve(mixed, sr, np.maximum(suspense, duck))
    for start, end, drop in ((1.2, 1.8, (6, 9)), (3.6, 3.9, (2.9, 3.1))):
        sl = slice(int(start * sr), int(end * sr))
        expected = np.abs(np.fft.rfft(stereo[sl, 0]))
        actual = np.abs(np.fft.rfft(mixed[sl, 0]))
        bins = [round(freq * (end - start)) for freq in (150, 3000)]
        reduction = 20 * np.log10(expected[bins] / actual[bins])
        assert all(drop[0] <= db <= drop[1] for db in reduction)
        assert abs(reduction[0] - reduction[1]) < 0.02


def test_static_master_keeps_transient_dynamics_and_true_peak_headroom():
    sr = 48000
    t = np.arange(sr * 3) / sr
    sig = (0.04 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    stereo = np.stack([sig, sig], axis=1)
    stereo[sr:sr + 16] = 0.85
    original = stereo.copy()
    lufs, peak, gain, peak_limited = _static_master(stereo, sr, -16, -1.5)
    assert lufs < -16 and peak_limited
    assert abs(peak + gain - (-1.5)) < 0.02
    np.testing.assert_allclose(stereo, original * 10 ** (gain / 20), atol=1e-7)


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
        assert res_d["has_original_audio"] is True
        assert res_d["max_duck_db"] <= 9
        assert abs(res_d["program_lufs"] - (-16.0)) <= 1.0 or res_d["program_peak_limited"]
        assert res_d["program_true_peak_dbtp"] <= -1.49
        assert bgm_wav.exists()

def test_avi_codec_fallback_to_h264(tmp_path):
    cfg = load_config()
    video = tmp_path / "raw.avi"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                    "testsrc2=size=240x144:rate=15:duration=2", "-c:v", "rawvideo", str(video)], check=True)
    with TrackDB(cfg["resolved_paths"]["sqlite_db"]) as db:
        row = db.list_all_indexed()[0]
        plan = build_mastering_plan(2.0, False, 0, [], [], [
            {"start_sec": 0, "end_sec": 2, "track_id": row["track_id"]}], db, cfg)
        output = tmp_path / "final.mp4"
        render_mastered_video(video, plan, output, cfg)
    meta = probe_video(output)
    assert meta.has_audio and abs(meta.duration_sec - 2) < .1
    codec = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                     "-show_entries", "stream=codec_name", "-of", "csv=p=0",
                                     str(output)], text=True)
    assert codec.strip() == "h264"
