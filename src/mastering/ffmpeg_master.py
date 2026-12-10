import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy.signal import butter, sosfilt

from src.mastering.timeline_planner import SegmentAudioPlan


def _apply_ffmpeg_atempo(
    audio_stereo: np.ndarray, sr: int, atempo: float
) -> np.ndarray:
    """Applies pitch-preserving FFmpeg `atempo` when ratio deviates from 1.0."""
    if abs(atempo - 1.0) < 1e-4:
        return audio_stereo

    with tempfile.TemporaryDirectory() as tmpdir:
        in_wav = Path(tmpdir) / "in.wav"
        out_wav = Path(tmpdir) / "out.wav"
        sf.write(str(in_wav), audio_stereo, sr, subtype="FLOAT")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(in_wav),
                "-filter:a",
                f"atempo={atempo:.5f}",
                "-c:a",
                "pcm_f32le",
                str(out_wav),
            ],
            check=True,
        )
        stretched, _ = sf.read(str(out_wav), dtype="float32", always_2d=True)
        return stretched


def _load_stereo_48k(filepath: str, sr: int = 48000) -> np.ndarray:
    y, _ = librosa.load(filepath, sr=sr, mono=False)
    if not y.size or not np.isfinite(y).all():
        raise ValueError(f"Track has no usable audio: {Path(filepath).name}")
    if y.ndim == 1:
        y = np.stack([y, y], axis=0)
    elif y.shape[0] > 2:
        y = y[:2, :]
    return y.T.astype(np.float32)  # (N, 2)


def _normalize_to_lufs(
    audio: np.ndarray,
    sr: int,
    target_lufs: float,
    measured_lufs: float | None = None,
) -> np.ndarray:
    """Normalizes stereo audio to exact target LUFS with soft -1.0 dBFS ceiling."""
    if audio.shape[0] >= int(0.5 * sr):
        meter = pyln.Meter(sr)
        cur_lufs = float(meter.integrated_loudness(audio.astype(np.float64)))
        if not np.isfinite(cur_lufs):
            cur_lufs = measured_lufs if measured_lufs is not None else target_lufs
    else:
        cur_lufs = measured_lufs if measured_lufs is not None else target_lufs

    gain_db = float(np.clip(target_lufs - cur_lufs, -24.0, 24.0))
    scaled = audio * (10.0 ** (gain_db / 20.0))

    # Soft ceiling limiter at -1.0 dBFS (~0.891) to guarantee zero digital clipping
    peak = float(np.max(np.abs(scaled)))
    if peak > 0.891:
        scaled = scaled * (0.891 / peak)
    return scaled.astype(np.float32)


def _apply_micro_and_edge_fades(
    audio: np.ndarray,
    sr: int,
    fade_in_sec: float,
    fade_out_sec: float,
    micro_fade_ms: float = 50.0,
) -> np.ndarray:
    out = audio.copy()
    n = out.shape[0]
    fi = min(n // 2, max(int(round((micro_fade_ms / 1000.0) * sr)), int(round(fade_in_sec * sr))))
    fo = min(n // 2, max(int(round((micro_fade_ms / 1000.0) * sr)), int(round(fade_out_sec * sr))))

    if fi > 0:
        ramp = np.linspace(0.0, 1.0, fi, dtype=np.float32)[:, None]
        out[:fi] *= ramp
    if fo > 0:
        ramp = np.linspace(1.0, 0.0, fo, dtype=np.float32)[:, None]
        out[-fo:] *= ramp
    return out


def _crossfade_splice(a: np.ndarray, b: np.ndarray, xfade_samples: int) -> np.ndarray:
    """Equal-power crossfade splice between two stereo arrays."""
    xf = min(xfade_samples, a.shape[0] // 2, b.shape[0] // 2)
    if xf <= 1:
        return np.concatenate([a, b], axis=0)

    t = np.linspace(0.0, 0.5 * np.pi, xf, dtype=np.float32)[:, None]
    fade_out = np.cos(t)
    fade_in = np.sin(t)
    blended = a[-xf:] * fade_out + b[:xf] * fade_in
    return np.concatenate([a[:-xf], blended, b[xf:]], axis=0)


def _render_single_segment(
    seg: SegmentAudioPlan, sr: int, target_lufs: float, micro_fade_ms: float
) -> np.ndarray:
    stereo = _load_stereo_48k(seg.filepath, sr=sr)
    n_total = stereo.shape[0]
    target_samples = max(1, int(round(seg.render_duration_sec * sr)))

    if not seg.needs_loop:
        s_i = int(np.clip(round(seg.source_trim_start_sec * sr), 0, n_total - 1))
        e_i = int(np.clip(round(seg.source_trim_end_sec * sr), s_i + 1, n_total))
        clip = stereo[s_i:e_i]
        clip = _apply_ffmpeg_atempo(clip, sr=sr, atempo=seg.atempo)
    else:
        # Preserve artistic intro on head, then repeat downbeat-aligned loop_body cleanly
        head_s = int(np.clip(round(seg.active_start_sec * sr), 0, n_total - 1))
        loop_s = int(np.clip(round(seg.loop_body_start_sec * sr), 0, n_total - 1))
        loop_e = int(np.clip(round(seg.loop_body_end_sec * sr), loop_s + int(0.5 * sr), n_total))

        head = stereo[head_s:loop_e]
        body = stereo[loop_s:loop_e]
        if body.shape[0] < int(0.25 * sr):
            body = stereo[head_s:n_total]

        seam_xf = min(int(round(0.03 * sr)), len(head) // 2, len(body) // 2)
        clip = np.empty((target_samples, 2), dtype=np.float32)
        filled = min(len(head), target_samples)
        clip[:filled] = head[:filled]
        if filled < target_samples and seam_xf <= 1:
            copies = (target_samples - filled + len(body) - 1) // len(body)
            clip[filled:] = np.tile(body, (copies, 1))[:target_samples - filled]
        elif filled < target_samples:
            phase = np.linspace(0, 0.5 * np.pi, seam_xf, dtype=np.float32)[:, None]
            fade_out, fade_in = np.cos(phase), np.sin(phase)
            while filled < target_samples:
                clip[filled - seam_xf:filled] *= fade_out
                clip[filled - seam_xf:filled] += body[:seam_xf] * fade_in
                count = min(len(body) - seam_xf, target_samples - filled)
                clip[filled:filled + count] = body[seam_xf:seam_xf + count]
                filled += count

    # Fit exact target sample count
    if clip.shape[0] > target_samples:
        clip = clip[:target_samples]
    elif clip.shape[0] < target_samples:
        pad = np.zeros((target_samples - clip.shape[0], 2), dtype=np.float32)
        clip = np.concatenate([clip, pad], axis=0)

    clip = _normalize_to_lufs(
        clip, sr=sr, target_lufs=target_lufs, measured_lufs=seg.integrated_lufs
    )
    clip = _apply_micro_and_edge_fades(
        clip,
        sr=sr,
        fade_in_sec=seg.fade_in_sec,
        fade_out_sec=seg.fade_out_sec,
        micro_fade_ms=micro_fade_ms,
    )
    return clip


def _apply_speech_ducking(
    bgm: np.ndarray,
    sr: int,
    speech_intervals: list[list[float]],
    duck_db: float = -14.0,
    attack_ms: float = 250.0,
    release_ms: float = 400.0,
) -> np.ndarray:
    """Applies smooth attack/release ducking envelope across merged Silero VAD windows."""
    if not speech_intervals:
        return bgm

    n = bgm.shape[0]
    min_gain = float(10.0 ** (duck_db / 20.0))
    env = np.ones(n, dtype=np.float32)

    att_n = max(1, int(round((attack_ms / 1000.0) * sr)))
    rel_n = max(1, int(round((release_ms / 1000.0) * sr)))

    for start_s, end_s in speech_intervals:
        s_i = int(np.clip(round(start_s * sr), 0, n))
        e_i = int(np.clip(round(end_s * sr), s_i, n))
        if e_i <= s_i:
            continue

        # Attack ramp leading into speech
        a_start = max(0, s_i - att_n)
        if s_i > a_start:
            ramp = np.linspace(1.0, min_gain, s_i - a_start, dtype=np.float32)
            env[a_start:s_i] = np.minimum(env[a_start:s_i], ramp)

        # Hold ducked gain across speech
        env[s_i:e_i] = np.minimum(env[s_i:e_i], min_gain)

        # Release ramp returning cleanly after speech
        r_end = min(n, e_i + rel_n)
        if r_end > e_i:
            ramp = np.linspace(min_gain, 1.0, r_end - e_i, dtype=np.float32)
            env[e_i:r_end] = np.minimum(env[e_i:r_end], ramp)

    return (bgm * env[:, None]).astype(np.float32)


def _apply_suspense_automation(
    bgm: np.ndarray,
    sr: int,
    suspense_events: list[dict[str, float]],
    dip_db: float = -18.0,
    lowpass_hz: float = 400.0,
    swell_ms: float = 150.0,
) -> np.ndarray:
    """
    Applies a cinematic -18 dB dip + 400 Hz low-pass sweep during SUSPENSE_HOLD
    windows, opening smoothly over `swell_ms` (150ms) on the visual reveal spike.
    """
    if not suspense_events:
        return bgm

    n = bgm.shape[0]
    sos = butter(4, lowpass_hz, btype="low", fs=sr, output="sos")
    bgm_lp = sosfilt(sos, bgm, axis=0).astype(np.float32)

    dip_gain = float(10.0 ** (dip_db / 20.0))
    wet_mix = np.zeros(n, dtype=np.float32)  # 0.0 = dry full-band, 1.0 = filtered + dipped
    entry_n = max(1, int(round(0.20 * sr)))  # 200ms smooth dive into tension
    swell_n = max(1, int(round((swell_ms / 1000.0) * sr)))

    for ev in suspense_events:
        s_i = int(np.clip(round(float(ev["start_sec"]) * sr), 0, n))
        r_i = int(np.clip(round(float(ev["reveal_sec"]) * sr), s_i, n))
        if r_i <= s_i:
            continue

        in_end = min(r_i, s_i + entry_n)
        if in_end > s_i:
            wet_mix[s_i:in_end] = np.maximum(
                wet_mix[s_i:in_end], np.linspace(0.0, 1.0, in_end - s_i, dtype=np.float32)
            )
        if r_i > in_end:
            wet_mix[in_end:r_i] = 1.0

        sw_end = min(n, r_i + swell_n)
        if sw_end > r_i:
            wet_mix[r_i:sw_end] = np.maximum(
                wet_mix[r_i:sw_end], np.linspace(1.0, 0.0, sw_end - r_i, dtype=np.float32)
            )

    gain_env = (1.0 - wet_mix) + wet_mix * dip_gain
    blended = (1.0 - wet_mix[:, None]) * bgm + wet_mix[:, None] * bgm_lp
    return (blended * gain_env[:, None]).astype(np.float32)


def render_mastered_video(
    video_path: Path | str,
    plan: dict[str, Any],
    output_video_path: Path | str,
    cfg: dict[str, Any],
    save_bgm_wav_path: Path | str | None = None,
) -> dict[str, Any]:
    """
    Executes Stage 6 mastering:
      1. Renders each beat-locked, loudness-normalized chapter segment
      2. Stitches chapters with beat-matched crossfades or clean downbeat fades
      3. Applies suspense low-pass automation and (when keeping original audio) speech ducking
      4. Muxes with original video via zero-re-encode FFmpeg (`-c:v copy -c:a aac`)
    """
    t0 = time.perf_counter()
    m_cfg = cfg["mastering"]
    sr = int(cfg["audio_worker"]["sample_rate"])
    micro_fade_ms = float(m_cfg["micro_fade_ms"])

    segments: list[SegmentAudioPlan] = plan["segments"]
    transitions: list[dict[str, Any]] = plan["transitions"]
    target_lufs = float(plan["target_lufs"])
    total_samples = max(1, int(round(float(plan["video_duration_sec"]) * sr)))
    replace_audio = bool(plan.get("replace_original_audio", False))

    # 1. Render segments & stitch transitions
    rendered = [
        _render_single_segment(seg, sr=sr, target_lufs=target_lufs, micro_fade_ms=micro_fade_ms)
        for seg in segments
    ]

    bgm = rendered[0]
    for idx, tr in enumerate(transitions):
        nxt = rendered[idx + 1]
        if tr["type"] == "crossfade":
            xf_samples = int(round(float(tr["duration_sec"]) * sr))
            bgm = _crossfade_splice(bgm, nxt, xf_samples)
        else:
            bgm = np.concatenate([bgm, nxt], axis=0)

    # Guarantee exact video timeline length to the sample (< 1 ms drift)
    if bgm.shape[0] > total_samples:
        bgm = bgm[:total_samples]
    elif bgm.shape[0] < total_samples:
        bgm = np.concatenate(
            [bgm, np.zeros((total_samples - bgm.shape[0], 2), dtype=np.float32)], axis=0
        )

    # Measure pre-ducking integrated LUFS for QA verification
    pre_duck_lufs = target_lufs
    if bgm.shape[0] >= int(0.5 * sr):
        val = float(pyln.Meter(sr).integrated_loudness(bgm.astype(np.float64)))
        if np.isfinite(val):
            pre_duck_lufs = round(val, 2)

    # 2. Apply suspense low-pass dip & (only when retaining original audio) smoothed speech ducking
    bgm = _apply_suspense_automation(
        bgm,
        sr=sr,
        suspense_events=plan.get("suspense_events", []),
        dip_db=float(m_cfg["suspense_dip_db"]),
        lowpass_hz=float(m_cfg["suspense_lowpass_hz"]),
        swell_ms=float(m_cfg["suspense_swell_ms"]),
    )
    if not replace_audio and plan["has_audio"]:
        bgm = _apply_speech_ducking(
            bgm,
            sr=sr,
            speech_intervals=plan.get("speech_intervals", []),
            duck_db=float(m_cfg["duck_db"]),
            attack_ms=float(m_cfg["duck_attack_ms"]),
            release_ms=float(m_cfg["duck_release_ms"]),
        )

    peak = float(np.max(np.abs(bgm)))
    if peak > 0.891:
        bgm *= 0.891 / peak

    out_path = Path(output_video_path)
    if out_path.resolve() == Path(video_path).resolve():
        raise ValueError("Choose a different destination from the source video.")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 3. Zero-re-encode FFmpeg mux (replaces original audio cleanly or mixes when requested)
    with tempfile.TemporaryDirectory() as tmpdir:
        bgm_wav = Path(save_bgm_wav_path) if save_bgm_wav_path else (Path(tmpdir) / "master_bgm.wav")
        bgm_wav.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(bgm_wav), bgm, sr, subtype="PCM_24")

        if replace_audio or not plan["has_audio"]:
            cmd = [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(video_path),
                "-i",
                str(bgm_wav),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                str(out_path),
            ]
        else:
            # Preserve the soundtrack duration and limit the final sum after ducking.
            cmd = [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(video_path),
                "-i",
                str(bgm_wav),
                "-filter_complex",
                (
                    f"[0:a:0]aresample={sr}:async=1:first_pts=0,"
                    "aformat=channel_layouts=stereo[original];"
                    "[original][1:a:0]amix=inputs=2:duration=longest:"
                    "dropout_transition=0:normalize=0,"
                    f"atrim=end_sample={total_samples},"
                    "alimiter=limit=0.891:level=0:latency=1[aout]"
                ),
                "-map",
                "0:v:0",
                "-map",
                "[aout]",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                str(out_path),
            ]
        with tempfile.NamedTemporaryFile(
            dir=out_path.parent, prefix=f".{out_path.stem}.", suffix=out_path.suffix, delete=False
        ) as temp:
            staged = Path(temp.name)
        try:
            cmd[1:1] = ["-nostdin"]
            cmd[-1] = str(staged)
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError(f"FFmpeg could not create {out_path.name}: {result.stderr.strip()}")
            os.replace(staged, out_path)
        finally:
            staged.unlink(missing_ok=True)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "output_video": str(out_path.resolve()),
        "bgm_duration_sec": round(bgm.shape[0] / float(sr), 4),
        "target_lufs": target_lufs,
        "measured_pre_duck_lufs": pre_duck_lufs,
        "has_original_audio": bool(plan["has_audio"] and not replace_audio),
        "replace_original_audio": replace_audio,
        "transitions": transitions,
        "mastering_latency_ms": elapsed_ms,
    }