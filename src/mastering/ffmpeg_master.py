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
from scipy.ndimage import maximum_filter1d, median_filter
from scipy.signal import resample_poly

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


def _integrated_lufs(audio: np.ndarray, sr: int) -> float | None:
    if audio.shape[0] < int(0.4 * sr) or not np.any(audio):
        return None
    value = float(pyln.Meter(sr).integrated_loudness(audio))
    return value if np.isfinite(value) else None


def _true_peak(audio: np.ndarray, sr: int) -> float:
    # Overlap adjacent FIR blocks so peak estimation stays independent of block edges.
    block_size, overlap = 8 * sr, 32
    peak = 0.0
    for start in range(0, len(audio), block_size):
        end = min(len(audio), start + block_size)
        left, right = max(0, start - overlap), min(len(audio), end + overlap)
        oversampled = resample_poly(audio[left:right], 4, 1, axis=0)
        peak = max(peak, float(np.max(np.abs(oversampled[4 * (start - left):4 * (end - left)]))))
    return peak


def _static_master(
    audio: np.ndarray, sr: int, target_lufs: float, peak_dbtp: float,
) -> tuple[float | None, float | None, float, bool]:
    """Meter the finished mix and apply a single gain with true-peak headroom."""
    measured = _integrated_lufs(audio, sr)
    requested_db = float(np.clip(target_lufs - measured, -24.0, 24.0)) if measured is not None else 0.0
    peak = _true_peak(audio, sr)
    current_dbtp = float(20.0 * np.log10(peak)) if peak > 0.0 else None
    peak_gain_db = peak_dbtp - current_dbtp if current_dbtp is not None else float("inf")
    gain_db = min(requested_db, peak_gain_db)
    audio *= 10.0 ** (gain_db / 20.0)
    return measured, current_dbtp, gain_db, gain_db < requested_db - 0.05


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
    seg: SegmentAudioPlan, sr: int, micro_fade_ms: float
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

    clip = _apply_micro_and_edge_fades(
        clip,
        sr=sr,
        fade_in_sec=seg.fade_in_sec,
        fade_out_sec=seg.fade_out_sec,
        micro_fade_ms=micro_fade_ms,
    )
    return clip


def _decode_foreground(video_path: Path | str, sr: int, samples: int) -> np.ndarray:
    proc = subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(video_path), "-map", "0:a:0",
        "-af", f"aresample={sr}:async=1:first_pts=0,atrim=end_sample={samples}",
        "-ac", "2", "-ar", str(sr), "-f", "f32le", "pipe:1",
    ], capture_output=True)
    if proc.returncode:
        raise RuntimeError(f"FFmpeg could not decode original audio: {proc.stderr.decode(errors='replace').strip()}")
    decoded = np.frombuffer(proc.stdout, dtype="<f4").reshape(-1, 2)
    foreground = np.zeros((samples, 2), dtype=np.float32)
    decoded = decoded[:samples]
    foreground[:len(decoded)] = decoded
    return foreground


def _foreground_reduction_db(
    foreground: np.ndarray, sr: int, speech_intervals: list[list[float]], cfg: dict[str, Any],
) -> np.ndarray:
    """Derive a broadband gain curve from speech activity and isolated foreground peaks."""
    hop = max(1, round(sr * 0.01))
    pad = -len(foreground) % hop
    blocks = np.pad(foreground, ((0, pad), (0, 0))).reshape(-1, hop, 2)
    rms = np.sqrt(np.mean(np.square(blocks), axis=(1, 2)))
    peaks = np.max(np.abs(blocks), axis=(1, 2))
    del blocks
    speech = np.zeros(len(peaks), dtype=bool)
    for start, end in speech_intervals:
        if end > start:
            speech[max(0, int(start * sr / hop)):max(0, int(np.ceil(end * sr / hop)))] = True

    voice_floor = 10.0 ** (float(cfg["duck_speech_floor_dbfs"]) / 20.0)
    active_voice = speech & (rms >= voice_floor)
    peak_floor = 10.0 ** (float(cfg["duck_transient_floor_dbfs"]) / 20.0)
    local_peaks = median_filter(peaks, size=41, mode="nearest")
    contrast = 10.0 ** (float(cfg["duck_transient_contrast_db"]) / 20.0)
    transients = (peaks >= peak_floor) & (peaks >= contrast * local_peaks)
    max_duck = float(cfg["duck_max_db"])
    min_duck = float(cfg["duck_min_db"])
    strength = np.clip(np.log10(np.maximum(rms / voice_floor, 1.0)), 0.0, 1.0)
    wanted = np.where(active_voice, min_duck + strength * (max_duck - min_duck), 0.0)
    wanted = np.maximum(wanted, np.where(transients, min_duck, 0.0))
    # A short hold closes individual phoneme gaps without bridging dialogue pauses.
    wanted = maximum_filter1d(wanted, size=7)
    attack_blocks = max(1.0, float(cfg["duck_attack_ms"]) * sr / (1000.0 * hop))
    release_blocks = max(1.0, float(cfg["duck_release_ms"]) * sr / (1000.0 * hop))
    for i in range(len(wanted) - 2, -1, -1):
        wanted[i] = max(wanted[i], wanted[i + 1] - max_duck / attack_blocks)
    for i in range(1, len(wanted)):
        wanted[i] = max(wanted[i], wanted[i - 1] - max_duck / release_blocks)
    return wanted.astype(np.float32)


def _suspense_reduction_db(
    blocks: int, hop_sec: float, events: list[dict[str, float]], cfg: dict[str, Any],
) -> np.ndarray:
    reduction = np.zeros(blocks, dtype=np.float32)
    for event in events:
        reveal = float(event["reveal_sec"])
        start = max(float(event["start_sec"]), reveal - float(cfg["suspense_max_lead_sec"]))
        if reveal <= start:
            continue
        first = max(0, int(np.ceil(start / hop_sec)))
        release = float(cfg["suspense_swell_ms"]) / 1000.0
        last = min(blocks, int(np.ceil((reveal + release) / hop_sec)))
        if last <= first:
            continue
        ts = np.arange(first, last) * hop_sec
        attack = min(0.12, reveal - start)
        curve = np.minimum((ts - start) / attack, (reveal + release - ts) / release)
        dip = np.clip(curve, 0.0, 1.0) * float(cfg["suspense_dip_db"])
        np.maximum(reduction[first:last], dip, out=reduction[first:last])
    return reduction


def _apply_gain_curve(audio: np.ndarray, sr: int, reduction: np.ndarray) -> None:
    if not np.any(reduction):
        return
    hop = max(1, round(sr * 0.01))
    ticks = np.arange(len(reduction)) * hop
    block_size = 8 * sr
    for start in range(0, len(audio), block_size):
        end = min(len(audio), start + block_size)
        db = np.interp(np.arange(start, end), ticks, reduction)
        audio[start:end] *= (10.0 ** (-db / 20.0))[:, None]


def render_mastered_video(
    video_path: Path | str,
    plan: dict[str, Any],
    output_video_path: Path | str,
    cfg: dict[str, Any],
    save_bgm_wav_path: Path | str | None = None,
) -> dict[str, Any]:
    """Render a beat-aligned soundtrack, master its program mix, and copy video packets."""
    t0 = time.perf_counter()
    m_cfg = cfg["mastering"]
    sr = int(cfg["audio_worker"]["sample_rate"])
    micro_fade_ms = float(m_cfg["micro_fade_ms"])

    segments: list[SegmentAudioPlan] = plan["segments"]
    transitions: list[dict[str, Any]] = plan["transitions"]
    target_lufs = float(plan["target_lufs"])
    total_samples = max(1, int(round(float(plan["video_duration_sec"]) * sr)))
    replace_audio = bool(plan.get("replace_original_audio", False))
    mix_options = plan.get("mix_options", {})
    bgm_gain_db = float(mix_options.get("bgm_gain_db", 0.0))
    speech_ducking = bool(mix_options.get("speech_ducking", True))
    speech_duck_strength = float(mix_options.get("speech_duck_strength", 1.0))

    # 1. Render segments & stitch transitions
    if not segments:
        raise ValueError("The render plan has no soundtrack segments.")
    rendered = [_render_single_segment(seg, sr=sr, micro_fade_ms=micro_fade_ms) for seg in segments]
    if len(rendered) > 1:
        # Match chapters relative to one another before mastering the complete program.
        loudness = [_integrated_lufs(segment, sr) for segment in rendered]
        measured = [value for value in loudness if value is not None]
        if measured:
            reference = float(np.median(measured))
            for segment, level in zip(rendered, loudness, strict=True):
                if level is not None:
                    segment *= 10.0 ** (float(np.clip(reference - level, -12.0, 12.0)) / 20.0)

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

    del rendered
    retain_original = bool(not replace_audio and plan["has_audio"])
    pre_duck_lufs = _integrated_lufs(bgm, sr)
    if retain_original and pre_duck_lufs is not None:
        # Set bed level relative to the original program before adaptive attenuation.
        bed_gain = float(np.clip(target_lufs - pre_duck_lufs, -24.0, 24.0))
        total_bed_gain = bed_gain + bgm_gain_db
        bgm *= 10.0 ** (total_bed_gain / 20.0)
        pre_duck_lufs += total_bed_gain

    hop = max(1, round(sr * 0.01))
    blocks = (total_samples + hop - 1) // hop
    suspense = _suspense_reduction_db(blocks, hop / sr, plan.get("suspense_events", []), m_cfg)
    duck = np.zeros(blocks, dtype=np.float32)
    if retain_original:
        program = _decode_foreground(video_path, sr, total_samples)
        if speech_ducking:
            duck = _foreground_reduction_db(program, sr, plan.get("speech_intervals", []), m_cfg)
            duck *= speech_duck_strength
        _apply_gain_curve(bgm, sr, np.maximum(suspense, duck))
        program += bgm
    else:
        program = bgm
        _apply_gain_curve(program, sr, suspense)

    program_target = float(m_cfg["target_lufs_mix"]) if retain_original else target_lufs
    raw_lufs, raw_dbtp, gain_db, peak_limited = _static_master(
        program, sr, program_target, float(m_cfg["max_true_peak_dbtp"]),
    )
    if not retain_original and pre_duck_lufs is not None:
        pre_duck_lufs += gain_db

    out_path = Path(output_video_path)
    if out_path.resolve() == Path(video_path).resolve():
        raise ValueError("Choose a different destination from the source video.")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Render the final audio independently and keep the source video bitstream.
    with tempfile.TemporaryDirectory() as tmpdir:
        program_wav = Path(tmpdir) / "program.wav"
        sf.write(str(program_wav), program, sr, subtype="PCM_24")
        if save_bgm_wav_path:
            bgm_wav = Path(save_bgm_wav_path)
            bgm_wav.parent.mkdir(parents=True, exist_ok=True)
            if retain_original:
                bgm *= 10.0 ** (gain_db / 20.0)
            sf.write(str(bgm_wav), bgm, sr, subtype="FLOAT")
        cmd = [
            "ffmpeg", "-y", "-v", "error", "-i", str(video_path), "-i", str(program_wav),
            "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac",
            "-b:a", "256k", str(out_path),
        ]
        with tempfile.NamedTemporaryFile(
            dir=out_path.parent, prefix=f".{out_path.stem}.", suffix=out_path.suffix, delete=False
        ) as temp:
            staged = Path(temp.name)
        try:
            cmd[1:1] = ["-nostdin"]
            cmd[-1] = str(staged)
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode and out_path.suffix.lower() == ".mp4":
                # Some input codecs cannot be remuxed into MP4.
                i = cmd.index("-c:v") + 1
                cmd[i:i+1] = ["libx264", "-preset", "veryfast", "-crf", "18",
                              "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p"]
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
        "measured_pre_duck_lufs": round(pre_duck_lufs, 2) if pre_duck_lufs is not None else None,
        "program_target_lufs": program_target,
        "program_lufs": round(raw_lufs + gain_db, 2) if raw_lufs is not None else None,
        "program_true_peak_dbtp": round(raw_dbtp + gain_db, 2) if raw_dbtp is not None else None,
        "program_gain_db": round(gain_db, 2),
        "program_peak_limited": peak_limited,
        "max_duck_db": round(float(duck.max()), 2),
        "ducking_seconds": round(float(np.count_nonzero(duck >= 1.0)) * hop / sr, 2),
        "suspense_accent_seconds": round(float(np.count_nonzero(suspense >= 1.0)) * hop / sr, 2),
        "has_original_audio": retain_original,
        "replace_original_audio": replace_audio,
        "bgm_gain_db": bgm_gain_db,
        "speech_ducking_enabled": speech_ducking and retain_original,
        "speech_duck_strength": speech_duck_strength,
        "transitions": transitions,
        "mastering_latency_ms": elapsed_ms,
    }