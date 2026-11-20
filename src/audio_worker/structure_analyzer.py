# BPM, Camelot Key, LUFS, V–A, Arc & Dual Boundaries

# Uses Krumhansl-Schmuckler tonal profiling, pyloudnorm integrated LUFS, OtoPittan-compatible Valence–Arousal coordinates, 3-bin energy arcs for Mode 1, < -55 dBFS true-silence bounds, and downbeat-aligned loop core bounds:

from typing import Any

import librosa
import numpy as np
import pyloudnorm as pyln

# Krumhansl-Kessler pitch-class profiles (C through B)
_KK_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_KK_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

_CAMELOT_MAJOR = ["8B", "3B", "10B", "5B", "12B", "7B", "2B", "9B", "4B", "11B", "6B", "1B"]
_CAMELOT_MINOR = ["5A", "12A", "7A", "2A", "9A", "4A", "11A", "6A", "1A", "8A", "3A", "10A"]


def estimate_camelot_key(y: np.ndarray, sr: int) -> tuple[str, str]:
    """Krumhansl-Schmuckler key estimation mapped to Camelot wheel (e.g. '8B', '8A')."""
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    chroma_vec = np.mean(chroma, axis=1)
    if np.std(chroma_vec) < 1e-8:
        return "8B", "major"

    best_corr = -2.0
    best_camelot = "8B"
    best_mode = "major"

    for shift in range(12):
        maj_prof = np.roll(_KK_MAJOR, shift)
        min_prof = np.roll(_KK_MINOR, shift)

        corr_maj = float(np.corrcoef(chroma_vec, maj_prof)[0, 1])
        if corr_maj > best_corr:
            best_corr = corr_maj
            best_camelot = _CAMELOT_MAJOR[shift]
            best_mode = "major"

        corr_min = float(np.corrcoef(chroma_vec, min_prof)[0, 1])
        if corr_min > best_corr:
            best_corr = corr_min
            best_camelot = _CAMELOT_MINOR[shift]
            best_mode = "minor"

    return best_camelot, best_mode


def detect_true_silence_bounds(
    y: np.ndarray,
    sr: int,
    threshold_dbfs: float = -55.0,
    min_silence_sec: float = 0.5,
    hop_length: int = 512,
) -> tuple[float, float]:
    """Trims only dead digital silence (< -55 dBFS) at track start/end."""
    duration = len(y) / float(sr)
    if len(y) == 0:
        return 0.0, 0.0

    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop_length)[0]
    dbfs = 20.0 * np.log10(rms + 1e-12)
    times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_length)

    non_silent = np.where(dbfs >= threshold_dbfs)[0]
    if len(non_silent) == 0:
        return 0.0, duration

    first_active = float(times[non_silent[0]])
    last_active = float(min(duration, times[non_silent[-1]] + hop_length / sr))

    active_start = first_active if first_active >= min_silence_sec else 0.0
    active_end = last_active if (duration - last_active) >= min_silence_sec else duration
    if active_end <= active_start:
        return 0.0, duration
    return round(active_start, 3), round(active_end, 3)


def extract_downbeats_and_bpm(y: np.ndarray, sr: int) -> tuple[float, list[float], np.ndarray]:
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr, onset_envelope=onset_env)
    bpm = float(np.atleast_1d(tempo)[0])
    if bpm <= 0.0 or not np.isfinite(bpm):
        bpm = 120.0

    if len(beat_frames) >= 4:
        # Select bar phase (0..3) with highest average onset strength
        phase_scores = [
            float(np.mean(onset_env[beat_frames[p::4]])) if len(beat_frames[p::4]) else -1.0
            for p in range(4)
        ]
        best_phase = int(np.argmax(phase_scores))
        downbeat_frames = beat_frames[best_phase::4]
        downbeats = [round(float(t), 3) for t in librosa.frames_to_time(downbeat_frames, sr=sr)]
    elif len(beat_frames) > 0:
        downbeats = [round(float(t), 3) for t in librosa.frames_to_time(beat_frames, sr=sr)]
    else:
        downbeats = [0.0]

    return round(bpm, 2), downbeats, onset_env


def detect_loop_body_bounds(
    y: np.ndarray,
    sr: int,
    active_start: float,
    active_end: float,
    downbeats: list[float],
) -> tuple[float, float]:
    """Finds steady, downbeat-aligned core bars for clean looping."""
    in_bounds = [t for t in downbeats if active_start <= t <= active_end]
    if len(in_bounds) < 3:
        return active_start, active_end

    bar_energies = []
    for i in range(len(in_bounds) - 1):
        s_idx = int(in_bounds[i] * sr)
        e_idx = int(in_bounds[i + 1] * sr)
        seg = y[s_idx:e_idx]
        bar_energies.append(float(np.sqrt(np.mean(seg ** 2))) if len(seg) > 0 else 0.0)

    median_e = float(np.median(bar_energies))
    steady_bars = [i for i, e in enumerate(bar_energies) if e >= 0.45 * median_e]
    if not steady_bars:
        return round(in_bounds[0], 3), round(in_bounds[-1], 3)

    loop_start = in_bounds[steady_bars[0]]
    loop_end = in_bounds[steady_bars[-1] + 1]
    if loop_end - loop_start < 2.0:
        return round(in_bounds[0], 3), round(in_bounds[-1], 3)
    return round(loop_start, 3), round(loop_end, 3)


def measure_integrated_lufs(y: np.ndarray, sr: int) -> float:
    """Measures ITU-R BS.1770 integrated loudness (LUFS) with short-clip fallback."""
    if len(y) >= int(0.5 * sr):
        meter = pyln.Meter(sr)
        lufs = float(meter.integrated_loudness(y.astype(np.float64)))
        if np.isfinite(lufs):
            return round(float(np.clip(lufs, -60.0, 0.0)), 2)

    rms = float(np.sqrt(np.mean(y ** 2))) + 1e-12
    fallback = 20.0 * np.log10(rms) - 0.691
    return round(float(np.clip(fallback, -60.0, 0.0)), 2)


def analyze_track_structure(
    y_mono: np.ndarray,
    sr: int,
    silence_threshold_dbfs: float = -55.0,
    min_silence_sec: float = 0.5,
) -> dict[str, Any]:
    duration_sec = round(len(y_mono) / float(sr), 3)
    bpm, downbeats, onset_env = extract_downbeats_and_bpm(y_mono, sr)
    camelot_key, mode = estimate_camelot_key(y_mono, sr)
    integrated_lufs = measure_integrated_lufs(y_mono, sr)

    active_start, active_end = detect_true_silence_bounds(
        y_mono, sr, threshold_dbfs=silence_threshold_dbfs, min_silence_sec=min_silence_sec
    )
    loop_start, loop_end = detect_loop_body_bounds(
        y_mono, sr, active_start, active_end, downbeats
    )

    # Energy arc on active region (Mode 1 temporal matching)
    s_i, e_i = int(active_start * sr), max(int(active_end * sr), int(active_start * sr) + 1)
    y_active = y_mono[s_i:e_i]
    rms_env = librosa.feature.rms(y=y_active, frame_length=2048, hop_length=512)[0]
    rms_max = float(np.max(rms_env)) + 1e-9
    rms_norm = rms_env / rms_max
    energy_std = round(float(np.std(rms_norm)), 4)

    bins = np.array_split(rms_norm, 3)
    energy_arc = [round(float(np.mean(b)) if len(b) else 0.0, 4) for b in bins]

    # Interpretable Valence & Arousal proxies in [-1.0, 1.0]
    centroid = float(np.mean(librosa.feature.spectral_centroid(y=y_active, sr=sr)))
    bright_norm = float(np.clip((centroid - 1800.0) / 2200.0, -1.0, 1.0))
    mode_bias = 0.45 if mode == "major" else -0.45
    valence = round(float(np.clip(mode_bias + 0.55 * bright_norm, -1.0, 1.0)), 4)

    bpm_norm = float(np.clip((bpm - 105.0) / 55.0, -1.0, 1.0))
    onset_norm = float(np.clip((float(np.mean(onset_env)) - 1.5) / 2.0, -1.0, 1.0))
    lufs_norm = float(np.clip((integrated_lufs + 18.0) / 10.0, -1.0, 1.0))
    arousal = round(
        float(np.clip(0.45 * bpm_norm + 0.35 * onset_norm + 0.20 * lufs_norm, -1.0, 1.0)),
        4,
    )

    return {
        "duration_sec": duration_sec,
        "bpm": bpm,
        "camelot_key": camelot_key,
        "valence": valence,
        "arousal": arousal,
        "integrated_lufs": integrated_lufs,
        "energy_std": energy_std,
        "energy_arc": energy_arc,
        "active_start_sec": active_start,
        "active_end_sec": active_end,
        "loop_body_start_sec": loop_start,
        "loop_body_end_sec": loop_end,
        "downbeats": downbeats,
    }