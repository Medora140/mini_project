# Decode 16 kHz mono audio and keep separate raw activity and merged dialogue spans.

import subprocess
from threading import Lock
from pathlib import Path
from typing import Any

import numpy as np
import torch
from silero_vad import get_speech_timestamps, load_silero_vad

_CACHED_VAD_MODEL = None
_VAD_LOCK = Lock()


def _get_vad_model():
    global _CACHED_VAD_MODEL
    if _CACHED_VAD_MODEL is None:
        _CACHED_VAD_MODEL = load_silero_vad()
    return _CACHED_VAD_MODEL


def morphological_close_intervals(
    intervals: list[tuple[float, float]],
    max_gap_sec: float = 1.2,
    duration_sec: float | None = None,
) -> list[list[float]]:
    """Merges adjacent speech spans for dialogue coverage and retrieval."""
    if not intervals:
        return []

    sorted_iv = sorted(intervals, key=lambda x: x[0])
    merged: list[list[float]] = []

    for start, end in sorted_iv:
        s = max(0.0, float(start))
        e = float(end)
        if duration_sec is not None:
            e = min(float(duration_sec), e)
        if e <= s:
            continue

        if not merged:
            merged.append([round(s, 3), round(e, 3)])
        else:
            prev_end = merged[-1][1]
            if s - prev_end <= max_gap_sec:
                merged[-1][1] = round(max(prev_end, e), 3)
            else:
                merged.append([round(s, 3), round(e, 3)])

    return merged


def _extract_audio_16k_mono(video_path: Path | str, sr: int = 16000) -> np.ndarray:
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-vn",
        "-map",
        "0:a:0",
        "-af",
        "aresample=async=1:first_pts=0",
        "-ac",
        "1",
        "-ar",
        str(sr),
        "-f",
        "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0:
        detail = proc.stderr.decode(errors="replace").strip()
        raise ValueError(f"Could not decode audio for speech detection: {detail}")
    if not proc.stdout:
        return np.array([], dtype=np.float32)
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def analyze_speech(
    video_path: Path | str,
    has_audio: bool,
    duration_sec: float,
    sr: int = 16000,
    closing_gap_sec: float = 1.2,
    vad_threshold: float = 0.5,
) -> dict[str, Any]:
    """
    Detects speech intervals without running speech-to-text.
    Skips cleanly when `has_audio == False`.
    """
    if not has_audio or duration_sec <= 0.0:
        return {
            "has_audio": False,
            "speech_ratio": 0.0,
            "speech_intervals": [],
            "speech_activity_intervals": [],
            "raw_segment_count": 0,
        }

    wav_np = _extract_audio_16k_mono(video_path, sr=sr)
    if wav_np.size == 0:
        return {
            "has_audio": False,
            "speech_ratio": 0.0,
            "speech_intervals": [],
            "speech_activity_intervals": [],
            "raw_segment_count": 0,
        }

    with _VAD_LOCK:
        raw_ts = get_speech_timestamps(
            torch.from_numpy(wav_np),
            _get_vad_model(),
            sampling_rate=sr,
            threshold=vad_threshold,
            return_seconds=True,
            time_resolution=3,
        )

    raw_intervals = [(float(seg["start"]), float(seg["end"])) for seg in raw_ts]
    merged = morphological_close_intervals(
        raw_intervals, max_gap_sec=closing_gap_sec, duration_sec=duration_sec
    )

    activity = morphological_close_intervals(raw_intervals, 0.0, duration_sec)
    speech_sec = sum(max(0.0, e - s) for s, e in activity)
    speech_ratio = round(float(np.clip(speech_sec / max(duration_sec, 1e-6), 0.0, 1.0)), 4)

    return {
        "has_audio": True,
        "speech_ratio": speech_ratio,
        "speech_intervals": merged,
        "speech_activity_intervals": morphological_close_intervals(
            raw_intervals, max_gap_sec=0.0, duration_sec=duration_sec
        ),
        "raw_segment_count": len(raw_intervals),
    }