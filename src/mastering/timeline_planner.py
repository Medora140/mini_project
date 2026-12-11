# Camelot Wheel harmonic compatibility, smart transition selection (1.5s beat-matched crossfade vs. 0.8s clean fade), post-transition exact chapter lengths, dual-boundary (active_start/end vs. loop_body_start/end) slicing, and downbeat-snapped atempo (0.97–1.03) solving.

import json
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.common.db import TrackDB


def parse_camelot(key_str: str | None) -> tuple[int, str] | None:
    if not key_str:
        return None
    s = key_str.strip().upper()
    if len(s) < 2 or s[-1] not in ("A", "B"):
        return None
    try:
        num = int(s[:-1])
    except ValueError:
        return None
    if not (1 <= num <= 12):
        return None
    return num, s[-1]


def are_camelot_compatible(key_a: str | None, key_b: str | None) -> bool:
    """True for identical key, adjacent wheel step (±1 same letter), or relative major/minor."""
    pa, pb = parse_camelot(key_a), parse_camelot(key_b)
    if pa is None or pb is None:
        return False
    na, la = pa
    nb, lb = pb
    if na == nb:
        return True  # Same key or relative major/minor (e.g. 8A <-> 8B)
    if la == lb and ((na - nb) % 12 in (1, 11)):
        return True  # Adjacent Camelot step (e.g. 12B <-> 1B)
    return False


def choose_transition(
    bpm_a: float,
    key_a: str | None,
    bpm_b: float,
    key_b: str | None,
    mastering_cfg: dict[str, Any],
) -> dict[str, Any]:
    max_diff_pct = float(mastering_cfg["crossfade_max_bpm_diff_pct"])
    bpm_diff_pct = abs(bpm_a - bpm_b) / max(min(bpm_a, bpm_b), 1.0)
    harmonic_ok = are_camelot_compatible(key_a, key_b)

    if bpm_diff_pct < max_diff_pct and harmonic_ok:
        return {
            "type": "crossfade",
            "duration_sec": float(mastering_cfg["crossfade_sec"]),
            "bpm_diff_pct": round(bpm_diff_pct, 4),
            "camelot_compatible": True,
        }
    return {
        "type": "clean_fade",
        "duration_sec": float(mastering_cfg["clean_fade_sec"]),
        "bpm_diff_pct": round(bpm_diff_pct, 4),
        "camelot_compatible": harmonic_ok,
    }


@dataclass
class SegmentAudioPlan:
    chapter_id: int
    track_id: str
    filepath: str
    title: str
    bpm: float
    camelot_key: str
    integrated_lufs: float
    timeline_start_sec: float
    timeline_end_sec: float
    render_duration_sec: float
    needs_loop: bool
    active_start_sec: float
    active_end_sec: float
    loop_body_start_sec: float
    loop_body_end_sec: float
    source_trim_start_sec: float
    source_trim_end_sec: float
    atempo: float
    fade_in_sec: float
    fade_out_sec: float


def _solve_downbeat_and_atempo(
    active_start: float,
    active_end: float,
    downbeats: list[float],
    target_dur: float,
    atempo_min: float = 0.97,
    atempo_max: float = 1.03,
) -> tuple[float, float, float]:
    """
    Finds a downbeat end point near `active_start + target_dur` whose natural span
    can be gently time-stretched (`atempo` in [0.97, 1.03]) to match `target_dur` exactly.
    """
    desired_end = active_start + target_dur
    min_raw = target_dur * atempo_min
    max_raw = target_dur * atempo_max

    candidates = [
        db
        for db in downbeats
        if (active_start + min_raw) <= db <= min(active_end, active_start + max_raw)
    ]
    if candidates:
        best_end = min(candidates, key=lambda d: abs(d - desired_end))
        raw_len = best_end - active_start
        ratio = float(np.clip(raw_len / max(target_dur, 1e-4), atempo_min, atempo_max))
        return round(active_start, 4), round(best_end, 4), round(ratio, 5)

    # No downbeat inside ±3% window -> exact trim with neutral tempo
    end_sec = min(active_end, desired_end)
    atempo = float(np.clip((end_sec - active_start) / max(target_dur, 1e-4), atempo_min, 1.0))
    return round(active_start, 4), round(end_sec, 4), round(atempo, 5)


def build_mastering_plan(
    video_duration_sec: float,
    has_audio: bool,
    speech_ratio: float,
    speech_intervals: list[list[float]],
    suspense_events: list[dict[str, float]],
    chapter_selections: list[dict[str, Any]],
    db: TrackDB,
    cfg: dict[str, Any],
    replace_original_audio: bool = True,
    mix_options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Builds a post-transition, downbeat-snapped mastering plan.
    `chapter_selections` is a list of dicts:
      [{"chapter_id": 0, "start_sec": 0.0, "end_sec": 48.5, "track_id": "<uuid>"}, ...]
    (Pass 1 entry spanning [0.0, video_duration_sec] for Single-Song Mode.)
    """
    if not math.isfinite(video_duration_sec) or video_duration_sec <= 0:
        raise ValueError("Mastering requires a positive video duration.")
    if not chapter_selections:
        raise ValueError("chapter_selections cannot be empty.")

    # One song assigned to adjacent chapters plays continuously through their boundary.
    selections: list[dict[str, Any]] = []
    previous_end = 0.0
    for selection in chapter_selections:
        start = float(selection["start_sec"])
        end = float(selection["end_sec"])
        if not math.isfinite(start) or not math.isfinite(end) or end <= start:
            raise ValueError("Chapter boundaries must be finite and increasing.")
        if abs(start - previous_end) > 0.01:
            raise ValueError("Chapters must cover a continuous video timeline.")
        previous_end = end
        if selections and selection["track_id"] == selections[-1]["track_id"]:
            selections[-1]["end_sec"] = end
        else:
            selections.append(dict(selection))
    if abs(previous_end - video_duration_sec) > 0.01:
        raise ValueError("The final chapter must end at the video duration.")
    chapter_selections = selections

    m_cfg = dict(cfg["mastering"])
    requested = dict(mix_options or {})

    def bounded(name: str, default: float, low: float, high: float) -> float:
        value = float(requested.get(name, default))
        if not math.isfinite(value) or value < low or value > high:
            raise ValueError(f"{name} must be between {low:g} and {high:g}.")
        return value

    controls = {
        "bgm_gain_db": bounded("bgm_gain_db", 0.0, -12.0, 6.0),
        "speech_ducking": bool(requested.get("speech_ducking", True)),
        "speech_duck_strength": bounded("speech_duck_strength", 1.0, 0.0, 1.5),
        "crossfade_sec": bounded("crossfade_sec", float(m_cfg["crossfade_sec"]), 0.1, 4.0),
        "clean_fade_sec": bounded("clean_fade_sec", float(m_cfg["clean_fade_sec"]), 0.0, 4.0),
        "crossfade_max_bpm_diff_pct": bounded(
            "crossfade_max_bpm_diff_pct", float(m_cfg["crossfade_max_bpm_diff_pct"]), 0.01, 0.5
        ),
    }
    m_cfg["crossfade_sec"] = controls["crossfade_sec"]
    m_cfg["clean_fade_sec"] = controls["clean_fade_sec"]
    m_cfg["crossfade_max_bpm_diff_pct"] = controls["crossfade_max_bpm_diff_pct"]
    atempo_min = float(m_cfg["atempo_min"])
    atempo_max = float(m_cfg["atempo_max"])
    micro_fade_sec = float(m_cfg["micro_fade_ms"]) / 1000.0

    # Resolve SQLite metadata for every selected track
    resolved_tracks: list[dict[str, Any]] = []
    for sel in chapter_selections:
        row = db.get_by_id(sel["track_id"])
        if row is None:
            raise KeyError(f"Track ID not found in SQLite tracks.db: {sel['track_id']}")
        resolved_tracks.append(row)

    # 1. Decide transitions between consecutive chapters FIRST
    transitions: list[dict[str, Any]] = []
    for i in range(len(resolved_tracks) - 1):
        tr = choose_transition(
            bpm_a=float(resolved_tracks[i]["bpm"]),
            key_a=resolved_tracks[i]["camelot_key"],
            bpm_b=float(resolved_tracks[i + 1]["bpm"]),
            key_b=resolved_tracks[i + 1]["camelot_key"],
            mastering_cfg=m_cfg,
        )
        if tr["type"] == "crossfade":
            left = float(chapter_selections[i]["end_sec"]) - float(chapter_selections[i]["start_sec"])
            right = float(chapter_selections[i + 1]["end_sec"]) - float(chapter_selections[i + 1]["start_sec"])
            tr["duration_sec"] = min(tr["duration_sec"], 0.5 * left, 0.5 * right)
        transitions.append(tr)

    # 2. Compute exact post-transition render durations so cumulative drift == 0
    segments: list[SegmentAudioPlan] = []
    n_seg = len(chapter_selections)

    for i, (sel, row) in enumerate(zip(chapter_selections, resolved_tracks)):
        t_start = float(sel["start_sec"])
        t_end = float(sel["end_sec"])
        if i == 0:
            t_start = 0.0
        if i == n_seg - 1:
            t_end = float(video_duration_sec)
        base_dur = t_end - t_start

        prev_tr = transitions[i - 1] if i > 0 else None
        next_tr = transitions[i] if i < n_seg - 1 else None

        # Crossfades add half the overlap duration to each bordering segment
        extra_left = (0.5 * prev_tr["duration_sec"]) if (prev_tr and prev_tr["type"] == "crossfade") else 0.0
        extra_right = (0.5 * next_tr["duration_sec"]) if (next_tr and next_tr["type"] == "crossfade") else 0.0
        render_dur = round(base_dur + extra_left + extra_right, 4)

        fade_in = (
            prev_tr["duration_sec"]
            if (prev_tr and prev_tr["type"] == "clean_fade")
            else (micro_fade_sec if i == 0 else 0.0)
        )
        fade_out = (
            next_tr["duration_sec"]
            if (next_tr and next_tr["type"] == "clean_fade")
            else (min(0.6, max(micro_fade_sec, base_dur * 0.1)) if i == n_seg - 1 else 0.0)
        )

        active_start = float(row["active_start_sec"] or 0.0)
        active_end = float(row["active_end_sec"] or row["duration_sec"])
        loop_start = float(row["loop_body_start_sec"] or active_start)
        loop_end = float(row["loop_body_end_sec"] or active_end)
        downbeats = json.loads(row["downbeats_json"]) if row.get("downbeats_json") else []

        active_span = max(0.1, active_end - active_start)
        needs_loop = active_span < (render_dur * atempo_min)

        if not needs_loop:
            trim_s, trim_e, atempo = _solve_downbeat_and_atempo(
                active_start, active_end, downbeats, render_dur, atempo_min, atempo_max
            )
        else:
            # Looping mode uses active_start -> loop_end (head) + loop_start -> loop_end repeats
            trim_s, trim_e, atempo = active_start, loop_end, 1.0

        segments.append(
            SegmentAudioPlan(
                chapter_id=int(sel.get("chapter_id", i)),
                track_id=row["track_id"],
                filepath=row["filepath"],
                title=row["title"],
                bpm=float(row["bpm"]),
                camelot_key=str(row["camelot_key"] or "8B"),
                integrated_lufs=float(row["integrated_lufs"] or -16.0),
                timeline_start_sec=round(t_start, 4),
                timeline_end_sec=round(t_end, 4),
                render_duration_sec=render_dur,
                needs_loop=needs_loop,
                active_start_sec=active_start,
                active_end_sec=active_end,
                loop_body_start_sec=loop_start,
                loop_body_end_sec=loop_end,
                source_trim_start_sec=trim_s,
                source_trim_end_sec=trim_e,
                atempo=atempo,
                fade_in_sec=round(min(fade_in, render_dur * 0.4), 4),
                fade_out_sec=round(min(fade_out, render_dur * 0.4), 4),
            )
        )

    keep_original = bool(has_audio and not replace_original_audio)
    use_dialogue_target = bool(keep_original and speech_ratio >= 0.05)
    target_lufs = float(
        m_cfg["target_lufs_dialogue"] if use_dialogue_target else m_cfg["target_lufs_solo"]
    )
    if not keep_original:
        target_lufs += controls["bgm_gain_db"]

    return {
        "video_duration_sec": round(float(video_duration_sec), 4),
        "has_audio": bool(has_audio),
        "replace_original_audio": bool(replace_original_audio),
        "speech_ratio": float(speech_ratio),
        "target_lufs": target_lufs,
        "speech_intervals": speech_intervals if keep_original else [],
        "suspense_events": suspense_events,
        "segments": segments,
        "transitions": transitions,
        "mix_options": controls,
    }