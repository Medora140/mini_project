# Runs HSV shot cut detection, mean frame luminance (for thriller/cut-to-black protection), and multi-threaded 256×256 OpenCV Farneback optical flow in a single pass—computing IUCVAE velocity $F_t$, positive motion intensity envelopes, normalized shifts quantized to $[-2, +2]$ (IUCVAE Eq. 17–23), clamped [4.5s, 10.0s] windows, peak-motion timestamps for VideoMAE bursts, and 3-bin visual energy arcs

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.video_engine.media_loader import VideoMetadata, stream_motion_frames


def _compute_hsv_hist(rgb_frame: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).flatten()
    total = float(np.sum(hist)) + 1e-9
    return (hist / total).astype(np.float32)


def _farneback_pair_mag(
    gray_prev: np.ndarray, gray_curr: np.ndarray, fb_cfg: dict[str, Any]
) -> np.ndarray:
    flow = cv2.calcOpticalFlowFarneback(
        gray_prev,
        gray_curr,
        None,
        float(fb_cfg["pyr_scale"]),
        int(fb_cfg["levels"]),
        int(fb_cfg["winsize"]),
        int(fb_cfg["iterations"]),
        int(fb_cfg["poly_n"]),
        float(fb_cfg["poly_sigma"]),
        0,
    )
    return np.hypot(flow[..., 0], flow[..., 1]).astype(np.float32)


def iucvae_quantize_shifts(values: list[float]) -> list[int]:
    """
    IUCVAE Eq. 20-23: normalizes per-window motion features around the video mean
    and quantizes them into relative dynamic shifts in [-2, +2].
    """
    if not values:
        return []
    arr = np.array(values, dtype=np.float64)
    mu = float(np.mean(arr))
    rng = float(np.max(arr) - np.min(arr))
    if rng < 1e-6:
        return [0] * len(values)
    normed = ((arr - mu) * 5.0) / rng
    return [int(np.clip(round(float(x)), -2, 2)) for x in normed]


def build_clamped_windows(
    cut_times: list[float],
    duration_sec: float,
    min_sec: float = 4.5,
    max_sec: float = 10.0,
) -> list[tuple[float, float]]:
    """
    Converts raw visual shot cuts into contiguous analysis windows clamped
    strictly to [min_sec, max_sec] (for videos >= min_sec).
    """
    if duration_sec <= 0.0:
        return []
    if duration_sec <= max_sec:
        return [(0.0, round(duration_sec, 3))]

    # Deduplicate and filter valid internal cuts
    clean_cuts = sorted(t for t in set(cut_times) if 0.5 < t < duration_sec - 0.5)
    boundaries = [0.0, *clean_cuts, duration_sec]

    # 1. Subdivide any raw shot longer than max_sec
    pieces: list[list[float]] = []
    for s, e in zip(boundaries[:-1], boundaries[1:]):
        seg_len = e - s
        if seg_len <= 1e-3:
            continue
        if seg_len > max_sec:
            n_sub = int(np.ceil(seg_len / max_sec))
            step = seg_len / n_sub
            for k in range(n_sub):
                pieces.append([s + k * step, s + (k + 1) * step])
        else:
            pieces.append([s, e])

    # 2. Merge any short piece (< min_sec) with neighbor, splitting evenly if > max_sec
    merged: list[list[float]] = []
    i = 0
    while i < len(pieces):
        s, e = pieces[i]
        while (e - s) < min_sec and (i + 1) < len(pieces):
            i += 1
            e = pieces[i][1]

        if (e - s) < min_sec and merged:
            # Short trailing tail -> merge into previous window
            merged[-1][1] = e
        else:
            merged.append([s, e])
        i += 1

    # 3. Final safety pass: ensure no merged window exceeds max_sec
    final_windows: list[tuple[float, float]] = []
    for s, e in merged:
        seg_len = e - s
        if seg_len > max_sec:
            n_sub = int(np.ceil(seg_len / max_sec))
            step = seg_len / n_sub
            for k in range(n_sub):
                final_windows.append((round(s + k * step, 3), round(s + (k + 1) * step, 3)))
        else:
            final_windows.append((round(s, 3), round(e, 3)))

    return final_windows


def analyze_video_motion(
    video_path: Path | str,
    meta: VideoMetadata,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    ve_cfg = cfg["video_engine"]
    rt_cfg = cfg["router"]
    fb_cfg = ve_cfg["farneback"]

    motion_fps = float(ve_cfg["motion_fps"])
    resize = (int(ve_cfg["flow_resize"][0]), int(ve_cfg["flow_resize"][1]))
    cpu_workers = int(cfg["hardware"].get("cpu_workers", 8))
    blackout_luma = float(rt_cfg["suspense_blackout_luma"])

    timestamps_all: list[float] = []
    flow_velocities: list[float] = []
    motion_intensities: list[float] = []
    luminances: list[float] = []
    hsv_deltas: list[float] = []
    raw_cuts: list[float] = []
    blackout_cut_times: list[float] = []

    prev_gray: np.ndarray | None = None
    prev_hist: np.ndarray | None = None
    prev_mag: np.ndarray | None = None
    prev_luma: float | None = None
    last_cut_ts = -10.0

    with ThreadPoolExecutor(max_workers=cpu_workers) as pool:
        for batch_ts, batch_rgb in stream_motion_frames(
            video_path, meta, target_fps=motion_fps, resize=resize, batch_size=64
        ):
            grays = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in batch_rgb]
            lumas = [float(np.mean(g)) for g in grays]
            hists = [_compute_hsv_hist(f) for f in batch_rgb]

            # Build consecutive frame pairs for parallel Farneback flow (OpenCV releases GIL)
            pairs: list[tuple[np.ndarray, np.ndarray]] = []
            for idx in range(len(grays)):
                if idx == 0:
                    if prev_gray is not None:
                        pairs.append((prev_gray, grays[0]))
                else:
                    pairs.append((grays[idx - 1], grays[idx]))

            mags = list(pool.map(lambda p: _farneback_pair_mag(p[0], p[1], fb_cfg), pairs))
            mag_cursor = 0

            for idx, ts in enumerate(batch_ts):
                ts_f = float(ts)
                luma = lumas[idx]
                hist = hists[idx]

                if prev_gray is None:
                    f_t = 0.0
                    intensity_t = 0.0
                    h_delta = 0.0
                    prev_mag = np.zeros_like(grays[0], dtype=np.float32)
                else:
                    mag = mags[mag_cursor]
                    mag_cursor += 1
                    # IUCVAE Eq. 17: average optical flow velocity across H*W
                    f_t = float(np.mean(mag))
                    # Positive-change influence envelope (Davis & Agrawala / IUCVAE)
                    intensity_t = float(np.mean(np.maximum(0.0, mag - prev_mag)))
                    prev_mag = mag

                    # Normalized L1 histogram distance in [0, 1]
                    h_delta = 0.5 * float(np.sum(np.abs(hist - prev_hist)))

                    # Detect blackout transitions vs standard visual cuts
                    is_blackout_drop = (luma <= blackout_luma) and (prev_luma is not None and prev_luma > blackout_luma * 2.0)
                    if is_blackout_drop:
                        blackout_cut_times.append(round(ts_f, 3))
                    elif h_delta >= 0.45 and (ts_f - last_cut_ts) >= 0.75:
                        raw_cuts.append(round(ts_f, 3))
                        last_cut_ts = ts_f
                    if is_blackout_drop or h_delta >= 0.45:
                        # Discontinuous shots have no meaningful inter-frame velocity.
                        f_t = intensity_t = 0.0
                        prev_mag = np.zeros_like(mag)

                timestamps_all.append(round(ts_f, 3))
                flow_velocities.append(round(f_t, 5))
                motion_intensities.append(round(intensity_t, 5))
                luminances.append(round(luma, 2))
                hsv_deltas.append(round(h_delta, 4))

                prev_gray = grays[idx]
                prev_hist = hist
                prev_luma = luma

    if not timestamps_all:
        raise ValueError("The video produced no motion frames.")
    ts_arr = np.array(timestamps_all, dtype=np.float64)
    flow_arr = np.array(flow_velocities, dtype=np.float64)
    int_arr = np.array(motion_intensities, dtype=np.float64)
    luma_arr = np.array(luminances, dtype=np.float64)

    windows_bounds = build_clamped_windows(
        raw_cuts,
        meta.duration_sec,
        min_sec=float(ve_cfg["window_min_sec"]),
        max_sec=float(ve_cfg["window_max_sec"]),
    )

    raw_win_speeds: list[float] = []
    raw_win_intensities: list[float] = []
    windows: list[dict[str, Any]] = []

    for wid, (w_start, w_end) in enumerate(windows_bounds):
        mask = (ts_arr >= w_start) & (ts_arr <= w_end)
        if not np.any(mask):
            nearest = int(np.argmin(np.abs(ts_arr - 0.5 * (w_start + w_end)))) if len(ts_arr) else 0
            w_ts = ts_arr[nearest : nearest + 1]
            w_flow = flow_arr[nearest : nearest + 1]
            w_int = int_arr[nearest : nearest + 1]
            w_luma = luma_arr[nearest : nearest + 1]
        else:
            w_ts = ts_arr[mask]
            w_flow = flow_arr[mask]
            w_int = int_arr[mask]
            w_luma = luma_arr[mask]

        mean_flow = float(np.mean(w_flow))
        peak_idx = int(np.argmax(w_flow))
        peak_flow = float(w_flow[peak_idx])
        peak_flow_sec = float(w_ts[peak_idx])
        mean_int = float(np.mean(w_int))
        min_luma = float(np.min(w_luma))
        mean_luma = float(np.mean(w_luma))

        raw_win_speeds.append(mean_flow)
        raw_win_intensities.append(mean_int)

        windows.append(
            {
                "window_id": wid,
                "start_sec": w_start,
                "end_sec": w_end,
                "duration_sec": round(w_end - w_start, 3),
                "mean_flow": round(mean_flow, 4),
                "peak_flow": round(peak_flow, 4),
                "peak_flow_sec": round(peak_flow_sec, 3),
                "peak_to_mean_ratio": round(peak_flow / max(mean_flow, 1e-4), 3),
                "mean_intensity": round(mean_int, 4),
                "min_luma": round(min_luma, 2),
                "mean_luma": round(mean_luma, 2),
                "has_blackout": bool(min_luma <= blackout_luma),
                "has_hard_cut_start": any(abs(c - w_start) <= 0.35 for c in raw_cuts),
            }
        )

    # IUCVAE quantized shifts [-2, +2] and per-window target BPM
    speed_shifts = iucvae_quantize_shifts(raw_win_speeds)
    intensity_shifts = iucvae_quantize_shifts(raw_win_intensities)

    for w, s_shift, i_shift in zip(windows, speed_shifts, intensity_shifts):
        base_bpm = 78.0 + 62.0 * (1.0 - np.exp(-w["mean_flow"] / 3.0))
        target_bpm = float(np.clip(base_bpm + 5.0 * s_shift + 3.0 * i_shift, 68.0, 165.0))
        w["iucvae_speed_shift"] = s_shift
        w["iucvae_intensity_shift"] = i_shift
        w["target_bpm"] = round(target_bpm, 1)

    # Global motion arc (matches Phase 1's 3-bin normalized audio energy arc)
    flow_max = float(np.max(flow_arr)) + 1e-9 if len(flow_arr) else 1.0
    flow_norm = flow_arr / flow_max if len(flow_arr) else np.zeros(3)
    energy_std = round(float(np.std(flow_norm)), 4)
    bins = np.array_split(flow_norm, 3)
    energy_arc = [round(float(np.mean(b)) if len(b) else 0.0, 4) for b in bins]

    return {
        "global_mean_flow": round(float(np.mean(flow_arr)) if len(flow_arr) else 0.0, 4),
        "global_target_bpm": round(
            float(np.mean([w["target_bpm"] for w in windows])) if windows else 110.0, 1
        ),
        "energy_std": energy_std,
        "energy_arc": energy_arc,
        "raw_cuts": raw_cuts,
        "blackout_cut_times": blackout_cut_times,
        "windows": windows,
        "timeline": {
            "timestamps": timestamps_all,
            "flow": flow_velocities,
            "intensity": motion_intensities,
            "luma": luminances,
            "hsv_delta": hsv_deltas,
        },
    }