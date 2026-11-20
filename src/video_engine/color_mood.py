# Extracts lighting-invariant log-chroma chromaticity histograms plus warmth and brightness cues to anchor visual Valence and Arousal

import cv2
import numpy as np


def compute_log_chroma_features(frames_rgb: np.ndarray, bins: int = 16) -> dict[str, float | list[float]]:
    """
    Computes V-MusProd style lighting-invariant log-chroma histograms:
      u = log((R + eps) / (G + eps)), v = log((B + eps) / (G + eps))
    and maps warmth, brightness, and saturation into visual Valence/Arousal cues.
    """
    if frames_rgb.size == 0:
        return {
            "log_chroma_hist": [0.0] * (bins * bins),
            "color_valence": 0.0,
            "color_arousal": 0.0,
            "warmth": 0.0,
            "mean_brightness": 0.5,
            "mean_saturation": 0.0,
        }

    # Downscale frames for fast color stats
    sampled = frames_rgb.astype(np.float32) / 255.0
    eps = 1e-3
    r = sampled[..., 0] + eps
    g = sampled[..., 1] + eps
    b = sampled[..., 2] + eps

    u = np.log(r / g)
    v = np.log(b / g)

    # 2D log-chroma histogram over [-2.0, 2.0]^2
    hist2d, _, _ = np.histogram2d(
        u.ravel(), v.ravel(), bins=bins, range=[[-2.0, 2.0], [-2.0, 2.0]]
    )
    hist_flat = hist2d.flatten().astype(np.float32)
    hist_flat /= float(np.sum(hist_flat)) + 1e-9

    # Warmth: red/yellow dominance over blue in log-chroma space
    warmth = float(np.clip(np.mean(u - v) / 0.8, -1.0, 1.0))

    # Brightness & saturation in HSV
    bright_vals = []
    sat_vals = []
    for f in frames_rgb:
        hsv = cv2.cvtColor(f, cv2.COLOR_RGB2HSV)
        sat_vals.append(float(np.mean(hsv[..., 1])) / 255.0)
        bright_vals.append(float(np.mean(hsv[..., 2])) / 255.0)

    mean_bright = float(np.mean(bright_vals))
    mean_sat = float(np.mean(sat_vals))

    # Bright + warm -> positive valence; dark + cool/desaturated -> negative valence
    color_valence = float(
        np.clip(0.55 * ((mean_bright - 0.45) / 0.35) + 0.30 * warmth + 0.15 * (mean_sat - 0.4), -1.0, 1.0)
    )
    # High saturation + contrast -> higher visual arousal
    color_arousal = float(
        np.clip(0.65 * ((mean_sat - 0.35) / 0.35) + 0.35 * ((mean_bright - 0.35) / 0.4), -1.0, 1.0)
    )

    return {
        "log_chroma_hist": [round(float(x), 5) for x in hist_flat],
        "color_valence": round(color_valence, 4),
        "color_arousal": round(color_arousal, 4),
        "warmth": round(warmth, 4),
        "mean_brightness": round(mean_bright, 4),
        "mean_saturation": round(mean_sat, 4),
    }