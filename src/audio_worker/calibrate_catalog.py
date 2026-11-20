# Global Calibration Bounds

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.common.db import TrackDB


def compute_and_save_calibration(db: TrackDB, out_path: Path | str) -> dict[str, Any]:
    rows = db.list_all_indexed()
    all_tag_sims: list[float] = []
    va_points: list[tuple[float, float]] = []

    for r in rows:
        if r.get("tag_scores_json"):
            scores = json.loads(r["tag_scores_json"])
            all_tag_sims.extend(float(v) for v in scores.values())
        if r.get("valence") is not None and r.get("arousal") is not None:
            va_points.append((float(r["valence"]), float(r["arousal"])))

    if len(all_tag_sims) >= 20:
        clap_low = float(np.percentile(all_tag_sims, 5))
        clap_high = float(np.percentile(all_tag_sims, 95))
        if clap_high - clap_low < 0.05:
            clap_low, clap_high = 0.15, 0.45
    else:
        clap_low, clap_high = 0.15, 0.45

    calibration = {
        "indexed_track_count": len(rows),
        "clap_sim_low": round(clap_low, 4),
        "clap_sim_high": round(clap_high, 4),
        "va_max_dist": 2.8284,  # max Euclidean distance in [-1, 1]^2
        "bpm_max_delta": 40.0,
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(calibration, indent=2), encoding="utf-8")
    return calibration