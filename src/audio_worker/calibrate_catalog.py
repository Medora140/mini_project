from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from src.common.artifacts import write_json_atomic
from src.common.context_tags import SUPPORTING_EVENTS
from src.common.db import TrackDB
from src.common.semantics import SOMBER_TAGS

if TYPE_CHECKING:
    from src.common.vector_store import LocalVectorStore


def compute_and_save_calibration(
    db: TrackDB,
    out_path: Path | str,
    vector_store: "LocalVectorStore | None" = None,
    tag_embeddings: np.ndarray | None = None,
    tags: list[str] | None = None,
) -> dict[str, Any]:
    """Fit one global calibration to independent CLAP text queries over the entire catalog."""
    ids = {row["track_id"] for row in db.list_all_indexed()}
    calibration: dict[str, Any] = {
        "version": 4,
        "indexed_track_count": len(ids),
        "clap_center": 0.3,
        "clap_scale": 0.10,
        "hubness_strength": 0.50,
        "hubness_probe_top_k": 5,
        "hubness_mean": 0.0,
        "track_hubness": {},
        "va_max_dist": 2.8284,
        "bpm_max_delta": 40.0,
    }
    if vector_store is not None and tag_embeddings is not None:
        points = {str(point.id): point.vector for point in vector_store.iter_points(with_vectors=True)}
        if points.keys() != ids:
            raise RuntimeError("SQLite and Qdrant differ after reconciliation. Calibration was not replaced.")
        if points:
            names = sorted(ids)
            audio = np.asarray([points[tid] for tid in names], dtype=np.float32)
            probes = np.asarray(tag_embeddings, dtype=np.float32)
            if audio.ndim != 2 or probes.ndim != 2 or audio.shape[1] != probes.shape[1]:
                raise ValueError("CLAP index and text bank vector dimensions differ.")
            probes = probes / np.maximum(np.linalg.norm(probes, axis=1, keepdims=True), 1e-8)
            if tags:
                scene_cues = [SOMBER_TAGS, *(
                    (event, *sorted(support), "joyful") for event, support in SUPPORTING_EVENTS.items()
                )]
                for cues in scene_cues:
                    indices = [tags.index(tag) for tag in cues if tag in tags]
                    if len(indices) > 1:
                        blend = probes[indices].mean(axis=0)
                        blend /= max(float(np.linalg.norm(blend)), 1e-8)
                        probes = np.vstack((probes, blend))
            audio /= np.maximum(np.linalg.norm(audio, axis=1, keepdims=True), 1e-8)
            scores = probes @ audio.T
            neighbors = min(calibration["hubness_probe_top_k"], len(names))
            # Stable tie ordering without allocating a full probes x tracks index matrix.
            top_hits = np.stack([np.argsort(-row, kind="stable")[:neighbors].copy() for row in scores])
            hubness = np.bincount(top_hits.ravel(), minlength=len(names)) / len(probes)
            center = neighbors / len(names)
            excess = np.maximum(hubness - center, 0.0)
            corrected = scores - calibration["hubness_strength"] * excess
            q25, median, q75 = np.percentile(corrected, [25, 50, 75])
            calibration.update(
                clap_center=round(float(median), 6),
                clap_scale=round(max(float(q75 - q25) / 1.349, 0.035), 6),
                hubness_mean=round(center, 6),
                track_hubness=dict(zip(names, (round(float(v), 6) for v in hubness))),
            )
    write_json_atomic(out_path, calibration)
    return calibration

