from pathlib import Path

import numpy as np

from src.audio_worker.calibrate_catalog import compute_and_save_calibration
from src.common.config import load_config
from src.common.db import TrackDB
from src.common.semantics import FUNERAL, is_funeral_fit
from src.common.vector_store import LocalVectorStore
from src.video_engine.narrative_router import build_narrative_plan


def test_majority_memorial_context_reaches_ambiguous_tail():
    scores = [
        {"funeral_memorial": 0.17, "graduation": 0.13, "emotional": 0.14, "uplifting": 0.12},
        {"funeral_memorial": 0.17, "graduation": 0.13, "emotional": 0.14, "uplifting": 0.12},
        {"funeral_memorial": 0.03, "graduation": 0.05, "emotional": 0.05, "uplifting": 0.15},
    ]
    windows = [
        {
            "window_id": i, "start_sec": i * 16, "end_sec": (i + 1) * 16,
            "all_tag_scores": tags, "valence": -0.3 if i < 2 else 0.4,
            "arousal": 0.0, "target_bpm": 95 if i < 2 else 140, "mean_flow": 1,
        }
        for i, tags in enumerate(scores)
    ]
    result = build_narrative_plan(
        48, windows, {"global_mean_flow": 1, "global_target_bpm": 115, "energy_std": 0, "energy_arc": [0, 0, 0], "timeline": {}},
        list(scores[0]), ["funeral_memorial", "graduation"], load_config(),
    )
    assert result["single_song_profile"]["occasion_lock"] == FUNERAL
    assert len(result["chapters"]) == 2
    assert all(ch["occasion_lock"] == FUNERAL for ch in result["chapters"])
    assert result["chapters"][1]["target_bpm"] == 105
    assert result["chapters"][0]["retrieval_tags"]["sad"] > 0


def test_occasion_and_acoustics_gate_somber_tracks():
    assert not is_funeral_fit({"occasion": "birthday", "valence": -0.8, "top_tags": [FUNERAL]})
    assert not is_funeral_fit({"valence": 0.4, "arousal": 0.1, "top_tags": [FUNERAL]})
    assert is_funeral_fit({"valence": -0.6, "arousal": -0.2, "top_tags": [FUNERAL]})


def test_calibration_recomputes_hubness_for_old_and_new_tracks(tmp_path: Path):
    from test_phase1_audio_worker import _DummyEmbedder, _make_synthetic_track
    from src.audio_worker.ingest_worker import ingest_single_file

    cfg = load_config()
    cfg["resolved_paths"]["catalog_audio"] = str(tmp_path / "catalog")
    refs = np.eye(512, dtype=np.float32)[:3]
    with TrackDB(tmp_path / "tracks.db") as db, LocalVectorStore(tmp_path / "vectors") as vectors:
        original = _make_synthetic_track(tmp_path / "original.wav")
        added = _make_synthetic_track(tmp_path / "added.wav", bpm=100.0)
        assert ingest_single_file(original, db, vectors, _DummyEmbedder(), cfg, set()) == "INDEXED"
        path = tmp_path / "calibration.json"
        first = compute_and_save_calibration(db, path, vectors, refs)
        assert ingest_single_file(added, db, vectors, _DummyEmbedder(), cfg, set()) == "INDEXED"
        second = compute_and_save_calibration(db, path, vectors, refs)
        assert first["indexed_track_count"] == 1 and second["indexed_track_count"] == 2
        assert first["track_hubness"].keys() < second["track_hubness"].keys()

