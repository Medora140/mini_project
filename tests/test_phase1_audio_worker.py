from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.audio_worker.build_tag_bank import load_canonical_tags
from src.audio_worker.calibrate_catalog import compute_and_save_calibration
from src.audio_worker.ingest_worker import ingest_single_file
from src.audio_worker.structure_analyzer import analyze_track_structure
from src.audio_worker.vocal_check import estimate_vocal_ratio
from src.common.config import load_config
from src.common.db import TrackDB
from src.common.vector_store import LocalVectorStore


class _DummyEmbedder:
    """Fast deterministic stub for unit-testing write-ahead crash recovery."""

    def embed_and_tag(self, y_48k: np.ndarray, sr: int = 48000, top_k: int = 8):
        rng = np.random.default_rng(int(abs(np.sum(y_48k[:1000])) * 1000) % (2**31))
        vec = rng.normal(size=512).astype(np.float32)
        vec /= np.linalg.norm(vec)
        return {
            "vector": vec.tolist(),
            "top_tags": ["happy", "piano", "pop", "birthday"],
            "tag_scores": {"happy": 0.41, "piano": 0.36, "pop": 0.32, "birthday": 0.29},
            "occasion": "birthday",
        }


def _make_synthetic_track(path: Path, sr: int = 48000, bpm: float = 120.0) -> Path:
    """1.0s dead silence + 8.0s C-major pulsed chord + 1.0s dead silence."""
    t_body = np.linspace(0, 8.0, int(8.0 * sr), endpoint=False)
    chord = (
        0.25 * np.sin(2 * np.pi * 261.63 * t_body)  # C4
        + 0.20 * np.sin(2 * np.pi * 329.63 * t_body)  # E4
        + 0.20 * np.sin(2 * np.pi * 392.00 * t_body)  # G4
    )
    beat_hz = bpm / 60.0
    pulse = 0.55 + 0.45 * np.maximum(0.0, np.sin(2 * np.pi * beat_hz * t_body))
    body = (chord * pulse).astype(np.float32)

    silence = np.zeros(int(1.0 * sr), dtype=np.float32)
    full = np.concatenate([silence, body, silence])
    sf.write(str(path), full, sr)
    return path


def test_canonical_tags_count_and_uniqueness():
    cfg = load_config()
    tags, categories, prompts = load_canonical_tags(cfg["resolved_paths"]["canonical_tags_yaml"])
    assert len(tags) == 150
    assert len(set(tags)) == 150
    assert set(categories) == {"mood", "genre", "instruments", "occasion"}
    assert len(prompts) == 150


def test_structure_analyzer_silence_key_lufs_and_arc(tmp_path: Path):
    wav = _make_synthetic_track(tmp_path / "cmaj_120.wav", sr=48000, bpm=120.0)
    y, sr = sf.read(str(wav), dtype="float32")

    res = analyze_track_structure(y, sr)
    assert abs(res["duration_sec"] - 10.0) < 0.05
    assert 0.8 <= res["active_start_sec"] <= 1.2
    assert 8.8 <= res["active_end_sec"] <= 9.2
    assert res["camelot_key"] == "8B"  # C Major
    assert -30.0 <= res["integrated_lufs"] <= -5.0
    assert len(res["energy_arc"]) == 3
    assert len(res["downbeats"]) >= 2

    vocal_ratio = estimate_vocal_ratio(wav, y, sr, use_demucs_if_ambiguous=False)
    assert 0.0 <= vocal_ratio <= 1.0


def test_write_ahead_crash_recovery_zero_drift(tmp_path: Path):
    cfg = load_config()
    cfg["resolved_paths"]["catalog_audio"] = str(tmp_path / "catalog")
    wav = _make_synthetic_track(tmp_path / "happy_birthday_piano.wav")
    embedder = _DummyEmbedder()

    with (
        TrackDB(tmp_path / "tracks.db") as db,
        LocalVectorStore(tmp_path / "qdrant", collection_name="test_col") as vstore,
    ):
        # 1. Simulate crash right before Qdrant upsert
        def _boom(_tid: str) -> None:
            raise RuntimeError("Simulated power loss before Qdrant commit")

        with pytest.raises(RuntimeError, match="Simulated power loss"):
            ingest_single_file(
                wav, db, vstore, embedder, cfg, {"birthday", "wedding"}, before_qdrant_hook=_boom
            )

        assert len(db.list_by_status(("FAILED",))) == 1
        assert len(vstore.list_all_ids()) == 0

        # 2. Restart -> Reconcile -> Re-ingest cleanly
        vstore.reconcile_with_db(db)
        status = ingest_single_file(wav, db, vstore, embedder, cfg, {"birthday", "wedding"})
        assert status == "INDEXED"

        # 3. Verify idempotency (second run skips) and zero drift
        assert ingest_single_file(wav, db, vstore, embedder, cfg, {"birthday", "wedding"}) == "SKIPPED"
        indexed_rows = db.list_all_indexed()
        assert len(indexed_rows) == 1
        assert indexed_rows[0]["occasion"] == "birthday"
        assert vstore.list_all_ids() == {indexed_rows[0]["track_id"]}

        # 4. Simulate orphan Qdrant vector and verify reconciler removes it
        vstore.upsert_track("00000000-0000-0000-0000-000000000099", [0.1] * 512, {"bpm": 100})
        rec = vstore.reconcile_with_db(db)
        assert "00000000-0000-0000-0000-000000000099" in rec["deleted_qdrant_orphans"]
        assert vstore.list_all_ids() == {indexed_rows[0]["track_id"]}

        cal = compute_and_save_calibration(db, tmp_path / "calibration.json")
        assert cal["indexed_track_count"] == 1

def test_silence_is_not_a_song(tmp_path):
    cfg = load_config()
    cfg["resolved_paths"]["catalog_audio"] = str(tmp_path / "managed")
    source = tmp_path / "silent.wav"
    sf.write(source, np.zeros(48000), 48000)
    with TrackDB(tmp_path / "db") as db, LocalVectorStore(tmp_path / "vectors") as store:
        with pytest.raises(ValueError, match="silent"):
            ingest_single_file(source, db, store, _DummyEmbedder(), cfg, set())
        assert not store.list_all_ids() and not db.list_all_indexed()


def test_metadata_refresh_reuses_vector(tmp_path):
    from types import SimpleNamespace
    import torch

    cfg = load_config()
    cfg["resolved_paths"]["catalog_audio"] = str(tmp_path / "managed")
    source = _make_synthetic_track(tmp_path / "birthday.wav")
    with TrackDB(tmp_path / "db") as db, LocalVectorStore(tmp_path / "vectors") as store:
        known = {"birthday", "wedding"}
        ingest_single_file(source, db, store, _DummyEmbedder(), cfg, known)
        renamed = source.rename(tmp_path / "wedding.wav")
        bank = SimpleNamespace(tags=list(known), categories=["occasion"] * 2,
                               tag_embeddings=torch.eye(2, 512))
        assert ingest_single_file(renamed, db, store, bank, cfg, known, refresh_tags=True) == "REFRESHED"
        row, = db.list_all_indexed()
        point, = store.client.retrieve(store.collection_name, ids=[row["track_id"]])
        assert row["occasion"] == point.payload["occasion"] == "wedding"
