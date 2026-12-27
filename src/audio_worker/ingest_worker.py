# Transactional Event-Driven Worker

import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable

import librosa
import numpy as np
from tqdm import tqdm

from src.audio_worker.build_tag_bank import build_tag_bank, load_canonical_tags, tag_bank_signature
from src.audio_worker.calibrate_catalog import compute_and_save_calibration
from src.audio_worker.clap_embedder import ClapAudioEmbedder
from src.audio_worker.semantic_tags import classify_track, read_audio_labels, source_occasion
from src.audio_worker.structure_analyzer import analyze_track_structure
from src.audio_worker.vocal_check import estimate_vocal_ratio
from src.common.config import load_config
from src.common.db import TrackDB
from src.common.hashing import compute_sha256, track_id_from_sha256
from src.common.vector_store import LocalVectorStore

SUPPORTED_EXTS = {".mp3", ".wav", ".flac", ".ogg", ".m4a"}


def ingest_single_file(
    filepath: Path,
    db: TrackDB,
    vstore: LocalVectorStore,
    embedder: Any,
    cfg: dict[str, Any],
    known_occasions: set[str],
    use_demucs: bool = False,
    before_qdrant_hook: Callable[[str], None] | None = None,
    refresh_tags: bool = False,
    source_digest: str | None = None,
) -> str:
    sha = source_digest or compute_sha256(filepath)
    tid = track_id_from_sha256(sha)
    existing = db.get_by_sha256(sha)
    if existing and existing["indexed_status"] == "INDEXED":
        stored = Path(existing["filepath"])
        if stored.is_file() and compute_sha256(stored) == sha:
            if not refresh_tags:
                return "SKIPPED"
            # Reuse the indexed audio projection for metadata-only changes.
            point = vstore.client.retrieve(
                collection_name=vstore.collection_name, ids=[tid], with_vectors=True,
            )[0]
            scores = embedder.tag_embeddings.numpy() @ np.asarray(point.vector, dtype=np.float32)
            embedded = read_audio_labels(stored)
            occasion, source = source_occasion(
                filepath, filepath.stem, known_occasions,
                Path(cfg["resolved_paths"]["music_inbox"]), embedded,
            )
            semantic = classify_track(
                dict(zip(embedder.tags, map(float, scores))), dict(zip(embedder.tags, embedder.categories)),
                filepath.stem, embedded, occasion, source, int(cfg["audio_worker"]["top_k_tags"]),
            )
            payload = {**point.payload, **semantic, "title": filepath.stem}
            vstore.upsert_track(tid, point.vector, payload)
            try:
                db.write(
                    "UPDATE tracks SET title=?, top_tags_json=?, tag_scores_json=?, "
                    "occasion=?, semantic_metadata_json=? WHERE track_id=?",
                    (filepath.stem, json.dumps(semantic["top_tags"]), json.dumps(semantic["tag_scores"]),
                     semantic["occasion"], json.dumps({k: semantic[k] for k in ("declared_tags", "occasion_source")}), tid),
                )
            except Exception:
                vstore.upsert_track(tid, point.vector, point.payload)
                raise
            return "REFRESHED"
        vstore.delete_ids([tid])

    # Copy into managed catalog folder if coming from inbox
    catalog_dir = Path(cfg["resolved_paths"]["catalog_audio"])
    catalog_dir.mkdir(parents=True, exist_ok=True)
    managed_path = catalog_dir / f"{tid}{filepath.suffix.lower()}"
    if filepath.resolve() != managed_path.resolve() and (
        not managed_path.exists() or compute_sha256(managed_path) != sha
    ):
        with tempfile.NamedTemporaryFile(dir=catalog_dir, suffix=".tmp", delete=False) as temp:
            staged = Path(temp.name)
        try:
            shutil.copy2(filepath, staged)
            if compute_sha256(staged) != sha:
                raise ValueError(f"Source changed during ingest: {filepath.name}")
            os.replace(staged, managed_path)
        finally:
            staged.unlink(missing_ok=True)

    # Preserve human-readable title when retrying from catalog_audio/<uuid>
    is_catalog_retry = filepath.resolve() == managed_path.resolve()
    title = (
        existing["title"]
        if (is_catalog_retry and existing and existing.get("title"))
        else filepath.stem
    )

    # Step 1: Write-ahead PENDING commit in SQLite
    db.mark_pending(tid, sha, str(managed_path), title)

    try:
        sr = int(cfg["audio_worker"]["sample_rate"])
        y_mono, _ = librosa.load(str(managed_path), sr=sr, mono=True)
        if len(y_mono) and (not np.isfinite(y_mono).all() or
                            np.max(np.abs(y_mono)) < 10 ** (float(cfg["audio_worker"]["silence_threshold_dbfs"]) / 20)):
            raise ValueError("Audio is silent or contains invalid samples.")
        if not len(y_mono):
            raise ValueError("Track contains no decoded audio samples.")

        # Step 2: Acoustic, loudness, arc & dual boundaries
        struct = analyze_track_structure(
            y_mono,
            sr,
            silence_threshold_dbfs=float(cfg["audio_worker"]["silence_threshold_dbfs"]),
            min_silence_sec=float(cfg["audio_worker"]["min_silence_duration_sec"]),
        )

        # Step 3: CLAP audio embedding, Top-8 canonical tags & zero-shot vocal check
        clap_res = embedder.embed_and_tag(
            y_mono, sr=sr, top_k=int(cfg["audio_worker"]["top_k_tags"])
        )

        if "clap_vocal_ratio" in clap_res and not use_demucs:
            vocal_ratio = float(clap_res["clap_vocal_ratio"])
        else:
            vocal_ratio = estimate_vocal_ratio(
                managed_path,
                y_mono,
                sr,
                use_demucs_if_ambiguous=use_demucs,
                device=cfg["hardware"]["device"],
            )

        embedded = read_audio_labels(managed_path)
        inbox = Path(cfg["resolved_paths"]["music_inbox"])
        occasion, source = source_occasion(filepath, title, known_occasions, inbox, embedded)
        tags, categories, _ = load_canonical_tags(cfg["resolved_paths"]["canonical_tags_yaml"])
        semantic = classify_track(
            clap_res.get("raw_tag_scores", clap_res["tag_scores"]),
            dict(zip(tags, categories, strict=True)), title, embedded, occasion, source,
            int(cfg["audio_worker"]["top_k_tags"]),
        )

        metadata = {**struct, **semantic, "vocal_ratio": vocal_ratio}

        payload = {
            "track_id": tid,
            "title": title,
            "duration_sec": metadata["duration_sec"],
            "bpm": metadata["bpm"],
            "camelot_key": metadata["camelot_key"],
            "valence": metadata["valence"],
            "arousal": metadata["arousal"],
            "vocal_ratio": metadata["vocal_ratio"],
            "energy_std": metadata["energy_std"],
            "energy_arc": metadata["energy_arc"],
            "top_tags": metadata["top_tags"],
            "occasion": metadata["occasion"],
            "occasion_source": metadata["occasion_source"],
            "declared_tags": metadata["declared_tags"],
            "somber_margin": float(clap_res.get("somber_margin", 0.0)),
        }

        if before_qdrant_hook is not None:
            before_qdrant_hook(tid)

        # ATOMIC COMMIT: Upsert Qdrant FIRST -> Commit INDEXED in SQLite SECOND
        vstore.upsert_track(tid, clap_res["vector"], payload)
        db.commit_indexed(tid, metadata)
        return "INDEXED"
    except Exception as exc:
        db.mark_failed(tid, str(exc) or type(exc).__name__)
        raise


def run_batch_ingest(
    config_path: Path | str | None = None, use_demucs: bool = False, *, refresh_tags: bool = False
) -> dict[str, int]:
    cfg = load_config(config_path)
    tag_bank_path = Path(cfg["resolved_paths"]["tag_bank_pt"])
    if not tag_bank_path.exists():
        build_tag_bank(config_path)

    embedder = ClapAudioEmbedder(
        tag_bank_path=tag_bank_path,
        model_id=cfg["audio_worker"].get(
            "clap_model_id", "laion/larger_clap_music_and_speech"
        ),
        device=cfg["hardware"]["device"],
        use_fp16=(cfg["hardware"]["dtype"] == "float16"),
        cfg=cfg,
    )
    known_occasions = {
        t for t, c in zip(embedder.tags, embedder.categories) if c == "occasion"
    }

    counts = {"INDEXED": 0, "SKIPPED": 0, "FAILED": 0}

    if refresh_tags:
        counts["REFRESHED"] = 0
    with (
        TrackDB(cfg["resolved_paths"]["sqlite_db"]) as db,
        LocalVectorStore(
            cfg["resolved_paths"]["qdrant_dir"],
            collection_name=cfg["qdrant"]["collection_name"],
            vector_size=cfg["qdrant"]["vector_size"],
        ) as vstore,
    ):
        analysis_config = {
            "version": 3,
            "bank": tag_bank_signature(cfg),
            "acoustic": cfg["audio_worker"],
            "use_demucs": use_demucs,
            "dtype": str(embedder.dtype),
        }
        signature = hashlib.sha256(json.dumps(analysis_config, sort_keys=True).encode()).hexdigest()
        # Accept existing catalogs produced on either supported hardware backend.
        compatible = {hashlib.sha256(json.dumps({**analysis_config, "dtype": dtype}, sort_keys=True).encode()).hexdigest()
                      for dtype in ("torch.float16", "torch.float32")}
        db.require_catalog_signature(signature, compatible)
        # Reconcile any prior crashes before scanning inbox
        rec = vstore.reconcile_with_db(db)
        if rec["deleted_qdrant_orphans"] or rec["requeued_missing_in_qdrant"]:
            print(f"[Reconcile] {rec}")

        inbox_dir = Path(cfg["resolved_paths"]["music_inbox"])
        if not inbox_dir.is_dir():
            raise FileNotFoundError(f"Music inbox does not exist: {inbox_dir}")
        inbox_files = sorted(
            (p for p in inbox_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS),
            key=lambda p: (
                source_occasion(p, p.stem, known_occasions, inbox_dir)[0] is None,
                bool(re.search(r" \(\d+\)$", p.stem)),
                str(p).casefold(),
            ),
        )
        retry_files = [
            Path(r["filepath"])
            for r in db.list_by_status(("PENDING", "FAILED"))
            if Path(r["filepath"]).exists()
        ]
        all_files = inbox_files + retry_files

        seen = set()
        for fp in tqdm(all_files, desc="Pipeline A Ingest"):
            try:
                digest = compute_sha256(fp)
                if digest in seen:
                    counts["SKIPPED"] += 1
                    continue
                seen.add(digest)
                status = ingest_single_file(
                    fp, db, vstore, embedder, cfg, known_occasions, use_demucs=use_demucs,
                    refresh_tags=refresh_tags and fp.is_relative_to(inbox_dir), source_digest=digest,
                )
                counts[status] += 1
            except Exception as exc:
                counts["FAILED"] += 1
                print(f"[FAILED] {fp.name}: {exc!r}")

        vstore.reconcile_with_db(db)
        cal = compute_and_save_calibration(
            db, cfg["resolved_paths"]["calibration_json"], vstore,
            embedder.tag_embeddings.numpy(), embedder.tags,
        )
        print(f"[Calibration] Indexed {cal['indexed_track_count']} tracks")

    print(f"[Pipeline A Complete] {counts}")
    return counts


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh-tags", action="store_true", help="Reclassify existing inbox entries from saved vectors")
    result = run_batch_ingest(refresh_tags=parser.parse_args().refresh_tags)
    raise SystemExit(1 if result["FAILED"] else 0)