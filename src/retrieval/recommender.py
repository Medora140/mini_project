# Combines Phase 3 analysis + Phase 4 search/reranking into the exact Mode 1 + Mode 2 JSON payload (and supports instant < 50 ms slider re-ranking on cached video analysis

import argparse
import json
import time
from pathlib import Path
from typing import Any

from src.audio_worker.build_tag_bank import load_validated_tag_bank
from src.audio_worker.calibrate_catalog import compute_and_save_calibration
from src.common.db import TrackDB
from src.common.config import load_config
from src.common.vector_store import LocalVectorStore
from src.retrieval.generative_fallback import LazyMusicGenFallback, build_musicgen_prompt
from src.retrieval.reranker import LateFusionReranker
from src.retrieval.searcher import HybridTrackSearcher


class BGMRecommender:
    def __init__(self, config_path: Path | str | None = None):
        self.cfg = load_config(config_path)
        self.vstore = LocalVectorStore(
            self.cfg["resolved_paths"]["qdrant_dir"],
            collection_name=self.cfg["qdrant"]["collection_name"],
            vector_size=self.cfg["qdrant"]["vector_size"],
        )
        try:
            paths = self.cfg["resolved_paths"]
            with TrackDB(paths["sqlite_db"]) as db:
                rows = {row["track_id"]: row for row in db.list_all_indexed()}
                if not rows.keys() <= self.vstore.list_all_ids():
                    raise ValueError("Missing catalog vectors. Run offline audio ingestion.")
                self.reranker = LateFusionReranker(self.cfg)
                if rows and (self.reranker.cal.get("version") != 4
                             or self.reranker.cal.get("indexed_track_count") != len(rows)
                             or set(self.reranker.cal.get("track_hubness", {})) != rows.keys()):
                    bank = load_validated_tag_bank(paths["tag_bank_pt"], self.cfg)
                    self.vstore.reconcile_with_db(db)
                    self.reranker.cal = compute_and_save_calibration(
                        db, paths["calibration_json"], self.vstore,
                        bank["embeddings"].float().numpy(), bank["tags"])
                self.vstore.detach_snapshot(rows)
            count = self.vstore.client.count(collection_name=self.vstore.collection_name).count
            if count and (
                self.reranker.cal.get("version") != 4
                or self.reranker.cal.get("indexed_track_count") != count
                or set(self.reranker.cal.get("track_hubness", {})) != self.vstore.list_all_ids()
            ):
                raise ValueError("Catalog calibration is stale. Run offline audio ingestion.")
            self.searcher = HybridTrackSearcher(
                vstore=self.vstore,
                tag_bank_path=self.cfg["resolved_paths"]["tag_bank_pt"],
                cfg=self.cfg,
                calibration=self.reranker.cal,
            )
        except Exception:
            self.vstore.close()
            raise
        self.musicgen = LazyMusicGenFallback(
            device=self.cfg["hardware"]["device"],
            use_fp16=(self.cfg["hardware"]["dtype"] == "float16"),
        )

    def close(self) -> None:
        try:
            self.musicgen.close()
        finally:
            self.vstore.close()

    def __enter__(self) -> "BGMRecommender":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def recommend_from_analysis(
        self,
        analysis: dict[str, Any],
        valence_slider_offset: float = 0.0,
        arousal_slider_offset: float = 0.0,
        top_k: int = 10,
        keep_original_audio: bool = False,
        recent_ids: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        """
        Pre-computes BOTH Mode 1 (Single-Song) and Mode 2 (Multi-Song Chapters)
        directly from cached/live video analysis in < 50 ms.
        """
        t0 = time.perf_counter()
        speech_ratio = float(analysis.get("speech", {}).get("speech_ratio", 0.0))

        # --- Mode 1: Single-Song Global Profile (TIVM + Energy-Arc) ---
        sp = analysis["single_song_profile"]
        s_search = self.searcher.search_candidates(
            tag_scores=sp.get("retrieval_tags", sp["tag_scores_tivm"]),
            target_bpm=float(sp["target_bpm"]),
            occasion_lock=sp.get("occasion_lock"),
            valence=float(sp["valence"]),
            arousal=float(sp["arousal"]),
        )
        single_top_k = self.reranker.rerank(
            candidates=s_search["candidates"],
            sparse_top_tags=s_search["sparse_top_tags"],
            target_bpm=float(sp["target_bpm"]),
            target_valence=float(sp["valence"]),
            target_arousal=float(sp["arousal"]),
            speech_ratio=speech_ratio if keep_original_audio else 0.0,
            duration_sec=analysis["metadata"]["duration_sec"],
            avoid_ids=recent_ids,
            tier_used=s_search["tier_used"],
            occasion_lock=sp.get("occasion_lock"),
            valence_slider_offset=valence_slider_offset,
            arousal_slider_offset=arousal_slider_offset,
            use_arc_sim=True,
            video_energy_arc=list(sp.get("energy_arc", [])),
            video_energy_std=float(sp.get("energy_std", 0.0)),
            top_k=top_k,
        )

        # --- Mode 2: Multi-Song Chapter Timeline ---
        chapters_out = []
        used = []
        for ch in analysis["chapters"]:
            c_search = self.searcher.search_candidates(
                tag_scores=ch.get("retrieval_tags", ch["tag_scores_mean"]),
                target_bpm=float(ch["target_bpm"]),
                occasion_lock=ch.get("occasion_lock"),
                valence=float(ch["valence"]),
                arousal=float(ch["arousal"]),
            )
            span = float(ch["end_sec"]) - float(ch["start_sec"])
            speech = analysis.get("speech", {})
            intervals = speech.get("speech_activity_intervals", speech.get("speech_intervals"))
            chapter_speech = speech_ratio
            if intervals is not None and span > 0:
                speech_sec = sum(
                    max(0.0, min(float(ch["end_sec"]), end) - max(float(ch["start_sec"]), start))
                    for start, end in intervals
                )
                chapter_speech = min(1.0, speech_sec / span)
            ch_top_k = self.reranker.rerank(
                candidates=c_search["candidates"],
                sparse_top_tags=c_search["sparse_top_tags"],
                target_bpm=float(ch["target_bpm"]),
                target_valence=float(ch["valence"]),
                target_arousal=float(ch["arousal"]),
                speech_ratio=chapter_speech if keep_original_audio else 0.0,
                duration_sec=span, avoid_ids=tuple(used) + recent_ids,
                tier_used=c_search["tier_used"],
                occasion_lock=ch.get("occasion_lock"),
                valence_slider_offset=valence_slider_offset,
                arousal_slider_offset=arousal_slider_offset,
                use_arc_sim=False,
                top_k=top_k,
            )
            if ch_top_k:
                used.append(ch_top_k[0]["track_id"])
            chapters_out.append(
                {
                    "chapter_id": ch["chapter_id"],
                    "start_sec": ch["start_sec"],
                    "end_sec": ch["end_sec"],
                    "detected_mood": ch["detected_mood"],
                    "occasion_lock": ch.get("occasion_lock"),
                    "target_bpm": ch["target_bpm"],
                    "has_suspense_hold": ch.get("has_suspense_hold", False),
                    "retrieval_tier": c_search["tier_used"],
                    "eligible_candidate_count": c_search.get("candidate_count", 0),
                    "scoped_out_count": c_search["scoped_out_count"],
                    "visual_cues": ch.get("visual_cues", []),
                    "occasion_context": ch.get("occasion_context"),
                    "speech_ratio": round(chapter_speech, 4),
                    "query_tags": c_search["sparse_top_tags"],
                    "top_k_tracks": ch_top_k,
                }
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "video_id": analysis["video_id"],
            "duration_sec": analysis["metadata"]["duration_sec"],
            "has_audio": analysis["metadata"]["has_audio"],
            "speech_ratio": speech_ratio,
            "recommended_mode": analysis["recommended_mode"],
            "slider_offsets": {
                "valence": valence_slider_offset,
                "arousal": arousal_slider_offset,
            },
            "single_song_retrieval_tier": s_search["tier_used"],
            "single_song_eligible_candidate_count": s_search.get("candidate_count", 0),
            "single_song_scoped_out_count": s_search["scoped_out_count"],
            "single_song_visual_cues": sp.get("visual_cues", []),
            "single_song_occasion_context": sp.get("occasion_context"),
            "single_song_query_tags": s_search["sparse_top_tags"],
            "single_song_top_k": single_top_k,
            "chapters": chapters_out,
            "suspense_events": analysis.get("suspense_events", []),
            "retrieval_latency_ms": elapsed_ms,
        }


if __name__ == "__main__":
    from src.video_engine.pipeline import VideoAnalysisPipeline

    parser = argparse.ArgumentParser(description="Run full Phase 3+4 video-to-BGM recommendation.")
    parser.add_argument("--video", required=True, help="Path to input video")
    parser.add_argument("--valence-offset", type=float, default=0.0)
    parser.add_argument("--arousal-offset", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--generate-custom", action="store_true", help="Test lazy MusicGen fallback")
    args = parser.parse_args()

    pipe = VideoAnalysisPipeline()
    analysis = pipe.analyze_video(args.video)

    with BGMRecommender() as rec:
        payload = rec.recommend_from_analysis(
            analysis,
            valence_slider_offset=args.valence_offset,
            arousal_slider_offset=args.arousal_offset,
            top_k=args.top_k,
        )
        print(json.dumps(payload, indent=2))

        if args.generate_custom:
            prompt = build_musicgen_prompt(
                top_tags=payload["single_song_query_tags"],
                target_bpm=float(analysis["single_song_profile"]["target_bpm"]),
                prefer_instrumental=(payload["speech_ratio"] > 0.2),
            )
            out_wav = Path(rec.cfg["resolved_paths"]["cache_dir"]) / f"{payload['video_id']}_custom.wav"
            gen = rec.musicgen.generate_custom_track(
                prompt=prompt,
                output_wav_path=out_wav,
                duration_sec=8.0,
                vision_manager=pipe.vision,
                progress_cb=lambda msg, p: print(f"[MusicGen {int(p*100):3d}%] {msg}"),
            )
            print("[MusicGen Result]", gen)