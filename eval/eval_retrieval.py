# Computes Recall@1/5/10, MRR, and Intra-List Diversity (ILD) comparing Qdrant MMR (0.35) against raw cosine top-K. Runs in Catalog Pseudo-Query Mode immediately on your local catalog, or in Held-Out Paired Video Mode (--pairs-json) when you pass a labeled dataset (e.g., SymMV or YouTube trailers

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.common.config import load_config
from src.common.db import TrackDB
from src.retrieval.recommender import BGMRecommender
from src.retrieval.searcher import mmr_select


def compute_ild(vectors: np.ndarray) -> float:
    n = len(vectors)
    if n < 2:
        return 0.0
    norms = np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-9
    v = vectors / norms
    sim = v @ v.T
    dists = [1.0 - float(sim[i, j]) for i in range(n) for j in range(i + 1, n)]
    return float(np.mean(dists))


def evaluate_catalog_retrieval(
    config_path: Path | str | None = None,
    pairs_json: Path | str | None = None,
    out_path: Path | str = "eval/retrieval_report.json",
) -> dict[str, Any]:
    cfg = load_config(config_path)
    ks = (1, 5, 10)
    hits = {k: 0 for k in ks}
    rr_list: list[float] = []
    ild_final = []
    first_choices = set()
    ild_raw_list: list[float] = []
    ild_mmr_list: list[float] = []

    with TrackDB(cfg["resolved_paths"]["sqlite_db"]) as db, BGMRecommender(config_path) as rec:
        if pairs_json and not Path(pairs_json).is_file():
            raise FileNotFoundError(pairs_json)
        if pairs_json:
            # Held-out paired video -> ground-truth track_id evaluation
            from src.video_engine.pipeline import VideoAnalysisPipeline

            pipe = VideoAnalysisPipeline(config_path)
            pairs = json.loads(Path(pairs_json).read_text(encoding="utf-8"))
            queries = []
            for item in pairs:
                analysis = pipe.analyze_video(item["video_path"])
                queries.append((item["ground_truth_track_id"], analysis))
            mode = "paired_video_dataset"
        else:
            # Self-retrieval pseudo-query benchmark from indexed catalog (perturbed BPM/V-A)
            rng = np.random.default_rng(42)
            rows = db.list_all_indexed()
            queries = []
            for r in rows:
                tag_scores = json.loads(r["tag_scores_json"]) if r.get("tag_scores_json") else {}
                analysis = {
                    "video_id": f"pseudo_{r['track_id'][:8]}",
                    "metadata": {"duration_sec": float(r["duration_sec"] or 30.0), "has_audio": False},
                    "speech": {"speech_ratio": 0.0, "speech_intervals": []},
                    "recommended_mode": "single_song",
                    "single_song_profile": {
                        "target_bpm": float(r["bpm"]) + float(rng.uniform(-4.0, 4.0)),
                        "valence": float(np.clip(float(r["valence"]) + rng.uniform(-0.1, 0.1), -1.0, 1.0)),
                        "arousal": float(np.clip(float(r["arousal"]) + rng.uniform(-0.1, 0.1), -1.0, 1.0)),
                        "energy_std": float(r["energy_std"] or 0.2),
                        "energy_arc": json.loads(r["energy_arc_json"]) if r.get("energy_arc_json") else [0.5, 0.5, 0.5],
                        "occasion_lock": r.get("occasion"),
                        "tag_scores_tivm": tag_scores,
                    },
                    "chapters": [],
                    "suspense_events": [],
                }
                queries.append((r["track_id"], analysis))
            mode = "catalog_pseudo_queries"

        for gt_tid, analysis in queries:
            sp = analysis["single_song_profile"]
            out = rec.recommend_from_analysis(analysis, top_k=10)
            ranked_ids = [t["track_id"] for t in out["single_song_top_k"]]

            if ranked_ids:
                first_choices.add(ranked_ids[0])
                final_points = rec.vstore.client.retrieve(
                    collection_name=rec.vstore.collection_name, ids=ranked_ids[:3], with_vectors=True)
                ild_final.append(compute_ild(np.asarray([p.vector for p in final_points])))
            if gt_tid in ranked_ids:
                rank_1based = ranked_ids.index(gt_tid) + 1
                rr_list.append(1.0 / rank_1based)
                for k in ks:
                    if rank_1based <= k:
                        hits[k] += 1
            else:
                rr_list.append(0.0)

            # Compare Raw Cosine Top-5 ILD vs MMR (diversity=0.35) Top-5 ILD
            q_vec, _ = rec.searcher.build_sparse_query_vector(
                sp.get("retrieval_tags", sp["tag_scores_tivm"]), occasion_lock=sp.get("occasion_lock"),
            )
            pts = rec.searcher._run_qdrant_query(q_vec, None, limit=50)
            if len(pts) >= 5:
                vecs = np.array([p.vector for p in pts], dtype=np.float32)
                scores = np.array([float(p.score) for p in pts], dtype=np.float32)
                raw_idx = list(np.argsort(scores)[::-1][:5])
                mmr_idx = mmr_select(
                    q_vec, vecs, scores, top_n=5, diversity=float(cfg["retrieval"]["mmr_diversity"])
                )
                ild_raw_list.append(compute_ild(vecs[raw_idx]))
                ild_mmr_list.append(compute_ild(vecs[mmr_idx]))

    n_q = max(1, len(queries))
    report = {
        "evaluation_mode": mode,
        "num_queries": len(queries),
        "unique_first_choices": len(first_choices),
        "ild_final_top3": round(float(np.mean(ild_final)), 4) if ild_final else None,
        "self_retrieval_only": mode == "catalog_pseudo_queries",
        "recall_at_k": {f"R@{k}": round(hits[k] / n_q, 4) for k in ks},
        "mrr": round(float(np.mean(rr_list)) if rr_list else 0.0, 4),
        "ild_raw_cosine_top5": round(float(np.mean(ild_raw_list)) if ild_raw_list else 0.0, 4),
        "ild_mmr_035_top5": round(float(np.mean(ild_mmr_list)) if ild_mmr_list else 0.0, 4),
    }

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Recall@K, MRR, and MMR Intra-List Diversity.")
    parser.add_argument("--pairs-json", default=None, help="Optional held-out video/track pairs JSON")
    parser.add_argument("--out", default="eval/retrieval_report.json")
    args = parser.parse_args()

    rep = evaluate_catalog_retrieval(pairs_json=args.pairs_json, out_path=args.out)
    print(json.dumps(rep, indent=2))