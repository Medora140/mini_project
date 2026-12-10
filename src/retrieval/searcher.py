# Sparse Top-5 tag projection (sparse_probs @ tag_bank.pt), 3-tier cascading Qdrant filter relaxation (zero empty results), and exact Maximal Marginal Relevance (diversity = 0.35) over Qdrant audio vectors.

from pathlib import Path
from typing import Any

import numpy as np
from qdrant_client.models import FieldCondition, Filter, MatchValue, Range

from src.audio_worker.build_tag_bank import load_validated_tag_bank
from src.common.semantics import FUNERAL, is_funeral_fit
from src.common.vector_store import LocalVectorStore


def mmr_select(
    query_vec: np.ndarray,
    candidate_vecs: np.ndarray,
    candidate_scores: np.ndarray,
    top_n: int = 50,
    diversity: float = 0.35,
) -> list[int]:
    """
    Maximal Marginal Relevance (MMR):
      MMR(d) = (1 - lambda) * sim(q, d) - lambda * max_{s in Selected} sim(d, s)
    Prevents returning near-duplicate or vector-hub tracks.
    """
    n = len(candidate_scores)
    if n == 0:
        return []
    k = min(top_n, n)
    if k <= 1 or diversity <= 0.0:
        return list(np.argsort(candidate_scores)[::-1][:k].astype(int))

    # Normalize candidate vectors for fast cosine similarity matrix
    norms = np.linalg.norm(candidate_vecs, axis=1, keepdims=True) + 1e-9
    norm_vecs = candidate_vecs / norms
    sim_matrix = norm_vecs @ norm_vecs.T  # (N, N)

    lam = float(np.clip(diversity, 0.0, 1.0))
    selected = [int(np.argmax(candidate_scores))]
    relevance = (1.0 - lam) * candidate_scores
    redundancy = sim_matrix[:, selected[0]].copy()
    while len(selected) < k:
        scores = relevance - lam * redundancy
        scores[selected] = -np.inf
        best_idx = int(np.argmax(scores))
        selected.append(best_idx)
        np.maximum(redundancy, sim_matrix[:, best_idx], out=redundancy)
    return selected


class HybridTrackSearcher:
    def __init__(
        self,
        vstore: LocalVectorStore,
        tag_bank_path: Path | str,
        cfg: dict[str, Any],
        calibration: dict[str, Any],
    ):
        self.vstore = vstore
        self.cfg = cfg
        self.ret_cfg = cfg["retrieval"]

        bank = load_validated_tag_bank(tag_bank_path, cfg)
        self.tags: list[str] = bank["tags"]
        self.tag_to_idx: dict[str, int] = {t: i for i, t in enumerate(self.tags)}
        values = bank["embeddings"].float().numpy()
        self.tag_embeddings = values / np.linalg.norm(values, axis=1, keepdims=True)
        self.track_hubness = calibration.get("track_hubness", {})
        self.hubness_mean = float(calibration.get("hubness_mean", 0.0))
        self.hubness_strength = float(calibration.get("hubness_strength", 0.0))

    def build_sparse_query_vector(
        self,
        tag_scores: dict[str, float],
        top_k: int | None = None,
        temperature: float = 0.08,
    ) -> tuple[np.ndarray, list[str]]:
        """
        Zeroes out all tags outside Top-K (default 5) and projects the sparse
        probability vector into CLAP audio space via `sparse_probs @ tag_bank.pt`.
        """
        k = int(top_k or self.ret_cfg["sparse_top_tags"])
        valid = [
            (tag, float(score)) for tag, score in tag_scores.items()
            if tag in self.tag_to_idx and np.isfinite(score)
        ]
        if not valid:
            vec = np.mean(self.tag_embeddings, axis=0)
            vec /= np.linalg.norm(vec) + 1e-9
            return vec.astype(np.float32), []

        valid.sort(key=lambda x: x[1], reverse=True)
        top_items = valid[:k]
        top_tags = [t for t, _ in top_items]
        raw = np.array([s for _, s in top_items], dtype=np.float64)

        scaled = (raw - np.max(raw)) / max(temperature, 1e-4)
        probs = np.exp(scaled)
        probs /= np.sum(probs) + 1e-12

        indices = [self.tag_to_idx[t] for t in top_tags]
        selected_embeds = self.tag_embeddings[indices]  # (K, 512)
        query_vec = (probs[:, None] * selected_embeds).sum(axis=0)
        query_vec /= np.linalg.norm(query_vec) + 1e-9
        return query_vec.astype(np.float32), top_tags

    def _run_qdrant_query(
        self,
        query_vec: np.ndarray,
        q_filter: Filter | None,
        limit: int = 120,
    ) -> list[Any]:
        res = self.vstore.client.query_points(
            collection_name=self.vstore.collection_name,
            query=query_vec.tolist(),
            query_filter=q_filter,
            limit=limit,
            with_payload=True,
            with_vectors=True,
        )
        return list(res.points)

    def _build_filter(
        self, occasion_lock: str | None, target_bpm: float | None, bpm_tol: float | None
    ) -> Filter | None:
        must = []
        if occasion_lock:
            must.append(FieldCondition(key="occasion", match=MatchValue(value=occasion_lock)))
        if target_bpm is not None and bpm_tol is not None:
            must.append(
                FieldCondition(
                    key="bpm",
                    range=Range(gte=float(target_bpm - bpm_tol), lte=float(target_bpm + bpm_tol)),
                )
            )
        return Filter(must=must) if must else None

    def search_candidates(
        self,
        tag_scores: dict[str, float],
        target_bpm: float,
        occasion_lock: str | None = None,
    ) -> dict[str, Any]:
        """
        Executes 3-Tier Cascading Relaxation + MMR (diversity=0.35):
          Tier 1: occasion (if locked) + BPM +- 12
          Tier 2: occasion (if locked) + BPM +- 25 (if < min_candidates)
          Tier 3: drop hard filters -> apply +0.25 soft occasion boost in reranker
        """
        query_vec, sparse_top_tags = self.build_sparse_query_vector(tag_scores)
        min_hits = int(self.ret_cfg["min_candidates_before_relax"])
        t1_tol = float(self.ret_cfg["tier1_bpm_tol"])
        t2_tol = float(self.ret_cfg["tier2_bpm_tol"])
        mmr_div = float(self.ret_cfg["mmr_diversity"])
        mmr_top_n = int(self.ret_cfg["mmr_top_n"])

        # Cap threshold to actual catalog size so small catalogs don't needlessly fail Tier 1
        total_points = self.vstore.client.count(collection_name=self.vstore.collection_name).count
        effective_min = min(min_hits, max(1, total_points))
        limit = max(120, min(total_points, 512))

        if occasion_lock == FUNERAL:
            # Match solemn context before the tempo gate can exclude a suitable song.
            tier_used = 4
            points = [
                point for point in self._run_qdrant_query(query_vec, None, limit=max(1, total_points))
                if is_funeral_fit(point.payload or {})
            ]
        elif total_points <= 512:
            # All candidates fit in one local response. Reuse the exact cosine scores
            # through the cascade regardless of which tier is eventually selected.
            all_points = self._run_qdrant_query(query_vec, None, limit=max(1, total_points))
            tight, loose = [], []
            for point in all_points:
                payload = point.payload or {}
                if occasion_lock and payload.get("occasion") != occasion_lock:
                    continue
                bpm = payload.get("bpm")
                if not isinstance(bpm, (float, int)):
                    continue
                distance = abs(bpm - target_bpm)
                if distance <= t1_tol:
                    tight.append(point)
                if distance <= t2_tol:
                    loose.append(point)
            if len(tight) >= effective_min:
                tier_used, points = 1, tight
            elif len(loose) >= effective_min:
                tier_used, points = 2, loose
            else:
                tier_used, points = 3, all_points
        else:
            tier_used = 1
            points = self._run_qdrant_query(
                query_vec, self._build_filter(occasion_lock, target_bpm, t1_tol), limit=limit
            )
            if len(points) < effective_min:
                tier_used = 2
                points = self._run_qdrant_query(
                    query_vec, self._build_filter(occasion_lock, target_bpm, t2_tol), limit=limit
                )
            if len(points) < effective_min:
                tier_used = 3
                points = self._run_qdrant_query(query_vec, None, limit=limit)

        if not points:
            return {
                "tier_used": tier_used,
                "sparse_top_tags": sparse_top_tags,
                "candidates": [],
            }

        def hubness_penalty(point: Any) -> float:
            exposure = float(self.track_hubness.get(str(point.id), self.hubness_mean))
            return self.hubness_strength * max(0.0, exposure - self.hubness_mean)

        candidate_count = len(points)
        points = sorted(points, key=lambda pt: (-float(pt.score) + hubness_penalty(pt), str(pt.id)))[:120]
        cand_vecs = np.array([pt.vector for pt in points], dtype=np.float32)
        cand_scores = np.array([float(pt.score) - hubness_penalty(pt) for pt in points], dtype=np.float32)
        mmr_indices = mmr_select(
            query_vec, cand_vecs, cand_scores, top_n=mmr_top_n, diversity=mmr_div
        )

        candidates = []
        for idx in mmr_indices:
            pt = points[idx]
            payload = dict(pt.payload or {})
            candidates.append(
                {
                    "track_id": str(pt.id),
                    "clap_sim": float(pt.score),
                    "clap_corrected": float(cand_scores[idx]),
                    "hubness_penalty": hubness_penalty(pt),
                    "payload": payload,
                }
            )

        return {
            "tier_used": tier_used,
            "sparse_top_tags": sparse_top_tags,
            "candidates": candidates,
            "candidate_count": candidate_count,
        }