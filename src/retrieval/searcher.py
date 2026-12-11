# Sparse Top-5 tag projection (sparse_probs @ tag_bank.pt), 3-tier cascading Qdrant filter relaxation (zero empty results), and exact Maximal Marginal Relevance (diversity = 0.35) over Qdrant audio vectors.

from pathlib import Path
from typing import Any

import numpy as np
from qdrant_client.models import FieldCondition, Filter, IsEmptyCondition, MatchValue, PayloadField

from src.audio_worker.build_tag_bank import load_validated_tag_bank
from src.common.context_tags import (
    CONFLICTING_MOODS, HIGH_INTENSITY_GENRES, LOW_INTENSITY_GENRES,
    MOOD_GROUP_BY_TAG, SUPPORTING_EVENTS,
)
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
        self.tag_categories = dict(zip(self.tags, bank["categories"], strict=True))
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
        occasion_lock: str | None = None,
    ) -> tuple[np.ndarray, list[str]]:
        """
        Zeroes out all tags outside Top-K (default 5) and projects the sparse
        probability vector into CLAP audio space via `sparse_probs @ tag_bank.pt`.
        """
        k = int(top_k or self.ret_cfg["sparse_top_tags"])
        confirmed = {occasion_lock} | set(SUPPORTING_EVENTS.get(occasion_lock, ()))
        valid = [
            (tag, float(score)) for tag, score in tag_scores.items()
            if tag in self.tag_to_idx and np.isfinite(score) and score > 0
            and (self.tag_categories[tag] != "occasion" or tag in confirmed)
        ]
        if not valid and self.tag_categories.get(occasion_lock) != "occasion":
            neutral = [self.tag_to_idx[tag] for tag in ("calm", "emotional", "cinematic") if tag in self.tag_to_idx]
            vec = np.mean(self.tag_embeddings[neutral], axis=0) if neutral else self.tag_embeddings[0].copy()
            vec /= np.linalg.norm(vec) + 1e-9
            return vec.astype(np.float32), []

        valid.sort(key=lambda x: (-x[1], x[0]))
        context = self.tag_to_idx.get(occasion_lock)
        if context is not None and self.tag_categories[occasion_lock] == "occasion":
            context_item = (occasion_lock, 0.0)
            valid = [item for item in valid if item[0] != occasion_lock]
            valid = [context_item, *valid]
        top_items = valid[:k]
        top_tags = [t for t, _ in top_items]
        raw = np.array([s for _, s in top_items], dtype=np.float64)

        if len(raw) > 1 and top_tags[0] == occasion_lock:
            context_weight = float(self.ret_cfg.get("context_query_weight", 0.75))
            support = raw[1:]
            scaled = (support - support.max()) / max(temperature, 1e-4)
            probs = np.exp(scaled)
            probs *= (1.0 - context_weight) / probs.sum()
            probs = np.r_[context_weight, probs]
        else:
            scaled = (raw - raw.max()) / max(temperature, 1e-4)
            probs = np.exp(scaled)
            probs /= probs.sum()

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

    @staticmethod
    def _context_filter(occasion_lock: str | None) -> Filter:
        allowed = [IsEmptyCondition(is_empty=PayloadField(key="occasion"))]
        if occasion_lock:
            allowed.append(FieldCondition(key="occasion", match=MatchValue(value=occasion_lock)))
        return Filter(should=allowed)

    @staticmethod
    def _style_penalty(
        payload: dict[str, Any], cues: list[str], valence: float, arousal: float,
    ) -> float:
        declared = payload.get("declared_tags") or {}
        styles = set(declared.get("genre", ()))
        moods = {MOOD_GROUP_BY_TAG[tag] for tag in declared.get("mood", ()) if tag in MOOD_GROUP_BY_TAG}
        cue_moods = {MOOD_GROUP_BY_TAG[tag] for tag in cues if tag in MOOD_GROUP_BY_TAG}
        incompatible = set().union(*(CONFLICTING_MOODS.get(mood, set()) for mood in cue_moods))
        penalty = 0.18 if moods and moods <= incompatible and not moods & cue_moods else 0.0
        if valence <= -0.30 and moods == {"positive"}:
            penalty = max(penalty, 0.22)
        if (arousal <= -0.20 and styles & HIGH_INTENSITY_GENRES
            or arousal >= 0.55 and styles & LOW_INTENSITY_GENRES):
            penalty = max(penalty, 0.25)
        return penalty

    def search_candidates(
        self,
        tag_scores: dict[str, float],
        target_bpm: float,
        occasion_lock: str | None = None,
        *,
        valence: float = 0.0,
        arousal: float = 0.0,
    ) -> dict[str, Any]:
        """Relax tempo within a scope that excludes unrelated event-specific tracks."""
        query_vec, sparse_top_tags = self.build_sparse_query_vector(tag_scores, occasion_lock=occasion_lock)
        min_hits = int(self.ret_cfg["min_candidates_before_relax"])
        t1_tol = float(self.ret_cfg["tier1_bpm_tol"])
        t2_tol = float(self.ret_cfg["tier2_bpm_tol"])
        mmr_div = float(self.ret_cfg["mmr_diversity"])
        mmr_top_n = int(self.ret_cfg["mmr_top_n"])

        total_points = self.vstore.client.count(collection_name=self.vstore.collection_name).count
        effective_min = min(min_hits, max(1, total_points))
        if total_points > 512 and occasion_lock:
            # A large neutral pool must not push matching tracks outside the ANN limit.
            exact_filter = Filter(must=[
                FieldCondition(key="occasion", match=MatchValue(value=occasion_lock)),
            ])
            raw_points = self._run_qdrant_query(query_vec, exact_filter, limit=512)
            raw_points += self._run_qdrant_query(query_vec, self._context_filter(None), limit=512)
        else:
            raw_points = self._run_qdrant_query(
                query_vec, self._context_filter(None) if total_points > 512 else None,
                limit=max(1, min(total_points, 512)),
            )
        neutral, exact = [], []
        for point in raw_points:
            theme = (point.payload or {}).get("occasion")
            if theme is None:
                neutral.append(point)
            elif theme == occasion_lock:
                exact.append(point)
        scoped_out = len(raw_points) - len(neutral) - len(exact)
        scoped = exact + neutral

        if occasion_lock == FUNERAL:
            tier_used = 4
            points = [point for point in scoped if is_funeral_fit(point.payload or {})]
        else:
            primary = exact if occasion_lock else neutral
            tight, loose = [], []
            for point in primary:
                bpm = (point.payload or {}).get("bpm")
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
                # Prefer the exact occasion once it can fill the Studio's three
                # slots. Neutral tracks backfill a small or absent exact pool.
                tier_used, points = 3, exact if len(exact) >= 3 else scoped

        if not points:
            return {
                "tier_used": tier_used,
                "sparse_top_tags": sparse_top_tags,
                "candidates": [],
                "candidate_count": 0,
                "scoped_out_count": scoped_out,
            }

        def hubness_penalty(point: Any) -> float:
            exposure = float(self.track_hubness.get(str(point.id), self.hubness_mean))
            return self.hubness_strength * max(0.0, exposure - self.hubness_mean)

        candidate_count = len(points)
        scored = []
        for point in points:
            corrected = float(point.score) - hubness_penalty(point)
            penalty = self._style_penalty(point.payload or {}, sparse_top_tags, valence, arousal)
            scoped_match = occasion_lock is not None and (point.payload or {}).get("occasion") == occasion_lock
            adjustment = (
                float(self.ret_cfg.get("context_match_boost", 0.25)) if scoped_match
                else -float(self.ret_cfg.get("context_neutral_penalty", 0.18)) if occasion_lock and occasion_lock != FUNERAL
                else 0.0
            )
            scored.append((point, corrected, penalty, corrected - penalty + adjustment))
        scored.sort(key=lambda item: (-item[3], str(item[0].id)))
        if occasion_lock and occasion_lock != FUNERAL:
            scored.sort(key=lambda item: (item[0].payload or {}).get("occasion") != occasion_lock)
        scored = scored[:120]
        cand_vecs = np.array([pt.vector for pt, _, _, _ in scored], dtype=np.float32)
        cand_scores = np.array([relevance for _, _, _, relevance in scored], dtype=np.float32)
        mmr_indices = mmr_select(
            query_vec, cand_vecs, cand_scores, top_n=mmr_top_n, diversity=mmr_div
        )

        if occasion_lock and occasion_lock != FUNERAL:
            # In a sparse thematic pool, MMR can otherwise remove even the last match.
            exact_indices = [
                idx for idx, (point, *_) in enumerate(scored)
                if (point.payload or {}).get("occasion") == occasion_lock
            ]
            if 0 < len(exact_indices) < 3:
                reserved = set(exact_indices)
                mmr_indices = (exact_indices + [idx for idx in mmr_indices if idx not in reserved])[:mmr_top_n]

        candidates = []
        for idx in mmr_indices:
            pt, corrected, penalty, _ = scored[idx]
            payload = dict(pt.payload or {})
            candidates.append(
                {
                    "track_id": str(pt.id),
                    "clap_sim": float(pt.score),
                    "clap_corrected": corrected,
                    "style_penalty": penalty,
                    "hubness_penalty": hubness_penalty(pt),
                    "payload": payload,
                }
            )

        return {
            "tier_used": tier_used,
            "sparse_top_tags": sparse_top_tags,
            "candidates": candidates,
            "candidate_count": candidate_count,
            "scoped_out_count": scoped_out,
        }