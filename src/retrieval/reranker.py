# Globally calibrated Late-Fusion scorer (using fixed bounds from data/calibration.json—zero batch Min-Max distortion), live OtoPittan Valence–Arousal slider re-ranking (< 50 ms on cached features), and unified JSON output for both Single-Song (Mode 1) and Multi-Song Chapters (Mode 2).

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from src.common.context_tags import MOOD_GROUP_BY_TAG
from src.common.semantics import CELEBRATORY_OCCASIONS, FUNERAL


def _clip01(val: float) -> float:
    return float(np.clip(val, 0.0, 1.0))


def _tag_jaccard(tags_a: list[str], tags_b: list[str]) -> float:
    sa, sb = set(tags_a), set(tags_b)
    if not sa or not sb:
        return 0.0
    return float(len(sa & sb) / len(sa | sb))


def _energy_arc_similarity(
    vid_arc: list[float],
    vid_std: float,
    trk_arc: list[float],
    trk_std: float,
) -> float:
    """Combines 3-bin normalized curve cosine similarity with RMS std proximity in [0, 1]."""
    if len(vid_arc) != 3 or len(trk_arc) != 3:
        return 0.5
    va = np.array(vid_arc, dtype=np.float64)
    ta = np.array(trk_arc, dtype=np.float64)
    denom = float(np.linalg.norm(va) * np.linalg.norm(ta)) + 1e-9
    cos_sim = float(np.clip(np.dot(va, ta) / denom, 0.0, 1.0))
    std_sim = float(np.clip(1.0 - abs(vid_std - trk_std) / 0.5, 0.0, 1.0))
    return float(0.65 * cos_sim + 0.35 * std_sim)


class LateFusionReranker:
    """
    Globally calibrated Late-Fusion scorer (zero per-batch Min-Max distortion)
    supporting live OtoPittan Valence/Arousal UI slider offsets.
    """

    def __init__(self, cfg: dict[str, Any], calibration_path: Path | str | None = None):
        self.cfg = cfg
        self.ret_cfg = cfg["retrieval"]
        self.weights = self.ret_cfg["weights"]

        cal_file = Path(calibration_path or cfg["resolved_paths"]["calibration_json"])
        if cal_file.exists():
            self.cal = json.loads(cal_file.read_text(encoding="utf-8"))
        else:
            self.cal = {
                "clap_center": 0.30,
                "clap_scale": 0.10,
                "va_max_dist": 2.8284,
                "bpm_max_delta": 40.0,
            }

    def rerank(
        self,
        candidates: list[dict[str, Any]],
        sparse_top_tags: list[str],
        target_bpm: float,
        target_valence: float,
        target_arousal: float,
        speech_ratio: float,
        tier_used: int,
        occasion_lock: str | None = None,
        valence_slider_offset: float = 0.0,
        arousal_slider_offset: float = 0.0,
        use_arc_sim: bool = False,
        video_energy_arc: list[float] | None = None,
        video_energy_std: float = 0.0,
        top_k: int = 10,
        duration_sec: float = 0.0,
        avoid_ids: tuple[str, ...] = (),
    ) -> list[dict[str, Any]]:
        w = self.weights
        center = float(self.cal.get("clap_center", 0.30))
        scale = max(float(self.cal.get("clap_scale", 0.10)), 1e-4)
        va_max = max(float(self.cal["va_max_dist"]), 1e-4)
        bpm_max = max(float(self.cal["bpm_max_delta"]), 1.0)
        match_boost = float(self.ret_cfg.get("context_match_boost", 0.25))
        neutral_penalty = float(self.ret_cfg.get("context_neutral_penalty", 0.18))

        adj_v = float(np.clip(target_valence + valence_slider_offset, -1.0, 1.0))
        adj_a = float(np.clip(target_arousal + arousal_slider_offset, -1.0, 1.0))

        cue_families = {MOOD_GROUP_BY_TAG[t] for t in sparse_top_tags if t in MOOD_GROUP_BY_TAG}
        scored: list[dict[str, Any]] = []
        for cand in candidates:
            p = cand["payload"]
            track_context = p.get("occasion")
            if track_context and track_context != occasion_lock:
                continue
            context_match = bool(occasion_lock and track_context == occasion_lock)
            raw_clap = float(cand["clap_sim"])
            corrected_clap = float(cand.get("clap_corrected", raw_clap))
            normalized_clap = float(np.clip((corrected_clap - center) / scale, -30.0, 30.0))
            cal_clap = 1.0 / (1.0 + math.exp(-normalized_clap))

            trk_tags = list(p.get("top_tags") or [])
            tag_jac = _tag_jaccard(sparse_top_tags, trk_tags)

            arc_sim = 0.0
            if use_arc_sim and video_energy_arc is not None:
                arc_sim = _energy_arc_similarity(
                    video_energy_arc,
                    float(video_energy_std),
                    list(p.get("energy_arc") or []),
                    float(p.get("energy_std", 0.0)),
                )

            trk_bpm = float(p.get("bpm", target_bpm))
            bpm_pen = _clip01(abs(trk_bpm - target_bpm) / bpm_max)

            trk_v = float(p.get("valence", 0.0))
            trk_a = float(p.get("arousal", 0.0))
            va_dist = float(np.hypot(trk_v - adj_v, trk_a - adj_a))
            cal_va = _clip01(va_dist / va_max)

            trk_vocal = float(p.get("vocal_ratio", 0.0))
            vocal_pen = _clip01(float(speech_ratio) * trk_vocal)

            occ_bonus = match_boost if context_match and occasion_lock != FUNERAL else 0.0
            context_penalty = neutral_penalty if occasion_lock and occasion_lock != FUNERAL and not context_match else 0.0

            # Repeated visual ceremony cues carry more meaning than edit pace.
            # Keep the term continuous for other low-valence, low-arousal profiles.
            somber_margin = float(p.get("somber_margin") or 0)
            somber_fit = 0.0
            mood_contradiction = 0.0
            if occasion_lock == FUNERAL:
                somber_fit = 0.23 * _clip01((somber_margin + 0.05) / 0.25)
                somber_fit += 0.12 * _clip01(-trk_v) + 0.06 * _clip01(-trk_a)
            elif adj_v <= -0.25 and adj_a <= 0.20:
                mood_contradiction = 0.12 * _clip01(trk_v - adj_v)
                if p.get("occasion") in CELEBRATORY_OCCASIONS:
                    mood_contradiction += 0.10

            w_arc = float(w["arc_sim"]) if use_arc_sim else 0.0
            bpm_weight = float(w["bpm_penalty"]) * (0.5 if occasion_lock == FUNERAL else 1.0)
            style_penalty = float(cand.get("style_penalty", 0.0))
            length = float(p.get("duration_sec") or 0)
            loop_cost = 0.07 * max(0.0, 1 - length / duration_sec) if length and duration_sec else 0.0
            repeat_cost = 0.14 if cand["track_id"] in avoid_ids else 0.0
            mood_bonus = 0.11 if (set(sparse_top_tags) - {occasion_lock}) & set(trk_tags) else 0.0
            if not mood_bonus and any(MOOD_GROUP_BY_TAG.get(t) in cue_families for t in trk_tags):
                mood_bonus = 0.06
            final_score = (
                mood_bonus - loop_cost - repeat_cost
                + float(w["clap_sim"]) * cal_clap
                + float(w["tag_jaccard"]) * tag_jac
                + w_arc * arc_sim
                - bpm_weight * bpm_pen
                - float(w["va_penalty"]) * cal_va
                - float(w["vocal_penalty"]) * vocal_pen
                + occ_bonus
                - context_penalty
                + somber_fit
                - mood_contradiction
                - style_penalty
            )

            scored.append(
                {
                    "track_id": cand["track_id"],
                    "title": str(p.get("title", cand["track_id"])),
                    "score": final_score,
                    "bpm": round(trk_bpm, 1),
                    "key": str(p.get("camelot_key", "8B")),
                    "valence": round(trk_v, 3),
                    "arousal": round(trk_a, 3),
                    "vocal_ratio": round(trk_vocal, 3),
                    "occasion": p.get("occasion"),
                    "top_tags": trk_tags,
                    "breakdown": {
                        "cue_bonus": mood_bonus,
                        "repeat_penalty": repeat_cost,
                        "loop_penalty": round(loop_cost, 4),
                        "cal_clap": round(cal_clap, 4),
                        "raw_clap": round(raw_clap, 5),
                        "corrected_clap": round(corrected_clap, 5),
                        "hubness_penalty": round(float(cand.get("hubness_penalty", 0.0)), 5),
                        "somber_margin": round(somber_margin, 5),
                        "somber_fit": round(somber_fit, 5),
                        "mood_contradiction": round(mood_contradiction, 5),
                        "style_penalty": round(style_penalty, 5),
                        "tag_jaccard": round(tag_jac, 4),
                        "arc_sim": round(arc_sim, 4),
                        "bpm_penalty": round(bpm_pen, 4),
                        "va_penalty": round(cal_va, 4),
                        "vocal_penalty": round(vocal_pen, 4),
                        "context_match_bonus": round(occ_bonus, 4),
                        "context_neutral_penalty": round(context_penalty, 4),
                    },
                }
            )

        scored.sort(key=lambda item: (
            bool(occasion_lock and occasion_lock != FUNERAL and item["occasion"] != occasion_lock),
            -item["score"], item["track_id"],
        ))
        vectors = {c["track_id"]: np.asarray(c["vector"], dtype=float)
                   for c in candidates if c.get("vector") is not None}
        out = []
        diversity = float(self.ret_cfg.get("mmr_diversity", 0.35))
        while scored and len(out) < top_k:
            def priority(item):
                vector = vectors.get(item["track_id"])
                similarity = max((float(vector @ vectors[t["track_id"]]) for t in out
                                  if vector is not None and t["track_id"] in vectors), default=0)
                cost = diversity * max(0.0, similarity - 0.60)
                return item["score"] - cost
            best = max(scored, key=priority) if out else scored[0]
            best["breakdown"]["diversity_penalty"] = round(best["score"] - priority(best), 5)
            scored.remove(best)
            best["score"] -= best["breakdown"]["diversity_penalty"]
            out.append(best)
        for rank_idx, item in enumerate(out, start=1):
            item["rank"] = rank_idx
            item["score"] = round(item["score"], 4)
        return out