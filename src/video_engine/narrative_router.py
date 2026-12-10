# Runs after Branch A + Branch B tags exist (eliminating the v4.0 circular dependency), handles both motion freezes and cut-to-black thriller drops, enforces the >= 15s dwell time before chapter splits, applies temperature-scaled margin checks for chapter-scoped occasion locks, and computes the TIVM Mean + Std Dev profile for Single-Song mode

from typing import Any

import numpy as np

from src.common.context_tags import MOOD_GROUP_BY_TAG
from src.common.semantics import FUNERAL, apply_funeral_context, funeral_context
from src.video_engine.cue_selection import choose_visual_context, select_visual_cues

SUSPENSE_ACTION_TAGS = {
    "tense",
    "suspenseful",
    "dark",
    "eerie",
    "spooky",
    "ominous",
    "dramatic",
    "intense",
    "aggressive",
    "horror_thriller",
    "crime_investigation",
    "sports_action",
}


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-9
    return float(np.dot(a, b) / denom)


def _window_tag_vector(window: dict[str, Any], tag_order: list[str]) -> np.ndarray:
    scores = window.get("all_tag_scores", {})
    return np.array([float(scores.get(t, 0.0)) for t in tag_order], dtype=np.float32)


def _has_preceding_suspense_context(
    windows: list[dict[str, Any]], idx: int, lookback_sec: float = 4.0
) -> bool:
    if idx <= 0:
        return False
    cur_start = float(windows[idx]["start_sec"])
    for prev_i in range(idx - 1, -1, -1):
        pw = windows[prev_i]
        if cur_start - float(pw["end_sec"]) > lookback_sec:
            break
        if float(pw.get("arousal", 0.0)) >= 0.25:
            return True
        top_tags = set(pw.get("top_tags", {}).keys())
        if top_tags & SUSPENSE_ACTION_TAGS:
            return True
    return False


def detect_suspense_holds(
    windows: list[dict[str, Any]],
    global_mean_flow: float,
    timeline: dict[str, list[float]],
    rt_cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, float]]]:
    """
    Post-feature SUSPENSE_HOLD guard:
    Triggers on either (a) sharp motion freeze without a hard scene cut OR
    (b) cut-to-black blackout, provided the preceding 4s carried high arousal/suspense tags.
    Also extracts exact dip/reveal timestamps for Phase 5 mastering (-18 dB + lowpass sweep).
    """
    flow_drop_ratio = float(rt_cfg["suspense_flow_drop_ratio"])
    blackout_luma = float(rt_cfg["suspense_blackout_luma"])
    lookback_sec = float(rt_cfg["suspense_lookback_sec"])

    ts_arr = np.array(timeline.get("timestamps", []), dtype=np.float64)
    flow_arr = np.array(timeline.get("flow", []), dtype=np.float64)
    luma_arr = np.array(timeline.get("luma", []), dtype=np.float64)

    suspense_events: list[dict[str, float]] = []
    updated: list[dict[str, Any]] = []

    for i, w in enumerate(windows):
        has_context = _has_preceding_suspense_context(windows, i, lookback_sec=lookback_sec)
        freeze_without_cut = (
            global_mean_flow > 1e-4
            and float(w["mean_flow"]) < flow_drop_ratio * global_mean_flow
            and not bool(w.get("has_hard_cut_start", False))
        )
        blackout_drop = bool(w.get("has_blackout", False))
        is_hold = bool(has_context and (freeze_without_cut or blackout_drop))

        w_copy = {**w, "suspense_hold": is_hold}
        updated.append(w_copy)

        if is_hold and len(ts_arr) > 0:
            w_s, w_e = float(w["start_sec"]), float(w["end_sec"])
            mask = (ts_arr >= w_s) & (ts_arr <= w_e)
            if np.any(mask):
                sub_ts = ts_arr[mask]
                sub_flow = flow_arr[mask]
                sub_luma = luma_arr[mask]
                low_mask = (sub_luma <= blackout_luma) | (
                    sub_flow < max(0.05, flow_drop_ratio * global_mean_flow)
                )
                low_idx = np.where(low_mask)[0]
                if len(low_idx) > 0:
                    dip_start = float(sub_ts[low_idx[0]])
                    dip_end = float(sub_ts[low_idx[-1]])
                    # Look for the first motion/brightness impact right after the dip
                    after_idx = low_idx[-1] + 1
                    reveal_sec = float(sub_ts[after_idx]) if after_idx < len(sub_ts) else min(w_e, dip_end + 0.25)
                    if reveal_sec - dip_start >= 0.35:
                        suspense_events.append(
                            {
                                "start_sec": round(dip_start, 3),
                                "end_sec": round(dip_end, 3),
                                "reveal_sec": round(reveal_sec, 3),
                            }
                        )

    return updated, suspense_events


def detect_chapter_occasion(
    chapter_tag_scores: dict[str, float],
    occasion_tags: list[str],
    margin_threshold: float = 0.15,
    temperature: float = 0.05,
    min_raw_score: float = 0.26,
    min_raw_gap: float = 0.07,
) -> tuple[str | None, float]:
    """
    Chapter-scoped occasion gate using both raw cosine separation and
    temperature-scaled softmax probability margin over occasion tags.
    """
    if len(occasion_tags) < 2:
        return None, 0.0

    raw = np.array([float(chapter_tag_scores.get(t, 0.0)) for t in occasion_tags], dtype=np.float64)
    order = np.argsort(raw)[::-1]
    top1_raw = float(raw[order[0]])
    top2_raw = float(raw[order[1]])
    raw_gap = top1_raw - top2_raw

    scaled = (raw - top1_raw) / max(temperature, 1e-4)
    probs = np.exp(scaled)
    probs /= np.sum(probs) + 1e-12

    top1_p = float(probs[order[0]])
    top2_p = float(probs[order[1]])
    margin = top1_p - top2_p

    if top1_raw >= min_raw_score and raw_gap >= min_raw_gap and top1_p >= 0.25 and margin > margin_threshold:
        return occasion_tags[int(order[0])], round(margin, 4)
    return None, round(margin, 4)


def _summarize_chapter(
    chapter_id: int,
    ch_windows: list[dict[str, Any]],
    tag_order: list[str],
    occasion_tags: list[str],
    margin_threshold: float,
) -> dict[str, Any]:
    vecs = np.stack([_window_tag_vector(w, tag_order) for w in ch_windows], axis=0)
    mean_vec = np.mean(vecs, axis=0)
    std_vec = np.std(vecs, axis=0)
    tag_scores = {t: round(float(v), 4) for t, v in zip(tag_order, mean_vec)}
    top_tags = dict(sorted(tag_scores.items(), key=lambda x: x[1], reverse=True)[:10])

    strong_occasion, occ_margin = detect_chapter_occasion(
        tag_scores, occasion_tags, margin_threshold=margin_threshold
    )
    occ_lock, evidence = choose_visual_context(ch_windows, occasion_tags, strong_occasion)

    mean_v = round(float(np.mean([float(w["valence"]) for w in ch_windows])), 4)
    mean_a = round(float(np.mean([float(w["arousal"]) for w in ch_windows])), 4)
    target_bpm = round(float(np.mean([float(w["target_bpm"]) for w in ch_windows])), 1)

    # Human-readable mood label from top 2 non-occasion tags
    non_occ = [t for t in top_tags.keys() if t not in set(occasion_tags)][:2]
    detected_mood = " / ".join(t.replace("_", " ") for t in non_occ) if non_occ else "balanced"

    return {
        "chapter_id": chapter_id,
        "start_sec": float(ch_windows[0]["start_sec"]),
        "end_sec": float(ch_windows[-1]["end_sec"]),
        "duration_sec": round(float(ch_windows[-1]["end_sec"]) - float(ch_windows[0]["start_sec"]), 3),
        "window_ids": [int(w["window_id"]) for w in ch_windows],
        "detected_mood": detected_mood,
        "occasion_lock": occ_lock,
        "occasion_margin": occ_margin,
        "occasion_context": evidence,
        "target_bpm": target_bpm,
        "valence": mean_v,
        "arousal": mean_a,
        "has_suspense_hold": any(bool(w.get("suspense_hold", False)) for w in ch_windows),
        "top_tags": top_tags,
        "tag_scores_mean": tag_scores,
        "tag_scores_std_norm": round(float(np.mean(std_vec)), 4),
    }


def build_narrative_plan(
    duration_sec: float,
    enriched_windows: list[dict[str, Any]],
    motion_summary: dict[str, Any],
    tag_order: list[str],
    occasion_tags: list[str],
    cfg: dict[str, Any],
    tag_categories: dict[str, str] | None = None,
) -> dict[str, Any]:
    rt_cfg = cfg["router"]
    min_multi_sec = float(rt_cfg["min_multi_chapter_video_sec"])
    min_dwell_sec = float(rt_cfg["min_chapter_dwell_sec"])
    occ_margin = float(rt_cfg["occasion_margin_threshold"])

    if not enriched_windows:
        raise ValueError("Video contains no usable analysis windows.")

    # Step 1: Post-feature SUSPENSE_HOLD guard
    windows, suspense_events = detect_suspense_holds(
        enriched_windows,
        global_mean_flow=float(motion_summary["global_mean_flow"]),
        timeline=motion_summary["timeline"],
        rt_cfg=rt_cfg,
    )

    # Step 2: Hysteresis Chapter Merger
    if duration_sec < min_multi_sec or len(windows) <= 1:
        chapter_groups = [windows]
    else:
        chapter_groups: list[list[dict[str, Any]]] = []
        current_group: list[dict[str, Any]] = [windows[0]]
        pending_group: list[dict[str, Any]] = []

        def _group_anchor(grp: list[dict[str, Any]]) -> tuple[np.ndarray, float, float]:
            v = np.mean(np.stack([_window_tag_vector(x, tag_order) for x in grp], axis=0), axis=0)
            val = float(np.mean([float(x["valence"]) for x in grp]))
            aro = float(np.mean([float(x["arousal"]) for x in grp]))
            return v, val, aro

        for w in windows[1:]:
            if bool(w["suspense_hold"]):
                # Suspense guard strictly forbids splitting during tension build
                if pending_group:
                    current_group.extend(pending_group)
                    pending_group = []
                current_group.append(w)
                continue

            anchor_vec, anchor_v, anchor_a = _group_anchor(current_group)
            w_vec = _window_tag_vector(w, tag_order)
            sem_shift = 1.0 - _cosine_sim(anchor_vec, w_vec)
            va_shift = float(np.hypot(float(w["valence"]) - anchor_v, float(w["arousal"]) - anchor_a))
            is_shifted = (sem_shift >= 0.14) or (va_shift >= 0.55)

            cur_dur = float(current_group[-1]["end_sec"]) - float(current_group[0]["start_sec"])

            if is_shifted and cur_dur >= min_dwell_sec:
                pending_group.append(w)
                pend_dur = float(pending_group[-1]["end_sec"]) - float(pending_group[0]["start_sec"])
                if pend_dur >= min_dwell_sec:
                    # Shift persisted >= 15s -> commit chapter split
                    chapter_groups.append(current_group)
                    current_group = pending_group
                    pending_group = []
            else:
                if pending_group:
                    # Brief shift reverted before 15s -> absorb back into current chapter
                    current_group.extend(pending_group)
                    pending_group = []
                current_group.append(w)

        if pending_group:
            pend_dur = float(pending_group[-1]["end_sec"]) - float(pending_group[0]["start_sec"])
            if pend_dur >= min_dwell_sec:
                chapter_groups.append(current_group)
                chapter_groups.append(pending_group)
            else:
                current_group.extend(pending_group)
                chapter_groups.append(current_group)
        else:
            chapter_groups.append(current_group)

    chapters = [
        _summarize_chapter(cid, grp, tag_order, occasion_tags, occ_margin)
        for cid, grp in enumerate(chapter_groups)
    ]

    # Step 3: Global TIVM Mean + Std Dev profile for Mode 1 (Single-Song)
    all_vecs = np.stack([_window_tag_vector(w, tag_order) for w in windows], axis=0)
    global_mean = np.mean(all_vecs, axis=0)
    global_std = np.std(all_vecs, axis=0)
    # Slightly emphasize high-variance tags so climax moods aren't washed out by static frames
    tivm_pooled = global_mean + 0.25 * global_std
    global_tag_scores = {t: round(float(v), 4) for t, v in zip(tag_order, tivm_pooled)}
    strong_global, global_occ_margin = detect_chapter_occasion(
        global_tag_scores, occasion_tags, margin_threshold=occ_margin
    )
    global_occ, evidence = choose_visual_context(windows, occasion_tags, strong_global)

    single_song_profile = {
        "target_bpm": float(motion_summary["global_target_bpm"]),
        "valence": round(float(np.mean([float(w["valence"]) for w in windows])), 4),
        "arousal": round(float(np.mean([float(w["arousal"]) for w in windows])), 4),
        "energy_std": float(motion_summary["energy_std"]),
        "energy_arc": list(motion_summary["energy_arc"]),
        "occasion_lock": global_occ,
        "occasion_margin": global_occ_margin,
        "occasion_context": evidence,
        "top_tags": dict(sorted(global_tag_scores.items(), key=lambda x: x[1], reverse=True)[:10]),
        "tag_scores_tivm": global_tag_scores,
    }

    local_contexts = [
        funeral_context(group, occasion_tags) if chapter["occasion_lock"] in (None, FUNERAL) else None
        for chapter, group in zip(chapters, chapter_groups, strict=True)
    ]
    global_funeral = funeral_context(windows, occasion_tags)
    if global_funeral is None and all(ch["occasion_lock"] in (None, FUNERAL) for ch in chapters):
        # A clearly identified majority chapter can supply context to a weaker tail.
        for chapter, context in zip(chapters, local_contexts, strict=True):
            share = float(chapter["duration_sec"]) / max(duration_sec, 1e-6)
            if context is not None and share >= 0.55:
                global_funeral = {**context, "dominant_chapter_share": round(share, 4)}
                break
    if global_funeral and global_occ in (None, FUNERAL):
        apply_funeral_context(single_song_profile, global_funeral)

    for chapter, local_funeral in zip(chapters, local_contexts, strict=True):
        inherited_funeral = (
            single_song_profile.get("occasion_context")
            if single_song_profile["occasion_lock"] == FUNERAL else None
        )
        context = local_funeral or inherited_funeral
        if context and chapter["occasion_lock"] in (None, FUNERAL):
            apply_funeral_context(chapter, context)

    categories = tag_categories or {
        tag: "occasion" if tag in occasion_tags else "mood" if tag in MOOD_GROUP_BY_TAG else ""
        for tag in tag_order
    }
    profiles = [
        (single_song_profile, windows, global_tag_scores),
        *((chapter, group, chapter["tag_scores_mean"])
          for chapter, group in zip(chapters, chapter_groups, strict=True)),
    ]
    for profile, group, scores in profiles:
        occasion = profile["occasion_lock"]
        accepted = select_visual_cues(scores, group, categories, occasion)
        profile["visual_cues"] = list(accepted)
        if occasion != FUNERAL or "retrieval_tags" not in profile:
            profile["retrieval_tags"] = accepted
        if "detected_mood" in profile and occasion != FUNERAL:
            moods = [tag.replace("_", " ") for tag in accepted if categories.get(tag) == "mood"]
            profile["detected_mood"] = " / ".join(moods) or "balanced"

    recommended_mode = "multi_song" if len(chapters) > 1 else "single_song"

    return {
        "recommended_mode": recommended_mode,
        "single_song_profile": single_song_profile,
        "chapters": chapters,
        "suspense_events": suspense_events,
        "windows": windows,
    }