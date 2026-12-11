"""Select corroborated scene cues while retaining raw scores for diagnostics."""

import math
from collections.abc import Callable
from typing import Any

from src.common.context_tags import CONFLICTING_MOODS, MOOD_GROUP_BY_TAG, SUPPORTING_EVENTS

# Only actions with a specific interpretation can independently support an occasion.
_EVENT_ACTIONS = {
    "birthday": ("blowing out candles",),
    "cooking_food": ("cooking ", "making a cake", "baking cookies"),
    "sports_action": ("(boxing)", "playing basketball", "playing tennis", "playing volleyball", "playing soccer"),
    "workout_fitness": ("push up", "pull ups", "bench pressing", "deadlifting"),
    "meditation_yoga": ("yoga", "tai chi"),
    "gaming_esports": ("playing video game",),
    "party": ("celebrating", "blowing out candles", "dancing"),
}
_VISIBLE_INSTRUMENTS = {
    "piano": "playing piano", "acoustic_guitar": "playing acoustic guitar",
    "guitar": "playing guitar", "drums": "playing drums",
    "violin": "playing violin", "cello": "playing cello", "flute": "playing flute",
    "trumpet": "playing trumpet", "saxophone": "playing saxophone", "ukulele": "playing ukulele",
    "harp": "playing harp", "banjo": "playing banjo", "accordion": "playing accordion",
}
_INSTRUMENT_TAG = {"guitar": "acoustic_guitar", "drums": "acoustic_drums"}
_FUNERAL_MOODS = {"sad", "calm", "tender"}
_VISUAL_MARGIN = 0.012
_COMPETITION_TEMPERATURE = 0.014
_GENERIC_MOOD_CUES = {"motivational", "inspirational", "uplifting", "cinematic", "corporate"}


def _seconds(window: dict[str, Any]) -> float:
    return max(0.0, float(window["end_sec"]) - float(window["start_sec"]))


def _coverage(windows: list[dict[str, Any]], accepts: Callable[[dict[str, Any]], bool]) -> float:
    duration = sum(_seconds(w) for w in windows)
    return sum(_seconds(w) for w in windows if accepts(w)) / duration if duration else 0.0


def _action_seen(window: dict[str, Any], labels: tuple[str, ...], probability: float = 0.14) -> bool:
    return any(
        float(item["prob"]) >= probability and any(label in item["label"].lower() for label in labels)
        for item in window.get("top_actions", [])
    )


def _cue_entropy(values: list[float]) -> float:
    # Measure how evenly the best competing labels share the evidence.
    top = sorted(values, reverse=True)[:4]
    if len(top) < 2:
        return 0.0
    weights = [math.exp((score - top[0]) / _COMPETITION_TEMPERATURE) for score in top]
    total = sum(weights)
    probs = [weight / total for weight in weights if weight > 0]
    return -sum(prob * math.log(prob) for prob in probs) / math.log(len(top))


def choose_visual_context(
    windows: list[dict[str, Any]], occasions: list[str], strong_occasion: str | None,
) -> tuple[str | None, dict[str, float] | None]:
    """Require a sustained winner and separate concrete scene evidence for soft locks."""
    if not windows or len(occasions) < 2:
        return None, None

    weight = sum(_seconds(w) for w in windows)
    if weight <= 0:
        return None, None

    def mean(tag: str, key: str) -> float:
        return sum(_seconds(w) * w.get(key, {}).get(tag, 0.0) for w in windows) / weight

    all_scores = {tag: mean(tag, "all_tag_scores") for tag in occasions}
    winner = max(all_scores, key=all_scores.get)
    rival_tags = [tag for tag in occasions if tag != winner and tag not in SUPPORTING_EVENTS.get(winner, ())]
    if not rival_tags:
        return None, None
    score = all_scores[winner]
    margin = score - max(all_scores[tag] for tag in rival_tags)

    def lead(window: dict[str, Any], key: str) -> float:
        scores = window.get(key, {})
        return scores.get(winner, 0.0) - max(scores.get(tag, 0.0) for tag in rival_tags)

    support = _coverage(windows, lambda w: lead(w, "all_tag_scores") >= _VISUAL_MARGIN)
    clear_scene = support >= 0.60 and margin >= max(_VISUAL_MARGIN, 0.08 * score)

    def details_agree(window: dict[str, Any]) -> bool:
        detail = window.get("detailed_event_scores", {})
        # A nearly tied object-level prompt is tolerated when the scene tag
        # repeatedly wins; an unrelated stronger description is not.
        lead = detail.get(winner, 0.0) - max(detail.get(tag, 0.0) for tag in rival_tags)
        return detail.get(winner, 0) >= 0.12 and lead >= -0.015

    detail_support = _coverage(windows, details_agree)
    actions = _EVENT_ACTIONS.get(winner, ())
    action_support = _coverage(windows, lambda w: _action_seen(w, actions))
    repeat_confirmed = score >= 0.15 and (detail_support >= 0.55 or action_support >= 0.12)
    if len(windows) == 1:
        repeat_confirmed = score >= 0.24 and margin >= 0.035 and (detail_support > 0 or action_support > 0)

    scene_entropy = _cue_entropy([score, *(all_scores[tag] for tag in rival_tags)])
    detailed = mean(winner, "detailed_event_scores")
    detailed_rivals = [mean(tag, "detailed_event_scores") for tag in rival_tags]
    detail_margin = detailed - max(detailed_rivals)
    detail_entropy = _cue_entropy([detailed, *detailed_rivals])
    corroborated = _coverage(windows, lambda w: (
        w.get("detailed_event_scores", {}).get(winner, 0.0) >= max(0.04, 0.50 * detailed)
        and lead(w, "all_tag_scores") >= 0.007
        and lead(w, "detailed_event_scores") >= 0.007
    ))
    detail_confirmed = (
        len(windows) >= 2 and corroborated >= 0.50
        and score >= 0.075 and detailed >= 0.075
        and margin >= max(0.020, 0.14 * score)
        and detail_margin >= max(0.022, 0.14 * detailed)
        and scene_entropy <= 0.72 and detail_entropy <= 0.72
    )
    if not (clear_scene and (winner == strong_occasion or repeat_confirmed) or detail_confirmed):
        return None, None
    return winner, {
        "support": round(support, 4), "margin": round(margin, 4),
        "detail_support": round(detail_support, 4), "action_support": round(action_support, 4),
        "corroborated_support": round(corroborated, 4), "detail_margin": round(detail_margin, 4),
        "scene_entropy": round(scene_entropy, 4), "detail_entropy": round(detail_entropy, 4),
    }


def select_visual_cues(
    scores: dict[str, float], windows: list[dict[str, Any]],
    categories: dict[str, str], occasion: str | None,
) -> dict[str, float]:
    """One specific context, supported broad cues, and compatible visible moods."""
    cues: dict[str, float] = {}
    if occasion is not None:
        cues[occasion] = max(0.07, scores.get(occasion, 0.0))
        for tag in sorted(SUPPORTING_EVENTS.get(occasion, ())):
            if (
                scores.get(tag, 0.0) >= 0.72 * cues[occasion]
                and _coverage(windows, lambda w: _action_seen(w, _EVENT_ACTIONS[tag], 0.10)) >= 0.25
            ):
                cues[tag] = scores[tag]

    mood_scores = {
        tag: value for tag, value in scores.items()
        if categories.get(tag) == "mood" and (occasion is None or tag not in _GENERIC_MOOD_CUES)
    }
    families: dict[str, float] = {}
    for tag, value in mood_scores.items():
        family = MOOD_GROUP_BY_TAG.get(tag, tag)
        families[family] = max(families.get(family, 0.0), value)
    peak = max(mood_scores.values(), default=0.0)
    cue_floor = max(0.065, 0.82 * peak, 0.70 * cues.get(occasion, 0.0))
    mood_limit = 1 if occasion or _cue_entropy(list(families.values())) > 0.75 else 2
    positive_mood = max(
        (score for tag, score in mood_scores.items() if MOOD_GROUP_BY_TAG.get(tag) == "positive"),
        default=0.0,
    )
    used_families: set[str] = set()
    for tag, score in sorted(mood_scores.items(), key=lambda item: -item[1]):
        family = MOOD_GROUP_BY_TAG.get(tag, tag)
        if score < cue_floor:
            break
        if (
            occasion == "birthday" and positive_mood >= cue_floor
            and family in {"tender", "sad", "tense"} and score < 1.15 * positive_mood
        ):
            continue
        if occasion == "funeral_memorial" and family not in _FUNERAL_MOODS and tag != "emotional":
            continue
        if family in used_families or CONFLICTING_MOODS.get(family, set()) & used_families:
            continue
        if tag in _GENERIC_MOOD_CUES and any(
            other not in _GENERIC_MOOD_CUES and value >= 0.85 * score
            for other, value in mood_scores.items()
        ):
            continue

        def supported(window: dict[str, Any]) -> bool:
            raw = window["all_tag_scores"]
            local_peak = max((raw.get(t, 0.0) for t in mood_scores), default=0.0)
            return raw.get(tag, 0.0) >= max(0.065, 0.78 * local_peak)

        if _coverage(windows, supported) < 0.45:
            continue
        cues[tag] = score
        used_families.add(family)
        if len(used_families) >= mood_limit:
            break

    for instrument, label in _VISIBLE_INSTRUMENTS.items():
        tag = _INSTRUMENT_TAG.get(instrument, instrument)
        if (
            categories.get(tag) == "instruments" and scores.get(tag, 0.0) >= 0.075
            and _coverage(windows, lambda w: _action_seen(w, (label,), 0.35)) >= 0.35
        ):
            cues[tag] = scores[tag]
            break
    return cues

