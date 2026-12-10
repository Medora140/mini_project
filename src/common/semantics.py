from collections.abc import Mapping, Sequence
from typing import Any

from src.common.context_tags import AUDIO_EVENT_PROMPTS

FUNERAL = "funeral_memorial"
SOMBER_TAGS = ("funeral_memorial", "melancholic", "sad", "emotional", "calm")
CELEBRATORY_OCCASIONS = {
    "baby_family", "birthday", "christmas", "festival", "graduation", "new_year",
    "party", "sports_action", "wedding", "workout_fitness",
}
INCOMPATIBLE_FUNERAL_OCCASIONS = CELEBRATORY_OCCASIONS | {"halloween", "horror_thriller"}
AUDIO_PROMPT_OVERRIDES = {
    **AUDIO_EVENT_PROMPTS,
    FUNERAL: "solemn, mournful instrumental music for a funeral, memorial, or remembrance",
}
SOMBER_ANCHORS = (
    "slow solemn instrumental funeral music, a mournful elegy for remembrance",
    "gentle melancholic piano and strings, subdued memorial background music",
    "quiet sorrowful instrumental music for grief and paying respects",
)
CELEBRATION_ANCHORS = (
    "happy cheerful upbeat celebration music with a driving dance rhythm",
    "joyful festive instrumental party music for a birthday or holiday",
    "bright triumphant motivational music, energetic and uplifting",
)


def funeral_context(
    windows: Sequence[Mapping[str, Any]], occasion_tags: Sequence[str]
) -> dict[str, float] | None:
    """Require relative support across windows for a specific mourning context."""
    rivals = [tag for tag in occasion_tags if tag != FUNERAL]
    if not windows or not rivals or FUNERAL not in occasion_tags:
        return None

    duration = support = margin = 0.0
    for window in windows:
        scores = window["all_tag_scores"]
        span = max(0.0, float(window["end_sec"]) - float(window["start_sec"]))
        lead = float(scores.get(FUNERAL, 0.0)) - max(float(scores.get(t, 0)) for t in rivals)
        duration += span
        margin += span * lead
        if lead >= 0.008:
            support += span

    if duration <= 0.0 or support / duration < 0.45 or margin / duration < 0.008:
        return None
    return {"support": round(support / duration, 4), "margin": round(margin / duration, 4)}


def apply_funeral_context(profile: dict[str, Any], evidence: dict[str, float]) -> None:
    profile.update(
        occasion_lock=FUNERAL,
        occasion_context=evidence,
        retrieval_tags=dict(zip(SOMBER_TAGS, (0.25, 0.22, 0.21, 0.19, 0.18))),
        target_bpm=min(float(profile["target_bpm"]), 105.0),
        valence=min(float(profile["valence"]), -0.45),
        arousal=min(float(profile["arousal"]), -0.30),
    )
    if "detected_mood" in profile:
        profile["detected_mood"] = "solemn / remembrance"


def is_funeral_fit(payload: Mapping[str, Any]) -> bool:
    occasion = payload.get("occasion")
    if occasion in INCOMPATIBLE_FUNERAL_OCCASIONS:
        return False
    if occasion == FUNERAL:
        return True
    return (
        float(payload.get("valence", 0)) <= -0.18
        and float(payload.get("arousal", 0)) <= 0.20
        and (
            FUNERAL in (payload.get("top_tags") or [])
            or float(payload.get("somber_margin") or 0) >= 0.035
        )
    )

