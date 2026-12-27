"""Separate explicit track context from acoustic descriptors."""

import json
import re
import subprocess
import unicodedata
from pathlib import Path
from typing import Any

from src.common.context_tags import EVENT_CUES, MOOD_GROUP_BY_TAG

_AUDIBLE_CONTEXTS = {"horror_thriller", "meditation_yoga", "study_focus", "workout_fitness"}
_STYLE_ALIASES = {
    "suspenseful": ("suspense",), "tense": ("tension",),
    "energetic": ("high energy",), "calm": ("soothing",),
    "hip_hop": ("hiphop",), "lo_fi": ("lofi",), "drum_and_bass": ("dnb", "drum n bass"),
    "rnb": ("r and b", "r b"), "happy": ("upbeat",), "inspiring": ("motivational", "motivation"),
}


def _words(value: str) -> str:
    plain = unicodedata.normalize("NFKD", value.casefold()).encode("ascii", "ignore").decode()
    return " " + " ".join(re.findall(r"[a-z0-9]+", plain)) + " "


def _matches(value: str, phrases: tuple[str, ...]) -> bool:
    value = _words(value)
    return any(_words(phrase) in value for phrase in phrases)


def _occasion(value: str, known: set[str]) -> str | None:
    matches = [
        tag for tag in known
        if _matches(value, (*EVENT_CUES.get(tag, ("", ()))[1], tag))
    ]
    specific = [tag for tag in matches if tag != "party"]
    # Leave contradictory descriptions undecided instead of choosing by tag order.
    if set(specific) == {"halloween", "horror_thriller"}:
        return "halloween"
    if len(specific) == 1:
        return specific[0]
    return "party" if matches == ["party"] else None


def source_occasion(
    filepath: Path, title: str, known: set[str], inbox: Path,
    embedded: dict[str, str] | None = None,
) -> tuple[str | None, str | None]:
    embedded = embedded or {}
    for text, source in (
        (embedded.get("title", ""), "metadata"), (title, "filename"),
        (embedded.get("grouping", ""), "metadata"), (embedded.get("genre", ""), "metadata"),
    ):
        match = _occasion(text, known)
        if match:
            return match, source
    try:
        folders = filepath.parent.resolve().relative_to(inbox.resolve()).parts
    except ValueError:
        folders = ()
    for folder in reversed(folders):
        match = _occasion(folder, known)
        if match:
            return match, "folder"
    return None, None


def read_audio_labels(path: Path) -> dict[str, str]:
    """Read only the ID3/container fields used as labeling evidence."""
    fields = {"title", "genre", "grouping", "mood"}
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-of", "json", "-show_entries", "format_tags", str(path)],
            capture_output=True, check=True, text=True, encoding="utf-8", errors="replace", timeout=5,
        )
        tags = json.loads(result.stdout).get("format", {}).get("tags", {})
        return {k.casefold(): str(v) for k, v in tags.items() if k.casefold() in fields}
    except (OSError, subprocess.SubprocessError, ValueError):
        # Tags are optional; the managed waveform is decoded and validated separately.
        return {}


def classify_track(
    raw_scores: dict[str, float], categories: dict[str, str], title: str,
    embedded: dict[str, str], occasion: str | None, occasion_source: str | None,
    limit: int,
) -> dict[str, Any]:
    descriptors = {
        "genre": (title, embedded.get("title", ""), embedded.get("genre", "")),
        "mood": (title, embedded.get("title", ""), embedded.get("mood", "")),
        "instruments": (title, embedded.get("title", "")),
    }
    declared: dict[str, list[str]] = {}
    for category, texts in descriptors.items():
        matches = [
            tag for tag, group in categories.items()
            if group == category and any(
                _matches(text, (tag, *_STYLE_ALIASES.get(tag, ()))) for text in texts
            )
        ]
        # A compound name such as hard rock already contains its parent rock marker.
        declared[category] = [
            t for t in matches if not any(t != other and _words(t) in _words(other) for other in matches)
        ]

    event_scores = sorted(((s, t) for t, s in raw_scores.items() if categories.get(t) == "occasion"), reverse=True)
    if occasion is None and len(event_scores) >= 2:
        (score, tag), (second, _) = event_scores[:2]
        if tag in _AUDIBLE_CONTEXTS and score >= 0.34 and score - second >= 0.09:
            occasion, occasion_source = tag, "audio"

    if _matches(title, ("phonk",)):
        declared["genre"].insert(0, "phonk")
    accepted = [occasion] if occasion else []
    accepted.extend(t for tags in declared.values() for t in tags)
    acoustic: list[tuple[float, str]] = []
    for category in descriptors:
        candidates = sorted(((s, t) for t, s in raw_scores.items() if categories.get(t) == category), reverse=True)
        if not candidates:
            continue
        cutoff = max(0.25, 0.83 * candidates[0][0])
        # Mood prompts often score below instrument prompts. Require a clear lead
        # before admitting a weaker prediction and never force an ambiguous label.
        if category == "mood" and len(candidates) > 1 and candidates[0][0] < 0.25:
            if candidates[0][0] >= 0.16 and candidates[0][0] - candidates[1][0] >= 0.012:
                cutoff = candidates[0][0]
        style_moods = {MOOD_GROUP_BY_TAG[t] for t in declared["mood"] if t in MOOD_GROUP_BY_TAG}
        if "inspiring" in declared["mood"]:
            style_moods.update({"positive", "intense"})
        for score, tag in candidates[:3]:
            mood = MOOD_GROUP_BY_TAG.get(tag)
            if score >= cutoff and (category != "mood" or not style_moods or not mood or mood in style_moods):
                acoustic.append((score, tag))
    ranked = sorted(acoustic, reverse=True)
    if not declared["mood"]:
        accepted.extend([t for _, t in ranked if categories[t] == "mood"][:2])
    accepted.extend(tag for _, tag in ranked)
    selected = list(dict.fromkeys(accepted))[:limit]
    return {
        "occasion": occasion, "occasion_source": occasion_source, "declared_tags": declared,
        "top_tags": selected, "tag_scores": {tag: raw_scores.get(tag, 0.0) for tag in selected},
    }

