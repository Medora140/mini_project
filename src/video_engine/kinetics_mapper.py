# Maps VideoMAE's 400 Kinetics labels deterministically into your 150 canonical tags and persists configs/kinetics_tag_map.json so you can inspect or fine-tune any mapping rule

import json
from pathlib import Path

# Keyword-rule mapping from Kinetics-400 action labels -> canonical tags with weights
_ACTION_KEYWORD_RULES: list[tuple[tuple[str, ...], dict[str, float]]] = [
    (("birthday", "blowing out candles", "celebrating", "applauding", "clapping"),
     {"birthday": 0.9, "happy": 0.7, "joyful": 0.7, "party": 0.6, "uplifting": 0.5}),
    (("wedding", "kissing", "hugging", "slow dancing", "tango", "waltz"),
     {"wedding": 0.7, "romantic": 0.85, "tender": 0.6, "emotional": 0.5, "piano": 0.4}),
    (("dancing", "breakdancing", "salsa", "zumba", "disco", "robot dancing", "swing dancing", "tap dancing"),
     {"energetic": 0.8, "party": 0.75, "groovy": 0.7, "funky": 0.6, "edm": 0.5, "pop": 0.5}),
    (("running", "sprinting", "parkour", "skateboarding", "surfing", "skiing", "snowboarding",
      "biking", "cycling", "skydiving", "bungee", "rock climbing", "swimming", "diving"),
     {"sports_action": 0.9, "energetic": 0.85, "exciting": 0.8, "intense": 0.6, "electronic": 0.4}),
    (("basketball", "soccer", "football", "tennis", "baseball", "volleyball", "hockey", "golf",
      "boxing", "wrestling", "karate", "taekwondo", "fencing", "archery", "gymnastics"),
     {"sports_action": 0.85, "intense": 0.75, "epic": 0.6, "workout_fitness": 0.6, "hip_hop": 0.4}),
    (("push up", "pull ups", "squat", "deadlifting", "bench pressing", "jogging", "exercising",
      "jumping jacks", "lunge", "clean and jerk", "snatch weight"),
     {"workout_fitness": 0.9, "energetic": 0.8, "intense": 0.7, "trap": 0.5, "electronic": 0.4}),
    (("cooking", "baking", "chopping", "frying", "grilling", "making pizza", "making sushi",
      "making tea", "making a cake", "barbequing", "tossing salad", "eating"),
     {"cooking_food": 0.9, "playful": 0.6, "cheerful": 0.6, "acoustic_folk": 0.5, "bossa_nova": 0.4}),
    (("yoga", "tai chi", "stretching", "meditating", "sleeping", "yawning", "reading"),
     {"meditation_yoga": 0.8, "calm": 0.85, "peaceful": 0.8, "relaxing": 0.8, "ambient": 0.6, "study_focus": 0.5}),
    (("crying", "weeping", "mourning"),
     {"sad": 0.9, "melancholic": 0.85, "emotional": 0.8, "solo_piano": 0.6, "string_section": 0.5}),
    (("laughing", "giggling", "smiling", "tickling", "playing with kids", "baby"),
     {"happy": 0.85, "joyful": 0.8, "playful": 0.75, "baby_family": 0.6, "ukulele": 0.4}),
    (("fighting", "punching", "kicking", "sword fighting", "shooting", "slapping", "headbutting"),
     {"intense": 0.85, "aggressive": 0.8, "dramatic": 0.75, "tense": 0.7, "horror_thriller": 0.5, "metal": 0.4}),
    (("driving", "riding", "motorcycling", "sailing", "canoeing", "kayaking", "hiking", "camping", "fishing"),
     {"travel_vlog": 0.75, "road_trip": 0.75, "nature_documentary": 0.6, "uplifting": 0.5, "indie_rock": 0.4}),
    (("playing piano", "playing keyboard", "playing organ"),
     {"piano": 0.9, "solo_piano": 0.7, "classical": 0.6, "emotional": 0.4}),
    (("playing guitar", "strumming guitar", "playing ukulele", "playing banjo"),
     {"acoustic_guitar": 0.85, "acoustic_folk": 0.7, "indie_pop": 0.5}),
    (("playing violin", "playing cello", "playing harp"),
     {"violin": 0.85, "string_section": 0.8, "classical": 0.7, "orchestral": 0.6}),
    (("playing drums", "drumming", "playing cymbals"),
     {"acoustic_drums": 0.9, "percussion": 0.8, "rock": 0.6, "energetic": 0.6}),
    (("playing saxophone", "playing trumpet", "playing trombone", "playing clarinet", "playing flute"),
     {"jazz": 0.75, "smooth_jazz": 0.6, "brass_section": 0.6, "saxophone": 0.6}),
    (("typing", "using computer", "writing", "drawing", "painting", "studying"),
     {"study_focus": 0.85, "lo_fi": 0.75, "chillhop": 0.65, "calm": 0.6, "tech_product": 0.4}),
    (("presenting", "giving or receiving award", "shaking hands", "answering questions"),
     {"corporate_presentation": 0.8, "inspiring": 0.65, "uplifting": 0.6, "graduation": 0.4}),
    (("playing video game", "playing poker", "playing chess", "playing paintball"),
     {"gaming_esports": 0.8, "electronic": 0.6, "synthwave": 0.5, "exciting": 0.5}),
]


def build_or_load_kinetics_map(
    map_path: Path | str,
    id2label: dict[int, str],
    valid_tags: set[str],
) -> dict[str, dict[str, float]]:
    path = Path(map_path)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))

    mapping: dict[str, dict[str, float]] = {}
    for label in id2label.values():
        low = label.lower()
        weights: dict[str, float] = {}
        for keywords, tag_weights in _ACTION_KEYWORD_RULES:
            if any(kw in low and not (kw == "shooting" and ("basketball" in low or "soccer" in low)) for kw in keywords):
                for tag, w in tag_weights.items():
                    if tag in valid_tags:
                        weights[tag] = max(weights.get(tag, 0.0), w)
        if low in ("playing flute", "playing ukulele", "playing cello", "playing harp", "playing trumpet", "playing clarinet"):
            weights = {low.removeprefix("playing "): 0.9}
        if low in ("clapping", "applauding", "celebrating"):
            weights.pop("birthday", None)
        if low in ("kissing", "hugging"):
            weights.pop("wedding", None)
        if weights:
            mapping[label] = weights

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(mapping, indent=2, sort_keys=True), encoding="utf-8")
    return mapping


def project_kinetics_to_tags(
    top_actions: list[tuple[str, float]],
    kinetics_map: dict[str, dict[str, float]],
) -> dict[str, float]:
    """Converts VideoMAE top-5 (action_label, prob) pairs into canonical tag boosts."""
    tag_boosts: dict[str, float] = {}
    for label, prob in top_actions:
        mapped = kinetics_map.get(label, {})
        for tag, weight in mapped.items():
            tag_boosts[tag] = tag_boosts.get(tag, 0.0) + float(prob) * float(weight)
    return {k: round(min(1.0, v), 4) for k, v in tag_boosts.items()}