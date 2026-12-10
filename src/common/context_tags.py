"""Domain-specific prompts and metadata aliases for the canonical context tags."""

EVENT_CUES = {
    "birthday": ("a birthday party with a birthday cake, candles and birthday decorations", ("birthday", "bday", "b day")),
    "wedding": ("a wedding ceremony with a couple getting married or exchanging rings", ("wedding", "bridal", "marriage ceremony")),
    "graduation": ("a graduation ceremony with academic gowns, caps and diplomas", ("graduation", "commencement ceremony")),
    "christmas": ("Christmas celebrations with a decorated Christmas tree, wrapped presents or Santa Claus", ("christmas", "xmas", "noel")),
    "halloween": ("Halloween costumes, trick-or-treating and carved pumpkins", ("halloween", "trick or treat")),
    "new_year": ("a New Year's Eve midnight countdown and New Year celebration", ("new year", "new years eve", "nye")),
    "festival": ("a cultural festival with a public gathering, traditional decorations or a procession", ("festival", "diwali", "deepavali", "holi", "eid")),
    "party": ("people visibly celebrating or dancing together at a party", ("party",)),
    "travel_vlog": ("travel footage of a visitor exploring destinations and sights", ("travel vlog", "travel video")),
    "nature_documentary": ("wildlife, plants or natural scenery in a nature documentary", ("nature documentary", "wildlife documentary")),
    "sports_action": ("athletes visibly competing or playing a sport", ("sports action", "sports", "sport", "boxing", "soccer", "basketball")),
    "workout_fitness": ("people exercising in a workout, doing gym repetitions or fitness training", ("workout", "fitness", "gym training", "gym")),
    "cooking_food": ("hands preparing, cooking or plating food", ("cooking", "food preparation", "cooking food")),
    "corporate_presentation": ("a business speaker giving a slide presentation to an audience", ("corporate presentation", "corporate", "business presentation")),
    "tech_product": ("a close-up demonstration of a technology product or gadget", ("tech product", "product demo", "tech review")),
    "fashion_runway": ("fashion models walking down a runway in a fashion show", ("fashion runway", "fashion show", "catwalk")),
    "gaming_esports": ("competitive video gameplay or an esports event with players and game screens", ("gaming esports", "esports", "gaming soundtrack")),
    "horror_thriller": ("a horror or thriller scene with a threat, fear or a frightening discovery", ("horror thriller", "horror", "thriller")),
    "crime_investigation": ("a crime investigation with investigators examining evidence", ("crime investigation", "detective investigation")),
    "funeral_memorial": ("a funeral or memorial service with grieving mourners paying respects", ("funeral memorial", "funeral", "memorial service", "requiem")),
    "meditation_yoga": ("someone sitting in meditation or deliberately practicing yoga poses", ("meditation yoga", "meditation", "yoga")),
    "study_focus": ("a person quietly studying, reading notes or writing at a desk", ("study focus", "study music", "study session")),
    "baby_family": ("a baby or young child being cared for by family members", ("baby family", "baby lullaby", "lullaby")),
    "road_trip": ("a road trip with a view from a moving vehicle on a road", ("road trip",)),
    "sunset_beach": ("a beach and ocean at sunset", ("sunset beach", "beach sunset")),
}

# A broader cue may support a specific scene, subject to its own visual evidence.
SUPPORTING_EVENTS = {"birthday": frozenset({"party"}), "new_year": frozenset({"party"})}

MOOD_FAMILIES = {
    "positive": frozenset({"happy", "joyful", "cheerful", "uplifting", "playful", "hopeful", "quirky", "whimsical", "comedic"}),
    "sad": frozenset({"sad", "melancholic", "lonely", "bittersweet"}),
    "tender": frozenset({"romantic", "tender", "sentimental"}),
    "calm": frozenset({"peaceful", "calm", "relaxing", "dreamy", "ethereal", "contemplative"}),
    "intense": frozenset({"intense", "aggressive", "angry", "energetic", "exciting", "rebellious", "epic", "triumphant", "heroic"}),
    "tense": frozenset({"dark", "eerie", "spooky", "ominous", "tense", "suspenseful", "mysterious"}),
}
CONFLICTING_MOODS = {
    "positive": {"sad", "tense"},
    "sad": {"positive", "intense"},
    "calm": {"intense", "tense"},
    "intense": {"calm", "sad"},
    "tense": {"positive", "calm"},
}
MOOD_GROUP_BY_TAG = {tag: family for family, tags in MOOD_FAMILIES.items() for tag in tags}
HIGH_INTENSITY_GENRES = frozenset({"metal", "hard_rock", "punk", "dubstep", "drum_and_bass", "trap", "techno"})
LOW_INTENSITY_GENRES = frozenset({"ambient", "minimalism", "lo_fi", "chillhop"})

# Descriptions address what a soundtrack is for, independently of how a scene looks.
AUDIO_EVENT_PROMPTS = {
    "birthday": "a birthday song or instrumental music for a birthday cake celebration",
    "christmas": "a Christmas carol or instrumental Christmas holiday music",
    "new_year": "countdown music for a New Year's Eve midnight celebration",
    "wedding": "wedding ceremony or wedding reception instrumental music",
    "graduation": "ceremonial music for an academic graduation and diploma procession",
    "halloween": "spooky themed Halloween music for costumes and trick or treating",
    "horror_thriller": "dark suspense score for a horror or thriller film",
    "sports_action": "high-energy instrumental score for an athletic competition",
    "workout_fitness": "rhythmic exercise music for a gym workout",
}

