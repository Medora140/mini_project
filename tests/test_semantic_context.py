from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.audio_worker.semantic_tags import classify_track, source_occasion
from src.retrieval.searcher import HybridTrackSearcher
from src.video_engine.cue_selection import choose_visual_context, select_visual_cues


def test_birthday_cues_reject_competing_events_and_unaudible_genre_guesses():
    scores = {
        "birthday": 0.21, "party": 0.18, "new_year": 0.17,
        "corporate_presentation": 0.16, "happy": 0.15, "sad": 0.14,
        "piano": 0.16, "reggae": 0.17,
    }
    windows = [
        {
            "start_sec": t, "end_sec": t + 10, "all_tag_scores": scores,
            "detailed_event_scores": {"birthday": 0.20, "new_year": 0.16, "corporate_presentation": 0.15},
            "top_actions": [{"label": "blowing out candles", "prob": 0.2}],
        }
        for t in (0, 10, 20)
    ]
    occasions = ["birthday", "party", "new_year", "corporate_presentation"]
    categories = {tag: "occasion" for tag in occasions}
    categories.update({"happy": "mood", "sad": "mood", "piano": "instruments", "reggae": "genre"})
    event, evidence = choose_visual_context(windows, occasions, None)
    assert event == "birthday" and evidence["support"] == 1.0
    assert list(select_visual_cues(scores, windows, categories, event)) == ["birthday", "party", "happy"]


def test_unconfirmed_parallel_cues_do_not_force_occasion():
    windows = [
        {"start_sec": 0, "end_sec": 10, "all_tag_scores": {"birthday": 0.22, "new_year": 0.21}},
        {"start_sec": 10, "end_sec": 20, "all_tag_scores": {"birthday": 0.21, "new_year": 0.22}},
    ]
    assert choose_visual_context(windows, ["birthday", "new_year"], None) == (None, None)


def test_explicit_metadata_and_acoustic_tags_remain_separate(tmp_path: Path):
    known = {"birthday", "christmas", "new_year", "horror_thriller"}
    path = tmp_path / "starostin-happy-christmas-music-644899.mp3"
    title = path.stem
    embedded = {"genre": "Jazz"}
    event, source = source_occasion(path, title, known, tmp_path, embedded)
    categories = {tag: "occasion" for tag in known} | {"happy": "mood", "jazz": "genre"}
    tags = classify_track(
        {"birthday": .81, "christmas": .52, "jazz": .23, "new_year": .57},
        categories, title, embedded, event, source, 8,
    )
    assert (event, source) == ("christmas", "filename")
    assert tags["top_tags"] == ["christmas", "jazz", "happy"]
    assert tags["declared_tags"]["genre"] == ["jazz"]
    assert "birthday" not in tags["tag_scores"]
    explicit = source_occasion(tmp_path / "track.mp3", "track", known, tmp_path, {"title": "New Year's Eve"})
    assert explicit == ("new_year", "metadata")
    assert classify_track(
        {"birthday": .8, "christmas": .5}, categories, "neutral", {}, None, None, 8
    )["occasion"] is None


def _test_searcher():
    searcher = HybridTrackSearcher.__new__(HybridTrackSearcher)
    searcher.vstore = SimpleNamespace(
        client=SimpleNamespace(count=lambda **_: SimpleNamespace(count=3)), collection_name="context",
    )
    searcher.tags = ["birthday", "christmas", "new_year", "happy", "calm", "emotional", "cinematic"]
    searcher.tag_to_idx = {tag: i for i, tag in enumerate(searcher.tags)}
    searcher.tag_categories = {
        tag: "occasion" if i < 3 else "mood" for i, tag in enumerate(searcher.tags)
    }
    searcher.tag_embeddings = np.eye(len(searcher.tags), dtype=np.float32)
    searcher.track_hubness = {}
    searcher.hubness_strength = searcher.hubness_mean = 0.0
    searcher.ret_cfg = {
        "sparse_top_tags": 5, "min_candidates_before_relax": 15, "tier1_bpm_tol": 12,
        "tier2_bpm_tol": 25, "mmr_diversity": 0.35, "mmr_top_n": 50,
    }
    points = [
        SimpleNamespace(id="christmas", score=.95, vector=[0., 1., 0.], payload={"occasion": "christmas", "bpm": 105}),
        SimpleNamespace(id="birthday", score=.58, vector=[1., 0., 0.], payload={"occasion": "birthday", "bpm": 140}),
        SimpleNamespace(id="neutral", score=.41, vector=[0., 0., 1.], payload={"occasion": None, "bpm": 105}),
    ]
    searcher._run_qdrant_query = lambda *_a, **_kw: points
    return searcher


def test_context_mismatch_cannot_reenter_through_tempo_fallback():
    searcher = _test_searcher()
    result = searcher.search_candidates({"christmas": 1.0, "birthday": .4, "new_year": .5, "happy": .3}, 105, "birthday")
    assert result["tier_used"] == 3
    assert result["sparse_top_tags"] == ["birthday", "happy"]
    assert {item["track_id"] for item in result["candidates"]} == {"birthday", "neutral"}
    assert result["scoped_out_count"] == 1
    result = searcher.search_candidates({"new_year": .9, "happy": .6}, 105)
    assert [item["track_id"] for item in result["candidates"]] == ["neutral"]
    assert result["sparse_top_tags"] == ["happy"]


def test_declared_intense_genre_is_penalized_for_a_calm_scene():
    payload = {"declared_tags": {"genre": ["hard_rock"], "mood": ["aggressive"]}}
    assert HybridTrackSearcher._style_penalty(payload, ["calm"], 0, -.4) == .25
    assert HybridTrackSearcher._style_penalty(payload, ["intense"], 0, .8) == 0

