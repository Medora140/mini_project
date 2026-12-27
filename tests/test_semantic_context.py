from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.audio_worker.semantic_tags import classify_track, source_occasion
from src.common.config import load_config
from src.retrieval.reranker import LateFusionReranker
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



def test_distinct_visual_evidence_overrides_generic_mood_but_rejects_flat_competition():
    occasions = ["wedding", "graduation", "corporate_presentation", "party"]
    raw = dict(zip(occasions, (0.11, 0.08, 0.075, 0.064), strict=True))
    raw.update(uplifting=0.25, tender=0.16, calm=0.15)
    detail = dict(zip(occasions, (0.14, 0.10, 0.08, 0.07), strict=True))
    windows = [
        {"start_sec": t, "end_sec": t + 5, "all_tag_scores": raw, "detailed_event_scores": detail}
        for t in (0, 5, 10)
    ]
    event, evidence = choose_visual_context(windows, occasions, None)
    assert event == "wedding" and evidence["corroborated_support"] == 1.0
    categories = {tag: "occasion" if tag in occasions else "mood" for tag in raw}
    assert list(select_visual_cues(raw, windows, categories, event)) == ["wedding", "tender"]

    ambiguous_details = dict(zip(occasions, (0.13, 0.128, 0.127, 0.126), strict=True))
    ambiguous = [{**window, "detailed_event_scores": ambiguous_details} for window in windows]
    assert choose_visual_context(ambiguous, occasions, None) == (None, None)


def test_confirmed_context_controls_projection_and_final_rank_with_sparse_catalog():
    searcher = _test_searcher()
    vec, labels = searcher.build_sparse_query_vector(
        {"birthday": 0.1, "happy": 0.8, "cinematic": 0.7, "christmas": 0.9},
        occasion_lock="birthday",
    )
    assert labels == ["birthday", "happy", "cinematic"]
    assert vec[0] / (vec[3] + vec[6]) > 2.99
    assert vec[1] == 0

    cfg = load_config()
    reranker = LateFusionReranker(cfg)
    points = [
        {"track_id": "match", "clap_sim": 0.03, "payload": {"occasion": "birthday", "bpm": 64}},
        {"track_id": "generic", "clap_sim": 0.95, "payload": {"occasion": None, "bpm": 150}},
        {"track_id": "conflict", "clap_sim": 0.99, "payload": {"occasion": "christmas", "bpm": 150}},
    ]
    ranked = reranker.rerank(points, labels, 150, 0, 0, 0, 3, occasion_lock="birthday")
    assert [track["track_id"] for track in ranked] == ["match", "generic"]
    assert ranked[0]["breakdown"]["context_match_bonus"] > 0
    assert ranked[1]["breakdown"]["context_neutral_penalty"] > 0


def test_tempo_gate_preserves_semantic_alternative_and_large_catalog():
    searcher = _test_searcher()
    points = [SimpleNamespace(id=str(i), score=.8, vector=[1., 0., 0.],
                              payload={"bpm": 100.0}) for i in range(512)]
    points.append(SimpleNamespace(id="slow", score=.79, vector=[0., 1., 0.],
                                  payload={"bpm": 75., "top_tags": ["calm"]}))
    searcher.vstore.client.count = lambda **_: SimpleNamespace(count=len(points))
    searcher._run_qdrant_query = lambda *args, limit: points[:limit]
    result = searcher.search_candidates({"calm": .6}, 100)
    assert result["candidate_count"] == 513
    assert "slow" in {item["track_id"] for item in result["candidates"]}


def test_final_ranking_diversifies_similar_tracks_and_respects_history():
    ranker = LateFusionReranker(load_config())
    candidates = [
        {"track_id": key, "payload": {"bpm": 100}, "clap_sim": sim, "vector": vec}
        for key, sim, vec in [("a", .5, [1, 0]), ("b", .499, [1, 0]), ("c", .49, [0, 1])]
    ]
    args = (candidates, [], 100, 0, 0, 0, 1)
    assert [r["track_id"] for r in ranker.rerank(*args, top_k=2)] == ["a", "c"]
    assert ranker.rerank(*args, avoid_ids=("a",))[0]["track_id"] == "b"


def test_action_and_title_evidence():
    import json

    mapping = json.loads(Path(load_config()["resolved_paths"]["kinetics_tag_map_json"]).read_text())
    assert "horror_thriller" not in mapping["shooting basketball"]
    assert "flute" in mapping["playing flute"]
    assert "birthday" not in mapping["clapping"]
    tags = classify_track({}, {"suspenseful": "mood"}, "suspense phonk", {}, None, None, 8)
    assert set(tags["top_tags"]) == {"suspenseful", "phonk"}
