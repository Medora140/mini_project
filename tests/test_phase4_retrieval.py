# ests MMR diversity improvement, 3-tier cascading relaxation (verifying 0 empty queries even for an absent occasion), live < 100 ms slider re-ranking on the current Qdrant catalog, and the MusicGen offload/restore lifecycle

import time
from pathlib import Path

import numpy as np

from src.retrieval.generative_fallback import LazyMusicGenFallback, build_musicgen_prompt
from src.retrieval.recommender import BGMRecommender
from src.retrieval.searcher import mmr_select


def test_mmr_improves_intra_list_diversity():
    rng = np.random.default_rng(7)
    q = np.zeros(512, dtype=np.float32)
    q[0] = 1.0

    # 5 near-duplicate hub tracks + 5 distinct relevant tracks
    vecs = []
    scores = []
    # 5 true near-duplicate hub tracks (~0.995 pairwise cosine sim)
    for i in range(5):
        v = q + 0.003 * rng.normal(size=512).astype(np.float32)
        v /= np.linalg.norm(v)
        vecs.append(v)
        scores.append(0.95 - 0.005 * i)

    # 5 distinct relevant tracks
    for i in range(5):
        v = np.zeros(512, dtype=np.float32)
        v[0] = 0.68
        v[i + 1] = 0.733
        v /= np.linalg.norm(v)
        vecs.append(v)
        scores.append(0.86 - 0.01 * i)

    vecs_arr = np.stack(vecs, axis=0)
    scores_arr = np.array(scores, dtype=np.float32)

    raw_top5 = list(np.argsort(scores_arr)[::-1][:5])
    mmr_top5 = mmr_select(q, vecs_arr, scores_arr, top_n=5, diversity=0.35)

    def _ild(indices: list[int]) -> float:
        sub = vecs_arr[indices]
        sim = sub @ sub.T
        n = len(indices)
        dists = [1.0 - float(sim[i, j]) for i in range(n) for j in range(i + 1, n)]
        return float(np.mean(dists))

    ild_raw = _ild(raw_top5)
    ild_mmr = _ild(mmr_top5)
    print(f"\n[Phase 4 MMR] ILD raw={ild_raw:.4f} -> MMR(0.35)={ild_mmr:.4f}")
    assert ild_mmr > ild_raw * 3.0


def test_live_qdrant_cascade_and_slider_rerank_latency():
    # Uses the current indexed Qdrant catalog
    fake_analysis = {
        "video_id": "vid_phase4_smoke",
        "metadata": {"duration_sec": 45.0, "has_audio": True},
        "speech": {"speech_ratio": 0.45, "speech_intervals": [[2.0, 22.0]]},
        "recommended_mode": "multi_song",
        "single_song_profile": {
            "target_bpm": 115.0,
            "valence": 0.55,
            "arousal": 0.40,
            "energy_std": 0.22,
            "energy_arc": [0.45, 0.75, 0.60],
            "occasion_lock": None,
            "tag_scores_tivm": {"happy": 0.42, "uplifting": 0.39, "cinematic": 0.34, "pop": 0.31, "piano": 0.28},
        },
        "chapters": [
            {
                "chapter_id": 0,
                "start_sec": 0.0,
                "end_sec": 20.0,
                "detected_mood": "happy / birthday",
                "occasion_lock": "birthday",
                "target_bpm": 110.0,
                "valence": 0.85,
                "arousal": 0.65,
                "has_suspense_hold": False,
                "tag_scores_mean": {"birthday": 0.48, "happy": 0.41, "playful": 0.35, "pop": 0.30, "piano": 0.25},
            },
            {
                "chapter_id": 1,
                "start_sec": 20.0,
                "end_sec": 45.0,
                "detected_mood": "tense / cinematic",
                # Absent occasion ("wedding") forces clean Tier-3 fallback (zero empty results)
                "occasion_lock": "wedding",
                "target_bpm": 120.0,
                "valence": -0.60,
                "arousal": 0.75,
                "has_suspense_hold": False,
                "tag_scores_mean": {"tense": 0.45, "cinematic": 0.44, "horror_thriller": 0.40, "dark": 0.36, "string_section": 0.32},
            },
        ],
        "suspense_events": [],
    }

    with BGMRecommender() as rec:
        out_neutral = rec.recommend_from_analysis(fake_analysis, top_k=5)
        t0 = time.perf_counter()
        out_dark_calm = rec.recommend_from_analysis(
            fake_analysis, valence_slider_offset=-0.9, arousal_slider_offset=-0.8, top_k=5
        )
        slider_ms = (time.perf_counter() - t0) * 1000.0

    print(
        f"\n[Phase 4 Live Retrieval] latency={out_neutral['retrieval_latency_ms']} ms | "
        f"slider_rerank={slider_ms:.2f} ms | "
        f"ch0_tier={out_neutral['chapters'][0]['retrieval_tier']} "
        f"top1={out_neutral['chapters'][0]['top_k_tracks'][0]['title'][:32]} | "
        f"ch1_tier={out_neutral['chapters'][1]['retrieval_tier']} "
        f"top1={out_neutral['chapters'][1]['top_k_tracks'][0]['title'][:32]}"
    )

    assert len(out_neutral["single_song_top_k"]) > 0
    assert len(out_neutral["chapters"][0]["top_k_tracks"]) > 0
    assert len(out_neutral["chapters"][1]["top_k_tracks"]) > 0  # Zero empty queries
    assert out_neutral["chapters"][0]["top_k_tracks"][0]["occasion"] == "birthday"
    if not any(t["occasion"] == "wedding" for t in out_neutral["chapters"][1]["top_k_tracks"]):
        assert out_neutral["chapters"][1]["retrieval_tier"] == 3
    assert out_neutral["retrieval_latency_ms"] < 150.0
    assert slider_ms < 100.0

    # Verify OtoPittan sliders actually shifted scores
    s1 = out_neutral["single_song_top_k"][0]["score"]
    s2 = out_dark_calm["single_song_top_k"][0]["score"]
    assert s1 != s2


def test_lazy_musicgen_offload_restore_lifecycle(tmp_path: Path, monkeypatch):
    events: list[str] = []

    class _FakeVision:
        def offload_to_cpu(self):
            events.append("offload")

        def restore_to_gpu(self):
            events.append("restore")

    fallback = LazyMusicGenFallback()

    def _fake_run(prompt: str, duration_sec: float):
        events.append("generate")
        sr = 32000
        return np.zeros(int(sr * 1.0), dtype=np.float32), sr

    monkeypatch.setattr(fallback, "_load_and_run_model", _fake_run)

    prompt = build_musicgen_prompt(["cinematic", "epic"], 120.0, ["running"])
    assert "120 BPM" in prompt and "purely instrumental" in prompt

    fut = fallback.generate_custom_track_async(
        prompt=prompt,
        output_wav_path=tmp_path / "custom.wav",
        duration_sec=1.0,
        vision_manager=_FakeVision(),
    )
    res = fut.result(timeout=10)
    assert Path(res["filepath"]).exists()
    assert events == ["offload", "generate", "restore"]

def test_reader_releases_catalog_lock():
    from src.common.vector_store import LocalVectorStore

    with BGMRecommender() as rec:
        with LocalVectorStore(rec.cfg["resolved_paths"]["qdrant_dir"]) as writer:
            assert writer.list_all_ids() == rec.vstore.list_all_ids()
