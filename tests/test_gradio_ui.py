from pathlib import Path
from typing import Any

import gradio as gr

from src.ui.gradio_app import (
    MODE_MULTI_LABEL,
    MODE_SINGLE_LABEL,
    TOP_K_RECOMMENDATIONS,
    build_gradio_studio,
)
from src.ui.gradio_styles import render_hero_html, render_summary_html


class _StubController:
    def __init__(self, audio_path: Path, export_path: Path):
        self.audio_path = audio_path
        self.export_path = export_path
        self.top_k_requests: list[int] = []
        self.rerank_calls: list[tuple[float, float]] = []
        self.export_calls: list[dict[str, Any]] = []
        self.fail_musicgen = False

    def close(self) -> None:
        pass

    def get_track_filepath(self, track_id: str) -> str | None:
        return str(self.audio_path)

    def _make_recs(
        self, v_off: float = 0.0, a_off: float = 0.0, top_k: int = 3
    ) -> dict[str, Any]:
        pool = [
            {
                "rank": i + 1,
                "track_id": f"trk_{i}",
                "title": f"Track {i + 1}",
                "score": round(0.90 - 0.05 * i + 0.02 * v_off, 3),
                "bpm": 115.0 + i,
                "key": "8B",
                "vocal_ratio": 0.02,
                "top_tags": ["cinematic", "uplifting"],
            }
            for i in range(5)
        ]
        return {
            "video_id": "vid_stub",
            "duration_sec": 42.0,
            "has_audio": True,
            "speech_ratio": 0.35,
            "recommended_mode": "multi_song",
            "slider_offsets": {"valence": v_off, "arousal": a_off},
            "single_song_query_tags": ["cinematic", "uplifting"],
            "single_song_top_k": pool[:top_k],
            "chapters": [
                {
                    "chapter_id": 0,
                    "start_sec": 0.0,
                    "end_sec": 20.0,
                    "detected_mood": "happy / energetic",
                    "occasion_lock": None,
                    "target_bpm": 120.0,
                    "has_suspense_hold": False,
                    "top_k_tracks": pool[:top_k],
                },
                {
                    "chapter_id": 1,
                    "start_sec": 20.0,
                    "end_sec": 42.0,
                    "detected_mood": "calm / emotional",
                    "occasion_lock": None,
                    "target_bpm": 82.0,
                    "has_suspense_hold": False,
                    "top_k_tracks": [
                        {
                            "rank": 1,
                            "track_id": "trk_c",
                            "title": "Quiet Piano",
                            "score": 0.88,
                            "bpm": 80.0,
                            "key": "5A",
                            "vocal_ratio": 0.00,
                            "top_tags": ["solo_piano", "calm"],
                        }
                    ][:top_k],
                },
            ],
            "suspense_events": [],
            "retrieval_latency_ms": 6.4,
        }

    def analyze_video(
        self, video_path, valence_offset=0.0, arousal_offset=0.0, top_k=3, use_cache=True
    ):
        self.top_k_requests.append(top_k)
        analysis = {
            "video_id": "vid_stub",
            "cache_hit": False,
            "metadata": {"duration_sec": 42.0, "width": 1920, "height": 1080, "has_audio": True},
            "speech": {"has_audio": True, "speech_ratio": 0.35, "speech_intervals": [[2.0, 12.0]]},
            "single_song_profile": {"target_bpm": 104.0, "occasion_lock": None},
            "chapters": [
                {"chapter_id": 0, "start_sec": 0.0, "end_sec": 20.0},
                {"chapter_id": 1, "start_sec": 20.0, "end_sec": 42.0},
            ],
            "suspense_events": [],
            "telemetry": {"timings_sec": {"total": 2.41}},
        }
        return analysis, self._make_recs(valence_offset, arousal_offset, top_k=top_k)

    def rerank_with_sliders(self, analysis, valence_offset, arousal_offset, top_k=3):
        self.top_k_requests.append(top_k)
        self.rerank_calls.append((valence_offset, arousal_offset))
        return self._make_recs(valence_offset, arousal_offset, top_k=top_k)

    def generate_custom_track(
        self, analysis, recommendations, duration_sec=12.0, user_extra_prompt="", progress_cb=None
    ):
        if self.fail_musicgen:
            raise RuntimeError("CUDA out of memory during synthesis")
        if progress_cb:
            progress_cb("Synthesizing...", 0.5)
        return {
            "rank": 0,
            "track_id": "trk_custom",
            "title": "[AI Custom] vid_stub",
            "score": 1.0,
            "bpm": 110.0,
            "key": "8B",
            "vocal_ratio": 0.0,
            "top_tags": ["custom_ai", "musicgen"],
        }

    def export_mastered_video(
        self,
        video_path,
        analysis,
        mode,
        selected_single_track_id,
        chapter_track_map,
        output_video_path,
        replace_original_audio=True,
    ):
        self.export_calls.append(
            {
                "mode": mode,
                "single": selected_single_track_id,
                "chapters": dict(chapter_track_map),
                "replace_original_audio": replace_original_audio,
            }
        )
        return {
            "output_video": str(self.export_path),
            "target_lufs": -16.0,
            "program_lufs": -16.1,
            "program_target_lufs": -16.0,
            "has_original_audio": not replace_original_audio,
            "max_duck_db": 8.5,
            "replace_original_audio": replace_original_audio,
            "transitions": [{"type": "clean_fade", "duration_sec": 0.8}],
            "mastering_latency_ms": 840.0,
        }


def test_hero_copy_and_no_transcription_claims():
    hero = render_hero_html()
    assert "LOCAL-FIRST VIDEO SOUNDTRACK STUDIO" in hero
    assert "Sound that follows the story." in hero
    assert "speech presence" in hero
    assert "transcrib" not in hero.lower()

    empty_summary = render_summary_html(None, None)
    assert "transcrib" not in empty_summary.lower()


def test_gradio_studio_top3_and_replace_audio_only(tmp_path: Path):
    dummy_vid = tmp_path / "sample.mp4"
    dummy_vid.write_bytes(b"mp4")
    dummy_aud = tmp_path / "track.wav"
    dummy_aud.write_bytes(b"wav")
    dummy_out = tmp_path / "out.mp4"
    dummy_out.write_bytes(b"mp4")

    stub = _StubController(dummy_aud, dummy_out)
    demo, _ = build_gradio_studio(controller=stub)
    assert isinstance(demo, gr.Blocks)
    h = demo._studio_handlers

    # 1. Analyze requests top_k=3 and shows at most 3 table rows
    an_out = h["on_analyze_video"](str(dummy_vid), 0.0, 0.0, True)
    analysis, recs, single_tid, ch_map, active_ch, mode_label = an_out[:6]
    table_rows = an_out[12]
    assert TOP_K_RECOMMENDATIONS == 3
    assert stub.top_k_requests == [3]
    assert len(table_rows) == 3
    assert mode_label == MODE_MULTI_LABEL
    assert ch_map == {0: "trk_0", 1: "trk_c"}

    # 2. Mood steering invokes rerank_with_sliders with top_k=3
    rr_out = h["on_mood_rerank"](0.5, -0.3, analysis, mode_label, single_tid, ch_map, active_ch)
    assert stub.rerank_calls == [(0.5, -0.3)]
    assert stub.top_k_requests == [3, 3]
    assert len(rr_out[7]) == 3
    recs = rr_out[0]

    # 3. Assign chapter 0 to trk_1
    pick_out = h["on_track_dropdown_pick"](
        "trk_1", analysis, recs, MODE_MULTI_LABEL, single_tid, ch_map, 0
    )
    ch_map = pick_out[1]
    assert ch_map[0] == "trk_1"
    assert ch_map[1] == "trk_c"

    # 4. Custom MusicGen failure is handled cleanly without crashing
    stub.fail_musicgen = True
    gen_err = h["on_generate_custom"](
        "piano", 8, analysis, recs, MODE_SINGLE_LABEL, single_tid, ch_map, 0
    )
    assert "Custom track generation failed" in gen_err[-1]

    # 5. Export defaults to BGM only and supports retaining foreground audio
    h["on_export_video"](str(dummy_vid), analysis, MODE_MULTI_LABEL, single_tid, ch_map, "test_rep")
    assert stub.export_calls[0]["replace_original_audio"] is True
    assert stub.export_calls[0]["mode"] == "multi_song"
    result = h["on_export_video"](
        str(dummy_vid), analysis, MODE_MULTI_LABEL, single_tid, ch_map, "test_mix", True,
    )
    assert stub.export_calls[1]["replace_original_audio"] is False
    assert "8.5 dB of ducking" in result[0]
    assert "-16.1 LUFS" in result[0]