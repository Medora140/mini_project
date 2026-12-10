# Renders two anonymized videos for any uploaded clip—Full v5.0 Pipeline vs. a Mood-Only Baseline (no BPM penalty, no ducking, no suspense automation)—randomizes A/B order blindly, and logs human scores to eval/ab_results.jsonl for your paper/report

import json
import random
from datetime import datetime, timezone
from pathlib import Path

import gradio as gr

from src.mastering.ffmpeg_master import render_mastered_video
from src.mastering.timeline_planner import build_mastering_plan
from src.ui.controller import EngineController

RESULTS_LOG = Path("eval/ab_results.jsonl")
AB_OUT_DIR = Path("data/cache/ab_exports")


def build_gradio_app() -> gr.Blocks:
    ctrl = EngineController()

    def _generate_blind_pair(video_file: str):
        if not video_file:
            return None, None, {}, "Upload a video first."
        vid_path = Path(video_file)
        analysis, recs = ctrl.analyze_video(vid_path, top_k=10)
        vid_id = analysis["video_id"]

        # System 1: Full v5.0 Pipeline (BPM + Arc + Ducking + Suspense + Chapters)
        v5_path = AB_OUT_DIR / f"{vid_id}_v5.mp4"
        mode = recs["recommended_mode"]
        single_tid = recs["single_song_top_k"][0]["track_id"]
        ch_map = {int(c["chapter_id"]): c["top_k_tracks"][0]["track_id"] for c in recs["chapters"]}
        ctrl.export_mastered_video(
            vid_path, analysis, mode, single_tid, ch_map, v5_path, replace_original_audio=False
        )

        # System 2: Mood-Only Baseline (pure raw CLAP similarity, no ducking, no suspense, single track)
        sp = analysis["single_song_profile"]
        searcher = ctrl.recommender.searcher
        context = sp.get("occasion_lock")
        q_vec, _ = searcher.build_sparse_query_vector(
            sp.get("retrieval_tags", sp["tag_scores_tivm"]), occasion_lock=context,
        )
        raw_pts = searcher._run_qdrant_query(q_vec, searcher._context_filter(context), limit=5)
        base_tid = str(raw_pts[0].id) if raw_pts else single_tid
        base_path = AB_OUT_DIR / f"{vid_id}_baseline.mp4"
        base_plan = build_mastering_plan(
            video_duration_sec=float(analysis["metadata"]["duration_sec"]),
            has_audio=bool(analysis["metadata"]["has_audio"]),
            speech_ratio=0.0,  # Baseline disables speech ducking
            speech_intervals=[],
            suspense_events=[],
            chapter_selections=[
                {"chapter_id": 0, "start_sec": 0.0, "end_sec": float(analysis["metadata"]["duration_sec"]), "track_id": base_tid}
            ],
            db=ctrl.db,
            cfg=ctrl.cfg,
            replace_original_audio=False,
        )
        render_mastered_video(vid_path, base_plan, base_path, ctrl.cfg)

        # Randomly assign A and B for true blind evaluation
        if random.random() < 0.5:
            vid_a, vid_b = str(v5_path), str(base_path)
            mapping = {"A": "v5_full", "B": "mood_only_baseline", "video_id": vid_id}
        else:
            vid_a, vid_b = str(base_path), str(v5_path)
            mapping = {"A": "mood_only_baseline", "B": "v5_full", "video_id": vid_id}

        return vid_a, vid_b, mapping, "Blind pair ready. Watch both clips and submit your rating."

    def _submit_vote(mapping: dict, winner: str, emo_a: int, emo_b: int, sync_a: int, sync_b: int):
        if not mapping:
            return "Generate a pair first."
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "video_id": mapping.get("video_id"),
            "mapping": {"A": mapping.get("A"), "B": mapping.get("B")},
            "winner_system": mapping.get(winner, "tie"),
            "scores": {
                mapping.get("A", "A"): {"emotional_fit": emo_a, "rhythmic_sync": sync_a},
                mapping.get("B", "B"): {"emotional_fit": emo_b, "rhythmic_sync": sync_b},
            },
        }
        RESULTS_LOG.parent.mkdir(parents=True, exist_ok=True)
        with RESULTS_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        return f"Saved vote to {RESULTS_LOG} (Blind A={mapping['A']}, B={mapping['B']})."

    with gr.Blocks(title="Blind A/B Video-BGM Evaluation") as demo:
        gr.Markdown("## Blind A/B Subjective Evaluation (v5.0 Full vs. Mood-Only Baseline)")
        state_map = gr.State({})
        inp_video = gr.Video(label="Upload Test Video")
        btn_gen = gr.Button("Generate Blind A/B Pair", variant="primary")

        with gr.Row():
            out_a = gr.Video(label="Candidate A")
            out_b = gr.Video(label="Candidate B")

        with gr.Row():
            emo_a = gr.Slider(1, 5, value=3, step=1, label="A: Emotional Fit (1–5)")
            sync_a = gr.Slider(1, 5, value=3, step=1, label="A: Rhythmic Sync & Mix (1–5)")
            emo_b = gr.Slider(1, 5, value=3, step=1, label="B: Emotional Fit (1–5)")
            sync_b = gr.Slider(1, 5, value=3, step=1, label="B: Rhythmic Sync & Mix (1–5)")

        winner = gr.Radio(["A", "B", "Tie"], value="A", label="Overall Preference")
        btn_vote = gr.Button("Submit Rating")
        status = gr.Textbox(label="Status", interactive=False)

        btn_gen.click(_generate_blind_pair, inputs=[inp_video], outputs=[out_a, out_b, state_map, status])
        btn_vote.click(
            _submit_vote,
            inputs=[state_map, winner, emo_a, emo_b, sync_a, sync_b],
            outputs=[status],
        )

    return demo


if __name__ == "__main__":
    build_gradio_app().launch()