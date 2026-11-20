import os
import subprocess
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from eval.eval_retrieval import evaluate_catalog_retrieval
from src.ui.controller import EngineController
from src.video_engine.media_loader import probe_video


def test_controller_end_to_end_single_and_slider_export(tmp_path: Path):
    vid = tmp_path / "phase6_clip.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=24:duration=10",
            "-c:v", "libx264", "-preset", "ultrafast",
            str(vid),
        ],
        check=True,
    )

    ctrl = EngineController()
    try:
        analysis, recs = ctrl.analyze_video(vid, use_cache=False)
        assert len(recs["single_song_top_k"]) > 0

        reranked = ctrl.rerank_with_sliders(analysis, valence_offset=-0.8, arousal_offset=0.6)
        assert reranked["retrieval_latency_ms"] < 100.0

        top_tid = recs["single_song_top_k"][0]["track_id"]
        out_mp4 = tmp_path / "phase6_mastered.mp4"
        res = ctrl.export_mastered_video(
            vid, analysis, "single_song", top_tid, {}, out_mp4
        )
        out_meta = probe_video(out_mp4)
        assert out_meta.has_audio is True
        assert abs(out_meta.duration_sec - 10.0) < 0.1
        assert abs(res["measured_pre_duck_lufs"] - (-16.0)) <= 1.2
    finally:
        ctrl.close()


def test_pyside6_mainwindow_headless_init():
    from PySide6.QtWidgets import QApplication

    from src.ui.app import MainWindow

    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    assert win.windowTitle().startswith("Video BGM Engine")
    win.close()


def test_eval_retrieval_report(tmp_path: Path):
    rep = evaluate_catalog_retrieval(out_path=tmp_path / "ret_report.json")
    print(f"\n[Phase 6 Eval Retrieval] {rep}")
    assert rep["num_queries"] >= 1
    assert rep["recall_at_k"]["R@10"] > 0.0
    assert rep["ild_mmr_035_top5"] >= rep["ild_raw_cosine_top5"] - 0.02