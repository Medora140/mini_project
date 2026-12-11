# Exposes the full workflow cleanly without blocking the UI thread

import sys
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QThread, QUrl, Signal
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QSlider,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.ui.controller import EngineController

try:
    from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer

    HAS_MULTIMEDIA = True
except Exception:
    HAS_MULTIMEDIA = False


DARK_STYLESHEET = """
QMainWindow, QWidget { background-color: #14171f; color: #e6eaf2; font-family: 'Segoe UI'; font-size: 13px; }
QGroupBox { border: 1px solid #2a3142; border-radius: 8px; margin-top: 10px; padding: 10px; font-weight: 600; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 6px; color: #8ab4f8; }
QPushButton { background-color: #263147; border: 1px solid #38496b; border-radius: 6px; padding: 7px 14px; font-weight: 600; }
QPushButton:hover { background-color: #324261; }
QPushButton:disabled { background-color: #1c212e; color: #667085; }
QPushButton#primaryBtn { background-color: #2b6cb0; border-color: #3b82f6; color: #ffffff; }
QPushButton#primaryBtn:hover { background-color: #3182ce; }
QTableWidget, QListWidget { background-color: #1b202c; border: 1px solid #2a3142; border-radius: 6px; gridline-color: #252c3b; }
QHeaderView::section { background-color: #202736; color: #a9b4c9; padding: 6px; border: none; font-weight: 600; }
QLineEdit { background-color: #1b202c; border: 1px solid #2a3142; border-radius: 6px; padding: 6px; }
QProgressBar { background-color: #1b202c; border: 1px solid #2a3142; border-radius: 6px; text-align: center; height: 18px; }
QProgressBar::chunk { background-color: #3b82f6; border-radius: 5px; }
"""


class _AnalyzeWorker(QThread):
    finished_ok = Signal(dict, dict)
    failed = Signal(str)

    def __init__(self, controller: EngineController, video_path: str, v_off: float, a_off: float):
        super().__init__()
        self.controller = controller
        self.video_path = video_path
        self.v_off = v_off
        self.a_off = a_off

    def run(self) -> None:
        try:
            analysis, recs = self.controller.analyze_video(
                self.video_path, valence_offset=self.v_off, arousal_offset=self.a_off, top_k=10
            )
            self.finished_ok.emit(analysis, recs)
        except Exception as exc:
            self.failed.emit(str(exc))


class _ExportWorker(QThread):
    finished_ok = Signal(dict)
    failed = Signal(str)

    def __init__(
        self,
        controller: EngineController,
        video_path: str,
        analysis: dict[str, Any],
        mode: str,
        single_tid: str | None,
        chapter_map: dict[int, str],
        out_path: str,
        keep_original_audio: bool,
    ):
        super().__init__()
        self.controller = controller
        self.video_path = video_path
        self.analysis = analysis
        self.mode = mode
        self.single_tid = single_tid
        self.chapter_map = chapter_map
        self.out_path = out_path
        self.keep_original_audio = keep_original_audio

    def run(self) -> None:
        try:
            res = self.controller.export_mastered_video(
                self.video_path,
                self.analysis,
                self.mode,
                self.single_tid,
                self.chapter_map,
                self.out_path,
                replace_original_audio=not self.keep_original_audio,
            )
            self.finished_ok.emit(res)
        except Exception as exc:
            self.failed.emit(str(exc))


class _MusicGenWorker(QThread):
    progress = Signal(str, int)
    finished_ok = Signal(dict)
    failed = Signal(str)

    def __init__(
        self,
        controller: EngineController,
        analysis: dict[str, Any],
        recs: dict[str, Any],
        extra_prompt: str,
    ):
        super().__init__()
        self.controller = controller
        self.analysis = analysis
        self.recs = recs
        self.extra_prompt = extra_prompt

    def run(self) -> None:
        try:
            dur = min(20.0, max(8.0, float(self.analysis["metadata"]["duration_sec"])))
            track = self.controller.generate_custom_track(
                self.analysis,
                self.recs,
                duration_sec=dur,
                user_extra_prompt=self.extra_prompt,
                progress_cb=lambda msg, p: self.progress.emit(msg, int(p * 100)),
            )
            self.finished_ok.emit(track)
        except Exception as exc:
            self.failed.emit(str(exc))


class MainWindow(QMainWindow):
    def __init__(self, controller: EngineController | None = None):
        super().__init__()
        self.setWindowTitle("Video BGM Engine — Local-First Studio")
        self.resize(1220, 760)
        self.controller = controller or EngineController()

        self.video_path: str | None = None
        self.analysis: dict[str, Any] | None = None
        self.recs: dict[str, Any] | None = None
        self.selected_single_track_id: str | None = None
        self.chapter_track_map: dict[int, str] = {}
        self.active_chapter_id: int = 0
        self._worker: QThread | None = None

        # Optional audio preview player
        self.player = None
        self.audio_out = None
        if HAS_MULTIMEDIA:
            try:
                self.player = QMediaPlayer(self)
                self.audio_out = QAudioOutput(self)
                self.player.setAudioOutput(self.audio_out)
                self.audio_out.setVolume(0.8)
            except Exception:
                self.player = None

        self._build_ui()

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        main_layout = QVBoxLayout(root)

        splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(splitter, 1)

        # --- LEFT CONTROL PANE ---
        left = QWidget()
        left_lay = QVBoxLayout(left)

        # 1. Video Input
        vid_box = QGroupBox("1. Input Video")
        vid_lay = QVBoxLayout(vid_box)
        self.lbl_video = QLabel("No video loaded")
        self.lbl_video.setWordWrap(True)
        btn_row = QHBoxLayout()
        self.btn_browse = QPushButton("Upload Video...")
        self.btn_browse.clicked.connect(self._on_browse_video)
        self.btn_analyze = QPushButton("Analyze Video")
        self.btn_analyze.setObjectName("primaryBtn")
        self.btn_analyze.setEnabled(False)
        self.btn_analyze.clicked.connect(self._on_analyze)
        btn_row.addWidget(self.btn_browse)
        btn_row.addWidget(self.btn_analyze)
        self.lbl_telemetry = QLabel("Duration: — | Speech: — | VRAM: —")
        self.lbl_telemetry.setStyleSheet("color: #9aa5b8; font-size: 12px;")
        vid_lay.addWidget(self.lbl_video)
        vid_lay.addLayout(btn_row)
        vid_lay.addWidget(self.lbl_telemetry)
        left_lay.addWidget(vid_box)

        # 2. Playback Mode Toggle
        mode_box = QGroupBox("2. Soundtrack Mode")
        mode_lay = QVBoxLayout(mode_box)
        self.rb_single = QRadioButton("Single Song (Entire Video — TIVM Energy Arc)")
        self.rb_multi = QRadioButton("Multi-Song Chapter Timeline (Independent Top-K)")
        self.rb_single.setChecked(True)
        self.mode_group = QButtonGroup(self)
        self.mode_group.addButton(self.rb_single)
        self.mode_group.addButton(self.rb_multi)
        self.rb_single.toggled.connect(self._refresh_tables)
        mode_lay.addWidget(self.rb_single)
        mode_lay.addWidget(self.rb_multi)
        left_lay.addWidget(mode_box)

        # 3. OtoPittan Live Valence / Arousal Sliders
        va_box = QGroupBox("3. Live Mood Steering (Valence / Arousal)")
        va_lay = QVBoxLayout(va_box)
        self.lbl_val = QLabel("Valence Shift: 0.00  (Dark ← → Uplifting)")
        self.sl_val = QSlider(Qt.Horizontal)
        self.sl_val.setRange(-100, 100)
        self.sl_val.setValue(0)
        self.sl_val.valueChanged.connect(self._on_slider_changed)

        self.lbl_aro = QLabel("Arousal Shift: 0.00  (Calm ← → Intense)")
        self.sl_aro = QSlider(Qt.Horizontal)
        self.sl_aro.setRange(-100, 100)
        self.sl_aro.setValue(0)
        self.sl_aro.valueChanged.connect(self._on_slider_changed)

        btn_reset_va = QPushButton("Reset Sliders")
        btn_reset_va.clicked.connect(self._reset_sliders)
        va_lay.addWidget(self.lbl_val)
        va_lay.addWidget(self.sl_val)
        va_lay.addWidget(self.lbl_aro)
        va_lay.addWidget(self.sl_aro)
        va_lay.addWidget(btn_reset_va)
        left_lay.addWidget(va_box)

        # 4. Tier-2 Lazy MusicGen Fallback
        gen_box = QGroupBox("4. Custom AI Track (Lazy MusicGen-Small)")
        gen_lay = QVBoxLayout(gen_box)
        self.txt_custom_prompt = QLineEdit()
        self.txt_custom_prompt.setPlaceholderText("Optional vibe hint (e.g. warm acoustic piano)...")
        self.btn_generate = QPushButton("Generate Custom Track")
        self.btn_generate.setEnabled(False)
        self.btn_generate.clicked.connect(self._on_generate_custom)
        gen_lay.addWidget(self.txt_custom_prompt)
        gen_lay.addWidget(self.btn_generate)
        left_lay.addWidget(gen_box)

        # 5. Export Mastered Video
        exp_box = QGroupBox("5. Beat-Locked FFmpeg Export")
        exp_lay = QVBoxLayout(exp_box)
        self.chk_keep_original = QCheckBox("Keep original audio")
        self.chk_keep_original.setToolTip("Lower the soundtrack under speech and prominent foreground sounds.")
        exp_lay.addWidget(self.chk_keep_original)
        self.btn_export = QPushButton("Master & Export Video...")
        self.btn_export.setObjectName("primaryBtn")
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self._on_export)
        exp_lay.addWidget(self.btn_export)
        left_lay.addWidget(exp_box)
        left_lay.addStretch(1)

        splitter.addWidget(left)

        # --- RIGHT RECOMMENDATIONS & CHAPTER PANE ---
        right = QWidget()
        right_lay = QVBoxLayout(right)

        self.chapter_box = QGroupBox("Detected Chapters (Click a Chapter to Swap Its Song)")
        ch_lay = QVBoxLayout(self.chapter_box)
        self.list_chapters = QListWidget()
        self.list_chapters.setMaximumHeight(150)
        self.list_chapters.currentRowChanged.connect(self._on_chapter_selected)
        ch_lay.addWidget(self.list_chapters)
        right_lay.addWidget(self.chapter_box)

        rec_box = QGroupBox("Top-K Recommended Tracks")
        rec_lay = QVBoxLayout(rec_box)
        self.tbl_tracks = QTableWidget(0, 7)
        self.tbl_tracks.setHorizontalHeaderLabels(
            ["Rank", "Title", "Score", "BPM", "Key", "Vocal", "Top Tags"]
        )
        self.tbl_tracks.setSelectionBehavior(QTableWidget.SelectRows)
        self.tbl_tracks.setSelectionMode(QTableWidget.SingleSelection)
        self.tbl_tracks.setEditTriggers(QTableWidget.NoEditTriggers)
        self.tbl_tracks.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.tbl_tracks.horizontalHeader().setSectionResizeMode(6, QHeaderView.Stretch)
        self.tbl_tracks.itemSelectionChanged.connect(self._on_track_row_selected)
        rec_lay.addWidget(self.tbl_tracks)

        prev_row = QHBoxLayout()
        self.btn_preview = QPushButton("▶ Preview Selected Track")
        self.btn_preview.setEnabled(False)
        self.btn_preview.clicked.connect(self._on_preview_track)
        self.btn_stop = QPushButton("■ Stop Preview")
        self.btn_stop.clicked.connect(self._on_stop_preview)
        prev_row.addWidget(self.btn_preview)
        prev_row.addWidget(self.btn_stop)
        prev_row.addStretch(1)
        rec_lay.addLayout(prev_row)
        right_lay.addWidget(rec_box, 1)

        splitter.addWidget(right)
        splitter.setSizes([380, 840])

        # Status + Progress bar
        status_row = QHBoxLayout()
        self.lbl_status = QLabel("Ready. Upload a video to start.")
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setFixedWidth(260)
        status_row.addWidget(self.lbl_status, 1)
        status_row.addWidget(self.progress)
        main_layout.addLayout(status_row)

    def _current_mode(self) -> str:
        return "single_song" if self.rb_single.isChecked() else "multi_song"

    def _set_busy(self, busy: bool, message: str = "") -> None:
        self.btn_browse.setEnabled(not busy)
        self.btn_analyze.setEnabled((not busy) and bool(self.video_path))
        self.btn_export.setEnabled((not busy) and (self.analysis is not None))
        self.btn_generate.setEnabled((not busy) and (self.analysis is not None))
        if message:
            self.lbl_status.setText(message)
        if busy:
            self.progress.setRange(0, 0)
        else:
            self.progress.setRange(0, 100)
            self.progress.setValue(100 if self.analysis else 0)

    def _on_browse_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Input Video", "", "Videos (*.mp4 *.mov *.mkv *.avi)"
        )
        if path:
            self.video_path = path
            self.lbl_video.setText(Path(path).name)
            self.btn_analyze.setEnabled(True)
            self.lbl_status.setText(f"Loaded {Path(path).name}. Click 'Analyze Video'.")

    def _on_analyze(self) -> None:
        if not self.video_path:
            return
        self._on_stop_preview()
        self._set_busy(True, "Running Pipeline B (Decode + VAD + Vision GPU + Qdrant)...")
        worker = _AnalyzeWorker(
            self.controller,
            self.video_path,
            self.sl_val.value() / 100.0,
            self.sl_aro.value() / 100.0,
        )
        worker.finished_ok.connect(self._on_analysis_done)
        worker.failed.connect(self._on_worker_error)
        self._worker = worker
        worker.start()

    def _on_analysis_done(self, analysis: dict[str, Any], recs: dict[str, Any]) -> None:
        self.analysis = analysis
        self.recs = recs

        # Auto-select top-1 defaults for both modes
        if recs["single_song_top_k"]:
            self.selected_single_track_id = recs["single_song_top_k"][0]["track_id"]
        self.chapter_track_map = {
            int(ch["chapter_id"]): ch["top_k_tracks"][0]["track_id"]
            for ch in recs["chapters"]
            if ch["top_k_tracks"]
        }

        if recs["recommended_mode"] == "multi_song" and len(recs["chapters"]) > 1:
            self.rb_multi.setChecked(True)
        else:
            self.rb_single.setChecked(True)

        tel = analysis.get("telemetry", {})
        t_sec = tel.get("timings_sec", {}).get("total", 0.0)
        vram = tel.get("vram_allocated_gb", 0.0)
        dur = analysis["metadata"]["duration_sec"]
        sp_pct = int(round(recs["speech_ratio"] * 100))
        self.lbl_telemetry.setText(
            f"Duration: {dur:.1f}s | Speech: {sp_pct}% | Chapters: {len(recs['chapters'])} | "
            f"Analyze: {t_sec:.2f}s | Search: {recs['retrieval_latency_ms']:.1f}ms | VRAM: {vram:.2f}GB"
        )
        self._set_busy(False, "Analysis complete. Preview tracks, adjust sliders, or export.")
        self._refresh_tables()

    def _on_slider_changed(self) -> None:
        v_off = self.sl_val.value() / 100.0
        a_off = self.sl_aro.value() / 100.0
        self.lbl_val.setText(f"Valence Shift: {v_off:+.2f}  (Dark ← → Uplifting)")
        self.lbl_aro.setText(f"Arousal Shift: {a_off:+.2f}  (Calm ← → Intense)")

        if self.analysis is None:
            return
        self.recs = self.controller.rerank_with_sliders(self.analysis, v_off, a_off, top_k=10)
        if self.recs["single_song_top_k"]:
            self.selected_single_track_id = self.recs["single_song_top_k"][0]["track_id"]
        for ch in self.recs["chapters"]:
            if ch["top_k_tracks"]:
                self.chapter_track_map[int(ch["chapter_id"])] = ch["top_k_tracks"][0]["track_id"]
        self.lbl_status.setText(
            f"Re-ranked live in {self.recs['retrieval_latency_ms']:.1f} ms (SHA-256 cached)."
        )
        self._refresh_tables()

    def _reset_sliders(self) -> None:
        self.sl_val.setValue(0)
        self.sl_aro.setValue(0)

    def _refresh_tables(self) -> None:
        if self.recs is None:
            return
        mode = self._current_mode()
        is_multi = mode == "multi_song"
        self.chapter_box.setVisible(is_multi)

        if is_multi:
            self.list_chapters.blockSignals(True)
            self.list_chapters.clear()
            for ch in self.recs["chapters"]:
                cid = int(ch["chapter_id"])
                chosen_id = self.chapter_track_map.get(cid, "")
                chosen_title = next(
                    (t["title"] for t in ch["top_k_tracks"] if t["track_id"] == chosen_id), "—"
                )
                occ = f" | Lock:{ch['occasion_lock']}" if ch.get("occasion_lock") else ""
                susp = " | SUSPENSE" if ch.get("has_suspense_hold") else ""
                label = (
                    f"Ch {cid}: {ch['start_sec']:.1f}s–{ch['end_sec']:.1f}s | "
                    f"{ch['detected_mood']} ({ch['target_bpm']:.0f} BPM){occ}{susp}  →  [{chosen_title[:28]}]"
                )
                self.list_chapters.addItem(QListWidgetItem(label))
            row_idx = min(self.active_chapter_id, max(0, self.list_chapters.count() - 1))
            self.list_chapters.setCurrentRow(row_idx)
            self.list_chapters.blockSignals(False)
            tracks = self.recs["chapters"][row_idx]["top_k_tracks"] if self.recs["chapters"] else []
            active_tid = self.chapter_track_map.get(row_idx)
        else:
            tracks = self.recs["single_song_top_k"]
            active_tid = self.selected_single_track_id

        self._populate_track_table(tracks, active_tid)

    def _populate_track_table(self, tracks: list[dict[str, Any]], active_tid: str | None) -> None:
        self.tbl_tracks.blockSignals(True)
        self.tbl_tracks.setRowCount(len(tracks))
        selected_row = 0

        for r, tr in enumerate(tracks):
            items = [
                str(tr.get("rank", r + 1)),
                str(tr["title"]),
                f"{float(tr['score']):.3f}",
                f"{float(tr['bpm']):.1f}",
                str(tr.get("key", "—")),
                f"{float(tr.get('vocal_ratio', 0.0)):.2f}",
                ", ".join(tr.get("top_tags", [])[:4]),
            ]
            for c, txt in enumerate(items):
                item = QTableWidgetItem(txt)
                if c == 0:
                    item.setData(Qt.UserRole, tr["track_id"])
                self.tbl_tracks.setItem(r, c, item)
            if tr["track_id"] == active_tid:
                selected_row = r

        if tracks:
            self.tbl_tracks.selectRow(selected_row)
            self.btn_preview.setEnabled(HAS_MULTIMEDIA and self.player is not None)
        self.tbl_tracks.blockSignals(False)

    def _on_chapter_selected(self, row: int) -> None:
        if row < 0 or self.recs is None:
            return
        self.active_chapter_id = row
        tracks = self.recs["chapters"][row]["top_k_tracks"]
        self._populate_track_table(tracks, self.chapter_track_map.get(row))

    def _on_track_row_selected(self) -> None:
        row = self.tbl_tracks.currentRow()
        if row < 0:
            return
        id_item = self.tbl_tracks.item(row, 0)
        if id_item is None:
            return
        tid = str(id_item.data(Qt.UserRole))
        if self._current_mode() == "single_song":
            self.selected_single_track_id = tid
        else:
            self.chapter_track_map[self.active_chapter_id] = tid
            # Refresh chapter label without losing table focus
            self._refresh_tables()

    def _on_preview_track(self) -> None:
        if self.player is None:
            return
        row = self.tbl_tracks.currentRow()
        if row < 0:
            return
        tid = str(self.tbl_tracks.item(row, 0).data(Qt.UserRole))
        fp = self.controller.get_track_filepath(tid)
        if fp and Path(fp).exists():
            self.player.setSource(QUrl.fromLocalFile(fp))
            self.player.play()
            self.lbl_status.setText(f"Previewing: {self.tbl_tracks.item(row, 1).text()}")

    def _on_stop_preview(self) -> None:
        if self.player is not None:
            self.player.stop()

    def _on_generate_custom(self) -> None:
        if self.analysis is None or self.recs is None:
            return
        self._on_stop_preview()
        self._set_busy(True, "Generating custom track with MusicGen-Small (FP16)...")
        self.progress.setRange(0, 100)
        self.progress.setValue(5)
        worker = _MusicGenWorker(
            self.controller, self.analysis, self.recs, self.txt_custom_prompt.text()
        )
        worker.progress.connect(lambda msg, pct: (self.lbl_status.setText(msg), self.progress.setValue(pct)))
        worker.finished_ok.connect(self._on_custom_generated)
        worker.failed.connect(self._on_worker_error)
        self._worker = worker
        worker.start()

    def _on_custom_generated(self, custom_track: dict[str, Any]) -> None:
        assert self.recs is not None
        self.recs["single_song_top_k"].insert(0, custom_track)
        self.selected_single_track_id = custom_track["track_id"]
        self.rb_single.setChecked(True)
        self._set_busy(False, f"Custom AI track ready: {custom_track['title']}")
        self._refresh_tables()

    def _on_export(self) -> None:
        if not self.video_path or self.analysis is None:
            return
        default_out = str(Path(self.video_path).with_name(f"{Path(self.video_path).stem}_bgm.mp4"))
        out_path, _ = QFileDialog.getSaveFileName(
            self, "Save Mastered Video", default_out, "MP4 Video (*.mp4)"
        )
        if not out_path:
            return
        self._on_stop_preview()
        self._set_busy(True, "Mastering audio (LUFS + Downbeats + Ducking + FFmpeg Mux)...")
        worker = _ExportWorker(
            self.controller,
            self.video_path,
            self.analysis,
            self._current_mode(),
            self.selected_single_track_id,
            dict(self.chapter_track_map),
            out_path,
            self.chk_keep_original.isChecked(),
        )
        worker.finished_ok.connect(self._on_export_done)
        worker.failed.connect(self._on_worker_error)
        self._worker = worker
        worker.start()

    def _on_export_done(self, res: dict[str, Any]) -> None:
        measured = res["program_lufs"]
        loudness = f"{measured:g} LUFS" if measured is not None else "Loudness unavailable"
        if res["program_peak_limited"]:
            loudness += " (true-peak limited)"
        self._set_busy(
            False,
            f"Exported to {Path(res['output_video']).name} "
            f"({loudness} | {res['mastering_latency_ms']:.0f} ms)",
        )
        QMessageBox.information(
            self,
            "Export Complete",
            f"Mastered video saved:\n{res['output_video']}\n\n"
            f"Program loudness: {loudness}\n"
            f"Mastering Time: {res['mastering_latency_ms']:.0f} ms",
        )

    def _on_worker_error(self, err: str) -> None:
        self._set_busy(False, f"Error: {err}")
        QMessageBox.critical(self, "Error", err)

    def closeEvent(self, event) -> None:
        if self._worker is not None and self._worker.isRunning():
            self.lbl_status.setText("Wait for the active operation to finish before closing.")
            event.ignore()
            return
        self._on_stop_preview()
        self.controller.close()
        super().closeEvent(event)


def launch_desktop_app() -> None:
    app = QApplication(sys.argv)
    app.setStyleSheet(DARK_STYLESHEET)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    launch_desktop_app()