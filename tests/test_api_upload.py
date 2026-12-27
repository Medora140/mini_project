import asyncio
from pathlib import Path
from tempfile import SpooledTemporaryFile

import pytest
from fastapi import HTTPException, UploadFile

from src.api import server


def test_upload_replacement_versions_video_and_clears_session(tmp_path: Path, monkeypatch):
    session_id = "replacement-test"
    upload_dir = tmp_path / "web_sessions" / session_id / "uploads"
    upload_dir.mkdir(parents=True)
    old_path = upload_dir / "source.mp4"
    old_path.write_bytes(b"old video")
    old_export = tmp_path / "old-export.mp4"
    old_export.write_bytes(b"old export")

    state = server.StudioSession(
        session_id=session_id,
        video_path=old_path,
        video_name="old.mp4",
        video_revision="old-revision",
        analysis={"video_id": "old"},
        recommendations={"single_song_top_k": [{"track_id": "old-track"}]},
        mode="multi_song",
        single_track_id="old-track",
        chapter_track_map={0: "old-track"},
        active_chapter=3,
        export_path=old_export,
        export_result={"output_video": str(old_export)},
    )
    monkeypatch.setattr(server, "SESSION_ROOT", tmp_path / "web_sessions")
    monkeypatch.setattr(server, "_sessions", {session_id: state})

    def upload(filename: str, contents: bytes):
        stream = SpooledTemporaryFile()
        stream.write(contents)
        stream.seek(0)
        request_file = UploadFile(file=stream, filename=filename)
        coroutine = server.upload_video(session_id, request_file)
        return asyncio.run(coroutine)

    # This test exercises session versioning with byte fixtures.
    monkeypatch.setattr(server, "probe_video", lambda path: None)
    first = upload("winter.mov", b"new mov bytes")
    first_path = state.video_path
    assert first_path is not None
    assert first_path.suffix == ".mov"
    assert first_path.read_bytes() == b"new mov bytes"
    assert first["video_name"] == "winter.mov"
    assert first["video_url"].endswith(f"?v={state.video_revision}")
    assert first["analysis"] is None
    assert first["recommendations"] is None
    assert first["single_track_id"] is None
    assert first["chapter_track_map"] == {}
    assert first["active_chapter"] == 0
    assert first["export_url"] is None
    assert first["download_url"] is None
    assert first["export_result"] is None
    assert first["mode"] == "single_song"
    assert first["job"]["status"] == "idle"
    assert not old_path.exists()
    with pytest.raises(HTTPException) as stale:
        server.source_video(session_id, v="old-revision")
    assert stale.value.status_code == 410

    source_response = server.source_video(session_id, v=state.video_revision)
    assert Path(source_response.path) == first_path
    assert source_response.headers["cache-control"].startswith("no-store")
    assert Path(source_response.path).read_bytes() == b"new mov bytes"

    second = upload("next.mp4", b"new mp4 bytes")
    assert second["video_url"] != first["video_url"]
    assert state.video_path is not None and state.video_path.suffix == ".mp4"
    assert state.video_path.read_bytes() == b"new mp4 bytes"
    assert not first_path.exists()
    assert list(upload_dir.glob("source*")) == [state.video_path]


def test_mastered_export_is_written_to_project_exports(tmp_path: Path, monkeypatch):
    session_id = "export-test"
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    export_root = tmp_path / "project" / "data" / "exports"
    state = server.StudioSession(
        session_id=session_id,
        video_path=source,
        video_name="music-cut.mov",
        analysis={"metadata": {"duration_sec": 5.0}, "speech": {}},
        recommendations={"single_song_top_k": [{"track_id": "track-1"}]},
        single_track_id="track-1",
    )
    monkeypatch.setattr(server, "EXPORT_ROOT", export_root)
    monkeypatch.setattr(server, "_sessions", {session_id: state})
    captured = {}

    class StubController:
        def export_mastered_video(self, **kwargs):
            output = Path(kwargs["output_video_path"])
            output.write_bytes(b"mastered")
            captured["output"] = output
            return {"output_video": str(output)}

    monkeypatch.setattr(server, "_get_controller", lambda: StubController())

    def run_immediately(target, kind, task):
        target.job = {"id": "job-1", "kind": kind, "status": "running", "progress": 0.0, "message": "Running"}
        task(target, "job-1")
        target.job["status"] = "complete"
        return dict(target.job)

    monkeypatch.setattr(server, "_launch_job", run_immediately)
    request = server.ExportRequest(filename="Mastered Cut", mix=server.MixSettings())
    server.export_video(session_id, request)

    assert captured["output"] == export_root / "Mastered-Cut.mp4"
    assert captured["output"].read_bytes() == b"mastered"
    assert state.export_path == captured["output"]
    snapshot = server._snapshot(state)
    assert snapshot["export_url"].endswith(f"?v={state.export_path.stat().st_mtime_ns}")
    assert snapshot["download_url"].endswith(f"?v={state.export_path.stat().st_mtime_ns}")
    assert server.preview_export(session_id).headers["cache-control"].startswith("no-store")
    assert server.download_export(session_id).headers["cache-control"].startswith("no-store")


    # A second render must leave the first file intact.
    state.export_path.write_bytes(b"previous render")
    server.export_video(session_id, request)
    assert state.export_path != export_root / "Mastered-Cut.mp4"
    assert (export_root / "Mastered-Cut.mp4").read_bytes() == b"previous render"
    server.select_track(session_id, server.TrackSelectionRequest(track_id="track-1"))
    assert state.export_path is None and state.export_result is None


def test_invalid_replacement_keeps_previous_upload(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "SESSION_ROOT", tmp_path)
    monkeypatch.setattr(server, "_sessions", {})
    sid = server.create_session()["session_id"]
    state = server._get_session(sid)
    old = tmp_path / sid / "uploads" / "source-old.mp4"
    old.write_bytes(b"previous")
    state.video_path = old
    state.analysis = {"video_id": "keep"}
    stream = SpooledTemporaryFile()
    stream.write(b"invalid")
    stream.seek(0)
    with pytest.raises(HTTPException) as error:
        asyncio.run(server.upload_video(sid, UploadFile(file=stream, filename="bad.mp4")))
    assert error.value.status_code == 422
    assert old.read_bytes() == b"previous" and state.video_path == old
    assert state.analysis == {"video_id": "keep"}
    assert not list(old.parent.glob("*.part"))


def test_clear_session_keeps_export(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "SESSION_ROOT", tmp_path)
    monkeypatch.setattr(server, "_sessions", {})
    sid = server.create_session()["session_id"]
    state = server._get_session(sid)
    source = tmp_path / sid / "uploads" / "source-test.mp4"
    source.write_bytes(b"upload")
    state.video_path = source
    output = tmp_path / "export.mp4"
    output.write_bytes(b"export")
    state.export_path = output
    server.discard_session(sid)
    assert not source.exists() and output.is_file() and sid not in server._sessions
