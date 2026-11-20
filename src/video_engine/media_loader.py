import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from src.common.hashing import compute_sha256


@dataclass
class VideoMetadata:
    filepath: str
    sha256: str
    duration_sec: float
    fps: float
    width: int
    height: int
    total_frames: int
    has_audio: bool


def _parse_fps(rate_str: str | None) -> float:
    if not rate_str or rate_str == "0/0":
        return 30.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        den_f = float(den)
        return float(num) / den_f if den_f > 0 else 30.0
    return float(rate_str)


def probe_video(video_path: Path | str) -> VideoMetadata:
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    out = subprocess.check_output(cmd, text=True)
    info = json.loads(out)

    streams = info.get("streams", [])
    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video_stream is None:
        raise ValueError(f"No video stream found in {path}")

    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    fps = _parse_fps(video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate"))
    width = int(video_stream.get("width", 0))
    height = int(video_stream.get("height", 0))

    dur_raw = video_stream.get("duration") or info.get("format", {}).get("duration") or 0.0
    duration_sec = float(dur_raw)

    nb_frames_raw = video_stream.get("nb_frames")
    if nb_frames_raw and str(nb_frames_raw).isdigit():
        total_frames = int(nb_frames_raw)
    else:
        total_frames = max(1, int(round(duration_sec * fps)))

    if duration_sec <= 0.0 and total_frames > 0 and fps > 0:
        duration_sec = total_frames / fps

    return VideoMetadata(
        filepath=str(path.resolve()),
        sha256=compute_sha256(path),
        duration_sec=round(duration_sec, 4),
        fps=round(fps, 4),
        width=width,
        height=height,
        total_frames=total_frames,
        has_audio=has_audio,
    )


def _open_decord_reader(
    video_path: str, width: int = -1, height: int = -1
):
    import decord

    # Try NVDEC first; gracefully fall back to fast CPU context if wheel is CPU-only
    for ctx_fn in (lambda: decord.gpu(0), lambda: decord.cpu(0)):
        try:
            ctx = ctx_fn()
            return decord.VideoReader(video_path, ctx=ctx, width=width, height=height)
        except Exception:
            continue
    return None


def _read_exact(stream, n_bytes: int) -> bytes:
    buf = bytearray()
    while len(buf) < n_bytes:
        chunk = stream.read(n_bytes - len(buf))
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)


def stream_motion_frames(
    video_path: Path | str,
    meta: VideoMetadata,
    target_fps: float = 8.0,
    resize: tuple[int, int] = (256, 256),
    batch_size: int = 64,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """
    Single-pass FFmpeg streaming decoder capped at `target_fps` (6-8 FPS) and
    downscaled to `resize` (W, H) in RGB uint8. Eliminates H.264 GOP seek overhead.
    """
    path_str = str(Path(video_path))
    target_w, target_h = int(resize[0]), int(resize[1])
    eff_fps = min(float(target_fps), max(1.0, meta.fps))
    frame_bytes = target_w * target_h * 3
    chunk_bytes = frame_bytes * batch_size

    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-hwaccel",
        "auto",
        "-i",
        path_str,
        "-vf",
        f"fps={eff_fps},scale={target_w}:{target_h}:flags=fast_bilinear",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    frame_cursor = 0
    try:
        assert proc.stdout is not None
        while True:
            raw = _read_exact(proc.stdout, chunk_bytes)
            if not raw:
                break
            usable = (len(raw) // frame_bytes) * frame_bytes
            if usable == 0:
                break
            n_frames = usable // frame_bytes
            arr = np.frombuffer(raw[:usable], dtype=np.uint8).reshape(
                (n_frames, target_h, target_w, 3)
            )
            ts = (np.arange(frame_cursor, frame_cursor + n_frames, dtype=np.float64)) / eff_fps
            frame_cursor += n_frames
            yield ts, arr.copy()
    finally:
        if proc.stdout:
            proc.stdout.close()
        if proc.stderr:
            proc.stderr.close()
        proc.wait()


def sample_frames_at_timestamps(
    video_path: Path | str,
    meta: VideoMetadata,
    timestamps_sec: list[float],
    resize: tuple[int, int] | None = None,
) -> np.ndarray:
    """
    Random-access frame fetcher for Phase 3 GPU branches (InternVideo2-CLIP 8 frames
    and VideoMAE 16-frame peak-motion bursts) without loading the whole video into RAM.
    Returns RGB uint8 array of shape [N, H, W, 3].
    """
    path_str = str(Path(video_path))
    w, h = (int(resize[0]), int(resize[1])) if resize else (-1, -1)

    vr = _open_decord_reader(path_str, width=w, height=h)
    if vr is not None:
        n_frames = len(vr)
        indices = [
            int(np.clip(round(t * meta.fps), 0, n_frames - 1)) for t in timestamps_sec
        ]
        return vr.get_batch(indices).asnumpy()

    # Fallback via OpenCV seek
    cap = cv2.VideoCapture(path_str)
    frames: list[np.ndarray] = []
    try:
        for t in timestamps_sec:
            idx = int(np.clip(round(t * meta.fps), 0, max(0, meta.total_frames - 1)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, bgr = cap.read()
            if not ok:
                bgr = np.zeros((h if h > 0 else 224, w if w > 0 else 224, 3), dtype=np.uint8)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if resize and (rgb.shape[1], rgb.shape[0]) != (w, h):
                rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
            frames.append(rgb)
    finally:
        cap.release()
    return np.stack(frames, axis=0)