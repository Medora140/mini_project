import shutil
import sqlite3
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from src.common.config import load_config


def test_config_loads():
    cfg = load_config()
    assert cfg["qdrant"]["vector_size"] == 512
    assert cfg["video_engine"]["farneback"]["winsize"] == 15
    assert Path(cfg["resolved_paths"]["qdrant_dir"]).exists()


def test_cuda_and_fp16_on_gpu():
    assert torch.cuda.is_available(), "CUDA is not available. Verify CUDA 12.8 PyTorch install."
    device_name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    total_vram_gb = props.total_memory / (1024**3)
    print(f"\n[GPU] {device_name} | VRAM: {total_vram_gb:.2f} GB | Capability: {props.major}.{props.minor}")

    a = torch.randn((512, 512), device="cuda", dtype=torch.float16)
    b = torch.randn((512, 512), device="cuda", dtype=torch.float16)
    c = a @ b
    torch.cuda.synchronize()
    assert c.dtype == torch.float16
    assert torch.isfinite(c).all()


def test_ffmpeg_and_required_filters():
    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    assert ffmpeg_bin is not None, "ffmpeg not found on PATH."
    assert ffprobe_bin is not None, "ffprobe not found on PATH."

    filters_out = subprocess.check_output(
        [ffmpeg_bin, "-hide_banner", "-filters"], text=True, stderr=subprocess.STDOUT
    )
    required_filters = ["ebur128", "atempo", "afade", "acrossfade", "lowpass", "amix"]
    for flt in required_filters:
        assert flt in filters_out, f"Missing required FFmpeg audio filter: {flt}"

    encoders_out = subprocess.check_output(
        [ffmpeg_bin, "-hide_banner", "-encoders"], text=True, stderr=subprocess.STDOUT
    )
    assert " aac " in encoders_out, "Missing AAC encoder in FFmpeg build."


def test_video_decoder_and_farneback():
    has_decord = False
    try:
        import decord  # noqa: F401
        has_decord = True
    except Exception:
        pass

    has_pyav = False
    try:
        import av  # noqa: F401
        has_pyav = True
    except Exception:
        pass

    print(f"\n[Decoders] decord={has_decord}, PyAV={has_pyav}")
    assert has_decord or has_pyav, "Neither decord nor PyAV is installed."

    # Verify OpenCV Farneback optical flow runs cleanly
    cfg = load_config()["video_engine"]["farneback"]
    f1 = np.zeros((256, 256), dtype=np.uint8)
    f2 = np.zeros((256, 256), dtype=np.uint8)
    cv2.rectangle(f1, (50, 50), (100, 100), 255, -1)
    cv2.rectangle(f2, (58, 50), (108, 100), 255, -1)
    flow = cv2.calcOpticalFlowFarneback(
        f1,
        f2,
        None,
        cfg["pyr_scale"],
        cfg["levels"],
        cfg["winsize"],
        cfg["iterations"],
        cfg["poly_n"],
        cfg["poly_sigma"],
        0,
    )
    assert flow.shape == (256, 256, 2)
    assert float(np.mean(np.linalg.norm(flow, axis=-1))) > 0.0


def test_sqlite_wal_mode(tmp_path: Path):
    db_file = tmp_path / "smoke_tracks.db"
    conn = sqlite3.connect(db_file)
    mode = conn.execute("PRAGMA journal_mode=WAL;").fetchone()[0]
    conn.execute("CREATE TABLE smoke (id TEXT PRIMARY KEY, status TEXT);")
    conn.execute("INSERT INTO smoke VALUES ('trk_1', 'INDEXED');")
    conn.commit()
    row = conn.execute("SELECT status FROM smoke WHERE id='trk_1';").fetchone()
    conn.close()

    assert mode.lower() == "wal"
    assert row == ("INDEXED",)


def test_qdrant_embedded_local_roundtrip(tmp_path: Path):
    client = QdrantClient(path=str(tmp_path / "qdrant_smoke"))
    col = "smoke_512"
    client.create_collection(
        collection_name=col,
        vectors_config=VectorParams(size=512, distance=Distance.COSINE),
    )

    rng = np.random.default_rng(42)
    vec = rng.normal(size=512).astype(np.float32)
    vec /= np.linalg.norm(vec)

    client.upsert(
        collection_name=col,
        points=[
            PointStruct(
                id=1,
                vector=vec.tolist(),
                payload={"bpm": 120.0, "occasion": "birthday", "vocal_ratio": 0.05},
            )
        ],
    )
    res = client.query_points(collection_name=col, query=vec.tolist(), limit=1)
    client.close()

    assert len(res.points) == 1
    assert res.points[0].payload["occasion"] == "birthday"
    assert res.points[0].score > 0.99