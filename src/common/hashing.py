import hashlib
import uuid
from pathlib import Path

TRACK_UUID_NAMESPACE = uuid.UUID("7f3b9a84-2b4d-4f6a-9c52-8e1c9d0b1a42")


def compute_sha256(filepath: Path | str, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with Path(filepath).open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def track_id_from_sha256(sha256_hex: str) -> str:
    """Deterministic UUID5 so SQLite and Qdrant share identical idempotent IDs."""
    return str(uuid.uuid5(TRACK_UUID_NAMESPACE, sha256_hex))