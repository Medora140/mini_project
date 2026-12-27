# Embedded Local Qdrant + Reconciler

from pathlib import Path
from typing import Any, Iterator

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointIdsList, PointStruct, VectorParams

from src.common.db import TrackDB


class LocalVectorStore:
    def __init__(
        self,
        qdrant_dir: Path | str,
        collection_name: str = "bgm_tracks_v1",
        vector_size: int = 512,
    ):
        self.qdrant_dir = Path(qdrant_dir)
        self.qdrant_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.vector_size = vector_size
        try:
            self.client = QdrantClient(path=str(self.qdrant_dir))
        except RuntimeError as exc:
            if "already accessed" in str(exc):
                raise RuntimeError("Catalog busy. Finish the active import or close older engine processes and retry.") from exc
            raise
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        existing = {c.name for c in self.client.get_collections().collections}
        if self.collection_name not in existing:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.vector_size,
                    distance=Distance.COSINE,
                ),
            )
        else:
            params = self.client.get_collection(self.collection_name).config.params.vectors
            if not isinstance(params, VectorParams) or params.size != self.vector_size or params.distance != Distance.COSINE:
                self.close()
                raise ValueError("Qdrant collection width or metric is incompatible. Rebuild the catalog.")

    def detach_snapshot(self, rows: dict[str, dict[str, Any]]) -> None:
        """Release the on-disk lock after loading an immutable reader snapshot."""
        memory = QdrantClient(":memory:")
        memory.create_collection(self.collection_name, vectors_config=VectorParams(
            size=self.vector_size, distance=Distance.COSINE))
        offset = None
        try:
            while True:
                points, offset = self.client.scroll(
                    self.collection_name, limit=256, offset=offset, with_vectors=True, with_payload=True)
                batch = []
                for point in points:
                    row = rows.get(str(point.id))
                    if row is None:
                        continue
                    payload = {**point.payload, "duration_sec": row["duration_sec"]}
                    batch.append(PointStruct(id=point.id, vector=point.vector, payload=payload))
                if batch:
                    memory.upsert(self.collection_name, points=batch)
                if offset is None:
                    break
        except Exception:
            memory.close()
            raise
        self.client.close()
        self.client = memory

    def close(self) -> None:
        self.client.close()

    def __enter__(self) -> "LocalVectorStore":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def upsert_track(
        self, track_id: str, vector: list[float], payload: dict[str, Any]
    ) -> None:
        self.client.upsert(
            collection_name=self.collection_name,
            points=[PointStruct(id=track_id, vector=vector, payload=payload)],
        )

    def iter_points(self, *, with_vectors: bool = False) -> Iterator[Any]:
        offset = None
        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=256,
                offset=offset,
                with_payload=False,
                with_vectors=with_vectors,
            )
            yield from points
            if offset is None:
                return

    def list_all_ids(self) -> set[str]:
        return {str(point.id) for point in self.iter_points()}

    def delete_ids(self, ids: list[str]) -> None:
        if not ids:
            return
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=PointIdsList(points=ids),
        )

    def reconcile_with_db(self, db: TrackDB) -> dict[str, list[str]]:
        """
        Ensures SQLite and Qdrant stay strictly synchronized after crashes:
        1. Deletes orphan vectors in Qdrant that are NOT 'INDEXED' in SQLite.
        2. Marks SQLite 'INDEXED' rows missing from Qdrant back to 'PENDING'.
        """
        qdrant_ids = self.list_all_ids()
        indexed_rows = db.list_all_indexed()
        sqlite_indexed_ids = {r["track_id"] for r in indexed_rows}

        orphan_qdrant = sorted(qdrant_ids - sqlite_indexed_ids)
        missing_in_qdrant = sorted(sqlite_indexed_ids - qdrant_ids)

        if orphan_qdrant:
            self.delete_ids(orphan_qdrant)

        for tid in missing_in_qdrant:
            row = db.get_by_id(tid)
            if row:
                db.mark_pending(tid, row["sha256"], row["filepath"], row["title"])

        return {
            "deleted_qdrant_orphans": orphan_qdrant,
            "requeued_missing_in_qdrant": missing_in_qdrant,
        }