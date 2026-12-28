"""Build/update the Qdrant collection with one named vector per aspect.

score(q, c) = sum_a w_a * cos(q_a, c_a) is computed server-side at query
time by api/search.py; this module is only responsible for getting
aspect vectors (from trained heads if available, else raw pooled stem
embeddings as the ablation baseline) into Qdrant.
"""

from __future__ import annotations

import argparse
import atexit
import logging
import threading
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

if TYPE_CHECKING:
    import pandas as pd

from pipeline.config import ASPECTS, MODEL, PATHS, QDRANT

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def stable_point_id(track_id: str) -> int:
    """Deterministic across processes. Python's built-in hash() is salted per
    interpreter session (PYTHONHASHSEED), so using it for point IDs makes
    non-numeric track IDs unfindable in any later session and creates
    duplicates on re-upsert."""
    if str(track_id).isdigit():
        return int(track_id)
    import hashlib

    return int.from_bytes(hashlib.md5(str(track_id).encode()).digest()[:8], "big") >> 1


_CLIENT_LOCK = threading.Lock()
_CLIENT: QdrantClient | None = None
_CLIENT_KEY: tuple | None = None


def _client_key() -> tuple:
    if QDRANT.local_path:
        return ("local", QDRANT.local_path)
    if QDRANT.url:
        return ("url", QDRANT.url, QDRANT.api_key)
    return ("host", QDRANT.host, QDRANT.port)


def close_client() -> None:
    """Close and clear the cached Qdrant client singleton."""
    global _CLIENT, _CLIENT_KEY
    with _CLIENT_LOCK:
        if _CLIENT is not None:
            try:
                _CLIENT.close()
            except Exception:  # noqa: BLE001
                log.debug("Failed closing Qdrant client", exc_info=True)
            _CLIENT = None
            _CLIENT_KEY = None


atexit.register(close_client)


def get_client() -> QdrantClient:
    """Return a config-keyed QdrantClient singleton.

    Local (embedded) mode holds an exclusive file lock, and cloud/server modes
    reuse HTTP/gRPC connection pools. Rotates and closes the previous client
    when QDRANT config changes."""
    global _CLIENT, _CLIENT_KEY
    with _CLIENT_LOCK:
        key = _client_key()
        if _CLIENT is None or _CLIENT_KEY != key:
            if _CLIENT is not None:
                try:
                    _CLIENT.close()
                except Exception:  # noqa: BLE001
                    log.debug("Failed closing rotated Qdrant client", exc_info=True)
            if key[0] == "local":
                log.info("Using local Qdrant at %s (no server)", QDRANT.local_path)
                _CLIENT = QdrantClient(path=QDRANT.local_path)
            elif key[0] == "url":
                _CLIENT = QdrantClient(url=QDRANT.url, api_key=QDRANT.api_key)
            else:
                _CLIENT = QdrantClient(host=QDRANT.host, port=QDRANT.port)
            _CLIENT_KEY = key
        return _CLIENT


def ensure_collection(client: QdrantClient, dim: int = MODEL.head_output_dim) -> None:
    # The lyric vector comes from the sentence-transformer (768-d), not the
    # 128-d aspect heads -- declaring it at head dim would make every lyric
    # upsert fail with a dimension mismatch.
    vectors_config = {
        aspect: qmodels.VectorParams(
            size=MODEL.lyric_embed_dim if aspect == "lyric" else dim,
            distance=qmodels.Distance.COSINE,
        )
        for aspect in ASPECTS
    }
    existing = [c.name for c in client.get_collections().collections]
    if QDRANT.collection in existing:
        log.info("Collection %s already exists", QDRANT.collection)
        return
    client.create_collection(
        collection_name=QDRANT.collection,
        vectors_config=vectors_config,
        # Scalar quantization keeps a 30k-track x 5-aspect index inside the
        # 1GB Qdrant Cloud free tier, per the budget plan.
        quantization_config=qmodels.ScalarQuantization(
            scalar=qmodels.ScalarQuantizationConfig(
                type=qmodels.ScalarType.INT8, quantile=0.99, always_ram=True
            )
        ),
    )
    log.info("Created collection %s with aspects %s", QDRANT.collection, ASPECTS)


def load_aspect_table(embeddings_path: Path) -> pd.DataFrame:
    """Expects a parquet with columns: track_id, rhythm, melody, timbre, vocal, lyric
    (each an array of floats) -- i.e. already-projected aspect vectors, produced by
    training/aspect_heads.py's `project_all` + pipeline/lyrics.py for the lyric column."""
    import pandas as pd

    return pd.read_parquet(embeddings_path)


def upsert_tracks(client: QdrantClient, df: pd.DataFrame, batch_size: int = 256) -> None:
    import pandas as pd

    n = len(df)
    for start in range(0, n, batch_size):
        chunk = df.iloc[start : start + batch_size]
        points = []
        for i, row in chunk.iterrows():
            vectors = {}
            for aspect in ASPECTS:
                if aspect not in row:
                    continue
                v = row[aspect]
                if v is None or (isinstance(v, float) and np.isnan(v)):
                    continue  # e.g. instrumental track with no lyric vector
                vectors[aspect] = np.asarray(v, dtype=np.float32).tolist()
            if not vectors:
                continue
            payload = {"track_id": str(row["track_id"])}
            # Optional passthrough columns (e.g. "path" -> playable CDN URL in
            # the web app; "language" from the lyrics manifest).
            # NB: upsert replaces the whole payload -- names stamped by
            # pipeline/track_names.py must be re-stamped after a re-upsert
            # unless these columns are present in the dataframe.
            for extra in ("path", "language", "title", "artist"):
                if extra in row and row[extra] is not None and not (isinstance(row[extra], float) and np.isnan(row[extra])):
                    payload[extra] = str(row[extra])
            if "is_upload" in row and row["is_upload"] is not None and not pd.isna(row["is_upload"]):
                payload["is_upload"] = bool(row["is_upload"])
            points.append(
                qmodels.PointStruct(
                    id=stable_point_id(row["track_id"]),
                    vector=vectors,
                    payload=payload,
                )
            )
        if points:
            client.upsert(collection_name=QDRANT.collection, points=points)
        log.info("Upserted %d/%d", min(start + batch_size, n), n)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--aspect-embeddings", type=Path, default=PATHS.embeddings_dir / "aspect_vectors.parquet"
    )
    parser.add_argument("--dim", type=int, default=MODEL.head_output_dim)
    args = parser.parse_args()

    client = get_client()
    ensure_collection(client, dim=args.dim)
    df = load_aspect_table(args.aspect_embeddings)
    upsert_tracks(client, df)
    log.info("Indexed %d tracks into Qdrant collection %s", len(df), QDRANT.collection)


if __name__ == "__main__":
    main()
