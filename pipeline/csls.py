"""Precompute per-track CSLS hubness terms r_T(x) and stamp them onto Qdrant.

For each aspect a and track c, r_T(c_a) is the mean cosine similarity of c_a
to its k nearest neighbors in the collection. At query time, api/search.py
computes CSLS(q_a, c_a) = 2 * cos(q_a, c_a) - r_T(q_a) - r_T(c_a) in O(1)
with zero extra RPCs by reading `csls_r_t` from the retrieved payload.

Usage:
    QDRANT_LOCAL_PATH=qdrant_storage python -m pipeline.csls --k 10
"""

from __future__ import annotations

import argparse
import logging

import numpy as np

from pipeline.config import ASPECTS, QDRANT

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def compute_hubness(
    vectors_by_aspect: dict[str, tuple[list, np.ndarray]],
    k: int = 10,
    chunk_size: int = 2048,
) -> dict[object, dict[str, float]]:
    """Return {point_id: {aspect: mean_top_k_cosine}} for every point."""
    hubness: dict[object, dict[str, float]] = {}

    for aspect, (point_ids, mat) in vectors_by_aspect.items():
        n = len(point_ids)
        if n <= 1:
            for pid in point_ids:
                hubness.setdefault(pid, {})[aspect] = 0.0
            continue

        eff_k = min(k, n - 1)
        x = np.asarray(mat, dtype=np.float32)
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        norms = np.where(norms > 0, norms, 1.0)
        x = x / norms

        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            sims = x[start:end] @ x.T
            # Mask self-similarity on the diagonal
            rows = np.arange(end - start)
            sims[rows, start + rows] = -np.inf
            top_k = np.partition(sims, -eff_k, axis=1)[:, -eff_k:]
            means = top_k.mean(axis=1)
            for offset, pid in enumerate(point_ids[start:end]):
                hubness.setdefault(pid, {})[aspect] = round(float(means[offset]), 6)

    return hubness


def stamp_csls_hubness(client, k: int = 10, batch_size: int = 512) -> int:
    """Scroll all points with vectors, compute r_T per aspect, and stamp payloads."""
    ids_per_aspect: dict[str, list] = {a: [] for a in ASPECTS}
    vecs_per_aspect: dict[str, list[list[float]]] = {a: [] for a in ASPECTS}

    offset = None
    total_points = 0
    while True:
        points, offset = client.scroll(
            collection_name=QDRANT.collection,
            limit=batch_size,
            offset=offset,
            with_payload=False,
            with_vectors=True,
        )
        for p in points:
            total_points += 1
            if not isinstance(p.vector, dict):
                continue
            for a in ASPECTS:
                v = p.vector.get(a)
                if v is not None:
                    ids_per_aspect[a].append(p.id)
                    vecs_per_aspect[a].append(v)
        if offset is None:
            break

    vectors_by_aspect = {
        a: (ids_per_aspect[a], np.asarray(vecs_per_aspect[a], dtype=np.float32))
        for a in ASPECTS
        if ids_per_aspect[a]
    }
    log.info(
        "Computing CSLS hubness (k=%d) across %d points and %d aspects",
        k, total_points, len(vectors_by_aspect),
    )
    hubness = compute_hubness(vectors_by_aspect, k=k)

    for pid, r_t in hubness.items():
        client.set_payload(
            collection_name=QDRANT.collection,
            payload={"csls_r_t": r_t},
            points=[pid],
        )
    return len(hubness)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=10, help="Neighborhood size for r_T(x)")
    args = parser.parse_args()

    from pipeline.qdrant_index import close_client, get_client

    client = get_client()
    try:
        updated = stamp_csls_hubness(client, k=args.k)
        log.info("Stamped csls_r_t (k=%d) on %d points in '%s'", args.k, updated, QDRANT.collection)
    finally:
        close_client()


if __name__ == "__main__":
    main()
