"""Server-side weighted multi-vector fusion search.

score(q, c) = sum_a w_a * cos(q_a, c_a)

Qdrant's Query API supports fusion natively (prefetch per named vector +
a fusion stage), so this hits one round trip rather than 5 separate
per-aspect queries + client-side merge.
"""

from __future__ import annotations

import time

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from pipeline.config import ASPECTS, QDRANT
from pipeline.qdrant_index import get_client, stable_point_id


def fetch_seed_vectors(client: QdrantClient, seed_track_id: str) -> dict[str, list[float]]:
    points = client.retrieve(
        collection_name=QDRANT.collection,
        ids=[stable_point_id(seed_track_id)],
        with_vectors=True,
    )
    if not points:
        raise ValueError(f"Seed track {seed_track_id} not found in index")
    return points[0].vector  # {aspect: [floats]}


def _query_batch(
    client: QdrantClient,
    seed_vectors: dict[str, list[float]],
    aspects: list[str],
    limit: int,
    with_payload: bool,
) -> list[list]:
    if hasattr(client, "query_batch_points"):
        responses = client.query_batch_points(
            collection_name=QDRANT.collection,
            requests=[
                qmodels.QueryRequest(
                    query=seed_vectors[a],
                    using=a,
                    limit=limit,
                    with_payload=with_payload,
                )
                for a in aspects
            ],
        )
        return [resp.points for resp in responses]

    hit_lists = []
    for a in aspects:
        if hasattr(client, "query_points"):
            pts = client.query_points(
                collection_name=QDRANT.collection,
                query=seed_vectors[a],
                using=a,
                limit=limit,
                with_payload=with_payload,
            ).points
        else:
            pts = client.search(
                collection_name=QDRANT.collection,
                query_vector=qmodels.NamedVector(name=a, vector=seed_vectors[a]),
                limit=limit,
                with_payload=with_payload,
            )
        hit_lists.append(pts)
    return hit_lists


def weighted_fusion_search(
    client: QdrantClient,
    seed_vectors: dict[str, list[float]],
    weights: dict[str, float],
    top_k: int = 20,
    exclude_id: str | None = None,
) -> tuple[list[dict], float]:
    """Prefetch top candidates per aspect in one batched RPC, retrieve full
    named vectors for the deduplicated union, and compute exact weighted
    cosine fusion scores."""
    start = time.perf_counter()
    active_aspects = [a for a in ASPECTS if weights.get(a, 0.0) > 0 and a in seed_vectors]
    if not active_aspects:
        return [], (time.perf_counter() - start) * 1000

    prefetch_k = max(top_k * 5, 100)
    exclude_pid = stable_point_id(exclude_id) if exclude_id is not None else None

    if len(active_aspects) == 1:
        aspect = active_aspects[0]
        w = weights[aspect]
        hits = _query_batch(client, seed_vectors, [aspect], prefetch_k, with_payload=True)[0]
        fused = []
        for hit in hits:
            payload = hit.payload or {}
            track_id = payload.get("track_id", str(hit.id))
            if exclude_id is not None and (track_id == exclude_id or hit.id == exclude_pid):
                continue
            s = float(hit.score)
            fused.append({
                "track_id": track_id,
                "score": w * s,
                "per_aspect_score": {aspect: s},
                "path": payload.get("path"),
                "title": payload.get("title"),
                "artist": payload.get("artist"),
            })
        fused.sort(key=lambda r: -r["score"])
        latency_ms = (time.perf_counter() - start) * 1000
        return fused[:top_k], latency_ms

    hit_lists = _query_batch(client, seed_vectors, active_aspects, prefetch_k, with_payload=False)
    seen_ids: set = set()
    candidate_ids: list = []
    for hits in hit_lists:
        for hit in hits:
            pid = hit.id
            if exclude_pid is not None and pid == exclude_pid:
                continue
            if pid not in seen_ids:
                seen_ids.add(pid)
                candidate_ids.append(pid)

    if not candidate_ids:
        return [], (time.perf_counter() - start) * 1000

    retrieved = []
    for i in range(0, len(candidate_ids), 500):
        chunk = candidate_ids[i : i + 500]
        retrieved.extend(
            client.retrieve(
                collection_name=QDRANT.collection,
                ids=chunk,
                with_vectors=True,
                with_payload=True,
            )
        )

    seed_norm: dict[str, np.ndarray] = {}
    for a in active_aspects:
        sv = np.asarray(seed_vectors[a], dtype=np.float32)
        denom = float(np.linalg.norm(sv))
        seed_norm[a] = sv / denom if denom > 0 else sv

    fused = []
    for p in retrieved:
        payload = p.payload or {}
        track_id = payload.get("track_id", str(p.id))
        if exclude_id is not None and track_id == exclude_id:
            continue
        per_aspect: dict[str, float] = {}
        if isinstance(p.vector, dict):
            for a in active_aspects:
                cv_raw = p.vector.get(a)
                if cv_raw is None:
                    continue
                cv = np.asarray(cv_raw, dtype=np.float32)
                c_norm = float(np.linalg.norm(cv))
                per_aspect[a] = float(seed_norm[a] @ (cv / c_norm)) if c_norm > 0 else 0.0
        total = sum(weights[a] * s for a, s in per_aspect.items())
        fused.append({
            "track_id": track_id,
            "score": total,
            "per_aspect_score": per_aspect,
            "path": payload.get("path"),
            "title": payload.get("title"),
            "artist": payload.get("artist"),
        })

    fused.sort(key=lambda r: -r["score"])
    latency_ms = (time.perf_counter() - start) * 1000
    return fused[:top_k], latency_ms


def search_similar(
    seed_track_id: str, weights: dict[str, float], top_k: int = 20
) -> tuple[list[dict], float]:
    client = get_client()
    seed_vectors = fetch_seed_vectors(client, seed_track_id)
    return weighted_fusion_search(
        client, seed_vectors, weights, top_k=top_k, exclude_id=seed_track_id
    )
