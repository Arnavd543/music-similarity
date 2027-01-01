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


def _query_hubness(hits: list, exclude_pid: object, k: int) -> float:
    """Mean top-k cosine similarity of the query to non-seed neighbors (r_T(q))."""
    scores = [
        float(h.score)
        for h in hits
        if getattr(h, "score", None) is not None
        and (exclude_pid is None or h.id != exclude_pid)
    ]
    if not scores:
        return 0.0
    scores.sort(reverse=True)
    top = scores[: min(k, len(scores))]
    return sum(top) / len(top)


def _apply_csls(
    cos_sim: float,
    q_rt: float,
    payload: dict,
    aspect: str,
    use_csls: bool,
    fallback_rt: float | None = None,
) -> float:
    """Apply CSLS(q, c) = 2*cos(q, c) - r_T(q) - r_T(c) when hubness is stamped.

    When some candidates in a pool carry `csls_r_t` and others (e.g. fresh
    uploads) do not, pass `fallback_rt` (the pool mean r_T) so unstamped tracks
    stay on the CSLS scale instead of getting an artificial raw-cosine boost.
    """
    if not use_csls:
        return cos_sim
    r_t_map = payload.get("csls_r_t")
    if isinstance(r_t_map, dict) and aspect in r_t_map:
        return 2.0 * cos_sim - q_rt - float(r_t_map[aspect])
    if fallback_rt is not None:
        return 2.0 * cos_sim - q_rt - fallback_rt
    return cos_sim


def _pool_fallback_rt(payloads: list[dict], aspect: str, use_csls: bool) -> float | None:
    """Mean stamped r_T for `aspect` across the pool, or None if no candidate is stamped."""
    if not use_csls:
        return None
    vals = [
        float(p["csls_r_t"][aspect])
        for p in payloads
        if isinstance(p.get("csls_r_t"), dict) and aspect in p["csls_r_t"]
    ]
    return (sum(vals) / len(vals)) if vals else None


def weighted_fusion_search(
    client: QdrantClient,
    seed_vectors: dict[str, list[float]],
    weights: dict[str, float],
    top_k: int = 20,
    exclude_id: str | None = None,
    normalize: str = "zscore",
    use_csls: bool = True,
    csls_k: int = 10,
) -> tuple[list[dict], float]:
    """Prefetch top candidates per aspect in one batched RPC, retrieve full
    named vectors for the deduplicated union, apply optional CSLS hubness
    scaling and per-aspect z-score normalization, and compute weighted fusion."""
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
        q_rt = _query_hubness(hits, exclude_pid, csls_k)
        kept_hits = []
        for hit in hits:
            payload = hit.payload or {}
            track_id = payload.get("track_id", str(hit.id))
            if exclude_id is not None and (track_id == exclude_id or hit.id == exclude_pid):
                continue
            kept_hits.append((hit, payload, track_id))
        fallback_rt = _pool_fallback_rt([pl for _, pl, _ in kept_hits], aspect, use_csls)
        fused = []
        for hit, payload, track_id in kept_hits:
            s = float(hit.score)
            adj = _apply_csls(s, q_rt, payload, aspect, use_csls, fallback_rt=fallback_rt)
            fused.append({
                "track_id": track_id,
                "score": w * adj,
                "per_aspect_score": {aspect: s},
                "path": payload.get("path"),
                "title": payload.get("title"),
                "artist": payload.get("artist"),
            })
        fused.sort(key=lambda r: -r["score"])
        latency_ms = (time.perf_counter() - start) * 1000
        return fused[:top_k], latency_ms

    hit_lists = _query_batch(client, seed_vectors, active_aspects, prefetch_k, with_payload=False)
    q_rt_map = {
        a: _query_hubness(hits, exclude_pid, csls_k)
        for a, hits in zip(active_aspects, hit_lists)
    }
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

    kept_points = []
    for p in retrieved:
        payload = p.payload or {}
        track_id = payload.get("track_id", str(p.id))
        if exclude_id is not None and track_id == exclude_id:
            continue
        kept_points.append((p, payload, track_id))

    fallback_rt_map = {
        a: _pool_fallback_rt([pl for _, pl, _ in kept_points], a, use_csls)
        for a in active_aspects
    }

    candidates: list[tuple[dict, dict[str, float]]] = []
    for p, payload, track_id in kept_points:
        per_aspect: dict[str, float] = {}
        adjusted: dict[str, float] = {}
        if isinstance(p.vector, dict):
            for a in active_aspects:
                cv_raw = p.vector.get(a)
                if cv_raw is None:
                    continue
                cv = np.asarray(cv_raw, dtype=np.float32)
                c_norm = float(np.linalg.norm(cv))
                cos_sim = float(seed_norm[a] @ (cv / c_norm)) if c_norm > 0 else 0.0
                per_aspect[a] = cos_sim
                adjusted[a] = _apply_csls(
                    cos_sim, q_rt_map[a], payload, a, use_csls, fallback_rt=fallback_rt_map[a]
                )
        candidates.append((
            {
                "track_id": track_id,
                "per_aspect_score": per_aspect,
                "path": payload.get("path"),
                "title": payload.get("title"),
                "artist": payload.get("artist"),
            },
            adjusted,
        ))

    if normalize == "zscore" and len(candidates) > 2:
        min_z: dict[str, float] = {}
        for a in active_aspects:
            vals = np.array([adj[a] for _, adj in candidates if a in adj], dtype=np.float64)
            if vals.size > 1:
                mean, std = float(vals.mean()), float(vals.std())
                z_vals = (vals - mean) / std if std > 1e-8 else np.zeros_like(vals)
                min_z[a] = float(z_vals.min())
                for _, adj in candidates:
                    if a in adj:
                        adj[a] = (adj[a] - mean) / std if std > 1e-8 else 0.0
            else:
                min_z[a] = 0.0
                for _, adj in candidates:
                    if a in adj:
                        adj[a] = 0.0
        # Missing active aspects get the pool minimum z-score instead of 0.0 (mean)
        for _, adj in candidates:
            for a in active_aspects:
                if a not in adj:
                    adj[a] = min_z[a]

    fused = []
    for item, adj in candidates:
        item["score"] = sum(weights[a] * s for a, s in adj.items())
        fused.append(item)

    fused.sort(key=lambda r: -r["score"])
    latency_ms = (time.perf_counter() - start) * 1000
    return fused[:top_k], latency_ms


def search_similar(
    seed_track_id: str,
    weights: dict[str, float],
    top_k: int = 20,
    normalize: str = "zscore",
    use_csls: bool = True,
) -> tuple[list[dict], float]:
    client = get_client()
    seed_vectors = fetch_seed_vectors(client, seed_track_id)
    return weighted_fusion_search(
        client,
        seed_vectors,
        weights,
        top_k=top_k,
        exclude_id=seed_track_id,
        normalize=normalize,
        use_csls=use_csls,
    )
