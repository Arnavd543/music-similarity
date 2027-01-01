from types import SimpleNamespace

import numpy as np
import pytest
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from api.search import weighted_fusion_search
from pipeline.config import ASPECTS, QDRANT
from pipeline.qdrant_index import stable_point_id


class _FakeBatchClient:
    def __init__(self, batch_responses, retrieved_points):
        self.batch_responses = batch_responses
        self.retrieved_points = retrieved_points
        self.batch_calls = []
        self.retrieve_calls = []

    def query_batch_points(self, collection_name, requests):
        self.batch_calls.append((collection_name, requests))
        return [SimpleNamespace(points=pts) for pts in self.batch_responses]

    def retrieve(self, collection_name, ids, with_vectors=True, with_payload=True):
        self.retrieve_calls.append((collection_name, list(ids), with_vectors, with_payload))
        id_set = set(ids)
        return [p for p in self.retrieved_points if p.id in id_set]


class _FakeQueryPointsOnlyClient:
    def __init__(self, hits):
        self.hits = hits
        self.calls = 0

    def query_points(self, **kwargs):
        self.calls += 1
        return SimpleNamespace(points=self.hits)


def test_empty_active_aspects_returns_empty():
    client = _FakeBatchClient([], [])
    results, latency_ms = weighted_fusion_search(
        client, {"rhythm": [1.0, 0.0]}, {"rhythm": 0.0, "melody": 1.0}, top_k=5
    )
    assert results == []
    assert isinstance(latency_ms, float)
    assert client.batch_calls == []


def test_single_aspect_fast_path_uses_one_rpc_and_excludes_seed():
    seed_id = "seed_1"
    seed_pid = stable_point_id(seed_id)
    hits = [
        SimpleNamespace(id=seed_pid, score=1.0, payload={"track_id": seed_id, "title": "Seed"}),
        SimpleNamespace(id=101, score=0.9, payload={"track_id": "t1", "title": "T1", "artist": "A1"}),
        SimpleNamespace(id=102, score=0.5, payload={"track_id": "t2", "title": "T2"}),
    ]
    client = _FakeBatchClient([hits], [])
    results, latency_ms = weighted_fusion_search(
        client,
        {"rhythm": [1.0, 0.0], "melody": [0.0, 1.0]},
        {"rhythm": 0.8, "melody": 0.0},
        top_k=10,
        exclude_id=seed_id,
    )
    assert len(client.batch_calls) == 1
    assert client.batch_calls[0][1][0].with_payload is True
    assert client.retrieve_calls == []
    assert [r["track_id"] for r in results] == ["t1", "t2"]
    assert results[0]["score"] == pytest.approx(0.8 * 0.9)
    assert results[0]["per_aspect_score"] == {"rhythm": pytest.approx(0.9)}
    assert isinstance(latency_ms, float)


def test_single_aspect_fallback_without_query_batch_points():
    hits = [SimpleNamespace(id=10, score=0.75, payload={"track_id": "t10"})]
    client = _FakeQueryPointsOnlyClient(hits)
    results, _ = weighted_fusion_search(
        client, {"rhythm": [1.0, 0.0]}, {"rhythm": 1.0}, top_k=5
    )
    assert client.calls == 1
    assert [r["track_id"] for r in results] == ["t10"]


def test_multi_aspect_batches_dedups_chunks_and_omits_missing_vectors():
    # Generate >500 candidate IDs so retrieve must chunk by 500
    batch_rhythm = [SimpleNamespace(id=i) for i in range(1, 351)]
    batch_melody = [SimpleNamespace(id=i) for i in range(300, 601)]  # 50.. overlap, total 600 unique
    seed_id = "seed"
    batch_rhythm.insert(0, SimpleNamespace(id=stable_point_id(seed_id)))

    retrieved = []
    for i in range(1, 601):
        vec = {"rhythm": [0.0, 1.0]}
        if i != 599:  # 599 genuinely lacks melody vector
            vec["melody"] = [0.0, 1.0] if i != 600 else [1.0, 0.0]
        if i == 599:
            vec["rhythm"] = [0.5, 0.5]
        if i == 600:
            vec = {"rhythm": [1.0, 0.0], "melody": [1.0, 0.0]}
        retrieved.append(SimpleNamespace(id=i, vector=vec, payload={"track_id": f"t_{i}"}))

    client = _FakeBatchClient([batch_rhythm, batch_melody], retrieved)
    results, _ = weighted_fusion_search(
        client,
        {"rhythm": [1.0, 0.0], "melody": [1.0, 0.0]},
        {"rhythm": 0.5, "melody": 0.5},
        top_k=5,
        exclude_id=seed_id,
        normalize="none",
    )

    assert len(client.batch_calls) == 1
    assert all(req.with_payload is False for req in client.batch_calls[0][1])
    assert len(client.retrieve_calls) == 2
    assert len(client.retrieve_calls[0][1]) == 500
    assert len(client.retrieve_calls[1][1]) == 100

    assert results[0]["track_id"] == "t_600"
    assert results[0]["score"] == pytest.approx(1.0)
    by_id = {r["track_id"]: r for r in results}
    assert "t_599" in by_id
    assert "melody" not in by_id["t_599"]["per_aspect_score"]
    assert by_id["t_599"]["per_aspect_score"]["rhythm"] == pytest.approx(1.0 / np.sqrt(2), abs=1e-5)


def test_zscore_balances_unequal_aspect_variances():
    # Rhythm has wide spread (0.0 to 1.0); melody has tight spread (0.80 to 0.85).
    # Candidate A wins rhythm moderately; Candidate B is the clear outlier on melody.
    # Under raw cosine, wide rhythm variance dominates; under z-score, B wins.
    retrieved = [
        SimpleNamespace(
            id=1,
            vector={"rhythm": [0.7, np.sqrt(1 - 0.49)], "melody": [0.80, np.sqrt(1 - 0.64)]},
            payload={"track_id": "A"},
        ),
        SimpleNamespace(
            id=2,
            vector={"rhythm": [0.6, np.sqrt(1 - 0.36)], "melody": [0.85, np.sqrt(1 - 0.7225)]},
            payload={"track_id": "B"},
        ),
        SimpleNamespace(
            id=3,
            vector={"rhythm": [0.0, 1.0], "melody": [0.80, np.sqrt(1 - 0.64)]},
            payload={"track_id": "C"},
        ),
        SimpleNamespace(
            id=4,
            vector={"rhythm": [0.1, np.sqrt(1 - 0.01)], "melody": [0.80, np.sqrt(1 - 0.64)]},
            payload={"track_id": "D"},
        ),
    ]
    hits = [SimpleNamespace(id=p.id, score=0.5) for p in retrieved]
    client = _FakeBatchClient([hits, hits], retrieved)
    seed = {"rhythm": [1.0, 0.0], "melody": [1.0, 0.0]}
    weights = {"rhythm": 0.5, "melody": 0.5}

    raw_results, _ = weighted_fusion_search(
        client, seed, weights, top_k=4, normalize="none", use_csls=False
    )
    z_results, _ = weighted_fusion_search(
        client, seed, weights, top_k=4, normalize="zscore", use_csls=False
    )
    assert raw_results[0]["track_id"] == "A"
    assert z_results[0]["track_id"] == "B"


def test_csls_demotes_hub_tracks():
    # Hub track has slightly higher raw cosine (0.82 vs 0.80) but high r_T (0.95 vs 0.40).
    hits = [
        SimpleNamespace(
            id=1, score=0.82, payload={"track_id": "hub", "csls_r_t": {"rhythm": 0.95}}
        ),
        SimpleNamespace(
            id=2, score=0.80, payload={"track_id": "specific", "csls_r_t": {"rhythm": 0.40}}
        ),
    ]
    client = _FakeBatchClient([hits], [])
    seed = {"rhythm": [1.0, 0.0]}

    no_csls, _ = weighted_fusion_search(client, seed, {"rhythm": 1.0}, top_k=2, use_csls=False)
    with_csls, _ = weighted_fusion_search(client, seed, {"rhythm": 1.0}, top_k=2, use_csls=True)

    assert [r["track_id"] for r in no_csls] == ["hub", "specific"]
    assert [r["track_id"] for r in with_csls] == ["specific", "hub"]
    # per_aspect_score remains raw cosine for UI display
    assert with_csls[0]["per_aspect_score"]["rhythm"] == pytest.approx(0.80)


def test_stamp_csls_hubness_end_to_end(monkeypatch):
    from pipeline.csls import stamp_csls_hubness

    monkeypatch.setattr(QDRANT, "collection", "test_csls")
    client = QdrantClient(":memory:")
    client.create_collection(
        collection_name="test_csls",
        vectors_config={
            a: qmodels.VectorParams(size=2, distance=qmodels.Distance.COSINE)
            for a in ASPECTS
        },
    )
    client.upsert(
        collection_name="test_csls",
        points=[
            qmodels.PointStruct(id=1, vector={"rhythm": [1.0, 0.0]}, payload={"track_id": "t1"}),
            qmodels.PointStruct(id=2, vector={"rhythm": [0.99, 0.14]}, payload={"track_id": "t2"}),
            qmodels.PointStruct(id=3, vector={"rhythm": [0.0, 1.0]}, payload={"track_id": "t3"}),
        ],
    )
    updated = stamp_csls_hubness(client, k=1)
    assert updated == 3
    pts = {p.id: p.payload for p in client.retrieve("test_csls", ids=[1, 2, 3], with_payload=True)}
    assert pts[1]["csls_r_t"]["rhythm"] > 0.98
    assert pts[3]["csls_r_t"]["rhythm"] < 0.20


def test_zscore_missing_aspect_does_not_beat_negative_z():
    # Candidate missing melody should receive the pool's minimum z-score on melody,
    # not 0.0 (which would beat a candidate with a below-mean melody match).
    retrieved = [
        SimpleNamespace(
            id=1,
            vector={"rhythm": [0.8, 0.6], "melody": [1.0, 0.0]},
            payload={"track_id": "strong_both"},
        ),
        SimpleNamespace(
            id=2,
            vector={"rhythm": [0.8, 0.6], "melody": [0.6, 0.8]},
            payload={"track_id": "mid_melody"},
        ),
        SimpleNamespace(
            id=3,
            vector={"rhythm": [0.8, 0.6], "melody": [0.2, np.sqrt(1 - 0.04)]},
            payload={"track_id": "weak_melody"},
        ),
        SimpleNamespace(
            id=4,
            vector={"rhythm": [0.8, 0.6]},  # missing melody
            payload={"track_id": "missing_melody"},
        ),
    ]
    hits = [SimpleNamespace(id=p.id, score=0.5) for p in retrieved]
    client = _FakeBatchClient([hits, hits], retrieved)
    res, _ = weighted_fusion_search(
        client,
        {"rhythm": [1.0, 0.0], "melody": [1.0, 0.0]},
        {"rhythm": 0.5, "melody": 0.5},
        top_k=4,
        normalize="zscore",
        use_csls=False,
    )
    by_id = {r["track_id"]: r["score"] for r in res}
    assert by_id["missing_melody"] <= by_id["weak_melody"] + 1e-9
    assert by_id["missing_melody"] < by_id["mid_melody"]


def test_csls_mixed_pool_unstamped_candidate_not_artificially_boosted():
    # Stamped catalog track has higher raw cosine (0.90) than an unstamped uploaded track (0.70).
    # Unstamped track must use the pool fallback r_T rather than raw cosine.
    hits = [
        SimpleNamespace(
            id=1, score=0.90, payload={"track_id": "catalog", "csls_r_t": {"rhythm": 0.70}}
        ),
        SimpleNamespace(
            id=2, score=0.70, payload={"track_id": "uploaded"}  # no csls_r_t
        ),
    ]
    client = _FakeBatchClient([hits], [])
    res, _ = weighted_fusion_search(
        client, {"rhythm": [1.0, 0.0]}, {"rhythm": 1.0}, top_k=2, use_csls=True
    )
    assert [r["track_id"] for r in res] == ["catalog", "uploaded"]


def test_multi_aspect_end_to_end_with_in_memory_qdrant(monkeypatch):
    monkeypatch.setattr(QDRANT, "collection", "test_tracks")
    client = QdrantClient(":memory:")
    client.create_collection(
        collection_name="test_tracks",
        vectors_config={
            a: qmodels.VectorParams(size=4, distance=qmodels.Distance.COSINE)
            for a in ASPECTS
        },
    )
    client.upsert(
        collection_name="test_tracks",
        points=[
            qmodels.PointStruct(
                id=1,
                vector={"rhythm": [1, 0, 0, 0], "melody": [1, 0, 0, 0]},
                payload={"track_id": "seed", "title": "Seed"},
            ),
            qmodels.PointStruct(
                id=2,
                vector={"rhythm": [1, 0, 0, 0], "melody": [0, 1, 0, 0]},
                payload={"track_id": "rhythm_only", "title": "RhythmOnly"},
            ),
            qmodels.PointStruct(
                id=3,
                vector={"rhythm": [0.9, 0.1, 0, 0], "melody": [0.9, 0.1, 0, 0]},
                payload={"track_id": "both_close", "title": "BothClose"},
            ),
        ],
    )

    results, latency_ms = weighted_fusion_search(
        client,
        {"rhythm": [1.0, 0.0, 0.0, 0.0], "melody": [1.0, 0.0, 0.0, 0.0]},
        {"rhythm": 0.5, "melody": 0.5},
        top_k=5,
        exclude_id="seed",
    )
    assert [r["track_id"] for r in results] == ["both_close", "rhythm_only"]
    assert results[0]["score"] > results[1]["score"]
    assert latency_ms >= 0.0
