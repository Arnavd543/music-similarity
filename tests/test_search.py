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
