import pandas as pd
import pytest

import pipeline.qdrant_index as qi


def test_get_client_caches_rotates_and_closes(monkeypatch, tmp_path):
    qi.close_client()
    created = []

    class _FakeQdrantClient:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.closed = False
            created.append(self)

        def close(self):
            self.closed = True

    monkeypatch.setattr(qi, "QdrantClient", _FakeQdrantClient)
    monkeypatch.setattr(qi.QDRANT, "local_path", str(tmp_path / "q1"))
    monkeypatch.setattr(qi.QDRANT, "url", None)
    monkeypatch.setattr(qi.QDRANT, "api_key", None)
    monkeypatch.setattr(qi.QDRANT, "host", "localhost")
    monkeypatch.setattr(qi.QDRANT, "port", 6333)

    c1 = qi.get_client()
    c1_again = qi.get_client()
    assert c1 is c1_again
    assert c1.kwargs == {"path": str(tmp_path / "q1")}

    # Rotate to URL config -> closes c1
    monkeypatch.setattr(qi.QDRANT, "local_path", None)
    monkeypatch.setattr(qi.QDRANT, "url", "https://example.qdrant.io")
    monkeypatch.setattr(qi.QDRANT, "api_key", "k1")
    c2 = qi.get_client()
    assert c1.closed is True
    assert c2 is not c1
    assert c2.kwargs == {"url": "https://example.qdrant.io", "api_key": "k1"}

    # Rotate to host config -> closes c2
    monkeypatch.setattr(qi.QDRANT, "url", None)
    c3 = qi.get_client()
    assert c2.closed is True
    assert c3.kwargs == {"host": "localhost", "port": 6333}

    qi.close_client()
    assert c3.closed is True
    assert qi._CLIENT is None


def test_upsert_tracks_passes_is_upload_when_non_null():
    upserted = []

    class _MockClient:
        def upsert(self, collection_name, points):
            upserted.extend(points)

    df = pd.DataFrame(
        [
            {"track_id": "t1", "rhythm": [1.0, 0.0], "is_upload": True},
            {"track_id": "t2", "rhythm": [0.0, 1.0], "is_upload": False},
            {"track_id": "t3", "rhythm": [0.5, 0.5], "is_upload": None},
        ]
    )
    qi.upsert_tracks(_MockClient(), df)
    by_tid = {p.payload["track_id"]: p.payload for p in upserted}
    assert by_tid["t1"]["is_upload"] is True
    assert by_tid["t2"]["is_upload"] is False
    assert "is_upload" not in by_tid["t3"]
    assert pytest.approx(upserted[0].vector["rhythm"]) == [1.0, 0.0]
