import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

import api.feedback_store as feedback_store
import api.main as api_main
from pipeline.config import ASPECTS
from training.personalization import MIN_JUDGMENTS, PairwiseJudgment


@pytest.fixture(autouse=True)
def _reset_api_state(monkeypatch):
    api_main._upload_jobs.clear()
    api_main._upload_timestamps.clear()
    api_main._latencies_ms.clear()
    api_main._modal_calls.clear()
    api_main._name_index = None
    monkeypatch.delenv("MS_UPLOAD_TOKEN", raising=False)
    monkeypatch.delenv("USE_MODAL_UPLOAD", raising=False)
    monkeypatch.delenv("MS_UPLOAD_RATE_LIMIT", raising=False)
    monkeypatch.delenv("MS_UPLOAD_RATE_WINDOW_SECONDS", raising=False)
    monkeypatch.delenv("MS_MAX_UPLOAD_BYTES", raising=False)


def test_lifespan_closes_qdrant_client(monkeypatch):
    closed = []
    monkeypatch.setattr(api_main, "close_client", lambda: closed.append(True))
    with TestClient(api_main.app) as client:
        assert client.get("/health").status_code == 200
    assert closed == [True]


def test_upload_auth_fail_closed_with_modal(monkeypatch):
    monkeypatch.setenv("USE_MODAL_UPLOAD", "1")
    client = TestClient(api_main.app)

    r_post = client.post("/upload", files={"file": ("song.mp3", b"abc")})
    assert r_post.status_code == 503

    r_get = client.get("/upload/some-id")
    assert r_get.status_code == 503


def test_upload_auth_bearer_and_api_key(monkeypatch, tmp_path):
    monkeypatch.setenv("MS_UPLOAD_TOKEN", "secret-token")
    monkeypatch.setattr(api_main.PATHS, "data_dir", tmp_path)
    monkeypatch.setattr(api_main, "_process_upload", lambda job_id, path: None)
    client = TestClient(api_main.app)

    assert client.post("/upload", files={"file": ("song.mp3", b"abc")}).status_code == 401
    assert (
        client.post(
            "/upload",
            files={"file": ("song.mp3", b"abc")},
            headers={"Authorization": "Bearer wrong"},
        ).status_code
        == 401
    )

    r1 = client.post(
        "/upload",
        files={"file": ("song.mp3", b"abc")},
        headers={"Authorization": "Bearer secret-token"},
    )
    assert r1.status_code == 200
    job_id = r1.json()["job_id"]

    assert client.get(f"/upload/{job_id}").status_code == 401
    r_get = client.get(f"/upload/{job_id}", headers={"X-API-Key": "secret-token"})
    assert r_get.status_code == 200


def test_upload_rate_limit(monkeypatch, tmp_path):
    monkeypatch.setenv("MS_UPLOAD_RATE_LIMIT", "2")
    monkeypatch.setenv("MS_UPLOAD_RATE_WINDOW_SECONDS", "60")
    monkeypatch.setattr(api_main.PATHS, "data_dir", tmp_path)
    monkeypatch.setattr(api_main, "_process_upload", lambda job_id, path: None)
    client = TestClient(api_main.app)

    for _ in range(2):
        resp = client.post("/upload", files={"file": ("song.mp3", b"abc")})
        assert resp.status_code == 200
    resp3 = client.post("/upload", files={"file": ("song.mp3", b"abc")})
    assert resp3.status_code == 429


def test_upload_streaming_size_empty_and_suffix_validation(monkeypatch, tmp_path):
    monkeypatch.setenv("MS_MAX_UPLOAD_BYTES", "1024")
    monkeypatch.setenv("MS_UPLOAD_RATE_LIMIT", "20")
    monkeypatch.setattr(api_main.PATHS, "data_dir", tmp_path)
    monkeypatch.setattr(api_main, "_process_upload", lambda job_id, path: None)
    client = TestClient(api_main.app)

    assert client.post("/upload", files={"file": ("bad.txt", b"abc")}).status_code == 400
    assert client.post("/upload", files={"file": ("empty.wav", b"")}).status_code == 400
    assert client.post("/upload", files={"file": ("big.mp3", b"x" * 2048)}).status_code == 413

    ok = client.post("/upload", files={"file": ("good.FLAC", b"1234")})
    assert ok.status_code == 200


def test_process_upload_sets_is_upload_eval_no_grad_and_cleans_up(monkeypatch, tmp_path):
    audio_file = tmp_path / "upload_j1.mp3"
    audio_file.write_bytes(b"fake")
    api_main._upload_jobs["j1"] = api_main.UploadJobStatus(job_id="j1", status="queued")

    calls = {"ensure": 0, "eval": 0, "no_grad_entered": False, "no_grad_exited": False}
    upserted_dfs = []

    class _FakeNoGrad:
        def __enter__(self):
            calls["no_grad_entered"] = True

        def __exit__(self, *args):
            calls["no_grad_exited"] = True

    class _FakeTensor:
        def __init__(self, arr):
            self.arr = np.asarray(arr, dtype=np.float32)

        def unsqueeze(self, _dim):
            return self

        def squeeze(self, _dim):
            return self

        def detach(self):
            return self

        def numpy(self):
            return self.arr

    fake_torch = ModuleType("torch")
    fake_torch.float32 = np.float32
    fake_torch.no_grad = lambda: _FakeNoGrad()
    fake_torch.tensor = lambda v, dtype=None: _FakeTensor(v)
    fake_torch.load = lambda *a, **kw: {}

    class _FakeHead:
        def eval(self):
            calls["eval"] += 1

        def load_state_dict(self, _sd):
            pass

    class _FakeModel:
        def __init__(self):
            self.heads = {a: _FakeHead() for a in ASPECTS if a != "lyric"}

        def eval(self):
            calls["eval"] += 1

        def project_all(self, _stem_embeddings):
            assert calls["no_grad_entered"]
            return {"rhythm": _FakeTensor([0.1, 0.2])}

    fake_aspect_heads = ModuleType("training.aspect_heads")
    fake_aspect_heads.MultiAspectModel = _FakeModel

    fake_demucs = ModuleType("demucs")
    fake_demucs_pretrained = ModuleType("demucs.pretrained")
    fake_demucs_pretrained.get_model = lambda _name: SimpleNamespace(
        to=lambda _dev: None, eval=lambda: None
    )

    fake_mert = ModuleType("pipeline.mert_embed")
    fake_mert.MertEmbedder = lambda: object()

    fake_colab = ModuleType("pipeline.colab_pipeline")
    fake_colab.process_one_track = lambda *a, **kw: {
        "track_id": "upload_j1",
        "embeddings": {"drums": [0.1, 0.2]},
    }

    fake_qindex = ModuleType("pipeline.qdrant_index")
    fake_qindex.get_client = lambda: "fake-client"
    fake_qindex.ensure_collection = lambda c: calls.__setitem__("ensure", calls["ensure"] + 1)
    fake_qindex.upsert_tracks = lambda c, df: upserted_dfs.append(df)

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "training.aspect_heads", fake_aspect_heads)
    monkeypatch.setitem(sys.modules, "demucs", fake_demucs)
    monkeypatch.setitem(sys.modules, "demucs.pretrained", fake_demucs_pretrained)
    monkeypatch.setitem(sys.modules, "pipeline.mert_embed", fake_mert)
    monkeypatch.setitem(sys.modules, "pipeline.colab_pipeline", fake_colab)
    monkeypatch.setitem(sys.modules, "pipeline.qdrant_index", fake_qindex)
    monkeypatch.setattr(api_main.PATHS, "data_dir", tmp_path)

    api_main._process_upload("j1", str(audio_file))

    assert api_main._upload_jobs["j1"].status == "done"
    assert calls["ensure"] == 1
    assert calls["eval"] >= 4
    assert calls["no_grad_entered"] and calls["no_grad_exited"]
    assert not audio_file.exists()
    assert len(upserted_dfs) == 1
    assert isinstance(upserted_dfs[0], pd.DataFrame)
    assert bool(upserted_dfs[0].iloc[0]["is_upload"]) is True


def test_process_upload_cleans_up_on_error(monkeypatch, tmp_path):
    audio_file = tmp_path / "upload_j2.mp3"
    audio_file.write_bytes(b"fake")
    api_main._upload_jobs["j2"] = api_main.UploadJobStatus(job_id="j2", status="queued")

    fake_torch = ModuleType("torch")
    fake_torch.no_grad = lambda: (lambda fn: fn)
    fake_demucs = ModuleType("demucs")
    fake_demucs_pretrained = ModuleType("demucs.pretrained")
    fake_demucs_pretrained.get_model = lambda _name: (_ for _ in ()).throw(RuntimeError("boom"))
    fake_mert = ModuleType("pipeline.mert_embed")
    fake_mert.MertEmbedder = lambda: object()
    fake_aspect_heads = ModuleType("training.aspect_heads")
    fake_aspect_heads.MultiAspectModel = lambda: object()

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "demucs", fake_demucs)
    monkeypatch.setitem(sys.modules, "demucs.pretrained", fake_demucs_pretrained)
    monkeypatch.setitem(sys.modules, "pipeline.mert_embed", fake_mert)
    monkeypatch.setitem(sys.modules, "training.aspect_heads", fake_aspect_heads)

    api_main._process_upload("j2", str(audio_file))
    assert api_main._upload_jobs["j2"].status == "failed"
    assert not audio_file.exists()


def test_search_personalization_threshold_and_feedback_count(monkeypatch):
    def _j(win="rhythm"):
        return PairwiseJudgment(
            seed_sims_a={a: (0.9 if a == win else 0.1) for a in ASPECTS},
            seed_sims_b={a: 0.1 for a in ASPECTS},
            chose_a=True,
        )

    few = [_j() for _ in range(MIN_JUDGMENTS - 1)]
    many = [_j() for _ in range(MIN_JUDGMENTS)]

    monkeypatch.setattr("pipeline.qdrant_index.get_client", lambda: object())
    monkeypatch.setattr(api_main, "search_similar", lambda seed, w, top_k=20: ([], 1.0))

    client = TestClient(api_main.app)
    custom_weights = {"rhythm": 0.0, "melody": 1.0, "timbre": 0.0, "vocal": 0.0, "lyric": 0.0}

    monkeypatch.setattr("api.feedback_store.load_user_judgments", lambda c, uid: few)
    r_few = client.post(
        "/search",
        json={"seed_track_id": "s1", "weights": custom_weights, "user_id": "u1"},
    )
    assert r_few.status_code == 200
    assert r_few.json()["weights_used"]["melody"] == pytest.approx(1.0)

    monkeypatch.setattr("api.feedback_store.load_user_judgments", lambda c, uid: many)
    r_many = client.post(
        "/search",
        json={"seed_track_id": "s1", "weights": custom_weights, "user_id": "u1"},
    )
    assert r_many.status_code == 200
    assert r_many.json()["weights_used"]["rhythm"] > r_many.json()["weights_used"]["melody"]

    # /feedback uses count_user_judgments
    monkeypatch.setattr("api.search.fetch_seed_vectors", lambda c, tid: {"rhythm": [1.0, 0.0]})
    monkeypatch.setattr("api.feedback_store.save_judgment", lambda *a, **kw: None)
    monkeypatch.setattr("api.feedback_store.count_user_judgments", lambda c, uid: 42)
    r_fb = client.post(
        "/feedback",
        json={
            "user_id": "u1",
            "seed_track_id": "s1",
            "candidate_a": "a",
            "candidate_b": "b",
            "chose_a": True,
        },
    )
    assert r_fb.status_code == 200
    assert r_fb.json() == {"status": "recorded", "n_judgments": 42}


def test_feedback_store_caching_weakref_count_and_pagination():
    # 1. Real in-memory Qdrant pagination & count
    qclient = QdrantClient(":memory:")
    for i in range(5):
        feedback_store.save_judgment(
            qclient,
            "u1",
            "seed",
            PairwiseJudgment(seed_sims_a={"rhythm": 0.9}, seed_sims_b={"rhythm": 0.1}, chose_a=(i % 2 == 0)),
        )
    feedback_store.save_judgment(
        qclient,
        "u2",
        "seed",
        PairwiseJudgment(seed_sims_a={"rhythm": 0.9}, seed_sims_b={"rhythm": 0.1}, chose_a=True),
    )

    assert feedback_store.count_user_judgments(qclient, "u1") == 5
    assert feedback_store.count_user_judgments(qclient, "u2") == 1
    assert len(feedback_store.load_user_judgments(qclient, "u1", limit=None, page_size=2)) == 5
    assert len(feedback_store.load_user_judgments(qclient, "u1", limit=3, page_size=2)) == 3

    # 2. Custom non-weakrefable client (__slots__ without __weakref__) + index creation
    class _SlottedMockClient:
        __slots__ = ("index_calls", "scroll_calls")

        def __init__(self):
            self.index_calls = 0
            self.scroll_calls = []

        def get_collections(self):
            return SimpleNamespace(collections=[SimpleNamespace(name=feedback_store.FEEDBACK_COLLECTION)])

        def create_payload_index(self, **kwargs):
            self.index_calls += 1

        def scroll(self, **kwargs):
            self.scroll_calls.append(kwargs)
            pt = SimpleNamespace(
                payload={"seed_sims_a": {"rhythm": 0.5}, "seed_sims_b": {"rhythm": 0.2}, "chose_a": True}
            )
            if kwargs["offset"] is None:
                return ([pt], "page2")
            return ([pt], None)

    slotted = _SlottedMockClient()
    judgments = feedback_store.load_user_judgments(slotted, "u1", limit=10, page_size=1)
    assert len(judgments) == 2
    assert slotted.index_calls == 1
    assert all(call["with_vectors"] is False for call in slotted.scroll_calls)
