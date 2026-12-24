import importlib
import sys

import numpy as np
import pytest
import torch

import pipeline.mert_embed as mert_embed


def _dummy_embedder(sample_rate: int = 24000) -> mert_embed.MertEmbedder:
    emb = object.__new__(mert_embed.MertEmbedder)
    emb.sample_rate = sample_rate
    emb.device = "cpu"
    return emb


def test_import_mert_embed_does_not_require_torchaudio(monkeypatch):
    monkeypatch.setitem(sys.modules, "torchaudio", None)
    reloaded = importlib.reload(mert_embed)
    assert reloaded is mert_embed


def test_embed_skips_torchaudio_at_native_sr_and_chunks_weighted(monkeypatch):
    monkeypatch.setitem(sys.modules, "torchaudio", None)
    emb = _dummy_embedder(sample_rate=100)

    seen_lengths = []

    def fake_embed_chunk(chunk):
        seen_lengths.append(chunk.numel())
        # Chunk 0 -> [1.0, 0.0], Chunk 1 -> [0.0, 1.0]
        if len(seen_lengths) == 1:
            return torch.tensor([1.0, 0.0], dtype=torch.float32)
        return torch.tensor([0.0, 1.0], dtype=torch.float32)

    monkeypatch.setattr(emb, "_embed_chunk", fake_embed_chunk)

    # 10s chunk + 5s second chunk at sr=100 -> weights 1000 and 500
    wav = torch.zeros(2, 1500)  # stereo
    out = emb.embed(wav, sr=100, max_chunk_seconds=10.0, max_total_seconds=300.0)
    assert seen_lengths == [1000, 500]
    assert np.allclose(out, [1000 / 1500, 500 / 1500], atol=1e-6)


def test_embed_drops_short_trailing_sliver_and_caps_total(monkeypatch):
    emb = _dummy_embedder(sample_rate=100)
    seen_lengths = []

    def fake_embed_chunk(chunk):
        seen_lengths.append(chunk.numel())
        return torch.ones(4, dtype=torch.float32)

    monkeypatch.setattr(emb, "_embed_chunk", fake_embed_chunk)

    # max_total_seconds=20.0 caps 30s -> 2000 samples; max_chunk_seconds=10.0 -> 2 chunks
    wav = torch.zeros(3000)
    emb.embed(wav, sr=100, max_chunk_seconds=10.0, max_total_seconds=20.0)
    assert seen_lengths == [1000, 1000]

    # 10.2s -> trailing 0.2s (< 0.5s) is skipped because >= 1 chunk exists
    seen_lengths.clear()
    emb.embed(torch.zeros(1020), sr=100, max_chunk_seconds=10.0, max_total_seconds=300.0)
    assert seen_lengths == [1000]

    # 0.2s total -> single chunk is NOT dropped
    seen_lengths.clear()
    emb.embed(torch.zeros(20), sr=100, max_chunk_seconds=10.0, max_total_seconds=300.0)
    assert seen_lengths == [20]


def test_embed_resamples_only_when_sr_differs(monkeypatch):
    emb = _dummy_embedder(sample_rate=100)
    resampled = []

    class _FakeFunctional:
        @staticmethod
        def resample(wav, sr_from, sr_to):
            resampled.append((sr_from, sr_to))
            return torch.zeros(100)

    fake_ta = type("FakeTA", (), {"functional": _FakeFunctional})()
    monkeypatch.setitem(sys.modules, "torchaudio", fake_ta)
    monkeypatch.setattr(emb, "_embed_chunk", lambda c: torch.ones(4))

    emb.embed(torch.zeros(200), sr=200, max_chunk_seconds=10.0)
    assert resampled == [(200, 100)]
