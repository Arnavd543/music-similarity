import numpy as np

import training.triplet_render as tr


def _make_source(tmp_path):
    (tmp_path / "anchor_song").mkdir()
    (tmp_path / "neg_song").mkdir()
    return tr.SongSource(tmp_path)


def _fake_stems(sr, seconds):
    n = int(seconds * sr)
    rng = np.random.RandomState(0)
    return {name: rng.randn(n).astype(np.float32) for name in ("drums", "bass", "vocals", "other")}


def test_timbre_sub_window_nested_inside_anchor(tmp_path, monkeypatch):
    sr = 100
    stems = _fake_stems(sr, tr.SEGMENT_SECONDS * 3)
    monkeypatch.setitem(tr.LOADERS, "musdb", lambda song_dir, sr: stems)
    source = _make_source(tmp_path)

    t = {
        "triplet_id": "timbre_anchor_song_neg_song_easy",
        "factor": "timbre",
        "difficulty": "easy",
        "anchor_track_id": "anchor_song",
        "negative_track_id": "neg_song",
        "positive_track_id": "anchor_song+section2",
    }
    out_dir = tmp_path / "out_sub_window"
    assert tr.render_triplet(t, source, "musdb", out_dir, sr=sr, timbre_positive_mode="sub_window")

    import soundfile as sf

    anchor_wav, _ = sf.read(str(out_dir / t["triplet_id"] / "anchor.wav"))
    positive_wav, _ = sf.read(str(out_dir / t["triplet_id"] / "positive.wav"))
    assert len(positive_wav) == int(tr.TIMBRE_SUBWINDOW_SECONDS * sr)
    assert len(positive_wav) < len(anchor_wav)


def test_timbre_cross_section_default_unchanged(tmp_path, monkeypatch):
    sr = 100
    stems = _fake_stems(sr, tr.SEGMENT_SECONDS * 3)
    monkeypatch.setitem(tr.LOADERS, "musdb", lambda song_dir, sr: stems)
    source = _make_source(tmp_path)

    t = {
        "triplet_id": "timbre_anchor_song_neg_song_easy",
        "factor": "timbre",
        "difficulty": "easy",
        "anchor_track_id": "anchor_song",
        "negative_track_id": "neg_song",
        "positive_track_id": "anchor_song+section2",
    }
    out_dir = tmp_path / "out_cross_section"
    assert tr.render_triplet(t, source, "musdb", out_dir, sr=sr)

    import soundfile as sf

    positive_wav, _ = sf.read(str(out_dir / t["triplet_id"] / "positive.wav"))
    assert len(positive_wav) == int(tr.SEGMENT_SECONDS * sr)
