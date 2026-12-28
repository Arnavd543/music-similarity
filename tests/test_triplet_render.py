import logging

import numpy as np
import soundfile as sf

import training.triplet_render as tr


def _make_source(tmp_path):
    (tmp_path / "anchor_song").mkdir(exist_ok=True)
    (tmp_path / "donor_song").mkdir(exist_ok=True)
    (tmp_path / "neg_song").mkdir(exist_ok=True)
    return tr.SongSource(tmp_path)


def _fake_stems(sr, seconds, seed=0):
    n = int(seconds * sr)
    rng = np.random.RandomState(seed)
    return {name: rng.randn(n).astype(np.float32) for name in ("drums", "bass", "vocals", "other")}


def test_segment_range_clamping_and_short_input():
    assert tr._segment_range(100, sr=10, start_frac=0.5, seconds=20.0) == (0, 100)
    assert tr._segment_range(1000, sr=10, start_frac=0.95, seconds=20.0) == (800, 1000)
    assert tr._segment_range(1000, sr=10, start_frac=-0.2, seconds=20.0) == (0, 200)
    x = np.arange(1000, dtype=np.float32)
    seg = tr._segment(x, sr=10, start_frac=0.5, seconds=20.0)
    assert np.array_equal(seg, x[500:700])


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

    anchor_wav, _ = sf.read(str(out_dir / t["triplet_id"] / "anchor.wav"))
    positive_wav, _ = sf.read(str(out_dir / t["triplet_id"] / "positive.wav"))
    assert len(positive_wav) == int(tr.TIMBRE_SUBWINDOW_SECONDS * sr)
    assert len(positive_wav) < len(anchor_wav)


def test_timbre_sub_window_short_anchor_bounded(tmp_path, monkeypatch):
    sr = 100
    stems = _fake_stems(sr, 5.0)  # shorter than SEGMENT_SECONDS and TIMBRE_SUBWINDOW_SECONDS
    monkeypatch.setitem(tr.LOADERS, "musdb", lambda song_dir, sr: stems)
    source = _make_source(tmp_path)

    t = {
        "triplet_id": "timbre_anchor_song_neg_song_hard",
        "factor": "timbre",
        "difficulty": "hard",
        "anchor_track_id": "anchor_song",
        "negative_track_id": "neg_song",
        "positive_track_id": "anchor_song+section2",
    }
    out_dir = tmp_path / "out_short_sub"
    assert tr.render_triplet(t, source, "musdb", out_dir, sr=sr, timbre_positive_mode="sub_window")
    anchor_wav, _ = sf.read(str(out_dir / t["triplet_id"] / "anchor.wav"))
    positive_wav, _ = sf.read(str(out_dir / t["triplet_id"] / "positive.wav"))
    assert len(positive_wav) == len(anchor_wav) == int(5.0 * sr)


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

    positive_wav, _ = sf.read(str(out_dir / t["triplet_id"] / "positive.wav"))
    assert len(positive_wav) == int(tr.SEGMENT_SECONDS * sr)


def test_rhythm_and_melody_independent_donor_length(tmp_path, monkeypatch):
    sr = 100
    # Anchor is 90s, donor is 45s (different lengths); both >= SEGMENT_SECONDS (30s)
    anchor_stems = _fake_stems(sr, 90.0, seed=1)
    donor_stems = _fake_stems(sr, 45.0, seed=2)
    neg_stems = _fake_stems(sr, 60.0, seed=3)

    def loader(song_dir, sr):
        if song_dir.name == "anchor_song":
            return anchor_stems
        if song_dir.name == "donor_song":
            return donor_stems
        return neg_stems

    monkeypatch.setitem(tr.LOADERS, "musdb", loader)
    source = _make_source(tmp_path)

    for factor in ("rhythm", "melody"):
        t = {
            "triplet_id": f"{factor}_anchor_song_donor_song_neg_song_medium",
            "factor": factor,
            "difficulty": "medium",
            "anchor_track_id": "anchor_song",
            "donor_track_id": "donor_song",
            "negative_track_id": "neg_song",
            "positive_track_id": "unused",
        }
        out_dir = tmp_path / f"out_{factor}"
        assert tr.render_triplet(t, source, "musdb", out_dir, sr=sr)
        pos_wav, _ = sf.read(str(out_dir / t["triplet_id"] / "positive.wav"))
        assert len(pos_wav) == int(tr.SEGMENT_SECONDS * sr)


def test_rhythm_melody_skip_when_kept_or_swapped_missing(tmp_path, monkeypatch, caplog):
    sr = 100
    anchor_stems = {"drums": np.ones(sr * 40, dtype=np.float32)}  # no bass/other for melody
    donor_stems = {"bass": np.ones(sr * 40, dtype=np.float32)}  # no drums/vocals for melody, no vocals/other for rhythm
    neg_stems = _fake_stems(sr, 40.0)

    def loader(song_dir, sr):
        if song_dir.name == "anchor_song":
            return anchor_stems
        if song_dir.name == "donor_song":
            return donor_stems
        return neg_stems

    monkeypatch.setitem(tr.LOADERS, "musdb", loader)
    source = _make_source(tmp_path)

    with caplog.at_level(logging.WARNING):
        for factor in ("rhythm", "melody"):
            t = {
                "triplet_id": f"{factor}_anchor_song_donor_song_neg_song_easy",
                "factor": factor,
                "difficulty": "easy",
                "anchor_track_id": "anchor_song",
                "donor_track_id": "donor_song",
                "negative_track_id": "neg_song",
                "positive_track_id": "unused",
            }
            assert not tr.render_triplet(t, source, "musdb", tmp_path / f"skip_{factor}", sr=sr)
    assert "Skipping" in caplog.text


def test_song_source_zip_lru_and_cleanup(tmp_path):
    import io
    import json
    import zipfile

    sr = 100
    zip_path = tmp_path / "musdb_mini.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for song in ("song_a", "song_b", "song_c"):
            for stem in ("drums", "bass", "vocals", "other"):
                buf = io.BytesIO()
                sf.write(buf, np.ones(sr * 35, dtype=np.float32) * 0.1, sr, format="WAV")
                zf.writestr(f"train/{song}/{stem}.wav", buf.getvalue())

    with tr.SongSource(zip_path, zip_root="train", cache_songs=2) as src:
        cache_dir = src._cache_dir
        assert src.list_songs() == ["song_a", "song_b", "song_c"]
        d_a = src.song_dir("song_a")
        d_b = src.song_dir("song_b")
        assert d_a.exists() and d_b.exists()
        d_c = src.song_dir("song_c")
        assert d_c.exists() and not d_a.exists()  # song_a evicted by cache_songs=2
    assert not cache_dir.exists()  # cleaned up on context exit

    pool_path = tmp_path / "pool.jsonl"
    pool_path.write_text(
        json.dumps({
            "triplet_id": "rhythm_song_a_song_b_song_c_easy",
            "factor": "rhythm",
            "difficulty": "easy",
            "anchor_track_id": "song_a",
            "donor_track_id": "song_b",
            "negative_track_id": "song_c",
            "positive_track_id": "song_a__song_b+vocals_other",
        }) + "\n"
    )
    out_dir = tmp_path / "rendered"
    ok, total = tr.render_pool(pool_path, zip_path, "musdb", out_dir, zip_root="train", cache_songs=2)
    assert (ok, total) == (1, 1)
    assert (out_dir / "rhythm_song_a_song_b_song_c_easy" / "negative.wav").exists()
