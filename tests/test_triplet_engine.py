import json
import logging

import pytest

from training.triplet_engine import (
    DIFFICULTY_TIERS,
    FACTORS,
    build_melody_triplet,
    build_rhythm_triplet,
    build_timbre_triplet,
    generate_multi_corpus_pool,
    generate_triplet_pool,
    parse_corpus_spec,
)


def test_generate_triplet_pool_covers_all_factors_and_tiers():
    song_ids = [f"song_{i}" for i in range(50)]
    triplets = generate_triplet_pool(song_ids, n_per_factor=30, seed=0)

    assert len(triplets) == 30 * len(FACTORS)
    factors_seen = {t.factor for t in triplets}
    assert factors_seen == set(FACTORS)

    difficulties_seen = {t.difficulty for t in triplets}
    assert difficulties_seen <= set(DIFFICULTY_TIERS)


def test_triplets_reference_distinct_songs():
    song_ids = [f"song_{i}" for i in range(20)]
    triplets = generate_triplet_pool(song_ids, n_per_factor=10, seed=1)
    for t in triplets:
        assert t.anchor_track_id != t.negative_track_id


def test_deterministic_given_seed():
    song_ids = [f"song_{i}" for i in range(20)]
    a = generate_triplet_pool(song_ids, n_per_factor=10, seed=7)
    b = generate_triplet_pool(song_ids, n_per_factor=10, seed=7)
    assert [t.triplet_id for t in a] == [t.triplet_id for t in b]


def test_rhythm_and_melody_triplet_ids_include_negative_id():
    r = build_rhythm_triplet("a", "d", "n", "easy", source_corpus="musdb18hq")
    m = build_melody_triplet("a", "d", "n", "hard", source_corpus="musdb18hq")
    t = build_timbre_triplet("a", "n", "medium", source_corpus="musdb18hq")
    assert r.triplet_id == "rhythm_a_d_n_easy"
    assert m.triplet_id == "melody_a_d_n_hard"
    assert t.triplet_id == "timbre_a_n_medium"
    assert r.source_corpus == m.source_corpus == t.source_corpus == "musdb18hq"


def test_generate_triplet_pool_guards_too_few_songs():
    with pytest.raises(ValueError, match="at least 3"):
        generate_triplet_pool(["s1", "s2"], n_per_factor=5)


def test_generate_triplet_pool_deduplicates_and_warns_when_exhausted(caplog):
    song_ids = ["s0", "s1", "s2"]
    # Max unique triplets for 3 songs:
    # rhythm/melody: 3*2*1 * 3 tiers = 18; timbre: 3*2 * 3 tiers = 18
    with caplog.at_level(logging.WARNING):
        triplets = generate_triplet_pool(song_ids, n_per_factor=30, seed=0, source_corpus="musdb18hq")
    ids = [t.triplet_id for t in triplets]
    assert len(ids) == len(set(ids))
    assert len(triplets) == 18 * 3
    assert all(t.source_corpus == "musdb18hq" for t in triplets)
    assert "Exhausted unique" in caplog.text


def test_triplet_to_json_roundtrip_and_cross_factor_mode():
    r = build_rhythm_triplet("a", "d", "n", "hard", source_corpus="musdb", negative_mode="cross_factor")
    m = build_melody_triplet("a", "d", "n", "easy", source_corpus="moisesdb", negative_mode="cross_factor")
    assert r.triplet_id == "rhythm_a_d_xfac_hard"
    assert r.negative_track_id == "d+drums_bass__a+vocals_other"
    assert r.negative_mode == "cross_factor"
    assert m.triplet_id == "melody_a_d_xfac_easy"
    assert m.negative_track_id == "d+bass_other__a+drums_vocals"
    assert json.loads(r.to_json())["triplet_id"] == r.triplet_id

    pool = generate_triplet_pool([f"s{i}" for i in range(12)], n_per_factor=10, seed=3, negative_mode="cross_factor")
    assert len(pool) == 30
    assert len({t.triplet_id for t in pool}) == 30
    assert all(t.negative_mode == "cross_factor" for t in pool if t.factor in ("rhythm", "melody"))
    assert all(t.negative_mode == "unrelated" for t in pool if t.factor == "timbre")

    with pytest.raises(ValueError, match="negative_mode"):
        generate_triplet_pool(["s0", "s1", "s2"], n_per_factor=1, negative_mode="bogus")


def test_generate_multi_corpus_pool_and_parse_corpus_spec():
    corpora = {
        "musdb": [f"song_{i}" for i in range(10)],
        "moisesdb": [f"song_{i}" for i in range(20)],  # overlapping song names to test ID prefixing
    }
    pool = generate_multi_corpus_pool(corpora, n_per_factor=15, seed=5, negative_mode="cross_factor")
    assert len(pool) == 45
    assert len({t.triplet_id for t in pool}) == 45
    assert {t.source_corpus for t in pool} == {"musdb", "moisesdb"}
    assert all(t.triplet_id.startswith(f"{t.source_corpus}__") for t in pool)

    name, path, zroot = parse_corpus_spec("musdb:/tmp/musdb18hq.zip:train")
    assert (name, str(path), zroot) == ("musdb", "/tmp/musdb18hq.zip", "train")
    name2, path2, zroot2 = parse_corpus_spec("moisesdb:/tmp/moises")
    assert (name2, str(path2), zroot2) == ("moisesdb", "/tmp/moises", "")
    with pytest.raises(ValueError, match="Invalid --corpus-spec"):
        parse_corpus_spec("missing_colon")
