"""Inter-aspect similarity correlation -- the disentanglement/collapse
check documented in README.md ("Disentanglement verified: inter-aspect
similarity correlations 0.08-0.66"). For N random track pairs, computes
each aspect's cosine similarity, then the Pearson correlation between each
pair of aspects' similarity scores across those pairs. >0.9 between two
aspects would mean they've collapsed together; the baseline is
melody-timbre at 0.66 (the closest pair, since timbre currently pools all
stems including the ones melody also uses) -- this module exists to
re-check that number against ablation variants (e.g. timbre excluding the
pitched stems it shares with melody).
"""

from __future__ import annotations

import random

import numpy as np
import pandas as pd


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a = a / (np.linalg.norm(a) + 1e-8)
    b = b / (np.linalg.norm(b) + 1e-8)
    return float(a @ b)


def aspect_correlation(
    aspect_df: pd.DataFrame, aspects: list[str], n_pairs: int = 1000, seed: int = 0
) -> pd.DataFrame:
    """aspect_df: one row per track_id, one column per aspect holding its
    embedding (list[float] or np.ndarray) -- matches the aspect table
    pipeline/qdrant_index.py expects (built in the notebook's Section 10 /
    the ablation cell). Returns a len(aspects) x len(aspects) Pearson
    correlation matrix of per-pair cosine similarities across aspects."""
    rng = random.Random(seed)
    track_ids = aspect_df["track_id"].tolist()
    if len(track_ids) < 2:
        raise ValueError("need at least 2 tracks to sample pairs")
    pairs = [tuple(rng.sample(track_ids, 2)) for _ in range(n_pairs)]

    by_track = aspect_df.set_index("track_id")
    # one dict per pair (row-oriented), not one list per aspect
    # (column-oriented) -- aspects skip independently per pair (missing
    # stems), so column lists end up different lengths and pd.DataFrame
    # rejects them; row-oriented dicts let pandas fill gaps with NaN and
    # .corr() already does pairwise-complete correlation over those.
    rows: list[dict[str, float]] = []
    for a, b in pairs:
        row_a, row_b = by_track.loc[a], by_track.loc[b]
        row: dict[str, float] = {}
        for aspect in aspects:
            va, vb = row_a.get(aspect), row_b.get(aspect)
            # missing aspects surface as NaN (float scalar), not None, once
            # aspect_df has gone through pd.DataFrame() -- a plain `is None`
            # check misses that case and np.asarray(NaN) crashes matmul
            if not isinstance(va, (list, np.ndarray)) or not isinstance(vb, (list, np.ndarray)):
                continue
            row[aspect] = cosine_sim(np.asarray(va), np.asarray(vb))
        rows.append(row)

    return pd.DataFrame(rows).corr()
