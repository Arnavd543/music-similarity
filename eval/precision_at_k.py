"""Retrieval precision@k against MTG-Jamendo tags: instrument tags validate
the timbre axis, genre/mood tags validate the others. No human labels
needed -- this is a proxy metric that's cheap to run at scale and is what
the ablation table (raw whole-mix MERT vs per-stem MERT vs trained heads)
is built from.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


def build_tag_index(metadata_tsv: Path) -> dict[str, set[str]]:
    """Manual TSV parse: MTG-Jamendo rows have a variable number of tag
    fields after DURATION, which pandas/DictReader silently truncate to the
    first tag -- that would quietly corrupt every precision@k number."""
    import csv

    tag_index: dict[str, set[str]] = {}
    with metadata_tsv.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader)
        n_fixed = header.index("TAGS") if "TAGS" in header else len(header) - 1
        id_col = header.index("TRACK_ID")
        for fields in reader:
            if not fields:
                continue
            track_id = fields[id_col].replace("track_", "")
            tag_index[track_id] = {t for t in fields[n_fixed:] if t}
    return tag_index


def knn(query_id: str, embeddings: dict[str, np.ndarray], k: int) -> list[str]:
    if k <= 0 or len(embeddings) <= 1:
        return []
    other_ids = [tid for tid in embeddings if tid != query_id]
    if not other_ids:
        return []
    q = np.asarray(embeddings[query_id], dtype=np.float32)
    q = q / (np.linalg.norm(q) + 1e-8)
    mat = np.stack([np.asarray(embeddings[tid], dtype=np.float32) for tid in other_ids], axis=0)
    mat = mat / (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-8)
    sims = mat @ q
    eff_k = min(k, len(other_ids))
    top_idx = np.argpartition(sims, -eff_k)[-eff_k:]
    top_idx = top_idx[np.argsort(-sims[top_idx], kind="stable")]
    return [other_ids[i] for i in top_idx]


def precision_at_k(
    embeddings: dict[str, np.ndarray],
    tag_index: dict[str, set[str]],
    k: int = 10,
    n_queries: int | None = None,
    seed: int = 42,
    batch_size: int = 256,
) -> float:
    """A retrieved track counts as relevant if it shares >=1 tag with the
    query. This is a coarse proxy (exact match on tag sets would be too
    strict) but scales to thousands of queries with zero human labeling."""
    track_ids = list(embeddings.keys())
    if len(track_ids) <= 1 or k <= 0:
        return float("nan")

    id_to_idx = {tid: i for i, tid in enumerate(track_ids)}
    query_ids = [tid for tid in track_ids if tid in tag_index and tag_index[tid]]
    if not query_ids:
        return float("nan")

    if n_queries:
        rng = np.random.default_rng(seed)
        query_ids = list(rng.choice(query_ids, size=min(n_queries, len(query_ids)), replace=False))

    M = np.stack([np.asarray(embeddings[tid], dtype=np.float32) for tid in track_ids], axis=0)
    M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-8)
    eff_k = min(k, len(track_ids) - 1)

    precisions = []
    for start in range(0, len(query_ids), batch_size):
        q_batch = query_ids[start : start + batch_size]
        q_indices = np.array([id_to_idx[qid] for qid in q_batch], dtype=np.intp)
        sims = M[q_indices] @ M.T
        sims[np.arange(len(q_indices)), q_indices] = -np.inf
        top_idx = np.argpartition(sims, -eff_k, axis=1)[:, -eff_k:]
        for row_i, qid in enumerate(q_batch):
            q_tags = tag_index[qid]
            neighbors = [track_ids[j] for j in top_idx[row_i]]
            relevant = sum(1 for nid in neighbors if tag_index.get(nid, set()) & q_tags)
            precisions.append(relevant / k)

    return float(np.mean(precisions)) if precisions else float("nan")


def ablation_table(
    variants: dict[str, dict[str, np.ndarray]], tag_index: dict[str, set[str]], k: int = 10
) -> pd.DataFrame:
    """variants: {"raw_whole_mix_mert": {track_id: vec}, "per_stem_mert": {...},
    "trained_heads": {...}} -> the ablation table from the plan (§Phase 2 eval item 3)."""
    rows = []
    for name, embeddings in variants.items():
        p = precision_at_k(embeddings, tag_index, k=k)
        rows.append({"variant": name, f"precision@{k}": p})
    return pd.DataFrame(rows)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--n-queries", type=int, default=500)
    args = parser.parse_args()

    tag_index = build_tag_index(args.metadata)
    df = pd.read_parquet(args.embeddings)
    embeddings = {str(row["track_id"]): np.asarray(row["embedding"]) for _, row in df.iterrows()}

    p = precision_at_k(embeddings, tag_index, k=args.k, n_queries=args.n_queries)
    print(f"precision@{args.k}: {p:.4f}")


if __name__ == "__main__":
    main()
