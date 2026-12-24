"""Inter-annotator agreement (Krippendorff's alpha) for the human similarity
ratings collected in Phase 2's annotation campaign. Reviewers will look for
this when the paper reports the gold-set filtering criteria.

Expects a long-format dataframe: triplet_id | annotator_id | rating
(rating is an ordinal similarity judgment, e.g. 1-5).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _reliability_matrix(df: pd.DataFrame) -> np.ndarray:
    """Rows = items (triplets), columns = annotators, NaN where unrated."""
    pivot = df.pivot_table(
        index="triplet_id", columns="annotator_id", values="rating", aggfunc="first"
    )
    return pivot.to_numpy(dtype=float)


_VALID_LEVELS = {"nominal", "ordinal", "interval", "ratio"}


def krippendorff_alpha(df: pd.DataFrame, level: str = "ordinal") -> float:
    """Krippendorff's alpha via the `krippendorff` package."""
    import krippendorff as kd

    if level not in _VALID_LEVELS:
        raise ValueError(
            f"Invalid level_of_measurement {level!r}; expected one of {sorted(_VALID_LEVELS)}"
        )
    if df.empty:
        return float("nan")

    matrix = _reliability_matrix(df)  # (items, annotators)
    if matrix.size == 0 or matrix.shape[1] < 2:
        return float("nan")

    non_nan_per_item = np.sum(~np.isnan(matrix), axis=1)
    overlapping = matrix[non_nan_per_item >= 2]
    if overlapping.size == 0:
        return float("nan")

    valid_vals = overlapping[~np.isnan(overlapping)]
    if np.unique(valid_vals).size < 2:
        return 1.0

    return float(kd.alpha(reliability_data=matrix.T, level_of_measurement=level))


def filter_high_agreement(
    df: pd.DataFrame, min_annotators: int = 3, max_std: float = 1.0
) -> pd.DataFrame:
    """Gold-set filter: keep triplets with enough raters and low rating
    spread (annotators broadly agree)."""
    stats = df.groupby("triplet_id")["rating"].agg(["count", "std"])
    keep_ids = stats[(stats["count"] >= min_annotators) & (stats["std"] <= max_std)].index
    return df[df["triplet_id"].isin(keep_ids)]


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ratings", type=Path, required=True, help="csv: triplet_id,annotator_id,rating")
    parser.add_argument("--level", default="ordinal", choices=["ordinal", "nominal"])
    args = parser.parse_args()

    df = pd.read_csv(args.ratings)
    alpha = krippendorff_alpha(df, level=args.level)
    print(f"Krippendorff's alpha ({args.level}): {alpha:.4f}")

    gold = filter_high_agreement(df)
    print(f"Gold-set triplets (>=3 raters, std<=1.0): {gold['triplet_id'].nunique()}")


if __name__ == "__main__":
    main()
