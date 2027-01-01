"""Generate publication-quality vector figures for the arXiv paper.

Reads synced Drive manifests when available (falls back to recorded benchmark
numbers) so re-running after new baselines immediately updates the figures.

Usage:
    uv run --no-sync --with matplotlib python paper/make_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from eval.embed_triplets import _manifest_to_rows
from eval.triplet_accuracy import triplet_accuracy

OUT_DIR = Path(__file__).resolve().parent / "figures"
DRIVE_TRIPLETS = Path(
    "/Users/arnav/Library/CloudStorage/GoogleDrive-arnavd543@gmail.com"
    "/My Drive/music-similarity/colab_run/data/triplets/both_cross_factor_cross_section"
)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 200,
})


def make_disentanglement_figure() -> None:
    """3-panel inter-aspect Pearson correlation heatmap (4,869 Jamendo tracks)."""
    aspects = ["Rhythm", "Melody", "Timbre", "Vocal"]

    # Verified on 4,869 MTG-Jamendo tracks (n_pairs=2000, seed=42)
    infonce = np.array([
        [1.000, 0.070, 0.267, 0.100],
        [0.070, 1.000, 0.678, 0.122],
        [0.267, 0.678, 1.000, 0.309],
        [0.100, 0.122, 0.309, 1.000],
    ])
    # Naive stem exclusion ablation (timbre_head_no_pitched.pt: drums+vocals only)
    no_pitched = np.array([
        [1.000, 0.075, 0.620, 0.040],
        [0.075, 1.000, 0.139, 0.178],
        [0.620, 0.139, 1.000, 0.407],
        [0.040, 0.178, 0.407, 1.000],
    ])
    # Circle Loss heads (all 4 stems for timbre; n_pairs=2000, seed=42)
    circle = np.array([
        [1.000, 0.078, 0.259, 0.077],
        [0.078, 1.000, 0.567, 0.087],
        [0.259, 0.567, 1.000, 0.329],
        [0.077, 0.087, 0.329, 1.000],
    ])

    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.0), constrained_layout=True)
    panels = [
        ("InfoNCE (Baseline)", infonce),
        ("Stem Exclusion (Ablation)", no_pitched),
        ("Circle Loss (Ours)", circle),
    ]
    im = None
    for ax, (title, mat) in zip(axes, panels):
        im = ax.imshow(mat, vmin=0.0, vmax=1.0, cmap="YlGnBu")
        ax.set_xticks(range(4), aspects, rotation=25, ha="right")
        ax.set_yticks(range(4), aspects)
        ax.set_title(title, pad=6)
        for i in range(4):
            for j in range(4):
                val = mat[i, j]
                color = "white" if val > 0.55 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontsize=8)

    cbar = fig.colorbar(im, ax=axes, shrink=0.82, pad=0.02)
    cbar.set_label("Inter-Aspect Cosine Correlation (Pearson r)")
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"fig1_disentanglement.{ext}", bbox_inches="tight")
    plt.close(fig)


def _load_manifest_summary(fname: str) -> dict[str, float] | None:
    p = DRIVE_TRIPLETS / fname
    if not p.exists():
        return None
    rows, remapped = _manifest_to_rows(p)
    if not remapped:
        return None
    # score every model on the same 1,485 triplets (15 skipped due to missing stems)
    _, ref = _manifest_to_rows(DRIVE_TRIPLETS / "embed_manifest_raw.jsonl")
    ref_ids = {t["triplet_id"] for t in ref}
    remapped = [t for t in remapped if t["triplet_id"] in ref_ids]
    keep = {t[f"{r}_track_id"] for t in remapped for r in ("anchor", "positive", "negative")}
    embs = {r["track_id"]: np.asarray(r["embedding"]) for r in rows if r["track_id"] in keep}
    return triplet_accuracy(remapped, embs)


def make_benchmark_figure() -> None:
    """Grouped bar chart of triplet accuracy across factors and corpora."""
    series: list[tuple[str, dict[str, float], str]] = []
    candidates = [
        ("Whole-Mix CLAP", "embed_manifest_whole_mix_clap.jsonl", "#9e9e9e"),
        ("Whole-Mix MERT", "embed_manifest_whole_mix_mert.jsonl", "#78909c"),
        ("Stem-Routed MERT (Raw)", "embed_manifest_raw.jsonl", "#42a5f5"),
        ("Stem + InfoNCE", "embed_manifest.jsonl", "#1e88e5"),
        ("Stem + Circle Loss", "embed_manifest_circle.jsonl", "#0d47a1"),
    ]
    recorded_fallback = {
        "Whole-Mix CLAP": {
            "overall": 0.6411, "factor:rhythm": 0.4233, "factor:melody": 0.7309,
            "factor:timbre": 0.7651, "corpus:musdb": 0.6416, "corpus:moisesdb": 0.6409,
        },
        "Whole-Mix MERT": {
            "overall": 0.7158, "factor:rhythm": 0.4233, "factor:melody": 0.7751,
            "factor:timbre": 0.9438, "corpus:musdb": 0.7123, "corpus:moisesdb": 0.7173,
        },
        "Stem-Routed MERT (Raw)": {
            "overall": 0.9630, "factor:rhythm": 0.9980, "factor:melody": 0.9980,
            "factor:timbre": 0.8936, "corpus:musdb": 0.9498, "corpus:moisesdb": 0.9685,
        },
        "Stem + InfoNCE": {
            "overall": 0.9953, "factor:rhythm": 0.9959, "factor:melody": 1.0000,
            "factor:timbre": 0.9900, "corpus:musdb": 0.9932, "corpus:moisesdb": 0.9962,
        },
        "Stem + Circle Loss": {
            "overall": 0.9966, "factor:rhythm": 0.9980, "factor:melody": 0.9980,
            "factor:timbre": 0.9940, "corpus:musdb": 0.9954, "corpus:moisesdb": 0.9971,
        },
    }
    for label, fname, color in candidates:
        s = _load_manifest_summary(fname) or recorded_fallback[label]
        series.append((label, s, color))

    metrics = [
        ("overall", "Overall"),
        ("factor:rhythm", "Rhythm\n(xfac)"),
        ("factor:melody", "Melody\n(xfac)"),
        ("factor:timbre", "Timbre\n(xsec)"),
        ("corpus:musdb", "MUSDB18-HQ"),
        ("corpus:moisesdb", "MoisesDB"),
    ]

    x = np.arange(len(metrics))
    width = 0.78 / max(1, len(series))
    fig, ax = plt.subplots(figsize=(8.6, 3.3), constrained_layout=True)

    for idx, (label, s, color) in enumerate(series):
        offset = (idx - (len(series) - 1) / 2) * width
        vals = [100.0 * s.get(k, 0.0) for k, _ in metrics]
        bars = ax.bar(x + offset, vals, width * 0.92, label=label, color=color, edgecolor="white", linewidth=0.5)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.5,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
                rotation=0 if len(series) <= 3 else 90,
            )

    min_val = min(100.0 * s.get(k, 1.0) for _, s, _ in series for k, _ in metrics)
    ax.set_ylim(max(0.0, min(80.0, min_val - 8.0)), 104.5)
    ax.set_ylabel("Triplet Accuracy (%)")
    ax.set_xticks(x, [lbl for _, lbl in metrics])
    ax.axhline(50.0, color="#b71c1c", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, ncol=min(3, len(series)), loc="lower center", bbox_to_anchor=(0.5, 1.02))

    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"fig2_benchmark.{ext}", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    make_disentanglement_figure()
    make_benchmark_figure()
    print(f"Wrote figures to {OUT_DIR}")


if __name__ == "__main__":
    main()
