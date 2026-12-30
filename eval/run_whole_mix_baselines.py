"""One-command runner for whole-mix MERT + CLAP baselines on Colab rendered triplets."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from eval.embed_triplets import ClapEmbedder, embed_pool_whole_mix
from eval.triplet_accuracy import triplet_accuracy
from pipeline.config import MODEL, PATHS, configure_for_colab
from pipeline.mert_embed import MertEmbedder


def main() -> None:
    drive_root = Path(os.environ.get("MS_COLAB_ROOT", "/content/drive/MyDrive/music-similarity/colab_run"))
    if drive_root.exists():
        configure_for_colab(drive_root)
    run_tag = os.environ.get("MS_RUN_TAG", "both_cross_factor_cross_section")
    triplets_dir = PATHS.data_dir / "triplets" / run_tag
    pool_path = triplets_dir / f"pool_{run_tag}.jsonl"
    audio_dir = Path(f"/content/_triplets_rendered/{run_tag}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    triplets = [json.loads(line) for line in pool_path.open() if line.strip()]
    print(f"Running whole-mix baselines on {len(triplets)} triplets ({device})")

    for tag, enc in [
        ("whole_mix_mert", MertEmbedder(MODEL.mert_model, device=device)),
        ("whole_mix_clap", ClapEmbedder(device=device)),
    ]:
        mpath = triplets_dir / f"embed_manifest_{tag}.jsonl"
        rows, remapped = embed_pool_whole_mix(triplets, audio_dir, enc, mpath)
        pd.DataFrame(rows).to_parquet(triplets_dir / f"embeddings_{tag}.parquet")
        embs = {r["track_id"]: np.asarray(r["embedding"]) for r in rows}
        summary = triplet_accuracy(remapped, embs)
        print(f"\n{tag.upper()} (n={len(remapped)}):")
        for k, v in summary.items():
            print(f"  {k}: {v:.4f}")


if __name__ == "__main__":
    main()
