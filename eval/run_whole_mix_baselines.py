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
from training.triplet_cache import restore_rendered, save_rendered
from training.triplet_render import render_multi_corpus_pool


def main() -> None:
    drive_root = Path(os.environ.get("MS_COLAB_ROOT", "/content/drive/MyDrive/music-similarity/colab_run"))
    if drive_root.exists():
        configure_for_colab(drive_root)
    run_tag = os.environ.get("MS_RUN_TAG", "both_cross_factor_cross_section")
    triplets_dir = PATHS.data_dir / "triplets" / run_tag
    pool_path = triplets_dir / f"pool_{run_tag}.jsonl"
    audio_dir = Path(f"/content/_triplets_rendered/{run_tag}")

    # Restore persisted WAVs from Drive, render only what is missing, then persist once.
    tar_path = triplets_dir / "rendered_wavs.tar"
    n_restored = restore_rendered(tar_path, audio_dir)
    print(f"Restored {n_restored} members from {tar_path.name}")
    corpora = drive_root.parent / "music_storage"
    specs = {
        "musdb": (corpora / "musdb18hq.zip", "train"),
        "moisesdb": (corpora / "moisesdb.zip", "moisesdb/moisesdb_v0.1"),
    }
    ok, total = render_multi_corpus_pool(pool_path, specs, audio_dir)
    print(f"Rendered {ok}/{total} triplets")
    if n_restored == 0 or not tar_path.exists():
        print(f"Persisted {save_rendered(audio_dir, tar_path)} triplets -> {tar_path}")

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
