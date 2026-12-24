"""Embed rendered triplet audio (training/triplet_render.py output) through
frozen MERT + the trained AspectHeads, producing the (track_id, embedding)
parquet that eval/triplet_accuracy.py scores machine baselines against.

GPU-bound (Demucs + MERT per clip, unlike triplet_render.py which is
CPU-only) -- meant to run on Colab, not laptop CPU.

Anchor/positive/negative each get a synthetic track_id
(f"{triplet_id}::{role}") since the pool's own track_id fields aren't 1:1
with rendered audio (positive_track_id is a recipe description, not a real
song id). A remapped copy of the pool jsonl carries those same synthetic
ids as anchor/positive/negative_track_id, so eval/triplet_accuracy.py's
plain track_id join works against it unmodified.

Prerequisite on Colab: rhythm_head.pt / melody_head.pt / timbre_head.pt are
gitignored (*.pt) and were never committed, so `git pull` will NOT bring
them over -- copy them from the laptop (e.g. via Drive) before running this.

Usage (Colab):
    python -m eval.embed_triplets \
        --pool data/triplets/pool_pilot.jsonl \
        --audio-dir data/triplets/audio_pilot \
        --checkpoints-dir . \
        --out-embeddings data/triplets/embeddings_pilot.parquet \
        --out-triplets data/triplets/pool_pilot_remapped.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import tempfile
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

from pipeline.colab_pipeline import process_one_track
from pipeline.config import ASPECT_STEM_MAP
from training.aspect_heads import AspectHead

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

ROLES = ("anchor", "positive", "negative")


def load_heads(
    checkpoints_dir: Path, factors: set[str], checkpoint_names: dict[str, str] | None = None
) -> dict[str, AspectHead]:
    """checkpoint_names: {factor: filename} to load an ablation variant
    (e.g. {"timbre": "timbre_head_no_pitched.pt"}) instead of the default
    "{factor}_head.pt" -- the deployed checkpoints are never touched."""
    heads = {}
    for factor in factors:
        name = (checkpoint_names or {}).get(factor, f"{factor}_head.pt")
        head = AspectHead()
        head.load_state_dict(torch.load(checkpoints_dir / name, map_location="cpu"))
        head.eval()
        heads[factor] = head
    return heads


def project(
    stem_embeddings: dict[str, list[float]],
    factor: str,
    head: AspectHead,
    stems_override: list[str] | None = None,
) -> list[float]:
    stems = stems_override or ASPECT_STEM_MAP[factor]
    available = [torch.tensor(stem_embeddings[s]) for s in stems if s in stem_embeddings]
    if not available:
        raise ValueError(f"none of {stems} present for factor={factor}")
    pooled = torch.stack(available, dim=0).mean(dim=0)
    with torch.no_grad():
        return head(pooled.unsqueeze(0)).squeeze(0).tolist()


def pool_raw(
    stem_embeddings: dict[str, list[float]], factor: str, stems_override: list[str] | None = None
) -> list[float]:
    """Same stem pooling as project(), but skips the trained head entirely
    -- raw MERT features, no learned projection. Baseline to check whether
    triplet_accuracy on the rendered benchmark reflects learned
    disentanglement or a same-recording-vs-different-recording artifact
    (positives share literal audio with the anchor's own recording; if raw,
    untrained embeddings score just as high as the trained heads, the
    benchmark isn't measuring what it's supposed to -- see CLAUDE.md,
    Paper track state, July 23 pilot numbers)."""
    stems = stems_override or ASPECT_STEM_MAP[factor]
    available = [torch.tensor(stem_embeddings[s]) for s in stems if s in stem_embeddings]
    if not available:
        raise ValueError(f"none of {stems} present for factor={factor}")
    return torch.stack(available, dim=0).mean(dim=0).tolist()


def _load_completed_ids(manifest_path: Path) -> set[str]:
    if not manifest_path.exists():
        return set()
    done = set()
    for line in manifest_path.open():
        line = line.strip()
        if not line:
            continue
        try:
            done.add(json.loads(line)["triplet_id"])
        except (json.JSONDecodeError, KeyError):
            continue  # partial write from a crashed session; skip, will be retried
    return done


def _manifest_to_rows(manifest_path: Path) -> tuple[list[dict], list[dict]]:
    emb_rows: list[dict] = []
    remapped: list[dict] = []
    for line in manifest_path.open():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
            embeddings = row.pop("embeddings")
        except (json.JSONDecodeError, KeyError):
            continue
        for role in ROLES:
            emb_rows.append({"track_id": row[f"{role}_track_id"], "embedding": embeddings[role]})
        remapped.append(row)
    return emb_rows, remapped


def embed_pool(
    triplets: list[dict],
    audio_dir: Path,
    heads: dict[str, AspectHead] | None,
    demucs_model,
    embedder,
    device: str,
    manifest_path: Path | None = None,
    stems_overrides: dict[str, list[str]] | None = None,
) -> tuple[list[dict], list[dict]]:
    """manifest_path (optional): append one JSON line per completed triplet
    (recipe + its 3 embeddings) as soon as it finishes, and skip triplets
    already present there on start -- a crash/disconnect partway through
    only loses whatever wasn't flushed yet, not the whole run.

    heads=None runs the raw-pooled-MERT baseline (pool_raw) instead of the
    trained heads' projection (project) -- see pool_raw's docstring.

    stems_overrides: {factor: stem_list} to pool a different stem set than
    config.ASPECT_STEM_MAP's default for that factor -- ablations only,
    e.g. {"timbre": ["drums", "vocals"]}."""
    scratch = Path(tempfile.mkdtemp(prefix="embed_triplets_"))

    done_ids: set[str] = set()
    emb_rows: list[dict] = []
    remapped: list[dict] = []
    if manifest_path and manifest_path.exists():
        done_ids = _load_completed_ids(manifest_path)
        emb_rows, remapped = _manifest_to_rows(manifest_path)
        if done_ids:
            log.info("Resuming: %d/%d triplets already in manifest", len(done_ids), len(triplets))

    pending = [t for t in triplets if t["triplet_id"] not in done_ids]

    for t in tqdm(pending, desc="embedding", unit="triplet"):
        head = heads[t["factor"]] if heads is not None else None
        override = (stems_overrides or {}).get(t["factor"])
        tdir = audio_dir / t["triplet_id"]
        ids = {}
        role_embeddings = {}
        ok = True
        for role in ROLES:
            wav_path = tdir / f"{role}.wav"
            if not wav_path.exists():
                log.warning("Missing %s, skipping triplet %s", wav_path, t["triplet_id"])
                ok = False
                break
            row = process_one_track(wav_path, demucs_model, embedder, scratch, device)
            try:
                emb = (
                    project(row["embeddings"], t["factor"], head, stems_override=override)
                    if head is not None
                    else pool_raw(row["embeddings"], t["factor"], stems_override=override)
                )
            except ValueError as e:
                log.warning("Skipping triplet %s: %s", t["triplet_id"], e)
                ok = False
                break
            key = f"{t['triplet_id']}::{role}"
            role_embeddings[role] = emb
            ids[role] = key
        if not ok:
            continue

        nt = dict(t)
        nt["anchor_track_id"] = ids["anchor"]
        nt["positive_track_id"] = ids["positive"]
        nt["negative_track_id"] = ids["negative"]
        for role in ROLES:
            emb_rows.append({"track_id": ids[role], "embedding": role_embeddings[role]})
        remapped.append(nt)

        if manifest_path:
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            with manifest_path.open("a") as f:
                out = dict(nt)
                out["embeddings"] = role_embeddings
                f.write(json.dumps(out) + "\n")

    return emb_rows, remapped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--audio-dir", type=Path, required=True)
    parser.add_argument("--checkpoints-dir", type=Path, default=Path("."))
    parser.add_argument("--out-embeddings", type=Path, required=True)
    parser.add_argument("--out-triplets", type=Path, required=True)
    parser.add_argument("--demucs-model", default="htdemucs")
    parser.add_argument(
        "--raw-baseline", action="store_true",
        help="skip the trained heads -- score raw pooled MERT embeddings instead "
             "(diagnostic: see pool_raw's docstring)",
    )
    args = parser.parse_args()

    from demucs.pretrained import get_model

    from pipeline.config import MODEL
    from pipeline.mert_embed import MertEmbedder

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("Loading Demucs + MERT on %s", device)
    demucs_model = get_model(args.demucs_model)
    demucs_model.to(device)
    demucs_model.eval()
    embedder = MertEmbedder(MODEL.mert_model, device=device)

    triplets = [json.loads(line) for line in args.pool.open() if line.strip()]
    heads = None if args.raw_baseline else load_heads(args.checkpoints_dir, {t["factor"] for t in triplets})

    manifest_name = "embed_manifest_raw.jsonl" if args.raw_baseline else "embed_manifest.jsonl"
    manifest_path = args.out_embeddings.parent / manifest_name
    emb_rows, remapped = embed_pool(triplets, args.audio_dir, heads, demucs_model, embedder, device, manifest_path)

    args.out_embeddings.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(emb_rows).to_parquet(args.out_embeddings)
    log.info("Wrote %d embeddings to %s", len(emb_rows), args.out_embeddings)

    with args.out_triplets.open("w") as f:
        for nt in remapped:
            f.write(json.dumps(nt) + "\n")
    log.info("Wrote %d remapped triplets to %s", len(remapped), args.out_triplets)


if __name__ == "__main__":
    main()
