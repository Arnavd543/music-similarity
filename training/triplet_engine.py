"""Paper-track: factor-controlled triplet generation from real multitrack
stems (MoisesDB / MUSDB18-HQ / Slakh2100), not generated audio.

This is the benchmark's core artifact and doubles as the head-training
data generator for Phase 2. Each triplet is (anchor, positive, negative)
for one factor, built by *real* stem manipulation:

  - rhythm-positive:   swap vocals/other for a different song's vocals/other,
                        keep the anchor's drums+bass (rhythm section) intact
                        -> positive should still sound rhythmically similar
                        to the anchor. Bass stays with the drums because it's
                        rhythmically locked to them in real mixes (kick-bass
                        interlock, walking bass); swapping it independently
                        clashes against the anchor's actual groove regardless
                        of tempo match.
  - melody-positive:   swap drums/vocals for a different song's drums/vocals,
                        keep the anchor's bass+other (the melody-carrying
                        stems per ASPECT_STEM_MAP) intact -> positive should
                        still sound melodically similar to the anchor.
                        (Originally tempo-warp-only; replaced July 24 after
                        a raw-untrained-MERT diagnostic showed 0pt gap over
                        trained heads -- MERT features are mean-pooled over
                        time, so tempo-warping barely perturbs them,
                        regardless of learned disentanglement. Stem
                        substitution actually changes the measurable
                        features while still preserving true melodic
                        content, mirroring the rhythm-positive fix.)
  - timbre-positive:   same instrumentation/sample set, different song
                        section (so pitch/rhythm differ but timbre doesn't).

Manipulation strength is parameterized (`difficulty`) so the benchmark has
graded tiers -- a differentiator over MERIT's binary triplets.
"""

from __future__ import annotations

import json
import logging
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from pipeline.config import PATHS

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

FACTORS = ["rhythm", "melody", "timbre"]
DIFFICULTY_TIERS = ["easy", "medium", "hard"]
NEGATIVE_MODES = ("unrelated", "cross_factor")

# How strongly each tier perturbs the non-target stems -- larger = more
# aggressive substitution/warping, i.e. a *harder* discrimination task.
TIER_STRENGTH = {"easy": 0.3, "medium": 0.6, "hard": 0.9}


@dataclass
class Triplet:
    triplet_id: str
    factor: str
    difficulty: str
    anchor_track_id: str
    positive_track_id: str
    positive_recipe: str  # how the positive was constructed, for provenance
    negative_track_id: str
    source_corpus: str  # moisesdb | musdb18hq | slakh2100
    donor_track_id: str | None = None  # rhythm/melody triplets: source of swapped stems
    negative_mode: str = "unrelated"  # unrelated | cross_factor

    def to_json(self) -> str:
        return json.dumps(asdict(self))


def list_multitrack_songs(corpus_dir: Path, zip_root: str = "") -> list[str]:
    """Each subdirectory of corpus_dir is treated as one song with its own
    stem files (corpus-specific stem-folder conventions are normalized
    upstream by a per-corpus loader; this module only needs song IDs).
    Accepts either an extracted directory or a .zip archive."""
    if corpus_dir.suffix.lower() == ".zip":
        from training.triplet_render import SongSource

        return SongSource(corpus_dir, zip_root=zip_root).list_songs()
    return sorted(p.name for p in corpus_dir.iterdir() if p.is_dir())


def _build_swap_triplet(
    factor: str,
    keep_label: str,
    keep_desc: str,
    swap_label: str,
    swap_desc: str,
    anchor_id: str,
    donor_id: str,
    negative_id: str,
    difficulty: str,
    source_corpus: str = "moisesdb",
    negative_mode: str = "unrelated",
) -> Triplet:
    if negative_mode not in NEGATIVE_MODES:
        raise ValueError(f"Unsupported negative_mode={negative_mode!r}; expected one of {NEGATIVE_MODES}")
    recipe = (
        f"keep anchor {keep_desc}; replace {swap_desc} with "
        f"donor={donor_id}'s {swap_desc} at strength={TIER_STRENGTH[difficulty]}"
    )
    if negative_mode == "cross_factor":
        # Hard negative swaps roles: donor's target stems + anchor's non-target stems,
        # so both positive and negative share literal anchor audio/mastering.
        triplet_id = f"{factor}_{anchor_id}_{donor_id}_xfac_{difficulty}"
        neg_track_id = f"{donor_id}+{keep_label}__{anchor_id}+{swap_label}"
        recipe += "; hard negative swaps donor target stems with anchor non-target stems"
    else:
        triplet_id = f"{factor}_{anchor_id}_{donor_id}_{negative_id}_{difficulty}"
        neg_track_id = negative_id
    return Triplet(
        triplet_id=triplet_id,
        factor=factor,
        difficulty=difficulty,
        anchor_track_id=anchor_id,
        positive_track_id=f"{anchor_id}+{keep_label}__{donor_id}+{swap_label}",
        positive_recipe=recipe,
        negative_track_id=neg_track_id,
        source_corpus=source_corpus,
        donor_track_id=donor_id,
        negative_mode=negative_mode,
    )


def build_rhythm_triplet(
    anchor_id: str,
    donor_id: str,
    negative_id: str,
    difficulty: str,
    source_corpus: str = "moisesdb",
    negative_mode: str = "unrelated",
) -> Triplet:
    return _build_swap_triplet(
        "rhythm", "drums_bass", "drums+bass (rhythm section)",
        "vocals_other", "vocals/other",
        anchor_id, donor_id, negative_id, difficulty,
        source_corpus=source_corpus, negative_mode=negative_mode,
    )


def build_melody_triplet(
    anchor_id: str,
    donor_id: str,
    negative_id: str,
    difficulty: str,
    source_corpus: str = "moisesdb",
    negative_mode: str = "unrelated",
) -> Triplet:
    return _build_swap_triplet(
        "melody", "bass_other", "bass+other (melody-carrying stems)",
        "drums_vocals", "drums/vocals",
        anchor_id, donor_id, negative_id, difficulty,
        source_corpus=source_corpus, negative_mode=negative_mode,
    )


def build_timbre_triplet(
    anchor_id: str,
    negative_id: str,
    difficulty: str,
    source_corpus: str = "moisesdb",
) -> Triplet:
    recipe = f"same instrumentation, disjoint section, section-gap strength={TIER_STRENGTH[difficulty]}"
    return Triplet(
        triplet_id=f"timbre_{anchor_id}_{negative_id}_{difficulty}",
        factor="timbre",
        difficulty=difficulty,
        anchor_track_id=anchor_id,
        positive_track_id=f"{anchor_id}+section2",
        positive_recipe=recipe,
        negative_track_id=negative_id,
        source_corpus=source_corpus,
        negative_mode="unrelated",
    )


def generate_triplet_pool(
    song_ids: list[str],
    n_per_factor: int = 2000,
    seed: int = 42,
    source_corpus: str = "moisesdb",
    negative_mode: str = "unrelated",
) -> list[Triplet]:
    if negative_mode not in NEGATIVE_MODES:
        raise ValueError(f"Unsupported negative_mode={negative_mode!r}; expected one of {NEGATIVE_MODES}")
    if len(song_ids) < 3:
        raise ValueError(f"Need at least 3 distinct songs to build triplets, got {len(song_ids)}")

    rng = random.Random(seed)
    triplets: list[Triplet] = []
    seen_ids: set[str] = set()
    max_attempts = max(n_per_factor * 20, 1000)

    for factor in FACTORS:
        count = 0
        attempts = 0
        while count < n_per_factor and attempts < max_attempts:
            attempts += 1
            anchor_id, donor_id, negative_id = rng.sample(song_ids, 3)
            difficulty = rng.choice(DIFFICULTY_TIERS)
            if factor == "rhythm":
                t = build_rhythm_triplet(
                    anchor_id, donor_id, negative_id, difficulty,
                    source_corpus=source_corpus, negative_mode=negative_mode,
                )
            elif factor == "melody":
                t = build_melody_triplet(
                    anchor_id, donor_id, negative_id, difficulty,
                    source_corpus=source_corpus, negative_mode=negative_mode,
                )
            else:
                t = build_timbre_triplet(
                    anchor_id, negative_id, difficulty, source_corpus=source_corpus
                )
            if t.triplet_id in seen_ids:
                continue
            seen_ids.add(t.triplet_id)
            triplets.append(t)
            count += 1
        if count < n_per_factor:
            log.warning(
                "Exhausted unique %s triplets after %d attempts (%d/%d generated)",
                factor, attempts, count, n_per_factor,
            )

    return triplets


def generate_multi_corpus_pool(
    corpora: dict[str, list[str]],
    n_per_factor: int = 2000,
    seed: int = 42,
    negative_mode: str = "unrelated",
) -> list[Triplet]:
    """Generate a combined triplet pool across multiple multitrack corpora
    (e.g. {'musdb': [...], 'moisesdb': [...]}), splitting n_per_factor
    proportionally by corpus song count. Prefixes triplet_ids with the corpus
    name when >1 corpus is provided to prevent cross-corpus ID collisions."""
    if not corpora:
        raise ValueError("corpora must be a non-empty mapping of corpus_name -> song_ids")
    total_songs = sum(len(ids) for ids in corpora.values())
    if total_songs == 0:
        raise ValueError("corpora contains no songs")

    corpus_names = list(corpora)
    allocations: dict[str, int] = {}
    remaining = n_per_factor
    for i, name in enumerate(corpus_names):
        if i == len(corpus_names) - 1:
            alloc = remaining
        else:
            alloc = max(1, round(n_per_factor * len(corpora[name]) / total_songs)) if n_per_factor >= len(corpus_names) else round(n_per_factor * len(corpora[name]) / total_songs)
            alloc = min(alloc, remaining)
        allocations[name] = alloc
        remaining -= alloc

    combined: list[Triplet] = []
    prefix_ids = len(corpus_names) > 1
    for idx, name in enumerate(corpus_names):
        n_c = allocations[name]
        if n_c <= 0:
            continue
        sub = generate_triplet_pool(
            corpora[name],
            n_per_factor=n_c,
            seed=seed + idx * 1009,
            source_corpus=name,
            negative_mode=negative_mode,
        )
        if prefix_ids:
            for t in sub:
                t.triplet_id = f"{name}__{t.triplet_id}"
        combined.extend(sub)
    return combined


def parse_corpus_spec(spec: str) -> tuple[str, Path, str]:
    """Parse 'corpus:path[:zip_root]' CLI spec into (corpus, Path, zip_root)."""
    parts = spec.split(":", 2)
    if len(parts) < 2 or not parts[0] or not parts[1]:
        raise ValueError(f"Invalid --corpus-spec {spec!r}; expected 'corpus:path[:zip_root]'")
    return parts[0], Path(parts[1]), parts[2] if len(parts) == 3 else ""


def save_pool(triplets: list[Triplet], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for t in triplets:
            f.write(t.to_json() + "\n")
    log.info("Wrote %d triplets to %s", len(triplets), out_path)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", type=Path,
                        help="extracted corpus dir or .zip archive (single-corpus mode)")
    parser.add_argument("--corpus-spec", action="append", default=[],
                        help="repeatable 'corpus:path[:zip_root]' for multi-corpus pools "
                             "(e.g. musdb:music_storage/musdb18hq.zip:train)")
    parser.add_argument("--n-per-factor", type=int, default=2000)
    parser.add_argument("--out", type=Path, default=PATHS.data_dir / "triplets" / "pool.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--zip-root", default="",
                        help="'train' for MUSDB18-HQ zip, 'moisesdb/moisesdb_v0.1' for MoisesDB zip")
    parser.add_argument("--corpus", default="moisesdb",
                        help="source corpus label written into each triplet (e.g. moisesdb, musdb, musdb18hq)")
    parser.add_argument("--negative-mode", choices=list(NEGATIVE_MODES), default="unrelated",
                        help="'unrelated' (default) or 'cross_factor' (hard negatives sharing anchor non-target stems)")
    args = parser.parse_args()

    if args.corpus_spec:
        corpora: dict[str, list[str]] = {}
        for spec in args.corpus_spec:
            name, path, zroot = parse_corpus_spec(spec)
            songs = list_multitrack_songs(path, zip_root=zroot)
            log.info("Found %d multitrack songs in %s (%s)", len(songs), path, name)
            corpora[name] = songs
        triplets = generate_multi_corpus_pool(
            corpora, n_per_factor=args.n_per_factor, seed=args.seed, negative_mode=args.negative_mode
        )
    else:
        if args.corpus_dir is None:
            parser.error("either --corpus-dir or --corpus-spec is required")
        song_ids = list_multitrack_songs(args.corpus_dir, zip_root=args.zip_root)
        log.info("Found %d multitrack songs in %s", len(song_ids), args.corpus_dir)
        triplets = generate_triplet_pool(
            song_ids,
            n_per_factor=args.n_per_factor,
            seed=args.seed,
            source_corpus=args.corpus,
            negative_mode=args.negative_mode,
        )
    save_pool(triplets, args.out)


if __name__ == "__main__":
    main()
