"""Render triplet recipes (training/triplet_engine.py output) to actual audio.

Reads a pool.jsonl of Triplet recipes and writes, per triplet:

    <out_dir>/<triplet_id>/anchor.wav
    <out_dir>/<triplet_id>/positive.wav
    <out_dir>/<triplet_id>/negative.wav

Rendering per factor:
  rhythm  -- anchor's drums + bass (rhythm section) kept intact, donor
             song's vocals/other swapped in at gain scaled by the difficulty
             tier (stronger donor = harder discrimination).
  melody  -- anchor's bass + other (the melody-carrying stems) kept intact,
             donor song's drums/vocals swapped in at gain scaled by the
             difficulty tier -- mirrors the rhythm recipe. (Originally
             tempo-warp-only; replaced after a raw-untrained-MERT
             diagnostic showed it added zero signal over trained heads --
             MERT features are mean-pooled over time, so tempo-warping
             barely perturbs them regardless of learned disentanglement.)
  timbre  -- same song, a different section; section gap scales with tier.

CPU-only: numpy + soundfile for audio. No torch.

Usage:
    python -m training.triplet_render --pool data/triplets/pool.jsonl \
        --corpus-dir data/musdb18hq/train --corpus musdb --out data/triplets/audio
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from pipeline.config import STEM_NAMES
from training.triplet_engine import TIER_STRENGTH, parse_corpus_spec

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# Rhythm-positive swap set: vocals/other only. Bass stays with the anchor's
# drums (rhythm section) -- swapping a donor's bass in independently clashes
# against the anchor's actual groove (kick-bass lock, walking bass, etc.)
# regardless of tempo match or gain, which is what made "easy" rhythm
# triplets read as subtly off and "hard" ones read as barely related.
TIMBRE_SUBWINDOW_SECONDS = 10.0
RHYTHM_SWAP_STEMS = ("vocals", "other")
# Melody-positive swap set: drums/vocals only. Bass+other (the
# melody/harmony stems per ASPECT_STEM_MAP) stay with the anchor -- this
# mirrors the rhythm fix above and replaces the original tempo-warp-only
# construction, which a raw-untrained-MERT diagnostic showed was invisible
# to the pipeline's time-mean-pooled features (July 24).
MELODY_SWAP_STEMS = ("drums", "vocals")
TARGET_RMS = 0.1
SEGMENT_SECONDS = 30.0

# MoisesDB folder names -> canonical stem buckets. MoisesDB splits by
# instrument (per-folder wavs); everything pitched that isn't bass or vocals
# lands in `other`, mirroring the htdemucs convention used by the app pipeline.
_MOISES_MAP = {
    "drums": "drums", "percussion": "drums",
    "bass": "bass",
    "vocals": "vocals", "vox": "vocals",
}


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return data.mean(axis=1), sr  # mono


def _resample(x: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    if sr_from == sr_to:
        return x
    n_out = int(round(len(x) * sr_to / sr_from))
    return np.interp(
        np.linspace(0, len(x) - 1, n_out), np.arange(len(x)), x
    ).astype(np.float32)


def load_stems_musdb(song_dir: Path, sr: int = 44100) -> dict[str, np.ndarray]:
    """MUSDB18-HQ layout: <song>/{drums,bass,vocals,other}.wav"""
    stems = {}
    for name in STEM_NAMES:
        p = song_dir / f"{name}.wav"
        if p.exists():
            x, file_sr = _read_wav(p)
            stems[name] = _resample(x, file_sr, sr)
    return stems


def load_stems_moisesdb(song_dir: Path, sr: int = 44100) -> dict[str, np.ndarray]:
    """MoisesDB layout: <song>/<instrument_folder>/*.wav, one folder per
    instrument type. Folders are bucketed into the canonical 4 stems and
    summed (a song can have e.g. two guitar folders -> both into `other`)."""
    buckets: dict[str, list[np.ndarray]] = {}
    for sub in sorted(p for p in song_dir.iterdir() if p.is_dir()):
        bucket = _MOISES_MAP.get(sub.name.lower(), "other")
        for wav in sorted(sub.glob("*.wav")):
            x, file_sr = _read_wav(wav)
            buckets.setdefault(bucket, []).append(_resample(x, file_sr, sr))
    stems = {}
    for bucket, parts in buckets.items():
        n = max(len(p) for p in parts)
        acc = np.zeros(n, dtype=np.float32)
        for p in parts:
            acc[: len(p)] += p
        stems[bucket] = acc
    return stems


LOADERS = {
    "musdb": load_stems_musdb,
    "musdb18hq": load_stems_musdb,
    "moisesdb": load_stems_moisesdb,
}


class SongSource:
    """Resolves song IDs to on-disk stem directories, from either an
    extracted corpus directory or a .zip archive. Zips are read song-by-song
    into a bounded extraction cache, so a 100GB corpus never needs to be
    fully extracted (only `cache_songs` songs' stems exist on disk at once)."""

    def __init__(self, corpus_path: Path, zip_root: str = "", cache_songs: int = 16):
        self.corpus_path = corpus_path
        self.zip_root = zip_root.strip("/")
        self.cache_songs = cache_songs
        self._zip = None
        self._cache_dir: Path | None = None
        self._lru: list[str] = []
        self._stem_cache: dict[str, dict[str, np.ndarray]] = {}  # decoded stems, newest last
        self._members_by_song: dict[str, list[str]] = {}
        if corpus_path.suffix.lower() == ".zip":
            import zipfile

            self._zip = zipfile.ZipFile(corpus_path)
            self._cache_dir = Path(tempfile.mkdtemp(prefix="triplet_zip_cache_"))
            depth = self.zip_root.count("/") + 1 if self.zip_root else 0
            root_prefix = f"{self.zip_root}/" if self.zip_root else ""
            for name in self._zip.namelist():
                if root_prefix and not name.startswith(root_prefix):
                    continue
                parts = name.strip("/").split("/")
                if len(parts) > depth and parts[depth]:
                    self._members_by_song.setdefault(parts[depth], []).append(name)
            # When using the default 16-song cache on a host with plenty of local disk
            # (e.g. Colab Pro ~235 GB), cache the whole corpus so each song is read from
            # Drive FUSE once instead of re-extracted on every random donor/negative lookup.
            if self.cache_songs == 16 and len(self._members_by_song) > 16:
                import shutil

                free_gb = shutil.disk_usage(self._cache_dir).free / (1024**3)
                if free_gb >= 120.0:
                    self.cache_songs = max(250, len(self._members_by_song))
                    log.info(
                        "Auto-raised SongSource cache_songs to %d (%.0f GB free in %s)",
                        self.cache_songs, free_gb, self._cache_dir,
                    )

    def __enter__(self) -> "SongSource":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        if self._zip is not None:
            self._zip.close()
            self._zip = None
        if self._cache_dir is not None:
            import shutil

            shutil.rmtree(self._cache_dir, ignore_errors=True)
            self._cache_dir = None
        self._lru.clear()

    def load_stems(self, loader, song_dir: Path, sr: int, max_items: int = 6) -> dict[str, np.ndarray]:
        """loader(song_dir, sr), memoized per song: MoisesDB songs have 10-25 instrument WAVs and
        the same song is re-read for many triplets, so decoding once cuts render time sharply."""
        key = f"{song_dir}|{sr}"
        if key in self._stem_cache:
            self._stem_cache[key] = self._stem_cache.pop(key)  # mark most recent
            return self._stem_cache[key]
        stems = loader(song_dir, sr)
        self._stem_cache[key] = stems
        while len(self._stem_cache) > max_items:
            self._stem_cache.pop(next(iter(self._stem_cache)))
        return stems

    def _prefix(self, song_id: str) -> str:
        return f"{self.zip_root}/{song_id}/" if self.zip_root else f"{song_id}/"

    def list_songs(self) -> list[str]:
        if self._zip is None:
            return sorted(p.name for p in self.corpus_path.iterdir() if p.is_dir())
        return sorted(self._members_by_song)

    def song_dir(self, song_id: str) -> Path:
        if self._zip is None:
            return self.corpus_path / song_id
        dest = self._cache_dir / self._prefix(song_id)
        if not dest.exists():
            import shutil

            # Evict oldest cached songs before extracting if local disk headroom drops below 20 GB
            # (keeps auto-raised full-corpus caches from filling Colab's /tmp on large corpora).
            min_free_bytes = 20 * 1024**3
            while self._lru and shutil.disk_usage(self._cache_dir).free < min_free_bytes:
                evict = self._lru.pop(0)
                shutil.rmtree(self._cache_dir / self._prefix(evict), ignore_errors=True)
            members = self._members_by_song.get(song_id, [])
            self._zip.extractall(self._cache_dir, members=members)
            self._lru.append(song_id)
            while len(self._lru) > self.cache_songs:
                evict = self._lru.pop(0)
                shutil.rmtree(self._cache_dir / self._prefix(evict), ignore_errors=True)
        elif song_id in self._lru:
            self._lru.remove(song_id)
            self._lru.append(song_id)
        return dest


def _mix(stems: dict[str, np.ndarray], gains: dict[str, float] | None = None) -> np.ndarray:
    n = max(len(x) for x in stems.values())
    acc = np.zeros(n, dtype=np.float32)
    for name, x in stems.items():
        g = (gains or {}).get(name, 1.0)
        acc[: len(x)] += g * x
    return acc


def _segment_range(
    length: int, sr: int, start_frac: float, seconds: float = SEGMENT_SECONDS
) -> tuple[int, int]:
    n = int(seconds * sr)
    if length <= n:
        return (0, length)
    clamped = max(0.0, min(start_frac, 1.0 - n / length))
    start_idx = int(clamped * length)
    return (start_idx, start_idx + n)


def _segment(x: np.ndarray, sr: int, start_frac: float, seconds: float = SEGMENT_SECONDS) -> np.ndarray:
    start_idx, end_idx = _segment_range(len(x), sr, start_frac, seconds=seconds)
    return x[start_idx:end_idx]


def _normalize(x: np.ndarray, target_rms: float = TARGET_RMS) -> np.ndarray:
    rms = float(np.sqrt((x**2).mean()) + 1e-8)
    y = x * (target_rms / rms)
    peak = float(np.abs(y).max() + 1e-8)
    return y / peak * 0.99 if peak > 0.99 else y


def render_triplet(
    t: dict, source: SongSource, corpus: str, out_dir: Path, sr: int = 44100,
    timbre_positive_mode: str = "cross_section",
) -> bool:
    """Render one recipe dict (a Triplet as JSON). Returns False (and logs)
    on unrenderable songs, e.g. missing stems.

    timbre_positive_mode: ablation switch for the timbre factor only (rhythm/
    melody positives are stem-swap-based, not section-based, so this doesn't
    apply to them). 'cross_section' (default, unchanged) picks a disjoint 30s
    window elsewhere in the song. 'sub_window' instead nests a shorter crop
    inside the anchor's own window -- a weaker, more-overlapping positive --
    to check whether the stronger disjoint positive actually matters for
    timbre triplet accuracy/disentanglement. Use a different --out when
    rendering this variant; triplet_id doesn't encode the mode, so reusing
    the cross_section output dir would resumability-skip every triplet."""
    rng = random.Random(t["triplet_id"])  # reproducible segment choices
    load = LOADERS[corpus]
    strength = TIER_STRENGTH[t["difficulty"]]
    tdir = out_dir / t["triplet_id"]
    if (tdir / "negative.wav").exists():
        return True  # resumable

    factor = t["factor"]
    is_cross_factor_neg = (
        t.get("negative_mode") == "cross_factor" and factor in ("rhythm", "melody")
    )

    anchor_stems = source.load_stems(load, source.song_dir(t["anchor_track_id"]), sr)
    negative_stems = (
        None if is_cross_factor_neg
        else source.load_stems(load, source.song_dir(t["negative_track_id"]), sr)
    )
    if "drums" not in anchor_stems or (not is_cross_factor_neg and not negative_stems):
        log.warning("Skipping %s: missing required stems", t["triplet_id"])
        return False

    start = rng.uniform(0.2, 0.5)
    anchor_mix = _mix(anchor_stems)
    a_start, a_end = _segment_range(len(anchor_mix), sr, start)
    anchor = anchor_mix[a_start:a_end]

    if factor in ("rhythm", "melody"):
        if factor == "rhythm":
            donor_suffix, swap_stems, keep_stems = "+vocals_other", RHYTHM_SWAP_STEMS, ("drums", "bass")
        else:
            donor_suffix, swap_stems, keep_stems = "+drums_vocals", MELODY_SWAP_STEMS, ("bass", "other")
        donor_id = t.get("donor_track_id") or t["positive_track_id"].split("__")[-1].removesuffix(donor_suffix)
        donor_stems = source.load_stems(load, source.song_dir(donor_id), sr)
        swapped = {k: v for k, v in donor_stems.items() if k in swap_stems}
        kept = {k: v for k, v in anchor_stems.items() if k in keep_stems}
        if not kept or not swapped:
            log.warning("Skipping %s: missing %s stems (kept=%s, swapped=%s)", t["triplet_id"], factor, list(kept), list(swapped))
            return False
        kept_mix = _mix(kept)
        kept_seg = _segment(kept_mix, sr, start) if len(kept_mix) < a_end else kept_mix[a_start:a_end]
        swapped_seg = _segment(_mix(swapped, gains={k: strength for k in swapped}), sr, start)
        n_pos = min(len(kept_seg), len(swapped_seg))
        positive = kept_seg[:n_pos] + swapped_seg[:n_pos]

        if is_cross_factor_neg:
            # Symmetric cross-factor hard negative: donor's target stems (gain 1.0)
            # + anchor's non-target stems (gain=strength), so both positive and
            # negative share literal audio/mastering from the anchor recording.
            neg_kept = {k: v for k, v in donor_stems.items() if k in keep_stems}
            neg_swapped = {k: v for k, v in anchor_stems.items() if k in swap_stems}
            if not neg_kept or not neg_swapped:
                log.warning("Skipping %s: missing cross-factor negative stems", t["triplet_id"])
                return False
            neg_kept_seg = _segment(_mix(neg_kept), sr, start)
            neg_swapped_mix = _mix(neg_swapped, gains={k: strength for k in neg_swapped})
            neg_swapped_seg = (
                _segment(neg_swapped_mix, sr, start)
                if len(neg_swapped_mix) < a_end
                else neg_swapped_mix[a_start:a_end]
            )
            n_neg = min(len(neg_kept_seg), len(neg_swapped_seg))
            negative = neg_kept_seg[:n_neg] + neg_swapped_seg[:n_neg]
        else:
            negative = _segment(_mix(negative_stems), sr, rng.uniform(0.2, 0.5))
    elif timbre_positive_mode == "sub_window":
        # nested sub-crop of the anchor's own window -- strength scales how
        # far the crop drifts from the anchor's start, still fully inside it
        sub_len = min(int(TIMBRE_SUBWINDOW_SECONDS * sr), len(anchor))
        max_offset = max(0, len(anchor) - sub_len)
        offset = min(int(strength * max_offset), max_offset)
        positive = anchor[offset : offset + sub_len]
        negative = _segment(_mix(negative_stems), sr, rng.uniform(0.2, 0.5))
    else:  # timbre, cross_section (default): different section; gap grows with strength
        pos_start = (start + 0.15 + 0.3 * strength) % 0.85
        positive = _segment(anchor_mix, sr, pos_start)
        negative = _segment(_mix(negative_stems), sr, rng.uniform(0.2, 0.5))

    tdir.mkdir(parents=True, exist_ok=True)
    for name, audio in (("anchor", anchor), ("positive", positive), ("negative", negative)):
        sf.write(str(tdir / f"{name}.wav"), _normalize(audio), sr)
    return True


def _render_group(
    triplets: list[dict], corpus_dir: Path, corpus: str, out_dir: Path,
    zip_root: str = "", timbre_positive_mode: str = "cross_section", cache_songs: int = 16,
) -> int:
    from tqdm import tqdm

    # Group by anchor_track_id so consecutive triplets hit the local /tmp LRU cache
    # instead of re-fetching the same anchor over Google Drive FUSE. Deterministic
    # because render_triplet seeds its RNG from triplet_id independently.
    ordered = sorted(triplets, key=lambda t: t.get("anchor_track_id", ""))
    ok = 0
    with SongSource(corpus_dir, zip_root=zip_root, cache_songs=cache_songs) as source:
        for t in tqdm(ordered, desc=f"rendering ({corpus})", unit="triplet"):
            try:
                ok += render_triplet(t, source, corpus, out_dir, timbre_positive_mode=timbre_positive_mode)
            except Exception:
                log.exception("Failed rendering %s", t.get("triplet_id"))
    return ok


def render_pool(
    pool_path: Path, corpus_dir: Path, corpus: str, out_dir: Path, zip_root: str = "",
    timbre_positive_mode: str = "cross_section", cache_songs: int = 16,
) -> tuple[int, int]:
    triplets = [json.loads(line) for line in pool_path.open() if line.strip()]
    ok = _render_group(
        triplets, corpus_dir, corpus, out_dir,
        zip_root=zip_root, timbre_positive_mode=timbre_positive_mode, cache_songs=cache_songs,
    )
    return ok, len(triplets)


def render_multi_corpus_pool(
    pool_path: Path,
    corpus_specs: dict[str, tuple[Path, str]],
    out_dir: Path,
    timbre_positive_mode: str = "cross_section",
    cache_songs: int = 16,
) -> tuple[int, int]:
    """Render a multi-corpus pool.jsonl, opening one SongSource per corpus."""
    triplets = [json.loads(line) for line in pool_path.open() if line.strip()]
    by_corpus: dict[str, list[dict]] = {}
    for t in triplets:
        c = t.get("source_corpus", "")
        if c not in corpus_specs:
            raise KeyError(f"Triplet {t.get('triplet_id')} references corpus {c!r} not in corpus_specs {list(corpus_specs)}")
        by_corpus.setdefault(c, []).append(t)

    ok = 0
    for corpus, group in by_corpus.items():
        corpus_dir, zip_root = corpus_specs[corpus]
        ok += _render_group(
            group, corpus_dir, corpus, out_dir,
            zip_root=zip_root, timbre_positive_mode=timbre_positive_mode, cache_songs=cache_songs,
        )
    return ok, len(triplets)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--corpus-dir", type=Path,
                        help="extracted corpus dir, or a .zip archive (single-corpus mode)")
    parser.add_argument("--corpus", choices=list(LOADERS))
    parser.add_argument("--corpus-spec", action="append", default=[],
                        help="repeatable 'corpus:path[:zip_root]' for multi-corpus pools")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--zip-root", default="",
                        help="path inside the zip to the song dirs, e.g. 'train' (MUSDB18-HQ) or 'moisesdb/moisesdb_v0.1' (MoisesDB)")
    parser.add_argument("--cache-songs", type=int, default=16,
                        help="max songs cached in local /tmp when reading from a .zip (raise on Drive FUSE)")
    parser.add_argument("--timbre-positive-mode", default="cross_section",
                        choices=["cross_section", "sub_window"],
                        help="ablation: 'sub_window' nests the timbre positive inside the "
                             "anchor's own window instead of a disjoint section elsewhere in "
                             "the song -- use a different --out, don't reuse a cross_section render dir")
    args = parser.parse_args()

    if args.corpus_spec:
        specs: dict[str, tuple[Path, str]] = {}
        for spec in args.corpus_spec:
            name, path, zroot = parse_corpus_spec(spec)
            if name not in LOADERS:
                parser.error(f"Unknown corpus {name!r}; expected one of {list(LOADERS)}")
            specs[name] = (path, zroot)
        ok, total = render_multi_corpus_pool(
            args.pool, specs, args.out,
            timbre_positive_mode=args.timbre_positive_mode, cache_songs=args.cache_songs,
        )
    else:
        if args.corpus_dir is None or args.corpus is None:
            parser.error("either --corpus-spec or both --corpus-dir and --corpus are required")
        ok, total = render_pool(
            args.pool, args.corpus_dir, args.corpus, args.out, zip_root=args.zip_root,
            timbre_positive_mode=args.timbre_positive_mode, cache_songs=args.cache_songs,
        )
    log.info("Rendered %d/%d triplets to %s", ok, total, args.out)


if __name__ == "__main__":
    main()
