"""Lyrics pipeline: LRCLib lookup first, Whisper transcription of the vocal
stem as fallback (Jamendo's lyric-DB coverage is thin, so Whisper is the
primary source in practice), then embed with a sentence-transformer.

Output parquet: track_id | lyrics_text | source (lrclib|whisper) | embedding
"""

from __future__ import annotations

import argparse
import csv
import logging
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from pipeline.config import MODEL, PATHS

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

LRCLIB_SEARCH_URL = "https://lrclib.net/api/search"


def load_metadata_tsv(metadata_tsv: Path) -> list[dict[str, str]]:
    """Parse MTG-Jamendo metadata TSV without truncating variable trailing TAGS columns."""
    rows: list[dict[str, str]] = []
    with metadata_tsv.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader, None)
        if not header:
            return rows
        id_col = header.index("TRACK_ID")
        artist_col = next((header.index(c) for c in ("ARTIST_NAME", "ARTIST") if c in header), None)
        title_col = next((header.index(c) for c in ("TITLE", "TRACK_NAME") if c in header), None)
        for fields in reader:
            if not fields or len(fields) <= id_col:
                continue
            track_id = fields[id_col].removeprefix("track_")
            artist = fields[artist_col] if artist_col is not None and artist_col < len(fields) else ""
            title = fields[title_col] if title_col is not None and title_col < len(fields) else ""
            rows.append({"track_id": track_id, "artist": artist, "title": title})
    return rows


def lrclib_lookup(artist: str, title: str) -> str | None:
    """Free, unauthenticated API. Returns plain lyrics text or None on miss."""
    try:
        resp = requests.get(
            LRCLIB_SEARCH_URL, params={"artist_name": artist, "track_name": title}, timeout=10
        )
        resp.raise_for_status()
        results = resp.json()
    except requests.RequestException:
        log.warning("LRCLib request failed for %s - %s", artist, title)
        return None

    for r in results:
        text = r.get("plainLyrics")
        if text:
            return text
    return None


@lru_cache(maxsize=2)
def _get_whisper_model(model_size: str):
    from faster_whisper import WhisperModel

    return WhisperModel(model_size, compute_type="auto")


def whisper_transcribe(
    vocal_stem_path: Path, model_size: str = MODEL.whisper_model, model=None
) -> str | None:
    """Fallback: transcribe the isolated vocal stem with faster-whisper."""
    if model is None:
        try:
            model = _get_whisper_model(model_size)
        except ImportError:
            log.error("faster-whisper not installed; run `uv pip install faster-whisper`")
            return None

    segments, _info = model.transcribe(str(vocal_stem_path), vad_filter=True)
    text = " ".join(seg.text.strip() for seg in segments)
    return text.strip() or None


def get_lyrics_for_track(
    track_id: str,
    artist: str,
    title: str,
    vocal_stem_path: Path | None,
    whisper_model=None,
) -> tuple[str | None, str]:
    text = lrclib_lookup(artist, title)
    if text:
        return text, "lrclib"
    if vocal_stem_path and vocal_stem_path.exists():
        text = whisper_transcribe(vocal_stem_path, model=whisper_model)
        if text:
            return text, "whisper"
    return None, "none"


def embed_lyrics(texts: list[str], model_name: str = MODEL.sentence_model):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    return model.encode(texts, show_progress_bar=True, normalize_embeddings=True)


def build_lyrics_dataframe(rows: list[dict], embed_fn=embed_lyrics) -> pd.DataFrame:
    """Attach sentence embeddings to rows before building the DataFrame."""
    out_rows = [dict(r) for r in rows]
    has_text_idx = [
        i for i, r in enumerate(out_rows)
        if isinstance(r.get("lyrics_text"), str) and r["lyrics_text"]
    ]
    for r in out_rows:
        r["embedding"] = None
    if has_text_idx:
        texts = [out_rows[i]["lyrics_text"] for i in has_text_idx]
        embeddings = embed_fn(texts)
        for idx, emb in zip(has_text_idx, embeddings, strict=True):
            out_rows[idx]["embedding"] = np.asarray(emb, dtype=np.float32).tolist()
    log.info("Lyrics found for %d / %d tracks", len(has_text_idx), len(out_rows))
    if not out_rows:
        return pd.DataFrame(columns=["track_id", "lyrics_text", "source", "embedding"])
    return pd.DataFrame(out_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metadata", type=Path, default=PATHS.metadata_dir / "jamendo.tsv",
        help="TSV with columns including TRACK_ID, ARTIST_NAME, TITLE (as in MTG-Jamendo)",
    )
    parser.add_argument("--stems-dir", type=Path, default=PATHS.stems_dir)
    parser.add_argument("--out", type=Path, default=PATHS.lyrics_dir / "lyrics.parquet")
    args = parser.parse_args()

    meta_rows = load_metadata_tsv(args.metadata)
    rows = []
    for row in meta_rows:
        track_id = row["track_id"]
        vocal_path = args.stems_dir / track_id / "vocals.wav"
        text, source = get_lyrics_for_track(track_id, row["artist"], row["title"], vocal_path)
        rows.append({"track_id": track_id, "lyrics_text": text, "source": source})

    df = build_lyrics_dataframe(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out)
    log.info("Wrote %s", args.out)


if __name__ == "__main__":
    main()
