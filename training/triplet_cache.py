"""Persist rendered triplet WAVs on Drive as ONE tar so a recycled Colab runtime never re-renders.

Thousands of small files are slow on Drive FUSE and count against trash quota; a single
uncompressed tar (WAV is already incompressible) streams fast in both directions.
"""

from __future__ import annotations

import tarfile
from pathlib import Path


def save_rendered(audio_dir: Path, tar_path: Path) -> int:
    """Write audio_dir to tar_path atomically. Returns the number of triplet dirs archived."""
    audio_dir, tar_path = Path(audio_dir), Path(tar_path)
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tar_path.with_suffix(".tar.tmp")
    n = 0
    with tarfile.open(tmp, "w") as tf:
        for d in sorted(p for p in audio_dir.iterdir() if p.is_dir()):
            if (d / "negative.wav").exists():  # only complete triplets
                tf.add(d, arcname=d.name)
                n += 1
    tmp.replace(tar_path)
    return n


def restore_rendered(tar_path: Path, audio_dir: Path) -> int:
    """Extract tar_path into audio_dir if it exists. Returns the number of members extracted."""
    tar_path, audio_dir = Path(tar_path), Path(audio_dir)
    if not tar_path.exists():
        return 0
    audio_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path) as tf:
        members = tf.getmembers()
        tf.extractall(audio_dir, members=members, filter="data")
    return len(members)
