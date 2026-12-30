import soundfile as sf
import numpy as np

from training.triplet_cache import restore_rendered, save_rendered


def _make(root, name, complete=True):
    d = root / name
    d.mkdir(parents=True)
    for r in ("anchor", "positive") + (("negative",) if complete else ()):
        sf.write(str(d / f"{r}.wav"), np.zeros(100, dtype="float32"), 8000)


def test_roundtrip_skips_incomplete(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    _make(src, "t1")
    _make(src, "t2", complete=False)
    tar = tmp_path / "drive" / "r.tar"
    assert save_rendered(src, tar) == 1
    assert not tar.with_suffix(".tar.tmp").exists()
    assert restore_rendered(tar, dst) > 0
    assert (dst / "t1" / "negative.wav").exists() and not (dst / "t2").exists()
    assert restore_rendered(tmp_path / "missing.tar", dst) == 0
