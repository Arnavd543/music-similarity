import sys
from types import ModuleType

import numpy as np

from pipeline import lyrics


def test_load_metadata_tsv_handles_variable_tag_columns(tmp_path):
    tsv = tmp_path / "jamendo.tsv"
    tsv.write_text(
        "TRACK_ID\tARTIST_NAME\tTITLE\tDURATION\tTAGS\n"
        "track_101\tArtist A\tSong One\t180\tgenre---rock\tmood---happy\n"
        "track_202\tArtist B\tSong Two\t210\tinstrument---guitar\n",
        encoding="utf-8",
    )
    rows = lyrics.load_metadata_tsv(tsv)
    assert rows == [
        {"track_id": "101", "artist": "Artist A", "title": "Song One"},
        {"track_id": "202", "artist": "Artist B", "title": "Song Two"},
    ]


def test_load_metadata_tsv_alternate_column_names(tmp_path):
    tsv = tmp_path / "alt.tsv"
    tsv.write_text(
        "TRACK_ID\tARTIST\tTRACK_NAME\n"
        "303\tAlt Artist\tAlt Title\n",
        encoding="utf-8",
    )
    assert lyrics.load_metadata_tsv(tsv) == [
        {"track_id": "303", "artist": "Alt Artist", "title": "Alt Title"}
    ]


def test_whisper_model_cached_and_injected(monkeypatch, tmp_path):
    lyrics._get_whisper_model.cache_clear()
    init_calls = []

    class _FakeWhisperModel:
        def __init__(self, model_size, compute_type="auto"):
            init_calls.append(model_size)

        def transcribe(self, path, vad_filter=True):
            return [type("Seg", (), {"text": " hello world "})()], None

    fake_fw = ModuleType("faster_whisper")
    fake_fw.WhisperModel = _FakeWhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_fw)

    wav = tmp_path / "vocals.wav"
    wav.write_bytes(b"0")

    assert lyrics.whisper_transcribe(wav, model_size="tiny") == "hello world"
    assert lyrics.whisper_transcribe(wav, model_size="tiny") == "hello world"
    assert init_calls == ["tiny"]

    injected = _FakeWhisperModel("injected")
    monkeypatch.setattr(lyrics, "lrclib_lookup", lambda a, t: None)
    text, src = lyrics.get_lyrics_for_track("1", "a", "t", wav, whisper_model=injected)
    assert (text, src) == ("hello world", "whisper")
    assert init_calls == ["tiny", "injected"]


def test_build_lyrics_dataframe_mixed_none_and_embeddings():
    rows = [
        {"track_id": "1", "lyrics_text": "some lyrics", "source": "lrclib"},
        {"track_id": "2", "lyrics_text": None, "source": "none"},
    ]

    def fake_embed(texts):
        assert texts == ["some lyrics"]
        return np.array([[0.25, 0.75]], dtype=np.float32)

    df = lyrics.build_lyrics_dataframe(rows, embed_fn=fake_embed)
    assert list(df.columns) == ["track_id", "lyrics_text", "source", "embedding"]
    assert df.loc[0, "embedding"] == [0.25, 0.75]
    assert df.loc[1, "embedding"] is None
    assert "embedding" not in rows[0]  # input rows not mutated

    empty_df = lyrics.build_lyrics_dataframe([], embed_fn=fake_embed)
    assert empty_df.empty
