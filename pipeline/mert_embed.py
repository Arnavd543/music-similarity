"""Extract frozen MERT embeddings per stem and write parquet shards.

For each track that has separated stems, embed each of the 4 stems (plus
the original mix, kept as a whole-mix baseline vector) with frozen
MERT-v1-95M, mean-pool over time, and store to parquet:

    track_id | stem | embedding (list[float768])

This parquet is the input to both training/aspect_heads.py (frozen
features -> projection heads) and pipeline/qdrant_index.py (raw per-stem
vectors, useful as an ablation baseline against the trained heads).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import torch

from pipeline.config import MODEL, PATHS, STEM_NAMES

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


class MertEmbedder:
    def __init__(self, model_name: str = MODEL.mert_model, device: str | None = None):
        from transformers import AutoModel, Wav2Vec2FeatureExtractor

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = Wav2Vec2FeatureExtractor.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(
            model_name, trust_remote_code=True, output_hidden_states=True
        ).to(self.device)
        self.model.config.output_hidden_states = True
        self.model.eval()
        self.sample_rate = self.processor.sampling_rate
        self._use_layer_hooks = False

    def _forward_all_hidden_states(self, inputs) -> tuple[torch.Tensor, ...]:
        """Return tuple of all layer hidden states (13 tensors for MERT-v1-95M).

        In transformers >=5, custom trust_remote_code MERTModel can return
        outputs.hidden_states=None even when output_hidden_states=True. When
        that happens, capture the exact same 13 states via forward hooks on
        encoder.layers (input to layer 0 + each layer's output, with the final
        entry taken from outputs.last_hidden_state so final layer norm matches).
        """
        if not self._use_layer_hooks:
            outputs = self.model(**inputs, output_hidden_states=True)
            if outputs.hidden_states is not None:
                return outputs.hidden_states
            self._use_layer_hooks = True
            log.warning(
                "MERTModel returned hidden_states=None; falling back to encoder layer hooks"
            )

        captured: list[torch.Tensor] = []
        handles = []
        layers = getattr(getattr(self.model, "encoder", None), "layers", None)
        if layers:
            def _pre_hook(_mod, args):
                if args:
                    captured.append(args[0])

            def _layer_hook(_mod, _args, out):
                captured.append(out[0] if isinstance(out, tuple) else out)

            handles.append(layers[0].register_forward_pre_hook(_pre_hook))
            for layer in layers:
                handles.append(layer.register_forward_hook(_layer_hook))
        try:
            outputs = self.model(**inputs, output_hidden_states=True)
        finally:
            for h in handles:
                h.remove()

        if outputs.hidden_states is not None:
            return outputs.hidden_states
        if captured:
            # Replace final layer's un-normed output with last_hidden_state when shapes match
            if (
                hasattr(outputs, "last_hidden_state")
                and outputs.last_hidden_state is not None
                and captured[-1].shape == outputs.last_hidden_state.shape
            ):
                captured[-1] = outputs.last_hidden_state
            return tuple(captured)
        return (outputs.last_hidden_state,)

    @torch.no_grad()
    def _embed_chunk(self, chunk: torch.Tensor) -> torch.Tensor:
        inputs = self.processor(
            chunk.detach().cpu().numpy(), sampling_rate=self.sample_rate, return_tensors="pt"
        ).to(self.device)
        hidden_states = self._forward_all_hidden_states(inputs)
        # (num_layers=13, time, 768) -> mean over layers, then over time
        hidden = torch.stack(hidden_states, dim=1).squeeze(0)  # (13, T, 768)
        layer_mean = hidden.mean(dim=0)  # (T, 768)
        return layer_mean.mean(dim=0)  # (768,)

    @torch.no_grad()
    def embed(
        self,
        wav: torch.Tensor,
        sr: int,
        max_chunk_seconds: float = MODEL.segment_seconds,
        max_total_seconds: float = 300.0,
    ) -> np.ndarray:
        """wav: mono float tensor. Returns a single (768,) sample-length-weighted
        mean-pooled embedding across non-overlapping chunks."""
        if wav.dim() > 1:
            wav = wav.mean(dim=0)
        if sr != self.sample_rate:
            import torchaudio

            wav = torchaudio.functional.resample(wav, sr, self.sample_rate)

        max_total_samples = int(max_total_seconds * self.sample_rate)
        if max_total_samples > 0 and wav.numel() > max_total_samples:
            wav = wav[:max_total_samples]

        chunk_samples = int(max_chunk_seconds * self.sample_rate)
        if chunk_samples <= 0 or wav.numel() <= chunk_samples:
            chunks = [wav]
        else:
            chunks = [wav[i : i + chunk_samples] for i in range(0, wav.numel(), chunk_samples)]
            min_sliver = int(0.5 * self.sample_rate)
            if len(chunks) > 1 and chunks[-1].numel() < min_sliver:
                chunks.pop()

        embs = []
        weights = []
        for chunk in chunks:
            embs.append(self._embed_chunk(chunk))
            weights.append(chunk.numel())

        if len(embs) == 1:
            return embs[0].cpu().numpy()

        w = torch.tensor(weights, dtype=embs[0].dtype, device=embs[0].device)
        w = w / w.sum()
        pooled = (torch.stack(embs, dim=0) * w.unsqueeze(-1)).sum(dim=0)
        return pooled.cpu().numpy()


def iter_track_stems(stems_dir: Path):
    for track_dir in sorted(p for p in stems_dir.iterdir() if p.is_dir()):
        track_id = track_dir.name
        for stem in STEM_NAMES:
            wav_path = track_dir / f"{stem}.wav"
            if wav_path.exists():
                yield track_id, stem, wav_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stems-dir", type=Path, default=PATHS.stems_dir)
    parser.add_argument("--out", type=Path, default=PATHS.embeddings_dir / "mert_embeddings.parquet")
    parser.add_argument("--model", default=MODEL.mert_model)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()

    import pandas as pd
    import torchaudio

    embedder = MertEmbedder(args.model)

    items = list(iter_track_stems(args.stems_dir))
    items = [item for i, item in enumerate(items) if i % args.num_shards == args.shard_index]
    log.info("Embedding %d (track, stem) pairs", len(items))

    rows = []
    for track_id, stem, wav_path in items:
        try:
            wav, sr = torchaudio.load(str(wav_path))
            emb = embedder.embed(wav, sr)
            rows.append({"track_id": track_id, "stem": stem, "embedding": emb.tolist()})
        except Exception:
            log.exception("Failed embedding %s/%s", track_id, stem)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    shard_out = args.out.with_name(f"{args.out.stem}_shard{args.shard_index}{args.out.suffix}")
    pd.DataFrame(rows).to_parquet(shard_out)
    log.info("Wrote %d rows to %s", len(rows), shard_out)


if __name__ == "__main__":
    main()
