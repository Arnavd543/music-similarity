"""FastAPI backend.

Endpoints:
  POST /search           weighted multi-aspect similarity search over an indexed seed
  POST /upload            async job: run Demucs+MERT+heads on an uploaded file, then index it
  GET  /upload/{job_id}   poll job status
  POST /feedback          record a pairwise ("which is more similar") judgment
  GET  /users/{id}/weights  personalized weights fit from that user's feedback so far
  GET  /metrics            p50/p95 latency + request count

The upload path enqueues to a background worker rather than blocking the
request; in production this hands off to Modal/Replicate serverless GPU
(~$0.001-0.01/query per the budget plan) -- here it's a local asyncio
background task so the API is runnable without cloud credentials.
"""

from __future__ import annotations

import hmac
import logging
import os
import statistics
import threading
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request, UploadFile

from api.schemas import (
    PairwiseFeedback,
    SearchRequest,
    SearchResponse,
    SearchResultItem,
    SliderWeights,
    TrackMatch,
    UploadJobStatus,
)
from api.search import search_similar
from pipeline.config import PATHS
from pipeline.qdrant_index import close_client
from training.personalization import MIN_JUDGMENTS, PairwiseJudgment, fit_user_weights

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    close_client()


app = FastAPI(
    title="Controllable Multi-Axis Music Search",
    version="0.1.0",
    lifespan=lifespan,
)

# --- in-memory state (job statuses and metrics are fine to lose on restart;
# feedback judgments are durable in Qdrant via api/feedback_store.py) ---
_upload_jobs: dict[str, UploadJobStatus] = {}
_latencies_ms: deque[float] = deque(maxlen=2000)

_ALLOWED_UPLOAD_SUFFIXES = {".mp3", ".wav", ".flac", ".ogg", ".m4a"}
_UPLOAD_CHUNK_BYTES = 65536
_UPLOAD_RATE_LOCK = threading.Lock()
_upload_timestamps: dict[str, deque[float]] = {}


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


_name_index: list[dict] | None = None


def _load_name_index() -> list[dict]:
    """All (track_id, title, artist) from the collection's payloads, cached
    per process. ~5k entries, so in-memory substring search is plenty."""
    global _name_index
    if _name_index is None:
        from pipeline.config import QDRANT
        from pipeline.qdrant_index import get_client

        client = get_client()
        entries, offset = [], None
        while True:
            points, offset = client.scroll(
                collection_name=QDRANT.collection, limit=1000,
                offset=offset, with_payload=True, with_vectors=False,
            )
            for p in points:
                if p.payload.get("title"):
                    entries.append({
                        "track_id": p.payload["track_id"],
                        "title": p.payload["title"],
                        "artist": p.payload.get("artist", ""),
                    })
            if offset is None:
                break
        _name_index = entries
        log.info("Name index loaded: %d named tracks", len(entries))
    return _name_index


@app.get("/tracks", response_model=list[TrackMatch])
def find_tracks(q: str, limit: int = 20) -> list[TrackMatch]:
    """Substring search over 'artist title'. Requires payloads to carry
    names -- run `python -m pipeline.track_names` once to stamp them."""
    needle = q.strip().lower()
    if len(needle) < 2:
        return []
    matches = [
        e for e in _load_name_index()
        if needle in f"{e['artist']} {e['title']}".lower()
    ]
    return [TrackMatch(**m) for m in matches[:limit]]


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest) -> SearchResponse:
    weights = req.weights.as_dict()
    if req.user_id:
        from api.feedback_store import load_user_judgments
        from pipeline.qdrant_index import get_client

        judgments = load_user_judgments(get_client(), req.user_id)
        if len(judgments) >= MIN_JUDGMENTS:
            weights = fit_user_weights(judgments)
            log.info("Personalized weights for user %s (%d judgments): %s",
                     req.user_id, len(judgments), weights)

    start = time.perf_counter()
    try:
        results, latency_ms = search_similar(req.seed_track_id, weights, top_k=req.top_k)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    total_ms = (time.perf_counter() - start) * 1000
    _latencies_ms.append(total_ms)

    return SearchResponse(
        seed_track_id=req.seed_track_id,
        weights_used=weights,
        results=[SearchResultItem(**r) for r in results],
        latency_ms=round(total_ms, 2),
    )


def _process_upload(job_id: str, audio_path: str) -> None:
    """Runs the full ingest pipeline (Demucs -> MERT -> aspect heads -> Qdrant
    upsert) on one uploaded track, via the same process_one_track used by
    deploy/modal_upload.py's Modal path -- one implementation of the
    demucs+embed sequence instead of two. Heavy imports are deferred into
    this function so `uvicorn api.main:app` starts fast even without GPU
    deps installed for a pure-search deployment."""
    import pandas as pd
    import torch
    from demucs.pretrained import get_model

    from pipeline.colab_pipeline import process_one_track
    from pipeline.mert_embed import MertEmbedder
    from pipeline.qdrant_index import ensure_collection, get_client, upsert_tracks
    from training.aspect_heads import MultiAspectModel

    try:
        _upload_jobs[job_id].status = "processing"

        demucs_model = get_model("htdemucs")
        demucs_model.to("cpu")
        demucs_model.eval()
        embedder = MertEmbedder()
        row = process_one_track(Path(audio_path), demucs_model, embedder, PATHS.stems_dir, device="cpu")
        track_id = row["track_id"]

        model = MultiAspectModel()
        # load trained head checkpoints if present
        for aspect, head in model.heads.items():
            ckpt = PATHS.checkpoints_dir / f"{aspect}_head.pt"
            if ckpt.exists():
                head.load_state_dict(torch.load(ckpt, map_location="cpu"))
            head.eval()
        model.eval()

        stem_embeddings = {
            stem: torch.tensor(vec, dtype=torch.float32).unsqueeze(0)
            for stem, vec in row["embeddings"].items()
        }
        with torch.no_grad():
            aspect_vectors = model.project_all(stem_embeddings)

        out = {"track_id": track_id, "is_upload": True}
        for aspect, vec in aspect_vectors.items():
            out[aspect] = vec.squeeze(0).detach().numpy().tolist()
        df = pd.DataFrame([out])

        client = get_client()
        ensure_collection(client)
        upsert_tracks(client, df)

        _upload_jobs[job_id].status = "done"
        _upload_jobs[job_id].track_id = track_id
    except Exception as exc:  # noqa: BLE001
        log.exception("Upload job %s failed", job_id)
        _upload_jobs[job_id].status = "failed"
        _upload_jobs[job_id].error = str(exc)
    finally:
        Path(audio_path).unlink(missing_ok=True)


_modal_calls: dict[str, object] = {}


def _modal_ingest_fn():
    import modal

    lookup = getattr(modal.Function, "from_name", None) or modal.Function.lookup
    return lookup("music-similarity-upload", "ingest_upload")


def _require_upload_auth(request: Request) -> None:
    token = os.getenv("MS_UPLOAD_TOKEN", "")
    use_modal = bool(os.getenv("USE_MODAL_UPLOAD"))
    if use_modal and not token:
        raise HTTPException(
            status_code=503,
            detail="MS_UPLOAD_TOKEN must be configured when USE_MODAL_UPLOAD is enabled",
        )
    if not token:
        return

    auth_header = request.headers.get("authorization", "")
    provided = ""
    if auth_header.lower().startswith("bearer "):
        provided = auth_header[7:].strip()
    if not provided:
        provided = request.headers.get("x-api-key", "").strip()
    if not provided or not hmac.compare_digest(provided, token):
        raise HTTPException(status_code=401, detail="Invalid or missing upload token")


def _check_upload_rate_limit(request: Request) -> None:
    max_requests = int(os.getenv("MS_UPLOAD_RATE_LIMIT", "5"))
    window_seconds = float(os.getenv("MS_UPLOAD_RATE_WINDOW_SECONDS", "60"))
    if max_requests <= 0:
        return

    forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    client_key = forwarded or (request.client.host if request.client else "unknown")
    now = time.monotonic()
    with _UPLOAD_RATE_LOCK:
        q = _upload_timestamps.setdefault(client_key, deque())
        cutoff = now - window_seconds
        while q and q[0] <= cutoff:
            q.popleft()
        if len(q) >= max_requests:
            raise HTTPException(
                status_code=429,
                detail=f"Upload rate limit exceeded ({max_requests} per {int(window_seconds)}s)",
            )
        q.append(now)


@app.post("/upload", response_model=UploadJobStatus)
async def upload(
    request: Request, file: UploadFile, background_tasks: BackgroundTasks
) -> UploadJobStatus:
    _require_upload_auth(request)
    _check_upload_rate_limit(request)

    suffix = (Path(file.filename or "upload.mp3").suffix or ".mp3").lower()
    if suffix not in _ALLOWED_UPLOAD_SUFFIXES:
        raise HTTPException(status_code=400, detail=f"Unsupported audio format: {suffix}")

    max_bytes = int(os.getenv("MS_MAX_UPLOAD_BYTES", str(20 * 1024 * 1024)))
    chunks: list[bytes] = []
    total_bytes = 0
    while True:
        chunk = await file.read(_UPLOAD_CHUNK_BYTES)
        if not chunk:
            break
        total_bytes += len(chunk)
        if total_bytes > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Upload exceeds maximum size of {max_bytes} bytes",
            )
        chunks.append(chunk)

    if total_bytes == 0:
        raise HTTPException(status_code=400, detail="Empty upload file")

    contents = b"".join(chunks)
    job_id = str(uuid.uuid4())
    status = UploadJobStatus(job_id=job_id, status="queued")
    _upload_jobs[job_id] = status

    if os.getenv("USE_MODAL_UPLOAD"):
        # serverless GPU path (deploy/modal_upload.py); ~30s of T4 per track
        try:
            call = _modal_ingest_fn().spawn(contents, job_id)
            _modal_calls[job_id] = call
            status.status = "processing"
        except Exception as exc:  # noqa: BLE001
            log.exception("Modal dispatch failed")
            status.status = "failed"
            status.error = f"modal dispatch: {exc}"
        return status

    # local CPU fallback: works without cloud credentials, but slow (~minutes)
    dest = PATHS.audio_dir / f"upload_{job_id}{suffix}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(contents)
    background_tasks.add_task(_process_upload, job_id, str(dest))
    return status


@app.get("/upload/{job_id}", response_model=UploadJobStatus)
def upload_status(job_id: str, request: Request) -> UploadJobStatus:
    _require_upload_auth(request)
    status = _upload_jobs.get(job_id)
    if status is None:
        raise HTTPException(status_code=404, detail="Unknown job_id")
    call = _modal_calls.get(job_id)
    if call is not None and status.status == "processing":
        try:
            result = call.get(timeout=0)  # raises TimeoutError while running
            status.status = result.get("status", "done")
            status.track_id = result.get("track_id", job_id)
            _modal_calls.pop(job_id, None)
        except TimeoutError:
            pass
        except Exception as exc:  # noqa: BLE001
            status.status = "failed"
            status.error = str(exc)
            _modal_calls.pop(job_id, None)
    return status


@app.post("/feedback")
def feedback(fb: PairwiseFeedback) -> dict:
    """Compute per-aspect cosine sims server-side from the stored vectors
    and append a full PairwiseJudgment for this user."""
    import numpy as np

    from api.search import fetch_seed_vectors
    from pipeline.qdrant_index import get_client

    client = get_client()
    try:
        seed_v = fetch_seed_vectors(client, fb.seed_track_id)
        a_v = fetch_seed_vectors(client, fb.candidate_a)
        b_v = fetch_seed_vectors(client, fb.candidate_b)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    def per_aspect_sims(cand: dict) -> dict[str, float]:
        out = {}
        for aspect, sv in seed_v.items():
            cv = cand.get(aspect)
            if cv is None:
                continue
            s, c = np.asarray(sv), np.asarray(cv)
            denom = (np.linalg.norm(s) * np.linalg.norm(c)) + 1e-8
            out[aspect] = float(s @ c / denom)
        return out

    judgment = PairwiseJudgment(
        seed_sims_a=per_aspect_sims(a_v),
        seed_sims_b=per_aspect_sims(b_v),
        chose_a=fb.chose_a,
    )
    from api.feedback_store import count_user_judgments, save_judgment

    save_judgment(client, fb.user_id, fb.seed_track_id, judgment)
    n = count_user_judgments(client, fb.user_id)
    log.info("Recorded feedback for user=%s seed=%s (%d total)", fb.user_id, fb.seed_track_id, n)
    return {"status": "recorded", "n_judgments": n}


@app.get("/users/{user_id}/weights", response_model=SliderWeights)
def user_weights(user_id: str) -> SliderWeights:
    from api.feedback_store import load_user_judgments
    from pipeline.qdrant_index import get_client

    judgments = load_user_judgments(get_client(), user_id)
    weights = fit_user_weights(judgments)
    return SliderWeights(**weights)


@app.get("/metrics")
def metrics() -> dict:
    n = len(_latencies_ms)
    if n < 2:
        return {"p50_ms": None, "p95_ms": None, "n_requests": n}
    cuts = statistics.quantiles(_latencies_ms, n=100)
    p50, p95 = cuts[49], cuts[94]
    return {"p50_ms": round(p50, 2), "p95_ms": round(p95, 2), "n_requests": n}
