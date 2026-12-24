"""Durable storage for pairwise feedback judgments, backed by Qdrant.

The API host (e.g. a free-tier container) loses its memory on every idle
spin-down, so judgments live in a dedicated Qdrant collection instead --
the cluster is already the system's one durable store. Points carry a
1-d dummy vector (Qdrant requires a vector) and the judgment as payload.
"""

from __future__ import annotations

import threading
import time
import uuid
import weakref

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from training.personalization import PairwiseJudgment

FEEDBACK_COLLECTION = "feedback"

_ENSURED_LOCK = threading.Lock()
_ENSURED_CLIENTS: weakref.WeakSet = weakref.WeakSet()


def _user_filter(user_id: str) -> qmodels.Filter:
    return qmodels.Filter(
        must=[qmodels.FieldCondition(key="user_id", match=qmodels.MatchValue(value=user_id))]
    )


def ensure_feedback_collection(client: QdrantClient) -> None:
    with _ENSURED_LOCK:
        try:
            if client in _ENSURED_CLIENTS:
                return
        except TypeError:
            pass

        existing = [c.name for c in client.get_collections().collections]
        if FEEDBACK_COLLECTION not in existing:
            client.create_collection(
                collection_name=FEEDBACK_COLLECTION,
                vectors_config=qmodels.VectorParams(size=1, distance=qmodels.Distance.DOT),
            )
        client.create_payload_index(
            collection_name=FEEDBACK_COLLECTION,
            field_name="user_id",
            field_schema=qmodels.PayloadSchemaType.KEYWORD,
        )
        try:
            _ENSURED_CLIENTS.add(client)
        except TypeError:
            pass


def save_judgment(
    client: QdrantClient,
    user_id: str,
    seed_track_id: str,
    judgment: PairwiseJudgment,
) -> None:
    ensure_feedback_collection(client)
    client.upsert(
        collection_name=FEEDBACK_COLLECTION,
        points=[
            qmodels.PointStruct(
                id=str(uuid.uuid4()),
                vector=[0.0],
                payload={
                    "user_id": user_id,
                    "seed_track_id": seed_track_id,
                    "seed_sims_a": judgment.seed_sims_a,
                    "seed_sims_b": judgment.seed_sims_b,
                    "chose_a": judgment.chose_a,
                    "ts": time.time(),
                },
            )
        ],
    )


def count_user_judgments(client: QdrantClient, user_id: str) -> int:
    ensure_feedback_collection(client)
    return int(
        client.count(
            collection_name=FEEDBACK_COLLECTION,
            count_filter=_user_filter(user_id),
            exact=True,
        ).count
    )


def load_user_judgments(
    client: QdrantClient,
    user_id: str,
    limit: int | None = 1000,
    page_size: int = 256,
) -> list[PairwiseJudgment]:
    ensure_feedback_collection(client)
    if limit is not None and limit <= 0:
        return []
    judgments: list[PairwiseJudgment] = []
    offset = None
    user_filter = _user_filter(user_id)
    while True:
        batch_limit = page_size if limit is None else min(page_size, limit - len(judgments))
        if batch_limit <= 0:
            break
        points, offset = client.scroll(
            collection_name=FEEDBACK_COLLECTION,
            scroll_filter=user_filter,
            limit=batch_limit,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for p in points:
            judgments.append(
                PairwiseJudgment(
                    seed_sims_a=p.payload["seed_sims_a"],
                    seed_sims_b=p.payload["seed_sims_b"],
                    chose_a=p.payload["chose_a"],
                )
            )
        if offset is None or (limit is not None and len(judgments) >= limit):
            break
    return judgments
