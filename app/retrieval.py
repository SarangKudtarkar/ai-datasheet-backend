"""Note retrieval: bm25, vector (Qdrant), hybrid (RRF) or rerank. Choose with RETRIEVER in .env."""
import logging
import os
from functools import lru_cache

from . import rag

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
CANDIDATES = 10
RRF_K = 60
MODES = ("bm25", "vector", "hybrid", "rerank")
log = logging.getLogger("uvicorn.error")


@lru_cache(maxsize=1)
def _embedder():
    from fastembed import TextEmbedding  # downloads the model on first use
    return TextEmbedding(EMBED_MODEL)


@lru_cache(maxsize=1)
def _cross_encoder():
    from fastembed.rerank.cross_encoder import TextCrossEncoder
    return TextCrossEncoder(RERANK_MODEL)


def embed_passages(texts: list[str]) -> list[list[float]]:
    return [v.tolist() for v in _embedder().passage_embed(texts)]


def embed_query(text: str) -> list[float]:
    return next(iter(_embedder().query_embed(text))).tolist()


def rerank_scores(query: str, texts: list[str]) -> list[float]:
    return list(_cross_encoder().rerank(query, texts))


@lru_cache(maxsize=1)
def _index(texts: tuple[str, ...]):
    """In-memory Qdrant collection. Rebuilt only when the notes change."""
    from qdrant_client import QdrantClient, models

    vectors = embed_passages(list(texts))
    client = QdrantClient(":memory:")
    client.create_collection("notes", vectors_config=models.VectorParams(
        size=len(vectors[0]), distance=models.Distance.COSINE))
    client.upsert("notes", points=[models.PointStruct(id=i, vector=v) for i, v in enumerate(vectors)])
    return client


def vector_search(query: str, k: int = 3) -> list[dict]:
    chunks = rag.load_chunks()
    if not chunks:
        return []
    client = _index(tuple(c["text"] for c in chunks))
    hits = client.query_points("notes", query=embed_query(query), limit=k).points
    return [chunks[h.id] for h in hits]


def rrf(rankings: list[list[dict]], k: int) -> list[dict]:
    """Reciprocal Rank Fusion: each list adds 1 / (RRF_K + rank) to a chunk's score."""
    scores, found = {}, {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, 1):
            scores[chunk["source"]] = scores.get(chunk["source"], 0) + 1 / (RRF_K + rank)
            found[chunk["source"]] = chunk
    return [found[s] for s in sorted(scores, key=scores.get, reverse=True)[:k]]


def hybrid_search(query: str, k: int = 3) -> list[dict]:
    return rrf([rag.search(query, CANDIDATES), vector_search(query, CANDIDATES)], k)


def rerank_search(query: str, k: int = 3) -> list[dict]:
    candidates = hybrid_search(query, CANDIDATES)
    if not candidates:
        return []
    scores = rerank_scores(query, [c["text"] for c in candidates])
    order = sorted(range(len(candidates)), key=scores.__getitem__, reverse=True)
    return [candidates[i] for i in order[:k]]


def search(query: str, k: int = 3, mode: str | None = None) -> list[dict]:
    mode = mode or os.getenv("RETRIEVER", "bm25")
    functions = {"bm25": rag.search, "vector": vector_search,
                 "hybrid": hybrid_search, "rerank": rerank_search}
    if mode not in functions:
        log.warning("unknown RETRIEVER %r, using bm25", mode)
        mode = "bm25"
    try:
        return functions[mode](query, k)
    except Exception:  # for example, the model could not be downloaded
        log.exception("%s retrieval failed, using bm25", mode)
        return rag.search(query, k)
