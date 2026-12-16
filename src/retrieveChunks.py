from qdrant_client.models import Prefetch, Rrf, RrfQuery

from qdrant_connection import client
from createEmbeddings import createSparseQueryEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder

# Loaded once; reranks the RRF candidates locally.
_reranker = TextCrossEncoder(model_name="Xenova/ms-marco-MiniLM-L-6-v2")

COLLECTION = "people"
DENSE = "dense"
SPARSE = "bm25"

# Fusion weights, in the same order as the prefetches below: [dense, bm25]
DENSE_WEIGHT = 0.5
BM25_WEIGHT = 0.5


def retrieveRelevantChunks(query, query_embedding, top_k=5, prefetch_limit=20, rerank_pool=20):
    """Hybrid search (dense + BM25, weighted RRF), then cross-encoder rerank."""
    try:
        points = client.query_points(
            collection_name=COLLECTION,
            prefetch=[
                Prefetch(
                    query=query_embedding,
                    using=DENSE,
                    limit=prefetch_limit,
                ),
                Prefetch(
                    query=createSparseQueryEmbedding(query),
                    using=SPARSE,
                    limit=prefetch_limit,
                ),
            ],
            query=RrfQuery(
                rrf=Rrf(weights=[DENSE_WEIGHT, BM25_WEIGHT])
            ),
            limit=max(rerank_pool, top_k),
            with_payload=True,
        ).points

        chunks = []
        for point in points:
            metadata = point.payload["metadata"]
            chunks.append({
                "text": point.payload["text"],
                "source": metadata["source"],
                "paragraph_index": metadata["chunk_index"] + 1,
                "rrf_score": point.score,
            })
        for pos, chunk in enumerate(chunks, start=1):
            chunk["rrf_rank"] = pos

        if chunks:
            scores = _reranker.rerank(query, [c["text"] for c in chunks])
            for chunk, score in zip(chunks, scores):
                chunk["rerank_score"] = float(score)
            chunks.sort(key=lambda c: c["rerank_score"], reverse=True)

        return chunks[:top_k]

    except Exception as e:
        print(f"Error retrieving relevant chunks: {e}")
        raise
