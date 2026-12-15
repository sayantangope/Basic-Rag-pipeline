from qdrant_client.models import Prefetch, Rrf, RrfQuery

from qdrant_connection import client
from createSparseEmbeddings import createSparseQueryEmbedding

COLLECTION = "people"
DENSE = "dense"
SPARSE = "bm25"

# Fusion weights, in the same order as the prefetches below: [dense, bm25]
DENSE_WEIGHT = 0.5
BM25_WEIGHT = 0.5


def retrieveRelevantChunks(query, query_embedding, top_k=5, prefetch_limit=20):
    """Hybrid search: dense + BM25 fused by Qdrant with weighted RRF."""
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
            limit=top_k,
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
        return chunks

    except Exception as e:
        print(f"Error retrieving relevant chunks: {e}")
        raise
