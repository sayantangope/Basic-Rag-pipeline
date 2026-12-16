from qdrant_client.models import (
    Distance,
    Modifier,
    PointStruct,
    SparseVectorParams,
    VectorParams,
)
import uuid

from qdrant_connection import client
from createEmbeddings import createSparseDocumentEmbeddings

COLLECTION = "people"
DENSE = "dense"
SPARSE = "bm25"


def storeEmbeddings(chunks, embeddings, source):
    try:
        if not chunks:
            return

        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings count mismatch")
        if not client.collection_exists(COLLECTION):
            client.create_collection(
                collection_name=COLLECTION,
                vectors_config={
                    DENSE: VectorParams(
                        size=len(embeddings[0]),
                        distance=Distance.COSINE
                    )
                },
                sparse_vectors_config={
                    SPARSE: SparseVectorParams(modifier=Modifier.IDF)
                },
            )
        else:
            info = client.get_collection(COLLECTION)
            existing = info.config.params.sparse_vectors or {}
            if SPARSE not in existing:
                raise RuntimeError(
                    f"Collection '{COLLECTION}' has no '{SPARSE}' sparse "
                    "vector and Qdrant cannot add one in place. Delete the "
                    "collection and re-run to recreate it."
                )

        sparse_embeddings = createSparseDocumentEmbeddings(chunks)

        points = []

        for i in range(len(chunks)):
            points.append(PointStruct(
                id=str(uuid.uuid5(
                    uuid.NAMESPACE_URL, f"{source}:{i}"
                )),
                vector={
                    DENSE: embeddings[i],
                    SPARSE: sparse_embeddings[i],
                },
                payload={
                    "text": chunks[i],
                    "metadata": {
                        "source": source,
                        "chunk_index": i,
                        "total_chunks": len(chunks),
                        "embedding_model": "gemini-embedding-001"
                    }
                }
            ))

        client.upsert(
            collection_name=COLLECTION,
            points=points,
            wait=True
        )

        print(
            f"Stored {len(points)} embeddings from "
            f"'{source}' in the '{COLLECTION}' collection."
        )

    except Exception as e:
        print(f"Error storing embeddings: {e}")
        raise
