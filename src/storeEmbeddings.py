from qdrant_client.models import Distance, VectorParams
import uuid

from qdrant_connection import client


def storeEmbeddings(chunks, embeddings, source):
    try:
        if not chunks:
            return

        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings count mismatch")

        # Create collection if it doesn't exist
        if not client.collection_exists("people"):
            client.create_collection(
                collection_name="people",
                vectors_config=VectorParams(
                    size=len(embeddings[0]),
                    distance=Distance.COSINE
                )
            )

        points = []

        for i in range(len(chunks)):
            points.append({
                "id": str(uuid.uuid5(
                    uuid.NAMESPACE_URL, f"{source}:{i}"
                )),
                "vector": embeddings[i],
                "payload": {
                    "text": chunks[i],
                    "metadata": {
                        "source": source,
                        "chunk_index": i,
                        "total_chunks": len(chunks),
                        "embedding_model": "gemini-embedding-001"
                    }
                }
            })

        client.upsert(
            collection_name="people",
            points=points,
            wait=True
        )

        print(
            f"Stored {len(points)} embeddings from "
            f"'{source}' in the 'people' collection."
        )

    except Exception as e:
        print(f"Error storing embeddings: {e}")
        raise
