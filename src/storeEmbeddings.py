from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

client = QdrantClient(url="http://localhost:6333")


def storeEmbeddings(chunks, embeddings):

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
            "id": i + 1,
            "vector": embeddings[i],
            "payload": {
                "text": chunks[i],
                "metadata": {
                    "source": "document.txt",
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

    print(f"Stored {len(points)} embeddings in the 'people' collection.")