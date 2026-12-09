from qdrant_connection import client


def retrieveRelevantChunks(query_embedding):
    try:
        points = client.query_points(
            collection_name="people",
            query=query_embedding,
            limit=3,
            with_payload=True,
        ).points

        chunks = []
        for point in points:
            metadata = point.payload["metadata"]
            chunks.append({
                "text": point.payload["text"],
                "source": metadata["source"],
                "paragraph_index": metadata["chunk_index"] + 1,
                "score": point.score,
            })
        return chunks

    except Exception as e:
        print(f"Error retrieving relevant chunks: {e}")
        raise
