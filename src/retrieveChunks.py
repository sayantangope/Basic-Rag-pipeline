from qdrant_connection import client


def retrieveRelevantChunks(query_embedding):
    try:
        results = client.query_points(
            collection_name="people",
            query=query_embedding,
            limit=3
        ).points

        return results

    except Exception as e:
        print(f"Error retrieving relevant chunks: {e}")
        raise
