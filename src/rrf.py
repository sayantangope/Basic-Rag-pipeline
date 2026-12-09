def rrf(vector_chunks, bm25_chunks, k=60, top_k=5):
    scores = {}
    chunks = {}

    retrievals = {
        "dense": vector_chunks,
        "bm25": bm25_chunks
    }

    for method, ranked_chunks in retrievals.items():
        seen = set()

        for rank, chunk in enumerate(ranked_chunks, start=1):

            chunk_id = (
                chunk["source"],
                chunk["paragraph_index"]
            )

            if chunk_id in seen:
                continue

            seen.add(chunk_id)

            if chunk_id not in chunks:
                chunks[chunk_id] = {
                    "text": chunk["text"],
                    "source": chunk["source"],
                    "paragraph_index": chunk["paragraph_index"],
                    "dense_score": None,
                    "bm25_score": None,
                    "dense_rank": None,
                    "bm25_rank": None
                }

            chunks[chunk_id][f"{method}_score"] = chunk["score"]
            chunks[chunk_id][f"{method}_rank"] = rank

            scores[chunk_id] = (
                scores.get(chunk_id, 0) + 1 / (k + rank)
            )

    ranked_ids = sorted(
        scores,
        key=scores.get,
        reverse=True
    )

    return [
        {
            **chunks[chunk_id],
            "rrf_score": scores[chunk_id]
        }
        for chunk_id in ranked_ids[:top_k]
    ]