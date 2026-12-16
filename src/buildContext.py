def buildContext(chunks):
    try:
        context = ""

        for i, chunk in enumerate(chunks, start=1):
            context += (
                f"--- Chunk {i} ---\n"
                f"Source: {chunk['source']}\n"
                f"Paragraph: {chunk['paragraph_index']}\n"
                f"Rerank score: {chunk['rerank_score']:.4f}\n\n"
                f"{chunk['text']}\n\n"
            )

        return context.strip()

    except Exception as e:
        print(f"Error building context: {e}")
        raise
