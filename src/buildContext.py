def buildContext(chunks):
    try:
        context = ""

        for i, chunk in enumerate(chunks, start=1):
            context += (
                f"--- Chunk {i} ---\n"
                f"ID: {chunk.id}\n"
                f"Score: {chunk.score:.4f}\n\n"
                f"{chunk.payload['text']}\n\n"
            )

        return context.strip()

    except Exception as e:
        print(f"Error building context: {e}")
        raise