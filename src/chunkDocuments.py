def chunkDocuments(text):
     chunks = [chunk.strip() for chunk in text.strip().split("\n\n") if chunk.strip()]

     return chunks
