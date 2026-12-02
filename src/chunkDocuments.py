def chunkDocuments(text):
    try :
        chunks = [chunk.strip() for chunk in text.strip().split("\n\n") if chunk.strip()]
         
        if not chunks:
            raise ValueError("No valid chunks found in the text.")
        return chunks
    except Exception as e:
        print(f"An error occurred while chunking the document: {e}")
        raise
