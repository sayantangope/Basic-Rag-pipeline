from google.genai import errors
from httpx import TimeoutException

import createEmbeddings
import retrieveChunks
import buildContext

from generateResponse import generateResponse

query = input("Ask a question: ")

# 1. Generate query embedding
print("Embedding your question...", flush=True)
query_embedding = createEmbeddings.createEmbeddings(query)

# 2. Hybrid retrieval (dense + BM25), fused by Qdrant with weighted RRF
print("Performing hybrid search...", flush=True)
relevant_chunks = retrieveChunks.retrieveRelevantChunks(
    query,
    query_embedding,
    top_k=5
)

for rank, chunk in enumerate(relevant_chunks, start=1):
    print(f"\nRank: {rank}")
    print(f"Source: {chunk['source']}")
    print(f"Paragraph: {chunk['paragraph_index']}")
    print(f"Rerank Score: {chunk['rerank_score']:.4f}")
    print(f"RRF rank was: {chunk['rrf_rank']}")
    print(f"RRF Score: {chunk['rrf_score']:.8f}")
    print(f"Text: {chunk['text'][:150]}")
    print("-" * 60)


# 3. Context building
context = buildContext.buildContext(relevant_chunks)

# 4. Response generation
print("Waiting for Gemini to generate an answer...", flush=True)

try:
    response = generateResponse(context, query)

except (TimeoutException, errors.ServerError) as exc:
    status = getattr(exc, "code", None)

    if status == 503:
        message = "Gemini is temporarily unavailable."
    elif status == 504 or isinstance(exc, TimeoutException):
        message = "Gemini took too long to generate an answer."
    else:
        raise

    raise SystemExit(message) from None

print(f"\nAnswer:\n{response}")