from google.genai import errors
from httpx import TimeoutException

import createEmbeddings
import retrieveChunks
import buildContext

from retrieveBM25 import retrieveBM25
from generateResponse import generateResponse
from rrf import rrf

query = input("Ask a question: ")

# 1. Generate query embedding
print("Embedding your question...", flush=True)
query_embedding = createEmbeddings.createEmbeddings(query)

# 2. Dense retrieval
print("Performing vector search...", flush=True)
vector_chunks = retrieveChunks.retrieveRelevantChunks(
    query_embedding
)

# 3. Sparse retrieval
print("Performing BM25 search...", flush=True)
bm25_chunks = retrieveBM25(query, top_k=10)

# 4. Reciprocal Rank Fusion
print("Fusing search results...", flush=True)
relevant_chunks = rrf(
    vector_chunks,
    bm25_chunks,
    k=60,
    top_k=5
)

for rank, chunk in enumerate(relevant_chunks, start=1):
    print(f"\nRank: {rank}")
    print(f"Source: {chunk['source']}")
    print(f"Paragraph: {chunk['paragraph_index']}")
    print(f"Dense Score: {chunk['dense_score']}")
    print(f"BM25 Score: {chunk['bm25_score']}")
    print(f"Dense Rank: {chunk['dense_rank']}")
    print(f"BM25 Rank: {chunk['bm25_rank']}")
    print(f"RRF Score: {chunk['rrf_score']:.8f}")
    print(f"Text: {chunk['text'][:150]}")
    print("-" * 60)


# 5. Context building
context = buildContext.buildContext(relevant_chunks)

# 6. Response generation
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