from google import genai
from google.genai import types
from dotenv import load_dotenv
from fastembed import SparseTextEmbedding
from qdrant_client.models import SparseVector
from google.genai import errors as genai_errors
import os
import time

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# Sparse (BM25) embeddings run locally via fastembed; Gemini only does dense.
_sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")

BATCH_SIZE = 50
MAX_RETRIES = 5
RETRY_WAIT = 50  # seconds; free-tier quota resets per minute


def _embed_batch(batch):
    for attempt in range(MAX_RETRIES):
        try:
            response = client.models.embed_content(
                model="gemini-embedding-001",
                contents=batch,
                config=types.EmbedContentConfig(
                    output_dimensionality=1536
                )
            )
            return [e.values for e in response.embeddings]
        except genai_errors.ClientError as e:
            if e.code != 429 or attempt == MAX_RETRIES - 1:
                raise
            print(f"Rate limited, waiting {RETRY_WAIT}s...")
            time.sleep(RETRY_WAIT)


def createEmbeddings(texts):
    """A str returns one vector; a list returns a list (batched, 429 retry)."""
    if isinstance(texts, str):
        return _embed_batch([texts])[0]
    embeddings = []
    for i in range(0, len(texts), BATCH_SIZE):
        embeddings.extend(_embed_batch(texts[i:i + BATCH_SIZE]))
    return embeddings


def _to_sparse(embedding):
    return SparseVector(
        indices=embedding.indices.tolist(),
        values=embedding.values.tolist(),
    )


def createSparseDocumentEmbeddings(texts):
    return [_to_sparse(e) for e in _sparse_model.embed(texts)]


def createSparseQueryEmbedding(text):
    return _to_sparse(next(iter(_sparse_model.query_embed(text))))
