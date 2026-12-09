from google.genai import errors
from httpx import TimeoutException

import createEmbeddings
import retrieveChunks
import buildContext
from generateResponse import generateResponse

query = input("Ask a question: ")

print("Embedding your question…", flush=True)
query_embedding = createEmbeddings.createEmbeddings(query)

print("Searching indexed documents…", flush=True)
relevant_chunks = retrieveChunks.retrieveRelevantChunks(query_embedding) 

""" dense retrieval using embeddings search = retrieveChunks.py
keywords search = retrieveBM25.py 
    RRFc
"""


context = buildContext.buildContext(relevant_chunks)

print("Waiting for Gemini to generate an answer…", flush=True)
try:
    response = generateResponse(context, query)
except (TimeoutException, errors.ServerError) as exc:
    status = getattr(exc, "code", None)
    if status == 503:
        message = "Gemini is temporarily unavailable after several attempts. Please try again later."
    elif status == 504 or isinstance(exc, TimeoutException):
        message = "Gemini took too long to generate an answer after several attempts. Please try again."
    else:
        raise
    raise SystemExit(message) from None

print(f"\nAnswer:\n{response}")
