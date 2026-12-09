import loadDocuments
import chunkDocuments
import math

from tokenizer import tokenizer, STOPWORDS
from collections import Counter, defaultdict


def retrieveBM25(query, top_k=5, k1=1.5, b=0.75):

    # 1. Load documents
    documents = loadDocuments.loadDocuments()

    chunks = []
    vocabulary = set(STOPWORDS)

    # 2. Chunking and tokenization
    for document in documents:
        document_chunks = chunkDocuments.chunkDocuments(
            document["text"]
        )

        for paragraph_index, chunk in enumerate(document_chunks):

            tokens = tokenizer(chunk)
            vocabulary.update(tokens)

            chunks.append({
                "text": chunk,
                "source": document["source"],
                "paragraph_index": paragraph_index + 1,
                "tokens": tokens,
                "length": len(tokens)
            })

    # 3. Total number of chunks
    N = len(chunks)

    if N == 0:
        return []

    # 4. Average document length
    avgdl = sum(chunk["length"] for chunk in chunks) / N

    if avgdl == 0:
        return []

    # 5. Tokenize query
    query_tokens = set(tokenizer(query, vocabulary))

    # 6. Build inverted index and term frequencies
    inverted_index = defaultdict(dict)

    for index, chunk in enumerate(chunks):

        term_frequencies = Counter(chunk["tokens"])

        for token, frequency in term_frequencies.items():
            inverted_index[token][index] = frequency

    # 7. Calculate document frequency
    document_frequencies = {}

    for token in query_tokens:
        document_frequencies[token] = len(
            inverted_index.get(token, {})
        )

    # 8. Calculate inverse document frequency
    idf = {}

    for token in query_tokens:
        df = document_frequencies[token]

        idf[token] = math.log(
            1 + (N - df + 0.5) / (df + 0.5)
        )

    # 9. Calculate BM25 scores
    scores = defaultdict(float)

    for token in query_tokens:

        for index, tf in inverted_index.get(token, {}).items():

            dl = chunks[index]["length"]

            numerator = tf * (k1 + 1)

            denominator = tf + k1 * (
                1 - b + b * (dl / avgdl)
            )

            scores[index] += (
                idf[token] * numerator / denominator
            )

    # 10. Rank chunks
    ranked_indices = sorted(
        scores,
        key=scores.get,
        reverse=True
    )

    # 11. Return top K chunks
    results = []

    for index in ranked_indices[:top_k]:
        results.append({
            "text": chunks[index]["text"],
            "source": chunks[index]["source"],
            "paragraph_index": chunks[index]["paragraph_index"],
            "score": scores[index]
        })

    return results
if __name__ == "__main__":
    query = input("Enter your query: ")

    results = retrieveBM25(query, top_k=5)

    for rank, result in enumerate(results, start=1):
        print(f"\nRank: {rank}")
        print(f"BM25 Score: {result['score']:.4f}")
        print(f"Source: {result['source']}")
        print(f"Paragraph: {result['paragraph_index']}")
        print(f"Text: {result['text']}")
        print("-" * 60)

    if not results:
        print("No relevant chunks found.")