# Basic RAG Pipeline

This command-line project answers questions about local text files. It combines Qdrant vector search with BM25 keyword search and sends the highest-ranked paragraphs to Gemini as context.

## Setup

From the repository root, create a Python 3.12 virtual environment and install the dependencies.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

In Fish, activate the environment with `source .venv/bin/activate.fish`.

Create a local `.env` from `.env.example` if you don’t already have one. Set `GEMINI_API_KEY` to your Gemini API key and configure the Qdrant endpoint.

| Variable | Value |
| --- | --- |
| `GEMINI_API_KEY` | Your Gemini API key |
| `QDRANT_URL` | Qdrant base URL without a port, for example `http://localhost` |
| `QDRANT_PORT` | Qdrant HTTP port, for example `6333` |

If you need a local Qdrant instance, run this command in a separate terminal. The named volume keeps the index across container restarts. If Qdrant is already running at the configured endpoint, continue to indexing.

```sh
docker run --rm -p 6333:6333 -v basic-rag-qdrant:/qdrant/storage qdrant/qdrant
```

## Index documents and ask a question

Use the sample profiles in `src/data/` or place your own UTF-8 `.txt` files there. From the repository root, run the indexer. It splits each file on blank lines, embeds each paragraph with Gemini, and stores the vector, text, filename, and paragraph index in Qdrant’s `people` collection.

```sh
python src/index.py
```

Once indexing finishes, start the query script from the repository root.

```sh
python src/query.py
```

At the prompt, try `Who is Elon Musk?` with the sample profiles. Qdrant returns up to three paragraphs by vector similarity, and BM25 finds up to ten keyword matches in the local files. Reciprocal rank fusion combines the two rankings using the filename and paragraph number to identify matching paragraphs.

The script prints up to five fused results with their filenames, paragraph numbers, ranks, scores, and text previews. It sends the full text of those paragraphs to Gemini and asks it to answer using that context and cite the source filenames.
