# Basic RAG Pipeline

This Python project indexes local text files with Gemini embeddings, stores the vectors in Qdrant, and uses the retrieved text to answer questions with Gemini.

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

If you’re running Qdrant locally with Docker, start it in a separate terminal. The named volume keeps the index across container restarts.

```sh
docker run --rm -p 6333:6333 -v basic-rag-qdrant:/qdrant/storage qdrant/qdrant
```

## Index documents and ask a question

Place UTF-8 `.txt` files in `src/data/`. The indexer splits documents on blank lines and stores their embeddings in the `people` collection.

```sh
python index.py
python src/query.py
```

At the prompt, enter a question about the indexed documents. The query script retrieves up to three relevant chunks and sends them to Gemini to generate an answer.
