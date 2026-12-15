from fastembed import SparseTextEmbedding
from qdrant_client.models import SparseVector


_model = SparseTextEmbedding(model_name="Qdrant/bm25")


def _to_sparse(embedding):
    return SparseVector(
        indices=embedding.indices.tolist(),
        values=embedding.values.tolist(),
    )


def createSparseDocumentEmbeddings(texts):
    return [_to_sparse(e) for e in _model.embed(texts)]


def createSparseQueryEmbedding(text):
    return _to_sparse(next(iter(_model.query_embed(text))))
