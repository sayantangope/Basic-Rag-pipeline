import loadDocuments
import chunkDocuments
import createEmbeddings
import storeEmbeddings

documents = loadDocuments.loadDocuments()

for document in documents:
    chunks = chunkDocuments.chunkDocuments(document["text"])

    embeddings = createEmbeddings.createEmbeddings(chunks)

    storeEmbeddings.storeEmbeddings(
        chunks, embeddings, document["source"]
    )