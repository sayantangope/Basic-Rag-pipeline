import loadDocuments
import chunkDocuments
import createEmbeddings
import storeEmbeddings

data = loadDocuments.loadDocument("data/sundar_pichai.txt")
chunks = chunkDocuments.chunkDocuments(data)
embeddings = [createEmbeddings.createEmbeddings(chunk) for chunk in chunks]
storeEmbeddings.storeEmbeddings(chunks, embeddings)



