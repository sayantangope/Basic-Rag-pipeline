import createEmbeddings
import retrieveChunks
import buildContext
from generateResponse import generateResponse

query = input("Ask a question: ")

query_embedding = createEmbeddings.createEmbeddings(query)

relevant_chunks = retrieveChunks.retrieveRelevantChunks(query_embedding)

context = buildContext.buildContext(relevant_chunks)

response = generateResponse(context, query)

print(f"\nAnswer:\n{response}")