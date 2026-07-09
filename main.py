from rag_tool import search_knowledge

query = input("Ask a question: ")
print(search_knowledge.invoke(query))


