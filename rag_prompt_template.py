from langchain.prompts import ChatPromptTemplate

rag_template = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Use the following context to answer the user's question. If the answer is not in the context, say you don't know."),
    ("human", "Context:\n{context}\n\nQuestion:\n{query}")
])

