"""
TODO: Implement basic RAG system using vector stores and DIAL API

Requirements:
1. Load processed content from extract_content.py
2. Create embeddings and populate vector store
3. Implement similarity search for retrieval
4. Build prompt template with retrieved context
5. Generate responses using EPAM DIAL API

Example usage:
    python basic_rag.py --query "What is the main topic of the content?"
"""

import argparse
import json
import os
from uuid import uuid4

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langchain_core.vectorstores import VectorStore

from practice import get_embedding_model
from phase_2 import in_memory_db_connections
from phase_3 import rag_prompt_template, get_llm_client

load_dotenv()


class BasicRAG:
    def __init__(self, vector_store_type="faiss"):
        """
        Args:
            vector_store_type (str): Type of vector store to use (faiss/chromadb)
        """
        self.vector_store_type = vector_store_type
        self.vector_embedding = get_embedding_model.get_sentence_transformer_model()
        self.chroma_vector_store = in_memory_db_connections.get_chroma_in_memory_connection(self.vector_embedding)
        self.faiss_vector_store = in_memory_db_connections.get_faiss_in_memory_vector_store(self.vector_embedding)

    def load_documents(self, content_dir: str = "data/extracted_content") -> list[Document]:
        """
        Args:
            content_dir (str): Directory containing processed content
        """
        file_name = 'search_data_chunks.json'
        try:
            file_path = os.path.join(content_dir, file_name)
            with open(file_path, 'r', encoding='utf-8') as file:
                data = json.load(file)
                return [Document(page_content=doc["page_content"], metadata=doc.get("metadata", {})) for doc in data]

        except OSError as e:
            print(f"Error: {e}")
        return []

    def create_vector_store(self, documents: list[Document]):
        """
        Args:
            documents (list): List of documents to index
        """

        if self.vector_store_type == 'chromadb':
            self.add_docs_to_vector_store(documents, self.chroma_vector_store)
        else:
            self.add_docs_to_vector_store(documents, self.faiss_vector_store)

    def add_docs_to_vector_store(self, docs: list[Document], vector_client: VectorStore):
        uuids = [str(uuid4()) for _ in range(len(docs))]
        vector_client.add_documents(documents=docs, ids=uuids)

    def retrieve_relevant_docs(self, query: str, k: int = 3):
        """
        Args:
            query (str): User query
            k (int): Number of documents to retrieve

        Returns:
            list: List of relevant documents
        """
        if self.vector_store_type == 'chromadb':
            return self.chroma_vector_store.similarity_search(query=query, k=k)
        else:
            return self.faiss_vector_store.similarity_search(query=query, k=k)

    def generate_response(self, query: str, retrieved_docs: list[Document])->BaseMessage:
        """
        Args:
            query (str): User query
            retrieved_docs (list): Retrieved relevant documents

        Returns:
            str: Generated response
        """
        prompt = rag_prompt_template.rag_template.format_messages(
            context=retrieved_docs,
            query=query
        )

        return get_llm_client.client.invoke(prompt)

    def query(self, query: str):
        """
        Args:
            query (str): User query

        Returns:
            str: Generated response
        """
        docs = self.load_documents()
        self.create_vector_store(docs)
        result = self.retrieve_relevant_docs(query)
        output:BaseMessage = self.generate_response(query, result)
        print(output.content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Basic RAG Question Answering")
    parser.add_argument("--query", required=True, help="Query to ask")
    parser.add_argument("--vector_store", default="chromadb", choices=["faiss", "chromadb"], help="Vector store type")

    args = parser.parse_args()
    print(f"Answer query: {args.query}")
    BasicRAG(f"{args.vector_store}").query(f"{args.query}")

