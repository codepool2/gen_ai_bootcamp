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
import json
import os
from uuid import uuid4

import get_llm_client
import rag_prompt_template
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document

import get_embedding_model
import vector_db_client

load_dotenv()


def load_documents_to_chroma_vector_store(docs: list[Document], vector_client: Chroma):
    uuids = [str(uuid4()) for _ in range(len(docs))]
    vector_client.add_documents(documents=docs, ids=uuids)


class BasicRAG:

    def __init__(self, vector_store_type="chroma"):
        """
        TODO: Initialize RAG system
        
        Args:
            vector_store_type (str): Type of vector store to use (faiss/chromadb)
        """
        # self.dial_client = DIALClient()
        self.vector_store_type = vector_store_type
        self.embedding_model = os.getenv("azure_embedding_model")
        if self.vector_store_type == 'chroma':
            self.chroma_vector_client = (
                vector_db_client.get_vector_db_client(
                    get_embedding_model.get_azure_open_ai_embedding_model(self.embedding_model)))
        # TODO: Initialize vector store and embeddings

    def load_documents(self, content_dir: str = "data/extracted_content") -> list[Document]:
        """
        TODO: Load processed documents from content directory
        
        Args:
            content_dir (str): Directory containing processed content
        """
        file_name = 'search_data_chunks.json'
        try:
            # Create the directory if it doesn't exist

            # Construct the full file path
            file_path = os.path.join(content_dir, file_name)
            # Open the file and write/append the text
            with open(file_path, 'r', encoding='utf-8') as file:
                data = json.load(file)
                return [Document(page_content=doc["page_content"], metadata=doc.get("metadata", {})) for doc in data]

        except OSError as e:
            print(f"Error: {e}")
        return None

    def create_vector_store(self, documents: list[Document]):
        """
        TODO: Create vector store from documents
        
        Args:
            documents (list): List of documents to index
        """

        if self.vector_store_type == 'chroma':
            load_documents_to_chroma_vector_store(documents, self.chroma_vector_client)

        else:
            print("Unsupported db type")

    def retrieve_relevant_docs(self, query: str, k: int = 3) -> list[Document]:
        """
        TODO: Retrieve relevant documents for query
        
        Args:
            query (str): User query
            k (int): Number of documents to retrieve
            
        Returns:
            list: List of relevant documents
        """
        return self.chroma_vector_client.similarity_search(query=query, k=k)

    def generate_response(self, query: str, retrieved_docs: list[Document]):
        """
        TODO: Generate response using DIAL API and retrieved context
        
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

        res = get_llm_client.client.invoke(prompt)

        return res

    def query(self, query: str):
        """
        TODO: Complete RAG pipeline - retrieve and generate
        
        Args:
            query (str): User query
            
        Returns:
            str: Generated response
        """
        docs = self.load_documents()
        self.create_vector_store(docs)
        result = self.retrieve_relevant_docs(query)
        output = self.generate_response(query, result)
        print(output)

if __name__ == "__main__":
    basicRag = BasicRAG()
    basicRag.query("what is the subject about")
    # parser = argparse.ArgumentParser(description="Basic RAG Question Answering")
    # parser.add_argument("--query", required=True, help="Query to ask")
    # parser.add_argument("--vector-store", default="faiss", choices=["faiss", "chromadb"], help="Vector store type")
    #
    # args = parser.parse_args()
    #
    # # TODO: Implement main execution logic
    # print(f"TODO: Answer query: {args.query}")
#
# basicRag = BasicRAG()
# basicRag.query("what is the subject about")
