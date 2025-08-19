import chromadb
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings


def get_vector_db_client(embedding_model: Embeddings, collection: str = "search_data_collection") -> Chroma:
    return Chroma(
        collection_name=collection,
        embedding_function=embedding_model,
        client=get_chroma_client()
    )

def get_vector_db_client_in_memory(embedding_model: Embeddings, collection: str = "search_data_collection") -> Chroma:
    return Chroma(
        collection_name=collection,
        embedding_function=embedding_model,
        client=get_chroma_client()
    )


def get_chroma_client():
    return chromadb.HttpClient(host="localhost", port=8000, ssl=False)
