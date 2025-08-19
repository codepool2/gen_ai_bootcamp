import faiss
from langchain_chroma import Chroma
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS


def get_faiss_in_memory_vector_store(embedding):
    index = faiss.IndexFlatL2(len(embedding.embed_query("hello world")))

    return FAISS(
        embedding_function=embedding,
        index=index,
        docstore=InMemoryDocstore(),
        index_to_docstore_id={},
    )


def get_chroma_in_memory_connection(embedding):
    return Chroma(
        collection_name="example_collection",
        embedding_function=embedding
    )
