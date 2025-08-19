import time

from langchain_core.vectorstores import VectorStore

import db_comparision_test_data
from practice import get_embedding_model
from phase_2 import in_memory_db_connections
from db_comparision_test_data import documents

embedding = get_embedding_model.get_sentence_transformer_model()
chroma_client = in_memory_db_connections.get_chroma_in_memory_connection(embedding)
faiss_client = in_memory_db_connections.get_faiss_in_memory_vector_store(embedding)


docs = db_comparision_test_data.documents
indexes = db_comparision_test_data.uuids


def compare_storage_speeds(vectorstore:VectorStore):
    start = time.time()
    vectorstore.add_documents(documents=documents, ids=indexes)
    end = time.time()
    return end-start


def compare_retrieval_speeds(vectorstore:VectorStore, query:str):
    start = time.time()
    results = vectorstore.similarity_search_with_score(query, k=1)
    end = time.time()
    for res, score in results:
        print(f"* [SIM={score:3f}] {res.page_content} [{res.metadata}]")

    return end-start

chroma_client_storage_time = compare_storage_speeds(chroma_client)
faiss_client_storage_time = compare_storage_speeds(faiss_client)

print(f" Storage Time taken by chroma {chroma_client_storage_time}, by faiss {faiss_client_storage_time}")

query = "Will it be hot tomorrow?"
chroma_retrieval_speed = compare_retrieval_speeds(chroma_client, query)
faiss_retrieval_speed = compare_retrieval_speeds(faiss_client, query)
print(f" Retreival Time taken by chroma {chroma_retrieval_speed}, by faiss {faiss_retrieval_speed}")


# Storage Time taken by chroma 0.04679131507873535, by faiss 0.026648998260498047
# Retreival Time taken by chroma 0.044413089752197266, by faiss 0.00744175910949707
#In both cases, faiss out performs chroma, in faiss, we can define index, where as in chroma, we use inbuilt

# Define the comparison text
comparison_text = """
ChromaDB vs FAISS Indexing
===========================

| Feature                  | FAISS                                 | ChromaDB                             |
|--------------------------|----------------------------------------|--------------------------------------|
| Index Control            | Manual (e.g., IndexFlatL2, IVF, etc.) | Hidden (uses HNSW, not configurable) |
| Accuracy vs Speed Tradeoff | Fully configurable                   | Pre-optimized balance                |
| Metadata Filtering       | ❌ Not built-in                        | ✅ Yes                                |
| Persistent Storage       | Manual save/load                      | ✅ Built-in                           |
| Custom Distance Metrics  | ✅ Yes (L2, cosine, etc.)              | ❌ Not exposed (uses cosine)         |
| Ease of Use              | 🔧 Lower-level                         | 🧠 Higher-level, simpler API         |

Common Use Cases
----------------

FAISS:
- When you need full control over indexing strategies (Flat, IVF, PQ, HNSW)
- For large-scale vector databases (millions of embeddings)
- When you care about tuning speed vs accuracy yourself

ChromaDB:
- Ideal for LangChain and RAG systems
- When you need persistence and metadata filtering
- When you want fast and easy setup without low-level tuning
"""



