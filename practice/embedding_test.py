# from sentence_transformers import SentenceTransformer

# Load the model

from sentence_transformers import SentenceTransformer,util
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


import get_embedding_model
from vector_db_client import get_vector_db_client

print("here")
model = SentenceTransformer('multi-qa-MiniLM-L6-cos-v1')
corpus = [
    "Baahubali is an epic historical drama directed by Rajamouli.",
    "Magadheera is a reincarnation-based romantic action film.",
    "Eega is a revenge story told from the perspective of a housefly.",
    "RRR is a fictional story set during the Indian freedom struggle.",
    "Vikramarkudu is a high-octane action movie with a cop as the hero.",
    "Chatrapathi portrays the story of a displaced refugee's struggle.",
    "Yamadonga blends fantasy and action in the world of Yamaloka.",
    "Maryada Ramanna is a comedy-drama with unexpected twists.",
    "Student No. 1 was Rajamouli's directorial debut starring Jr NTR.",
    "Sye revolves around a rugby match between students and gangsters."
]
#
corpus_embeddings = model.encode(corpus, convert_to_tensor=True)
query = "directoral debut of rajamouli"
query_embedding = model.encode(query, convert_to_tensor=True)
cos_scores = util.cos_sim(query_embedding, corpus_embeddings)[0]

top_k = 3
top_results = np.argpartition(-cos_scores, range(top_k))[:top_k]

print(f"\nQuery: {query}\n")
for idx in top_results:
    print(f"Score: {cos_scores[idx]:.4f} - {corpus[idx]}")

azure_model = get_embedding_model.get_azure_open_ai_embedding_model("text-embedding-3-small-1")
corpus_embeddings_azure=azure_model.embed_documents(corpus)



azure_vector_store = get_vector_db_client(azure_model)
azure_vector_store.add_texts(texts=corpus)



results = azure_vector_store.similarity_search_with_score(
    query, k=3
)
for res, score in results:
    print(f"* [SIM={score:3f}] {res.page_content} [{res.metadata}]")



azure_query_embeddings = azure_model.embed_query(query)

       # shape: (dim,)

# Step 5: Convert to NumPy arrays and reshape
doc_embeddings = np.array(corpus_embeddings_azure)                    # shape: (N, dim)
query_embedding = np.array(azure_query_embeddings).reshape(1, -1)   # shape: (1, dim)

# Step 6: Calculate cosine similarities
similarities = cosine_similarity(query_embedding, doc_embeddings)[0]

# Step 7: Display ranked results
top_k = 3
top_indices = similarities.argsort()[-top_k:][::-1]

print(f"\nQuery: {query}\n")
for i in top_indices:
    print(f"Score: {similarities[i]:.4f} | Document: {corpus[i]}")


print(f"Dimesnion of sentence transformer {model.get_sentence_embedding_dimension()}")
print(f"Dimesnion of azure {len(azure_model.embed_query("hi"))}")


