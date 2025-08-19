"""
TODO: Compare different embedding models

Requirements:
1. Test sentence-transformers embeddings (e.g., all-MiniLM-L6-v2)
2. Test other embedding models (if available)
3. Compare embedding quality using similarity tasks
4. Compare embedding speed and computational requirements
5. Document when to use which embedding model

Example usage:
    python embedding_comparison.py
"""
import json
from enum import Enum

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from sentence_transformers import SentenceTransformer
import time
from typing import List, Dict

import get_embedding_model
import vector_db_client



class EmbeddingModel(Enum):
    AZURE_EMBEDDING_MODEL = 'text-embedding-3-small-1'
    ALL_MP_NET_BASE_V2 = "all-mpnet-base-v2"  # 768 dimension
    MULTI_QA_MINILM_L6_COS_V1 = "multi-qa-MiniLM-L6-cos-v1"  # 384 Optimized for semantic search
    ALL_MINILM_L6_V2 = "all-MiniLM-L6-v2"  # 384   Small, fast, very good general-purpose


from pydantic import BaseModel
class EmbeddingComparisionModel(BaseModel):
    name: str
    dimension: int
    embedding_speed: float
    embed_query: str
    response1: str
    cosine_score: str

class SentenceTransformerEmbeddings(Embeddings):
    def __init__(self, model_name: str):
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, documents: List[str]) -> List[List[float]]:
        return self.model.encode(documents)

    def embed_query(self, query: str) -> List[float]:
        return self.model.encode([query])[0]

class EmbeddingComparison:
    collection_names = {
        "text-embedding-3-small-1": "text_embedding_3_small_1_docs",
        "all-mpnet-base-v2": "all_mpnet_base_v2_docs",
        "multi-qa-MiniLM-L6-cos-v1": "multi_qa_MiniLM_L6_cos_v1_docs",
        "all-MiniLM-L6-v2": "all_MiniLM_L6_v2_docs"

    }

    def __init__(self):
        """
        TODO: Initialize embedding models for comparison
        """
        self.embedding_vector_stores: Dict[str, Chroma] = {}
        self.embedding_models = {
            EmbeddingModel.ALL_MP_NET_BASE_V2.value: self.load_sentence_transformers_model(
                model_name=EmbeddingModel.ALL_MP_NET_BASE_V2.value),
            EmbeddingModel.MULTI_QA_MINILM_L6_COS_V1.value: self.load_sentence_transformers_model(
                model_name=EmbeddingModel.MULTI_QA_MINILM_L6_COS_V1.value
            ),
            EmbeddingModel.ALL_MINILM_L6_V2.value: self.load_sentence_transformers_model()

        }

        self.embedding_models.update(self.load_other_embedding_models())

        for k, v in self.embedding_models.items():
            self.embedding_vector_stores[k] = vector_db_client.get_vector_db_client(v,
                                                                                    EmbeddingComparison.collection_names[
                                                                                        k])

    def load_sentence_transformers_model(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        TODO: Load sentence-transformers model
        
        Args:
            model_name (str): Name of the sentence-transformers model
            
        Returns:
            Embedding model object
        """

        # return SentenceTransformer(model_name)
        return SentenceTransformerEmbeddings(model_name)

    def load_other_embedding_models(self):
        """
        TODO: Load other embedding models for comparison
        
        Returns:
            Dict of embedding models
        """
        return {EmbeddingModel.AZURE_EMBEDDING_MODEL.value: get_embedding_model.get_azure_open_ai_embedding_model(
            EmbeddingModel.AZURE_EMBEDDING_MODEL.value)}

    def measure_embedding_speed(self, texts: List[str], model_name: str) -> float:
        """
        TODO: Measure time to generate embeddings
        
        Args:
            texts (List[str]): Test texts
            model_name (str): Name of the model
            
        Returns:
            float: Average time per embedding
        """
        vector_store = self.embedding_vector_stores[model_name]
        vector_store.reset_collection()
        vector_store.add_texts(texts)
        if model_name is not EmbeddingModel.AZURE_EMBEDDING_MODEL.value:
            model = self.embedding_models.get(model_name)
            start = time.time()
            model.embed_documents(texts)
            end = time.time()
            return float(end - start) / len(texts)
        else:
            azure_model = self.embedding_models.get(model_name)
            start = time.time()
            azure_model.embed_documents(texts)
            end = time.time()
            return float(end - start) / len(texts)
        # add embedding to vector store

    def evaluate_embedding_quality(self, model_name: str, query: str) -> Dict[str, str]:
        """
        TODO: Evaluate embedding quality using similarity tasks
        
        Args:
            model_name (str): Name of the model to evaluate
            
        Returns:
            Dict[str, float]: Quality metrics
            :param model_name:
            :param query:
        """
        response_and_scores: Dict[str, str] = {}
        vector_store = self.embedding_vector_stores[model_name]
        similarity_scores: list[tuple[Document, float]] = vector_store.similarity_search_with_score(query=query)

        response_and_scores["content"] = similarity_scores[0][0].page_content
        response_and_scores["score"] = str(similarity_scores[0][1])

        return response_and_scores

    def compare_embedding_dimensions(self, model_name: str)->int:
        """
        TODO: Compare embedding dimensions and their impact
        
        Returns:
            Dict[str, int]: Embedding dimensions for each model
        """

        # if model_name is not EmbeddingModel.AZURE_EMBEDDING_MODEL.value:
        #     return self.embedding_models[model_name].get_sentence_embedding_dimension()
        return len(self.embedding_models[model_name].embed_query("hi"))

    def run_comparison(self, texts: [str]):
        """
        TODO: Run complete embedding model comparison
        :param data:
        """
        print("=== Embedding Model Comparison Report ===")
        print("TODO: Implement comparison logic")

        query = "name movie which is scifi"


        all_modes_data:list[EmbeddingComparisionModel] = []
        for value in EmbeddingModel:
            embedding_time = self.measure_embedding_speed(texts=texts, model_name=value.value)
            similarity_scores: Dict[str,str] = self.evaluate_embedding_quality(model_name=value.value, query=query)
            embedding_dimension = self.compare_embedding_dimensions(model_name=value.value)
            all_modes_data.append(EmbeddingComparisionModel(name=value.value,
                                      dimension=embedding_dimension,
                                      embedding_speed=embedding_time,
                                      embed_query=query,
                                      response1=similarity_scores["content"],
                                      cosine_score=similarity_scores["score"]
                                      ))

        print(all_modes_data)
        model_dicts = [m.model_dump() for m in all_modes_data]
        with open("model_comparision.json", 'a', encoding='utf-8') as file:
            json.dump(model_dicts, file, indent=4, ensure_ascii=False)

        # TODO: Load test data
        # TODO: Compare embedding speed
        # TODO: Compare embedding quality
        # TODO: Compare computational requirements
        # TODO: Generate recommendations


if __name__ == "__main__":
    test_data = [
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

    comparison = EmbeddingComparison()
    comparison.run_comparison(test_data)


# # Load from file
# with open("models.json", "r", encoding="utf-8") as f:
#     loaded_data = json.load(f)
#
# # Convert list of dicts back to model instances
# models_loaded = [EmbeddingComparisionModel(**d) for d in loaded_data]
#
# # Example usage
# for model in models_loaded:
#     print(f"{model.name} → Cosine Score: {model.cosine_score}")
