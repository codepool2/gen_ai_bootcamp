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

import time
from typing import List, Dict
from langchain_chroma import Chroma
from langchain_core.documents import Document

from practice import get_embedding_model
import vector_db_client
from phase_2.embedding_comparision_utility import EmbeddingModel, EmbeddingComparisionModel


class EmbeddingComparison:
    collection_names = {
        "text-embedding-3-small-1": "text_embedding_3_small_1_docs",
        "all-mpnet-base-v2": "all_mpnet_base_v2_docs",
        "multi-qa-MiniLM-L6-cos-v1": "multi_qa_MiniLM_L6_cos_v1_docs",
        "all-MiniLM-L6-v2": "all_MiniLM_L6_v2_docs"
    }

    def __init__(self):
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
        for model_name, model_embedding in self.embedding_models.items():
            self.embedding_vector_stores[model_name] = vector_db_client.get_vector_db_client_in_memory(model_embedding,
                                                                                             EmbeddingComparison.collection_names[
                                                                                                 model_name])

    def load_sentence_transformers_model(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Args:
            model_name (str): Name of the sentence-transformers model

        Returns:
            Embedding model object
        """
        return get_embedding_model.get_sentence_transformer_model(embedding_model_name=model_name)

    def load_other_embedding_models(self):
        """
            Returns:
            Dict of embedding models
        """
        return {EmbeddingModel.AZURE_EMBEDDING_MODEL.value: get_embedding_model.get_azure_open_ai_embedding_model(
            EmbeddingModel.AZURE_EMBEDDING_MODEL.value)}

    def measure_embedding_speed(self, texts: List[str], model_name: str) -> float:
        """
         Args:
            texts (List[str]): Test texts
            model_name (str): Name of the model

        Returns:
            float: Average time per embedding
        """
        # add embeddings to db
        vector_store = self.embedding_vector_stores[model_name]
        vector_store.reset_collection()
        vector_store.add_texts(texts)

        # calculate time take to embed
        model = self.embedding_models.get(model_name)
        start = time.time()
        model.embed_documents(texts)
        end = time.time()
        return float(end - start) / len(texts)

    def evaluate_embedding_quality(self, model_name: str, query: str) -> Dict[str, str]:
        """
        Args:
            model_name (str): Name of the model to evaluate

        Returns:
            Dict[str, float]: Quality metrics
        """
        response_and_scores: Dict[str, str] = {}
        vector_store = self.embedding_vector_stores[model_name]
        similarity_scores: list[tuple[Document, float]] = vector_store.similarity_search_with_score(query=query)

        response_and_scores["content"] = similarity_scores[0][0].page_content
        response_and_scores["score"] = str(similarity_scores[0][1])

        return response_and_scores

    def compare_embedding_dimensions(self, model_name: str)->int:
        """
        Returns:
            Dict[str, int]: Embedding dimensions for each model
        """
        return len(self.embedding_models[model_name].embed_query("hi"))

    def run_comparison(self):

        print("=== Embedding Model Comparison Report ===")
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
        query = "name movie which is scifi"
        all_models_params_result: list[EmbeddingComparisionModel] = []
        for value in EmbeddingModel:
            embedding_time = self.measure_embedding_speed(texts=test_data, model_name=value.value)
            similarity_scores: Dict[str, str] = self.evaluate_embedding_quality(model_name=value.value, query=query)
            embedding_dimension = self.compare_embedding_dimensions(model_name=value.value)
            all_models_params_result.append(EmbeddingComparisionModel(name=value.value,
                                                            dimension=embedding_dimension,
                                                            embedding_speed=embedding_time,
                                                            embed_query=query,
                                                            response1=similarity_scores["content"],
                                                            cosine_score=similarity_scores["score"]
                                                            ))

        print(all_models_params_result)
        model_dicts = [m.model_dump() for m in all_models_params_result]
        with open("phase_2/model_comparision_latest.json", 'a', encoding='utf-8') as file:
            json.dump(model_dicts, file, indent=4, ensure_ascii=False)

        print(all_models_params_result)


if __name__ == "__main__":
    comparison = EmbeddingComparison()
    comparison.run_comparison()
