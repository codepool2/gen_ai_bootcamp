from enum import Enum
from typing import List

from pydantic import BaseModel
from langchain_core.embeddings import Embeddings
from sentence_transformers import SentenceTransformer


class EmbeddingModel(Enum):
    AZURE_EMBEDDING_MODEL = 'text-embedding-3-small-1'
    ALL_MP_NET_BASE_V2 = "all-mpnet-base-v2"  # 768 dimension
    MULTI_QA_MINILM_L6_COS_V1 = "multi-qa-MiniLM-L6-cos-v1"  # 384 Optimized for semantic search
    ALL_MINILM_L6_V2 = "all-MiniLM-L6-v2"  # 384   Small, fast, very good general-purpose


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
