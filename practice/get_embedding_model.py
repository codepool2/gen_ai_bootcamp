import os

from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import AzureOpenAIEmbeddings

load_dotenv()
def get_azure_open_ai_embedding_model(embedding_model_name: str):
   return AzureOpenAIEmbeddings(
        azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
        model=embedding_model_name,
        api_key=os.environ["AZURE_OPENAI_API_KEY"],
        api_version='2024-02-01'
    )

def get_sentence_transformer_model(embedding_model_name:str="all-MiniLM-L6-v2"):
    return HuggingFaceEmbeddings(model_name=f"sentence-transformers/{embedding_model_name}")
