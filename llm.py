from typing import Tuple
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.embeddings import Embeddings
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from config import logger
from config import embedding_provider, embedding_model_name, llm_provider, llm_model_name, llm_api_key, llm_base_url

def load_embedding_model(llm_provider: str, embedding_model_name: str, config={}) -> Tuple[Embeddings, int]:
    logger.debug(f"LLM: Using Embedding provider '{llm_provider}' and model '{embedding_model_name}'")
    match llm_provider:
        case "ollama":
            embeddings = OllamaEmbeddings(base_url=config["ollama_base_url"], model=embedding_model_name)
            dimension = 4096
        case "openai":
            embeddings = OpenAIEmbeddings(base_url=config["llm_base_url"], api_key=config["llm_api_key"], model=embedding_model_name)
            dimension = 1536
        case "google-genai":
            embeddings = GoogleGenerativeAIEmbeddings(model=f"models/{embedding_model_name}", google_api_key=config["llm_api_key"])
            dimension = 768
        case _:
            raise ValueError(f"Invalid Embedding provider: {llm_provider}")
    return embeddings, dimension

def load_llm(llm_provider: str, llm_model: str, config={}) -> BaseChatModel:
    logger.debug(f"LLM: Using LLM provider '{llm_provider}' and model '{llm_model}'")
    match llm_provider:
        case "ollama":
                return ChatOllama(
                    temperature=0,
                    base_url=config["ollama_base_url"],
                    model=llm_model,
                    streaming=True,
                    # seed=2,
                    top_k=10,  # A higher value (100) will give more diverse answers, while a lower value (10) will be more conservative.
                    top_p=0.3,  # Higher value (0.95) will lead to more diverse text, while a lower value (0.5) will generate more focused text.
                    num_ctx=3072,  # Sets the size of the context window used to generate the next token.
                )
        case "openai":
            return ChatOpenAI(temperature=0, model_name=llm_model, streaming=True, base_url=config["llm_base_url"], api_key=config["llm_api_key"])
        case "google-genai":
            return ChatGoogleGenerativeAI(model=llm_model, streaming=True, google_api_key=config["llm_api_key"])
        case _:
            raise ValueError(f"Invalid LLM provider: {llm_provider}")

llm = load_llm(llm_provider, llm_model_name, config={"llm_api_key": llm_api_key, "llm_base_url": llm_base_url, "ollama_base_url": "http://127.0.0.1:11434"})
embeddings, dimension = load_embedding_model(embedding_provider, embedding_model_name, config={"llm_api_key": llm_api_key, "llm_base_url": llm_base_url, "ollama_base_url": "http://127.0.0.1:11434"})