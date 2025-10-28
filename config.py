import os

from streamlit.logger import get_logger

from dotenv import load_dotenv

load_dotenv(".env")

# Agent parameters
MAX_ITERATIONS = int(os.getenv("RAG_MAX_ITERATIONS", "9"))

# Graph retrieval caps
K_VECTOR = int(os.getenv("RAG_K_VECTOR", "3"))
MAX_TRIPLES_PER_CHUNK = int(os.getenv("RAG_MAX_TRIPLES_PER_CHUNK", "1000"))

# Chunking parameters
CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", "4000"))
CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", "12000"))

# Vector index
VECTOR_INDEX_NAME = os.getenv("RAG_VECTOR_INDEX_NAME", "user_chunks")
VECTOR_NODE_LABEL = os.getenv("RAG_VECTOR_NODE_LABEL", "Chunk")

GRAPH_EXPAND_FROM_SEED_QUERY = """
MATCH (c:Chunk {id: $id})<-[:HAS_CHUNK]-(d:Document)
MATCH (d)-[]-(a)
WHERE NOT 'Chunk' IN labels(a)
MATCH (a)-[r]-(b)
WHERE NOT type(r) IN ['MENTIONS', 'HAS_CHUNK']
  AND NOT 'Chunk' IN labels(b)
WITH '(' + coalesce(labels(a)[0],'Entity') + ':' + coalesce(a.id,'?') + ')-[:' + type(r) + ']-(' + coalesce(labels(b)[0],'Entity') + ':' + coalesce(b.id,'?') + ')' AS triple
RETURN collect(distinct triple)[0..$limit] AS triples
"""

llm_base_url = os.getenv("LLM_BASE_URL")
llm_api_key = os.getenv("LLM_API_KEY")
llm_provider = os.getenv("LLM_PROVIDER")
llm_model_name = os.getenv("LLM_MODEL")

embedding_provider = os.getenv("EMBEDDING_PROVIDER")
embedding_model_name = os.getenv("EMBEDDING_MODEL")

url = os.getenv("NEO4J_URI")
username = os.getenv("NEO4J_USERNAME")
password = os.getenv("NEO4J_PASSWORD")
# Remapping for Langchain Neo4j integration
os.environ["NEO4J_URL"] = url

logger = get_logger(__name__)