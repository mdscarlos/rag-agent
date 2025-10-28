
from typing import Callable, List, Dict, Any
import re

from langchain_core.language_models.chat_models import BaseChatModel

from langchain_neo4j import Neo4jGraph

from tools import vector_search, graph_expand_from_seed

from config import K_VECTOR, MAX_TRIPLES_PER_CHUNK

from config import logger

def run_cypher_chain(graph: Neo4jGraph) -> Callable[[str], List[Dict[str, Any]]]:
    def _run(query: str) -> List[Dict[str, Any]]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("run_cypher requires a non-empty Cypher string")
        q = query.replace("```", "").strip()
        if q.lower().startswith("cypher"):
            q = q[6:].strip()
        u = q.upper()
        forbidden = ["CREATE", "MERGE", "SET ", "DELETE", "DROP", "CALL", "LOAD", "REMOVE", "INDEX", "CONSTRAINT", "PROFILE", "EXPLAIN", "USE ", "START", "TRANSACTION"]
        if any(tok in u for tok in forbidden):
            raise ValueError("Only read-only Cypher is allowed (MATCH/OPTIONAL MATCH/WITH/WHERE/RETURN/ORDER BY/LIMIT)")
        if "MATCH" not in u or "RETURN" not in u or "LIMIT" not in u:
            raise ValueError(f"Query must include MATCH, RETURN and LIMIT (<= {MAX_TRIPLES_PER_CHUNK})")
        m = re.search(r"LIMIT\s+(\d+)", u)
        if not m or int(m.group(1)) > MAX_TRIPLES_PER_CHUNK:
            raise ValueError(f"LIMIT must be present and <= {MAX_TRIPLES_PER_CHUNK}")
        results = graph.query(q)
        logger.debug(f"Results: {results}")
        return results
    return _run

def vector_graph_chain(vectorstore, graph: Neo4jGraph) -> Callable[[str], Dict[str, List]]:
    def _run(question: str) -> Dict[str, List]:
        hits = vector_search(vectorstore, question, k=K_VECTOR)
        if not hits:
            return {"chunks": [], "kg_triples": []}
        # Use ONLY the first hit's chunk id to expand the KG context to avoid repetition
        seed_id = hits[0]["id"]
        triples_list = graph_expand_from_seed(graph, seed_id)
        return {
            "chunks": hits,
            "kg_triples": triples_list,
        }
    return _run