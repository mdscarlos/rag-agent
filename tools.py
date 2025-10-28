
from typing import List, Dict, Any

from langchain_neo4j import Neo4jVector, Neo4jGraph

from config import GRAPH_EXPAND_FROM_SEED_QUERY, K_VECTOR, MAX_TRIPLES_PER_CHUNK
from config import logger

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_experimental.graph_transformers import LLMGraphTransformer

def vector_search(vectorstore: Neo4jVector, query: str, *, k: int = K_VECTOR) -> List[Dict[str, Any]]:
    results = vectorstore.similarity_search_with_score(query, k=k)
    out: List[Dict[str, Any]] = []
    for doc, score in results:
        cid = doc.metadata.get("id")
        if cid:
            out.append({"id": cid, "text": doc.page_content or "", "score": score})
    return out

def extract_knowledge_graph(llm: BaseChatModel, graph: Neo4jGraph, chunks: List[str], ids: List[str], *, doc_id: str) -> None:
    # Knowledge Graph extraction from Chunk texts using LLMGraphTransformer
    try:
        transformer = LLMGraphTransformer(llm=llm)
        lc_docs = [Document(page_content=t, metadata={"id": cid}) for cid, t in zip(ids, chunks)]
        graph_docs = transformer.convert_to_graph_documents(lc_docs)

        # logger.debug(f"graph_docs: {graph_docs}")

        # Create entities and relationships
        graph.add_graph_documents(graph_docs, include_source=False, baseEntityLabel=False) # research with include_source and baseEntityLabel = True?

        # Link entities mentioned in the document to the Document (doc-level MENTIONS)
        doc_mentions: List[Dict[str, str]] = []
        for gd in graph_docs:
            for node in gd.nodes:
                doc_mentions.append({
                    "node_id": node.id,
                    "node_type": node.type,
                })
        if doc_mentions:
            # Build per-type batches to avoid Cypher label interpolation
            by_type = {}
            for r in doc_mentions:
                by_type.setdefault(r["node_type"], []).append(r)
            for node_type, rows in by_type.items():
                graph.query(
                    f"""
                    UNWIND $rows AS row
                    MATCH (d:Document {{id: $doc_id}})
                    MATCH (e:`{node_type}` {{id: row.node_id}})
                    MERGE (d)-[:MENTIONS]->(e)
                    """,
                    params={"rows": rows, "doc_id": doc_id},
                )
    except Exception as e:
        logger.error(f"KG extraction skipped or failed: {e}")

def graph_expand_from_seed(graph: Neo4jGraph, seed_chunk_id: str, limit: int = MAX_TRIPLES_PER_CHUNK) -> List[str]:
    if not seed_chunk_id:
        return []
    query = GRAPH_EXPAND_FROM_SEED_QUERY
    rows = graph.query(query, params={"id": seed_chunk_id, "limit": limit})
    if rows and "triples" in rows[0]:
        return rows[0]["triples"]
    return []