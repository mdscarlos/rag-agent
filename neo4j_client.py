from langchain_neo4j import Neo4jGraph, Neo4jVector

from config import url, username, password, logger

from config import VECTOR_NODE_LABEL, VECTOR_INDEX_NAME

from llm import embeddings

# https://python.langchain.com/api_reference/neo4j/graphs/langchain_neo4j.graphs.neo4j_graph.Neo4jGraph.html
graph = Neo4jGraph(url=url, username=username, password=password)

# https://python.langchain.com/docs/integrations/vectorstores/neo4jvector/
# https://python.langchain.com/api_reference/community/vectorstores/langchain_community.vectorstores.neo4j_vector.Neo4jVector.html
vectorstore = Neo4jVector(embedding=embeddings, url=url, username=username, password=password, node_label=VECTOR_NODE_LABEL, index_name=VECTOR_INDEX_NAME)

try:
    vectorstore.create_new_index()
    vectorstore = vectorstore.from_existing_index(
        embedding=embeddings,
        index_name=VECTOR_INDEX_NAME,
        # Custom retrieval query. Used for graph expansion (linking chunks to entities).
        retrieval_query=(
            "RETURN node.`text` AS text, score, "
            "node {.*, id: node.id, `text`: Null, `embedding`: Null} AS metadata"
        ),
    )
except Exception as e:
    logger.error(f"Error creating vectorstore: {e}")