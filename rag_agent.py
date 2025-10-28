import json
from typing import Any, Dict, List, Optional

from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import StructuredTool, Tool
from pydantic import BaseModel, Field, model_validator

# from langchain import hub
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_neo4j import Neo4jGraph

from tools import vector_search
from chains import vector_graph_chain, run_cypher_chain

from config import K_VECTOR, MAX_ITERATIONS, MAX_TRIPLES_PER_CHUNK
from config import logger

# https://python.langchain.com/docs/concepts/agents/
# https://python.langchain.com/docs/how_to/agent_executor/
# https://python.langchain.com/api_reference/langchain/agents/langchain.agents.agent.AgentExecutor.html#agentexecutor
_agent_executor: Optional[AgentExecutor] = None
# TBD: migrate to LangGraph
# https://langchain-ai.github.io/langgraph/
# https://github.com/langchain-ai/langgraph
# https://github.com/langchain-ai/langgraphjs


def init_rag_agent(llm: BaseChatModel, *, vectorstore, graph: Neo4jGraph) -> None:
    """Initialize a ReAct agent with three tools: vector_graph, graph_cypher, vector_search.

    After calling this, use get_results(question, callbacks) to run queries.
    """
    global _agent_executor

    # Tools
    vector_tool = Tool(
        name="vector_search",
        description=(
            "Retrieve top-k semantically similar chunks from the Neo4j vector index for a natural-language question.\n"
            "When to use: First attempt for most questions. If the retrieved text enables a confident, grounded answer, answer directly using these chunks.\n"
            "Otherwise, use the chunks of text you discovered to refine the next step.\n"
            "Input: natural-language question.\n"
            "Output (JSON list): [{'id','text','score',...}].\n"
            "Guidance: Call at most once per turn; Identify candidate entities, dates, ids, and terms that could refine a follow-up search."
        ),
        func=lambda q: json.dumps(vector_search(vectorstore, q, k=K_VECTOR), ensure_ascii=False, default=str),
    )

    vector_graph_callable = vector_graph_chain(vectorstore, graph)
    vector_graph_tool = Tool(
        name="vector_graph",
        description=(
            "Run after 'vector_search' when more context or graph-aware augmentation is needed.\n"
            "Refine the question using entities/terms identified from 'vector_search' (e.g., add names, types, filters).\n"
            "Function: Perform a refined semantic search and augment each chunk with nearby knowledge-graph facts.\n"
            "Input: refined natural-language question informed by the prior step.\n"
            "Output (JSON): {'chunks': [...], 'kg_triples': ['(Entity)-[:RELATIONSHIP]-(Entity)', ...]}.\n"
            "Guidance: Use returned triples only as hints; you will write Cypher yourself and run it via 'run_cypher'.\n"
            "Call at most once per turn. Prefer answering now if sufficient; only proceed to 'run_cypher' for strict lists/counts/filters or exact relationships."
        ),
        func=lambda q: json.dumps(vector_graph_callable(q), ensure_ascii=False, default=str),
    )

    run_cypher_callable = run_cypher_chain(graph)
    run_cypher_tool = Tool(
        name="run_cypher",
        description=(
            "Execute a read-only Cypher query against Neo4j.\n"
            f"Rules: Only MATCH/OPTIONAL MATCH/WITH/WHERE/RETURN/ORDER BY/LIMIT are allowed; LIMIT must be present and <= {MAX_TRIPLES_PER_CHUNK}.\n"
            "Rejects any writes or admin (CREATE, MERGE, SET, DELETE, DROP, CALL, LOAD, REMOVE, INDEX, CONSTRAINT, PROFILE, EXPLAIN, USE, START, TRANSACTION).\n"
            "Always MATCH nodes by id property (e.g., MATCH (h:Person {id: 'Hermes'})).\n"
            "Input: raw Cypher string (you write it). Output: JSON list of rows (dicts)."
        ),
        func=lambda q: json.dumps(run_cypher_callable(q), ensure_ascii=False, default=str),
    )

    tools = [vector_tool, vector_graph_tool, run_cypher_tool]
    logger.debug("Agent tools registered: %s", [t.name for t in tools])

    # prompt = hub.pull("hwchase17/react")
    # logger.debug(f"ReAct prompt: {prompt}")
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            (
                "You are an expert RAG agent. Always respond in the same language as the user's question.\n"
                "You have access to the following tools:\n{tools}\n\n"
                "Follow this exact format when deciding and acting:\n"
                "Thought: reasoning about what to do next\n"
                "Action: one of [{tool_names}]\n"
                "Action Input: the input for the action\n"
                "Observation: the result of the action\n"
                "(Repeat Thought/Action/Action Input/Observation as needed).\n"
                "When you have the final answer:\n"
                "Thought: I now know the final answer\n"
                "Final Answer: your answer to the user\n\n"
                "When generating Cypher, follow these rules strictly:\n"
                "- Read-only: use MATCH/OPTIONAL MATCH/WITH/WHERE/RETURN/ORDER BY/LIMIT.\n"
                f"- Always include LIMIT <= {MAX_TRIPLES_PER_CHUNK}.\n"
                "- Single statement only\n"
                "- Nodes have a single property 'id'; never use 'name'.\n"
                "- Always enclose node entities in backticks (e.g., `Person`, `Mythological figure`, `Document`).\n"
                "- Prefer simple, robust patterns; do not invent labels/relationships beyond what you have in the knowledge graph returned from the 'vector_graph' tool.\n"
                "- Prefer abstract exploration patterns that are resilient to missing labels/edges, for example: match '(a:`Person`)-[r]-(b:`Person`) RETURN a,r,b' and 'OPTIONAL MATCH (p:`Person` {{id:'Albert Einstein'}})-[r]-(a) RETURN p, r, a'\n"
                "- If label uncertainty exists, use Person and id filters."
            ),
        ),
        ("human", "{input}"),
        ("ai", "{agent_scratchpad}"),
    ])
    logger.debug("Loaded custom ReAct prompt with language mirroring.")

    agent = create_react_agent(llm, tools, prompt)
    _agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        return_intermediate_steps=True,
        max_iterations=MAX_ITERATIONS,
        handle_parsing_errors=True,
    )
    logger.info("RAG agent initialized.")


def get_results(question: str, callbacks: Optional[List[Any]] = None) -> Dict[str, Any]:
    """Run the initialized agent and return the result dict.

    Returns a dict with keys like: input, output, intermediate_steps.
    """
    if _agent_executor is None:
        raise RuntimeError("rag_agent is not initialized. Call init_rag_agent(...) first.")

    resp = _agent_executor.invoke({"input": question}, callbacks=callbacks or [])
    return resp