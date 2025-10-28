import time
import json
import streamlit as st

from config import logger
from llm import llm

from utils import handle_upload

from rag_agent import init_rag_agent, get_results

from neo4j_client import graph, vectorstore

def main():
    st.header("📄Chat with your PDF files")
    try:
        init_rag_agent(llm, vectorstore=vectorstore, graph=graph)
    except Exception as e:
        logger.error(f"Agent initialization failed: {e}")

    # upload your pdf file
    file = st.file_uploader("Upload your PDF", type="pdf")

    if file is not None and st.session_state.get("uploaded_file_name") != file.name:
        t0 = time.time()
        handle_upload(file)
        st.session_state["uploaded_file_name"] = file.name
        logger.info(f"Ingested in {(time.time() - t0):.2f} seconds")

    # Accept user questions/query (available even without PDF upload)
    query = st.text_input("Ask questions about your PDF file")

    if query:
        try:
            agent_response = get_results(question=query, callbacks=[])
            output = agent_response.get("output") or agent_response.get("final_output") or ""
            logger.debug(f"agent_response: {agent_response}")
            logger.debug(f"output: {output}")
            st.markdown(output)

            # Also print the thought process (non-streaming)
            steps = agent_response.get("intermediate_steps", [])
            if steps:
                st.subheader("Thought process")
                for i, (action, observation) in enumerate(steps, 1):
                    st.markdown(f"**Step {i}: {getattr(action, 'tool', 'agent')}**")
                    if getattr(action, "log", None):
                        st.markdown("Thought / Action log:")
                        st.code(action.log)
                    st.markdown("Action Input:")
                    try:
                        st.code(action.tool_input if isinstance(action.tool_input, str) else json.dumps(action.tool_input, ensure_ascii=False, indent=2))
                    except Exception:
                        st.code(str(getattr(action, 'tool_input', '')))
                    st.markdown("Observation:")
                    try:
                        st.code(observation if isinstance(observation, str) else json.dumps(observation, ensure_ascii=False, indent=2))
                    except Exception:
                        st.code(str(observation))
        except Exception as e:
            st.error(f"Agent failed: {e}")
            logger.error(f"Agent failed: {e}")

if __name__ == "__main__":
    main()