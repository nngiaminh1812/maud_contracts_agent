import uuid
import streamlit as st

from src.core.clients import init_clients
from src.core.config import settings
from src.rag.retriever import MetadataFirstRetriever
from src.agent.graph import build_agent_graph

@st.cache_resource(show_spinner="Initializing AI models and databases...")
def load_backend():
    """
    Initializes and caches the backend infrastructure for the application.
    
    This function sets up connections to the Qdrant vector database and the Neo4j 
    graph database. It also initializes the language and embedding models, 
    configures the custom metadata retriever, and compiles the LangGraph agent workflow
    with an integrated MemorySaver checkpointer.
    
    Returns:
        tuple: A tuple containing the compiled LangGraph application and the retriever instance.
    """
    qdrant_client, async_qdrant, neo4j_store, llm, embed_model = init_clients()
    
    retriever = MetadataFirstRetriever(
        qdrant_client=qdrant_client,
        async_qdrant_client=async_qdrant,
        graph_store=neo4j_store,
        embed_model=embed_model,
        collection_name=settings.collection_name,
        top_k=30
    )
    
    agent_graph = build_agent_graph(retriever)
    
    return agent_graph, retriever

def main():
    """
    Main execution function for the Streamlit chat application.
    Manages session thread isolation, transient UI state, and multi-turn reasoning.
    """
    st.set_page_config(
        page_title="Contract Intelligence Q&A",
        layout="centered"
    )

    st.title("Contract Intelligence Q&A")
    st.markdown("Ask complex structural, definitional, and multi-turn questions about your indexed agreements.")

    # Initialize session thread ID for LangGraph MemorySaver checkpointer isolation
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Sidebar for session thread management
    with st.sidebar:
        st.header("Session Management")
        st.caption(f"Active Thread ID: `{st.session_state.thread_id}`")
        if st.button("New Conversation / Reset", use_container_width=True):
            st.session_state.thread_id = str(uuid.uuid4())
            st.session_state.messages = []
            st.rerun()

    agent_graph, retriever = load_backend()

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Submit your legal inquiry here..."):
        
        st.chat_message("user").markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("assistant"):
            with st.status("Agent is processing the query...", expanded=True) as status:
                st.write("Routing query through safety verification and hybrid retrieval nodes...")
                
                # Prepare the initial state dictionary for LangGraph
                initial_state = {
                    "query": prompt,
                    "is_safe": True,
                    "retrieved_context": "",
                    "context_sufficient": False,
                    "evaluation_reasoning": "",
                    "final_response": "",
                    "messages": [{"role": "user", "content": prompt}]
                }
                
                # Invoke the compiled LangGraph workflow with thread isolation
                config = {"configurable": {"thread_id": st.session_state.thread_id}}
                final_state = agent_graph.invoke(initial_state, config=config)
                
                status.update(label="Agent processing complete", state="complete", expanded=False)

            response_text = final_state.get("final_response", "")
            st.markdown(response_text)
            
            # Display the Chain-of-Thought evaluation trace
            cot_reasoning = final_state.get("evaluation_reasoning", "")
            if cot_reasoning.strip():
                with st.expander("View Chain-of-Thought Evaluator Reason"):
                    st.markdown(cot_reasoning)

            # Display the independent LLM-as-a-Judge Quality & Faithfulness Audit
            eval_result = final_state.get("eval_result")
            if eval_result:
                with st.expander("Quality & Faithfulness Audit (LLM-as-a-Judge)"):
                    verdict = eval_result.get("overall_verdict", "PASS")
                    if verdict == "PASS":
                        st.success(f"Audit Verdict: {verdict}")
                    else:
                        st.error(f"Audit Verdict: {verdict}")

                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Faithfulness", f"{eval_result.get('faithfulness_score', 1.0) * 100:.0f}%")
                    with col2:
                        st.metric("Relevance", f"{eval_result.get('relevance_score', 1.0) * 100:.0f}%")
                    with col3:
                        is_hallucinating = eval_result.get("hallucination_detected", False)
                        st.metric("Hallucination", "Detected" if is_hallucinating else "None")

                    st.markdown(f"**Faithfulness Analysis:** {eval_result.get('faithfulness_reasoning', 'N/A')}")
                    st.markdown(f"**Relevance Analysis:** {eval_result.get('relevance_reasoning', 'N/A')}")
                    if eval_result.get("hallucination_details") and eval_result.get("hallucination_details") != "None":
                        st.markdown(f"**Hallucination Details:** {eval_result.get('hallucination_details')}")

            # Extract and display the contextual material utilized by the graph
            context_used = final_state.get("retrieved_context", "")
            if context_used.strip():
                with st.expander("View Retrieved Context Blocks"):
                    st.text(context_used)

            st.session_state.messages.append({"role": "assistant", "content": response_text})

if __name__ == "__main__":
    main()