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
    configures the custom metadata retriever, and compiles the LangGraph agent workflow.
    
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
    """
    st.set_page_config(
        page_title="Contract Intelligence Q&A",
        page_icon="⚖️",
        layout="centered"
    )

    st.title("⚖️ Contract Intelligence Q&A")
    st.markdown("Ask complex structural or definitional questions about your indexed agreements.")

    agent_graph, retriever = load_backend()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Submit your legal inquiry here..."):
        
        st.chat_message("user").markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("assistant"):
            with st.status("Agent is processing the query...", expanded=True) as status:
                st.write("Routing query through verification and retrieval nodes...")
                
                # Prepare the initial state dictionary for LangGraph
                initial_state = {
                    "query": prompt,
                    "is_safe": True,
                    "retrieved_context": "",
                    "context_sufficient": False,
                    "final_response": ""
                }
                
                # Invoke the compiled LangGraph workflow
                final_state = agent_graph.invoke(initial_state)
                
                status.update(label="Agent processing complete!", state="complete", expanded=False)

            response_text = final_state["final_response"]
            st.markdown(response_text)
            
            # Extract and display the contextual material utilized by the graph
            context_used = final_state.get("retrieved_context", "")
            if context_used.strip():
                with st.expander("View Retrieved Context Blocks"):
                    st.text(context_used)

            st.session_state.messages.append({"role": "assistant", "content": response_text})

if __name__ == "__main__":
    main()