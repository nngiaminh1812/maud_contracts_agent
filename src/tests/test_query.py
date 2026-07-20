import sys
import logging
from src.core.clients import init_clients
from src.core.config import settings
from src.rag.retriever import MetadataFirstRetriever

def setup_test_logging():
    """Configures standard stream logging for the isolated query test."""
    logging.basicConfig(
        stream=sys.stdout,
        level=logging.INFO,
        format="%(message)s"
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

def run_isolated_queries():
    """
    Executes intent-routed queries against the ingested Acceleron/Merck contract.
    """
    setup_test_logging()
    
    print("="*80)
    print("🔄 INITIALIZING BACKEND CLIENTS")
    print("="*80)
    qdrant_client, async_qdrant, neo4j_store, llm, embed_model = init_clients()
    
    retriever = MetadataFirstRetriever(
        qdrant_client=qdrant_client,
        async_qdrant_client=async_qdrant,
        graph_store=neo4j_store,
        embed_model=embed_model,
        collection_name=settings.collection_name,
        top_k=4
    )
    
    # Test 1: Definition Intent (Should route ONLY to Qdrant)
    query_1 = "What is the definition of a Company Material Adverse Effect in the Agreement and Plan of Merger?"
    print(f"\n📝 TEST QUERY 1: {query_1}")
    print("-" * 80)
    
    nodes_1 = retriever.retrieve(query_1)
    for i, node in enumerate(nodes_1):
        source = node.node.metadata.get("source", "qdrant_vector")
        print(f"Result {i+1} | Source: {source.upper()} | Score: {node.score:.3f}")
        # Print the first 150 characters to verify payload
        print(f"Preview: {node.node.text[:150]}...\n")


    # Test 2: Relational/Multi-Hop Intent (Should route to Qdrant + Neo4j)
    query_2 = "Regarding the Agreement and Plan of Merger dated September 29, 2021, what are the obligations of the Purchaser regarding the Offer Price?"
    print(f"\n🔗 TEST QUERY 2: {query_2}")
    print("-" * 80)
    
    nodes_2 = retriever.retrieve(query_2)
    for i, node in enumerate(nodes_2):
        source = node.node.metadata.get("source", "qdrant_vector")
        print(f"Result {i+1} | Source: {source.upper()} | Score: {node.score:.3f}")
        
        if source == "neo4j":
            print(f"Triplet: {node.node.text}\n")
        else:
            print(f"Preview: {node.node.text[:150]}...\n")

if __name__ == "__main__":
    run_isolated_queries()