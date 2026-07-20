import sys
import logging
from llama_index.core import Document, PropertyGraphIndex, Settings
from llama_index.core.indices.property_graph import DynamicLLMPathExtractor
from llama_index.vector_stores.qdrant import QdrantVectorStore

from src.core.clients import init_clients
from src.core.config import settings

def setup_test_logging():
    """
    Configures standard stream logging for the isolated pipeline test execution.
    
    Silences verbose network polling traffic while keeping primary operational status visible.
    """
    logging.basicConfig(
        stream=sys.stdout,
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

def run_isolated_test():
    """
    Executes a synchronized ingestion test using a tiny legal text block.
    
    This function initializes resilient clients, sets up the exact taxonomy extractors,
    creates a sample document, and executes a single write sequence to verify that 
    vector payloads land in Qdrant and triplets land in Neo4j with identical identifiers.
    """
    setup_test_logging()
    logger = logging.getLogger("test_pipeline")
    
    logger.info("Initializing custom resilient database clients and Gemini models...")
    qdrant_client, async_qdrant_client, neo4j_store, llm, embed_model = init_clients()
    
    # Synchronize global llama-index settings with the custom wrapper instances
    Settings.llm = llm
    Settings.embed_model = embed_model
    
    logger.info("Constructing explicit Qdrant Vector Store instance...")
    vector_store = QdrantVectorStore(
        client=qdrant_client,
        aclient=async_qdrant_client,
        collection_name=settings.collection_name,
    )
    
    # Establish the identical entity and relationship taxonomy rules used in production
    allowed_entities = [
        "CORPORATE_ENTITY", "TRANSACTION_ROLE", "FINANCIAL_OBLIGATION", 
        "REGULATORY_AUTHORITY", "LEGAL_DOCUMENT", "KEY_DATE"
    ]
    allowed_relations = [
        "EXECUTES_DOCUMENT", "REPRESENTS_ROLE", "MERGES_WITH", 
        "OBLIGATED_TO_PAY", "REQUIRES_APPROVAL_FROM", "GOVERNED_BY"
    ]
    
    kg_extractor = DynamicLLMPathExtractor(
        llm=llm,
        max_triplets_per_chunk=5,
        num_workers=1,
        allowed_entity_types=allowed_entities,
        allowed_relation_types=allowed_relations
    )
    
    # Create the text document using clean semantic boundaries
    test_text = (
        "ARTICLE II - COVENANTS AND MERGER OBLIGATIONS\n"
        "Section Paragraph One. Merger Structure. Acme Corporation hereby merges with and into Beta LLC "
        "pursuant to the terms of this Agreement.\n"
        "Section Paragraph Two. Financial Obligation. Beta LLC is obligated to pay the sum of ten million dollars "
        "to the stockholders of Acme Corporation at the Closing Date.\n"
        "Section Paragraph Three. Governing Law. This Legal Document and the underlying Transaction "
        "shall be governed by the regulatory authority of the State of Delaware."
    )
    
    section_doc = Document(
        text=test_text,
        metadata={
            "file_name": "test_contract.txt",
            "Document_Type": "Agreement and Plan of Merger",
            "Governing_Law": "State of Delaware",
            "Section": "ARTICLE II - COVENANTS AND MERGER OBLIGATIONS"
        }
    )
    
    print("\n" + "="*60)
    print("🚀 EXECUTING SYNCHRONIZED GRAPH AND VECTOR INGESTION")
    print("="*60 + "\n")
    
    PropertyGraphIndex.from_documents(
        [section_doc],
        kg_extractors=[kg_extractor],
        property_graph_store=neo4j_store,
        vector_store=vector_store,
        embed_model=embed_model,
        show_progress=False
    )
    
    print("\n" + "="*60)
    print("✅ TEST PIPELINE COMPLETE")
    print("   -> Check Qdrant collection for text embeddings and payload metadata.")
    print("   -> Check Neo4j Bloom for Acme Corporation and Beta LLC graph entities.")
    print("="*60 + "\n")

if __name__ == "__main__":
    run_isolated_test()