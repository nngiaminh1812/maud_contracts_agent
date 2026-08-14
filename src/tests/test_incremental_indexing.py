import json
import pytest
from unittest.mock import MagicMock, patch, call
from pathlib import Path
from llama_index.core import Document
from llama_index.core.llms.mock import MockLLM
from llama_index.core.embeddings.mock_embed_model import MockEmbedding
from src.rag.indexer import KnowledgeIndexer
from src.core.config import settings

TEST_TEXT_V1 = """
AGREEMENT AND PLAN OF MERGER
among ACME CORP, MERGER SUB INC, and BETA LLC
Dated as of January 15, 2024

ARTICLE I
DEFINITIONS
Section 1.1 Certain Terms. "Agreement" means this Agreement and Plan of Merger.

ARTICLE II
MERGER AND CLOSING
Section 2.1 The Merger. Acme Corp shall merge with and into Beta LLC pursuant to the laws of the State of Delaware.
Section 2.2 Merger Consideration. Beta LLC is obligated to pay $100,000,000 to the stockholders of Acme Corp.

ARTICLE III
TERMINATION
Section 3.1 Termination Fees. If the merger is terminated, Beta LLC is obligated to pay a termination fee of $5,000,000.
"""

TEST_TEXT_V2_MODIFIED_ARTICLE_II = """
AGREEMENT AND PLAN OF MERGER
among ACME CORP, MERGER SUB INC, and BETA LLC
Dated as of January 15, 2024

ARTICLE I
DEFINITIONS
Section 1.1 Certain Terms. "Agreement" means this Agreement and Plan of Merger.

ARTICLE II
MERGER AND CLOSING
Section 2.1 The Merger. Acme Corp shall merge with and into Beta LLC pursuant to the laws of the State of Delaware.
Section 2.2 Merger Consideration. Beta LLC is obligated to pay $150,000,000 to the stockholders of Acme Corp.

ARTICLE III
TERMINATION
Section 3.1 Termination Fees. If the merger is terminated, Beta LLC is obligated to pay a termination fee of $5,000,000.
"""

TEST_TEXT_V3_REMOVED_ARTICLE_III = """
AGREEMENT AND PLAN OF MERGER
among ACME CORP, MERGER SUB INC, and BETA LLC
Dated as of January 15, 2024

ARTICLE I
DEFINITIONS
Section 1.1 Certain Terms. "Agreement" means this Agreement and Plan of Merger.

ARTICLE II
MERGER AND CLOSING
Section 2.1 The Merger. Acme Corp shall merge with and into Beta LLC pursuant to the laws of the State of Delaware.
Section 2.2 Merger Consideration. Beta LLC is obligated to pay $150,000,000 to the stockholders of Acme Corp.
"""

@pytest.fixture
def mock_indexer(tmp_path):
    """Creates a KnowledgeIndexer with mocked backend clients and a temporary checkpoint directory."""
    with patch("src.rag.indexer.init_clients") as mock_init, \
         patch("src.rag.indexer.DynamicLLMPathExtractor") as mock_extractor_cls:
        
        mock_qdrant = MagicMock()
        mock_async_qdrant = MagicMock()
        mock_neo4j = MagicMock()
        mock_llm = MockLLM()
        mock_embed = MockEmbedding(embed_dim=768)
        mock_init.return_value = (mock_qdrant, mock_async_qdrant, mock_neo4j, mock_llm, mock_embed)
        mock_extractor_cls.return_value = MagicMock()

        with patch("src.rag.indexer.settings") as mock_settings:
            mock_settings.checkpoint_dir = str(tmp_path)
            mock_settings.collection_name = settings.collection_name
            indexer = KnowledgeIndexer()
            indexer.checkpoint_file = tmp_path / "checkpoint.json"
            indexer.checkpoints = {}
            return indexer

def test_compute_hash():
    """Validates deterministic SHA-256 generation."""
    h1 = KnowledgeIndexer._compute_hash("Test contract clause")
    h2 = KnowledgeIndexer._compute_hash("Test contract clause")
    h3 = KnowledgeIndexer._compute_hash("Different contract clause")
    assert h1 == h2
    assert h1 != h3
    assert len(h1) == 64

def test_legacy_checkpoint_migration(tmp_path):
    """Verifies that legacy flat format `{'file.txt': 'SUCCESS'}` is automatically migrated to the ledger format."""
    checkpoint_file = tmp_path / "checkpoint.json"
    with open(checkpoint_file, "w") as f:
        json.dump({"contract_legacy.txt": "SUCCESS"}, f)

    with patch("src.rag.indexer.init_clients") as mock_init, \
         patch("src.rag.indexer.DynamicLLMPathExtractor"):
        mock_init.return_value = (MagicMock(), MagicMock(), MagicMock(), MockLLM(), MockEmbedding(embed_dim=768))
        with patch("src.rag.indexer.settings") as mock_settings:
            mock_settings.checkpoint_dir = str(tmp_path)
            indexer = KnowledgeIndexer()
            indexer.checkpoint_file = checkpoint_file
            checkpoints = indexer._load_checkpoints()

            assert "contract_legacy.txt" in checkpoints
            assert isinstance(checkpoints["contract_legacy.txt"], dict)
            assert checkpoints["contract_legacy.txt"]["status"] == "SUCCESS"
            assert checkpoints["contract_legacy.txt"]["sections"] == {}

def test_delta_computation_initial_ingestion(mock_indexer):
    """Verifies that on initial ingestion all sections are marked as ADDED."""
    from src.rag.metadata_extractor import preprocess_and_section
    sections = preprocess_and_section(TEST_TEXT_V1)
    
    full_doc_hash, unchanged, modified, added, deleted = mock_indexer._compute_delta(
        "contract_test.txt", sections, TEST_TEXT_V1
    )
    
    assert len(added) == len(sections)
    assert len(unchanged) == 0
    assert len(modified) == 0
    assert len(deleted) == 0

def test_delta_computation_modified_section(mock_indexer):
    """Verifies that when Article II is modified, only Article II is flagged as MODIFIED while others are UNCHANGED."""
    from src.rag.metadata_extractor import preprocess_and_section
    sections_v1 = preprocess_and_section(TEST_TEXT_V1)
    
    # Simulate initial successful ingestion in ledger
    v1_ledger = {}
    for sec in sections_v1:
        v1_ledger[sec["title"]] = {
            "hash": KnowledgeIndexer._compute_hash(sec["content"]),
            "is_definition": sec["is_definition"]
        }
    mock_indexer._save_checkpoint(
        "contract_test.txt", 
        "SUCCESS", 
        KnowledgeIndexer._compute_hash(TEST_TEXT_V1), 
        v1_ledger
    )

    # Now ingest V2 with modified Article II
    sections_v2 = preprocess_and_section(TEST_TEXT_V2_MODIFIED_ARTICLE_II)
    full_doc_hash, unchanged, modified, added, deleted = mock_indexer._compute_delta(
        "contract_test.txt", sections_v2, TEST_TEXT_V2_MODIFIED_ARTICLE_II
    )

    assert len(modified) == 1
    assert "ARTICLE II" in modified[0]["title"]
    assert len(unchanged) >= 2  # Preamble, Article I, Article III are unchanged
    assert len(added) == 0
    assert len(deleted) == 0

def test_delta_computation_deleted_section(mock_indexer):
    """Verifies that when Article III is deleted from contract, it is flagged as DELETED."""
    from src.rag.metadata_extractor import preprocess_and_section
    sections_v2 = preprocess_and_section(TEST_TEXT_V2_MODIFIED_ARTICLE_II)
    
    # Store V2 in ledger
    v2_ledger = {}
    for sec in sections_v2:
        v2_ledger[sec["title"]] = {
            "hash": KnowledgeIndexer._compute_hash(sec["content"]),
            "is_definition": sec["is_definition"]
        }
    mock_indexer._save_checkpoint(
        "contract_test.txt", 
        "SUCCESS", 
        KnowledgeIndexer._compute_hash(TEST_TEXT_V2_MODIFIED_ARTICLE_II), 
        v2_ledger
    )

    # Ingest V3 where Article III is removed
    sections_v3 = preprocess_and_section(TEST_TEXT_V3_REMOVED_ARTICLE_III)
    full_doc_hash, unchanged, modified, added, deleted = mock_indexer._compute_delta(
        "contract_test.txt", sections_v3, TEST_TEXT_V3_REMOVED_ARTICLE_III
    )

    assert len(deleted) == 1
    assert any("ARTICLE III" in d for d in deleted)

def test_qdrant_targeted_purge(mock_indexer):
    """Verifies that Qdrant delete is called with exact filter conditions on file_name and Section."""
    mock_indexer._purge_qdrant_section("contract_test.txt", "ARTICLE II - MERGER AND CLOSING")
    
    mock_indexer.qdrant_client.delete.assert_called_once()
    call_args = mock_indexer.qdrant_client.delete.call_args
    assert call_args.kwargs["collection_name"] == settings.collection_name
    
    # Check that selector contains filter for file_name and Section
    selector = call_args.kwargs["points_selector"]
    conditions = selector.filter.must
    assert len(conditions) == 2
    assert conditions[0].key == "file_name"
    assert conditions[0].match.value == "contract_test.txt"
    assert conditions[1].key == "Section"
    assert conditions[1].match.value == "ARTICLE II - MERGER AND CLOSING"

def test_neo4j_subgraph_rollback(mock_indexer):
    """Verifies that Neo4j structured_query executes the 3-step relationship, chunk, and orphan entity rollback."""
    mock_indexer._rollback_neo4j_section("contract_test.txt", "ARTICLE II - MERGER AND CLOSING")
    
    # Should execute 3 queries: (1) Purge section relations, (2) Detach chunk nodes, (3) Prune orphan entities
    assert mock_indexer.graph_store.structured_query.call_count == 3
    queries = [call[0][0] for call in mock_indexer.graph_store.structured_query.call_args_list]
    
    assert "MATCH ()-[r]->()" in queries[0]
    assert "r.file_name = $file_name" in queries[0]
    assert "r.Section = $section_title" in queries[0]
    
    assert "MATCH (c:`__Node__` {file_name: $file_name, Section: $section_title})" in queries[1]
    assert "DETACH DELETE c" in queries[1]
    
    assert "MATCH (e:`__Entity__`)" in queries[2]
    assert "WHERE NOT (e)<-[:MENTIONS]-(:Chunk)" in queries[2]
    assert "DETACH DELETE e" in queries[2]

@patch("src.rag.indexer.VectorStoreIndex.from_documents")
@patch("src.rag.indexer.PropertyGraphIndex.from_documents")
def test_end_to_end_incremental_indexing_flow(mock_pg_from_docs, mock_vs_from_docs, mock_indexer):
    """
    Validates complete end-to-end incremental flow:
    1. Ingest V1: All sections indexed.
    2. Re-ingest V1: All sections skipped (0 indexing calls).
    3. Ingest V2 (Article II modified): Only Article II is purged and re-indexed.
    """
    doc_v1 = Document(text=TEST_TEXT_V1, metadata={"file_name": "contract_e2e.txt"})
    
    # Phase 1: Ingest V1
    mock_indexer.index_documents([doc_v1])
    assert mock_indexer.checkpoints["contract_e2e.txt"]["status"] == "SUCCESS"
    assert len(mock_indexer.checkpoints["contract_e2e.txt"]["sections"]) >= 3
    initial_pg_calls = mock_pg_from_docs.call_count
    initial_vs_calls = mock_vs_from_docs.call_count
    assert initial_pg_calls + initial_vs_calls >= 3

    # Phase 2: Re-ingest unchanged V1
    mock_indexer.index_documents([doc_v1])
    # No additional from_documents calls should be made!
    assert mock_pg_from_docs.call_count == initial_pg_calls
    assert mock_vs_from_docs.call_count == initial_vs_calls

    # Phase 3: Ingest V2 with modified Article II
    doc_v2 = Document(text=TEST_TEXT_V2_MODIFIED_ARTICLE_II, metadata={"file_name": "contract_e2e.txt"})
    mock_indexer.index_documents([doc_v2])
    
    # Exactly 1 section should be re-indexed (Article II via PropertyGraphIndex)
    assert mock_pg_from_docs.call_count == initial_pg_calls + 1
    assert mock_vs_from_docs.call_count == initial_vs_calls  # Definitions were not modified!
    
    # Check that Qdrant purge and Neo4j rollback were called for Article II
    mock_indexer.qdrant_client.delete.assert_called()
    assert mock_indexer.graph_store.structured_query.call_count >= 3
    
    # Check that ledger is updated
    sec_ledger = mock_indexer.checkpoints["contract_e2e.txt"]["sections"]
    assert any("ARTICLE II" in title for title in sec_ledger)
    for title, info in sec_ledger.items():
        if "ARTICLE II" in title:
            assert isinstance(info["hash"], str)
            assert len(info["hash"]) == 64
