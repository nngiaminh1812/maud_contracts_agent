import hashlib
import json
import os
import time
from typing import Sequence
from pathlib import Path
from llama_index.core import Document, PropertyGraphIndex, StorageContext, Settings, VectorStoreIndex
from llama_index.core.indices.property_graph import DynamicLLMPathExtractor
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client.http import models as rest

from src.core.clients import init_clients
from src.core.config import settings
from src.rag.metadata_extractor import extract_contract_metadata, preprocess_and_section

class KnowledgeIndexer:
    """
    Orchestrates the ingestion, chunking, and graph extraction of legal contracts.
    Manages vector storage in Qdrant and Knowledge Graph relations in Neo4j.
    Implements section-level SHA-256 differential indexing to minimize re-embedding 
    and LLM extraction costs on document modifications.
    """
    def __init__(self) -> None:
        """Initializes database clients, embedding models, and dynamic extraction protocols."""
        qdrant_client, async_qdrant_client, neo4j_store, llm, embed_model = init_clients()
        
        self.llm = llm
        self.qdrant_client = qdrant_client
        self.async_qdrant_client = async_qdrant_client
        self.graph_store = neo4j_store
        self.embed_model = embed_model
        
        allowed_entities = [
            "CORPORATE_ENTITY", "TRANSACTION_ROLE", "FINANCIAL_OBLIGATION", 
            "REGULATORY_AUTHORITY", "LEGAL_DOCUMENT", "KEY_DATE"
        ]
        allowed_relations = [
            "EXECUTES_DOCUMENT", "REPRESENTS_ROLE", "MERGES_WITH", 
            "OBLIGATED_TO_PAY", "REQUIRES_APPROVAL_FROM", "GOVERNED_BY"
        ]
        
        self.kg_extractor = DynamicLLMPathExtractor(
            llm=self.llm,
            max_triplets_per_chunk=5,
            num_workers=1,
            allowed_entity_types=allowed_entities,
            allowed_relation_types=allowed_relations
        )

        self.checkpoint_file = Path(settings.checkpoint_dir) / "checkpoint.json"
        self.checkpoints = self._load_checkpoints()

    @staticmethod
    def _compute_hash(text: str) -> str:
        """Calculates a deterministic SHA-256 hex digest for a string of text."""
        return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()

    def _load_checkpoints(self) -> dict:
        """
        Loads the structured JSON ledger of processed documents and section hashes.
        Automatically migrates legacy flat checkpoint formats to the differential ledger format.
        """
        if self.checkpoint_file.exists():
            try:
                with open(self.checkpoint_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    for k, v in list(data.items()):
                        if isinstance(v, str):
                            # Backward compatibility: migrate legacy flat status to ledger dict
                            data[k] = {
                                "status": v,
                                "doc_hash": None,
                                "sections": {}
                            }
                    return data
            except Exception as e:
                print(f"Warning: Could not load checkpoints from {self.checkpoint_file}: {e}")
                return {}
        return {}

    def _save_checkpoint(
        self, 
        file_name: str, 
        status: str, 
        doc_hash: str | None = None, 
        sections_ledger: dict | None = None
    ) -> None:
        """
        Updates the local JSON differential ledger with document and section-level hash states.
        """
        if file_name not in self.checkpoints or not isinstance(self.checkpoints[file_name], dict):
            self.checkpoints[file_name] = {
                "status": status,
                "doc_hash": doc_hash,
                "sections": sections_ledger or {}
            }
        else:
            self.checkpoints[file_name]["status"] = status
            if doc_hash is not None:
                self.checkpoints[file_name]["doc_hash"] = doc_hash
            if sections_ledger is not None:
                self.checkpoints[file_name]["sections"] = sections_ledger

        self.checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.checkpoint_file, 'w', encoding='utf-8') as f:
            json.dump(self.checkpoints, f, indent=4)

    def _purge_qdrant_section(self, file_name: str, section_title: str) -> None:
        """
        Executes a targeted purge of vector points matching the specified file_name and section title.
        """
        try:
            self.qdrant_client.delete(
                collection_name=settings.collection_name,
                points_selector=rest.FilterSelector(
                    filter=rest.Filter(
                        must=[
                            rest.FieldCondition(key="file_name", match=rest.MatchValue(value=file_name)),
                            rest.FieldCondition(key="Section", match=rest.MatchValue(value=section_title)),
                        ]
                    )
                )
            )
            print(f"      [Qdrant Purge] Successfully purged points for [{file_name}] -> '{section_title}'")
        except Exception as e:
            print(f"      [Qdrant Purge Warning] Could not purge points for '{section_title}': {e}")

    def _rollback_neo4j_section(self, file_name: str, section_title: str) -> None:
        """
        Executes a fine-grained subgraph entity and relationship rollback in Neo4j for a given section:
        Deletes all relationships tagged with file_name and Section.
        Detaches and deletes the chunk nodes matching file_name and Section.
        Prunes orphan/ghost entities that no longer connect to any remaining Chunk.
        """
        try:
            # Purge relationships created specifically by this section
            rel_query = """
            MATCH ()-[r]->()
            WHERE r.file_name = $file_name AND r.Section = $section_title
            DELETE r
            """
            self.graph_store.structured_query(
                rel_query,
                param_map={"file_name": file_name, "section_title": section_title}
            )

            # Detach and delete chunk nodes for this section
            chunk_query = """
            MATCH (c:`__Node__` {file_name: $file_name, Section: $section_title})
            DETACH DELETE c
            """
            self.graph_store.structured_query(
                chunk_query,
                param_map={"file_name": file_name, "section_title": section_title}
            )

            # Prune orphan entities that are no longer mentioned in ANY chunk
            orphan_query = """
            MATCH (e:`__Entity__`)
            WHERE NOT (e)<-[:MENTIONS]-(:Chunk)
            DETACH DELETE e
            """
            self.graph_store.structured_query(orphan_query)
            print(f"      [Neo4j Rollback] Rolled back relationships, chunks, and pruned orphans for [{file_name}] -> '{section_title}'")
        except Exception as e:
            print(f"      [Neo4j Rollback Warning] Could not rollback graph for '{section_title}': {e}")

    def _compute_delta(self, file_name: str, new_sections: list[dict], doc_text: str):
        """
        Compares new document sections against the stored differential ledger.
        Categorizes sections into: unchanged, modified, added, and deleted.
        """
        full_doc_hash = self._compute_hash(doc_text)
        stored_entry = self.checkpoints.get(file_name, {})
        stored_sections = stored_entry.get("sections", {}) if isinstance(stored_entry, dict) else {}

        # Quick check: if full document hash is identical and previous status was SUCCESS, skip document
        if stored_entry.get("status") == "SUCCESS" and stored_entry.get("doc_hash") == full_doc_hash:
            return full_doc_hash, new_sections, [], [], []

        new_sections_map = {s["title"]: s for s in new_sections}
        unchanged_sections = []
        modified_sections = []
        added_sections = []
        deleted_section_titles = []

        for title, sec in new_sections_map.items():
            new_hash = self._compute_hash(sec["content"])
            if title in stored_sections:
                old_sec_info = stored_sections[title]
                old_hash = old_sec_info.get("hash") if isinstance(old_sec_info, dict) else old_sec_info
                if new_hash == old_hash:
                    unchanged_sections.append(sec)
                else:
                    modified_sections.append(sec)
            else:
                added_sections.append(sec)

        for old_title in stored_sections:
            if old_title not in new_sections_map:
                deleted_section_titles.append(old_title)

        return full_doc_hash, unchanged_sections, modified_sections, added_sections, deleted_section_titles

    def index_documents(self, documents: Sequence[Document]):
        """
        Processes a batch of documents using section-level differential indexing.
        Skips unchanged sections, executes targeted Qdrant point purges and Neo4j
        subgraph rollbacks on modified/deleted sections, and indexes only delta content.
        """
        vector_store = QdrantVectorStore(
            client=self.qdrant_client,
            aclient=self.async_qdrant_client,
            collection_name=settings.collection_name,
        )
        
        qdrant_only_context = StorageContext.from_defaults(vector_store=vector_store)
        
        for doc in documents:
            file_name = doc.metadata.get("file_name", "unknown_contract")
            
            try:
                sections = preprocess_and_section(doc.text)
                if not sections:
                    print(f"No semantic sections found in {file_name}, skipping.")
                    continue
                
                (
                    full_doc_hash,
                    unchanged_sections,
                    modified_sections,
                    added_sections,
                    deleted_section_titles
                ) = self._compute_delta(file_name, sections, doc.text)
                
                stored_entry = self.checkpoints.get(file_name, {})
                sections_ledger = dict(stored_entry.get("sections", {})) if isinstance(stored_entry, dict) else {}

                # If document is completely identical to stored version, skip completely
                if (
                    stored_entry.get("status") == "SUCCESS" 
                    and stored_entry.get("doc_hash") == full_doc_hash
                    and not modified_sections 
                    and not added_sections 
                    and not deleted_section_titles
                ):
                    print(f"Skipping {file_name}: Document SHA-256 unchanged.")
                    continue

                print("\n=======================================================")
                print(f"DIFFERENTIAL INDEXING: {file_name}")
                print(f"   - Total Sections    : {len(sections)}")
                print(f"   - Unchanged (Skip)  : {len(unchanged_sections)}")
                print(f"   - Modified (Update) : {len(modified_sections)}")
                print(f"   - Added (New)       : {len(added_sections)}")
                print(f"   - Deleted (Purge)   : {len(deleted_section_titles)}")
                print("=======================================================\n")

                # Purge deleted sections from Qdrant and Neo4j
                for old_title in deleted_section_titles:
                    print(f"Purging deleted section: {old_title}")
                    self._purge_qdrant_section(file_name, old_title)
                    self._rollback_neo4j_section(file_name, old_title)
                    sections_ledger.pop(old_title, None)

                # Purge modified sections before re-indexing
                for mod_sec in modified_sections:
                    mod_title = mod_sec["title"]
                    print(f"Rolling back modified section for re-indexing: {mod_title}")
                    self._purge_qdrant_section(file_name, mod_title)
                    self._rollback_neo4j_section(file_name, mod_title)

                sections_to_index = modified_sections + added_sections

                if not sections_to_index:
                    print(f"No new content to extract for {file_name}. Updating ledger state.")
                    self._save_checkpoint(file_name, "SUCCESS", full_doc_hash, sections_ledger)
                    continue

                base_metadata = extract_contract_metadata(doc.text).as_dict()

                MAX_CHARS_PER_BATCH = 35000 
                parts = []
                current_bucket = []
                current_char_count = 0

                for section in sections_to_index:
                    section_len = len(section["content"])
                    if current_bucket and (current_char_count + section_len > MAX_CHARS_PER_BATCH):
                        parts.append(current_bucket)
                        current_bucket = []
                        current_char_count = 0
                        
                    current_bucket.append(section)
                    current_char_count += section_len

                if current_bucket:
                    parts.append(current_bucket)

                for part_idx, part in enumerate(parts):
                    batch_char_size = sum(len(s["content"]) for s in part)
                    print(f"\nStarting Delta Batch for {file_name} ({len(part)} sections, {batch_char_size} chars)")
                    
                    for section in part:
                        section_doc = Document(
                            text=section["content"],
                            metadata={**doc.metadata, **base_metadata, "Section": section["title"]}
                        )
                        title = section['title']
                        
                        if section["is_definition"]:
                            if "(" in title and ")" in title:
                                print(f"   -> Processing Definition Subsection: {title} (Max chunk size, Qdrant Only)")
                            else:
                                print(f"   -> Processing Definitions: {title} (Max chunk size, Qdrant Only)")
                                
                            Settings.chunk_size = 8192
                            Settings.chunk_overlap = 512
                            
                            VectorStoreIndex.from_documents(
                                [section_doc],
                                storage_context=qdrant_only_context,
                                embed_model=self.embed_model,
                                show_progress=False
                            )
                        else:
                            if "(" in title and ")" in title:
                                print(f"   -> Processing Subsection: {title}")
                            else:
                                print(f"   -> Processing Section: {title}")
                                
                            Settings.chunk_size = 2048
                            Settings.chunk_overlap = 256
                            extractors = [self.kg_extractor]

                            PropertyGraphIndex.from_documents(
                                [section_doc],
                                kg_extractors=extractors,
                                property_graph_store=self.graph_store,
                                vector_store=vector_store,
                                embed_model=self.embed_model,
                                show_progress=False
                            )

                        # Record section hash in ledger upon successful extraction
                        sections_ledger[title] = {
                            "hash": self._compute_hash(section["content"]),
                            "is_definition": section["is_definition"],
                            "last_indexed": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                        }
                        
                    if part_idx < len(parts) - 1:
                        print("\nBatch complete. Sleeping for cooldown to respect API limits...")
                        time.sleep(60)
                
                self._save_checkpoint(file_name, "SUCCESS", full_doc_hash, sections_ledger)
                print(f"\nSuccessfully finished differential indexing for {file_name}")
                
            except Exception as e:
                print(f"\nFailed processing {file_name}: {e}")
                self._save_checkpoint(file_name, "FAILED")