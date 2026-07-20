import json
import os
import time
from typing import Sequence
from pathlib import Path
from llama_index.core import Document, PropertyGraphIndex, StorageContext, Settings, VectorStoreIndex
from llama_index.core.indices.property_graph import DynamicLLMPathExtractor
from llama_index.vector_stores.qdrant import QdrantVectorStore

from src.core.clients import init_clients
from src.core.config import settings
from src.rag.metadata_extractor import extract_contract_metadata, preprocess_and_section

class KnowledgeIndexer:
    """
    Orchestrates the ingestion, chunking, and graph extraction of legal contracts.
    Manages vector storage in Qdrant and Knowledge Graph relations in Neo4j.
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

    def _load_checkpoints(self):
        """Loads the JSON ledger of processed documents to prevent duplicate work."""
        if self.checkpoint_file.exists():
            with open(self.checkpoint_file, 'r') as f:
                return json.load(f)
        return {}

    def _save_checkpoint(self, file_name: str, status: str):
        """Updates the local JSON checkpoint ledger with the document ingestion status."""
        self.checkpoints[file_name] = status
        with open(self.checkpoint_file, 'w') as f:
            json.dump(self.checkpoints, f, indent=4)

    def index_documents(self, documents: Sequence[Document]):
        """
        Processes a batch of documents, extracting semantic sections, batching them by
        character thresholds, and submitting them to the graph and vector stores while
        strictly enforcing API cooldown periods.
        """
        vector_store = QdrantVectorStore(
            client=self.qdrant_client,
            aclient=self.async_qdrant_client,
            collection_name=settings.collection_name,
        )
        
        qdrant_only_context = StorageContext.from_defaults(vector_store=vector_store)
        
        for doc in documents:
            file_name = doc.metadata.get("file_name", "unknown_contract")
            
            if self.checkpoints.get(file_name) == "SUCCESS":
                print(f"⏭️ Skipping {file_name}: Found in checkpoints.")
                continue
                
            try:
                base_metadata = extract_contract_metadata(doc.text).as_dict()
                sections = preprocess_and_section(doc.text)
                
                if not sections:
                    print(f"⚠️ No semantic sections found in {file_name}, skipping.")
                    continue
                
                print(f"📄 Splitting {file_name} into {len(sections)} semantic sections.")
                
                MAX_CHARS_PER_BATCH = 35000 
                parts = []
                current_bucket = []
                current_char_count = 0

                for section in sections:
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
                    print(f"\n🚀 Starting Batch {part_idx + 1} of {len(parts)} for {file_name} "
                          f"({len(part)} sections, {batch_char_size} chars)")
                    
                    for section in part:
                        section_doc = Document(
                            text=section["content"],
                            metadata={**doc.metadata, **base_metadata, "Section": section["title"]}
                        )
                        title = section['title']
                        
                        if section["is_definition"]:
                            if "(" in title and ")" in title:
                                print(f"   -> 📚 Processing Definition Subsection: {title} (Max chunk size, Qdrant Only)")
                            else:
                                print(f"   -> 📚 Processing Definitions: {title} (Max chunk size, Qdrant Only)")
                                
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
                                print(f"   -> 🧩 Processing Subsection: {title}")
                            else:
                                print(f"   -> 📑 Processing Section: {title}")
                                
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
                        
                    if part_idx < len(parts) - 1:
                        print(f"\n⏳ Batch {part_idx + 1} complete. Sleeping for cooldown to respect API limits...")
                        time.sleep(60)
                
                self._save_checkpoint(file_name, "SUCCESS")
                print(f"\n✅ Successfully finished {file_name}")
                
            except Exception as e:
                print(f"\n❌ Failed processing {file_name}: {e}")
                self._save_checkpoint(file_name, "FAILED")