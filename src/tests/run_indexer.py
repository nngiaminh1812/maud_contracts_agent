import sys
import gc
import time
import logging
from pathlib import Path
from llama_index.core import Document

from src.rag.indexer import KnowledgeIndexer
import nest_asyncio
nest_asyncio.apply()

def setup_logging():
    """Configures explicit standard streams for tracking prompt and parsing statuses."""
    logging.basicConfig(
        stream=sys.stdout,
        level=logging.DEBUG,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    # Silence verbose underlying HTTP network polling logs
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    # Silence Neo4j and Qdrant debug logs
    logging.getLogger("neo4j").setLevel(logging.WARNING)
    logging.getLogger("qdrant_client").setLevel(logging.WARNING)

def main():
    setup_logging()
    logger = logging.getLogger("run_indexer")

    # Target folder housing raw text data files
    contracts_dir = Path("data/contracts")
    if not contracts_dir.exists():
        logger.error(f"Directory '{contracts_dir}' not found. Please create it.")
        return

    all_files = list(contracts_dir.glob("*.txt"))
    if not all_files:
        logger.error(f"No text files found inside '{contracts_dir}'.")
        return

    # Restrict the run to exactly num of files for safe testing
    target_files = all_files[0:5]

    logger.info(f"Total available files detected: {len(all_files)}")
    print("\n" + "="*60)
    print(f"🔥 INITIALIZING CONTROLLED BATCH INGESTION ({len(target_files)} FILES)")
    print("="*60 + "\n")

    start_time = time.time()
    
    try:
        # Initialize indexer
        logger.info("Connecting to target database stores and Gemini APIs...")
        indexer = KnowledgeIndexer()
        
        logger.info("Executing contract enrichment and Knowledge Graph extraction...")
        
        # Iterate through files one by one to allow for pacing between documents
        for i, target_filepath in enumerate(target_files):
            logger.info(f"Processing contract {i + 1} of {len(target_files)}: {target_filepath.name}")
            
            with open(target_filepath, "r", encoding="utf-8") as file_stream:
                raw_text = file_stream.read()
                doc = Document(text=raw_text, metadata={"file_name": target_filepath.name})
            
            # Pass the single document to the indexer
            indexer.index_documents([doc])
            
            # Pause for 60 seconds before moving to the next contract, unless it is the final one
            if i < len(target_files) - 1:
                print("\n⏳ Contract processing complete. Pausing for 60 seconds to cool down API quotas...\n")
                time.sleep(70)

        duration = time.time() - start_time
        print("\n" + "="*60)
        print(f"✨ CONTROLLED BATCH INGESTION FINISHED")
        print(f"   -> Processing Duration: {duration:.2f} seconds")
        print("="*60 + "\n")

    except Exception as error:
        logger.error(f"❌ Pipeline failed during batch execution. Details: {error}", exc_info=True)

    finally:
        # Force garbage collection routine to drop VRAM/RAM text cache allocations
        logger.info("Flushing runtime processing array memory handles...")
        gc.collect()

if __name__ == "__main__":
    main()