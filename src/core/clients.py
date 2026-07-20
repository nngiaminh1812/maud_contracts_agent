import asyncio
import time
import hashlib
import sqlite3
import os
import threading
from pathlib import Path
from qdrant_client import QdrantClient, AsyncQdrantClient
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.core import Settings as LlamaSettings
from llama_index.graph_stores.neo4j import Neo4jPropertyGraphStore
from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception_type
from src.core.config import settings

# --- Setup SQLite Embedding Cache ---
CACHE_DB = Path(settings.cache_dir) / "embeddings_cache.db"

def init_cache_db():
    """
    Initializes the local SQLite database for caching embeddings.
    Creates the embeddings table if it does not already exist.
    """
    with sqlite3.connect(CACHE_DB) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS embeddings (hash TEXT PRIMARY KEY, vector TEXT)")

init_cache_db()

def get_cached_embedding(text: str):
    """
    Retrieves a cached vector embedding for a given text from the SQLite database.
    Uses a SHA-256 hash of the text for fast lookup.

    Args:
        text (str): The raw text string to look up.

    Returns:
        list or None: The parsed vector embedding if found, otherwise None.
    """
    text_hash = hashlib.sha256(text.encode('utf-8')).hexdigest()
    with sqlite3.connect(CACHE_DB) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT vector FROM embeddings WHERE hash = ?", (text_hash,))
        result = cursor.fetchone()
        if result:
            return eval(result[0]) 
    return None

def set_cached_embedding(text: str, vector: list):
    """
    Saves a text and its corresponding vector embedding into the SQLite cache.
    Prevents duplicate entries by ignoring inserts for existing hashes.

    Args:
        text (str): The raw text string that was embedded.
        vector (list): The generated embedding vector to store.
    """
    text_hash = hashlib.sha256(text.encode('utf-8')).hexdigest()
    with sqlite3.connect(CACHE_DB) as conn:
        conn.execute("INSERT OR IGNORE INTO embeddings (hash, vector) VALUES (?, ?)", (text_hash, str(vector)))


# --- Simplified Counter-Based Rate Limiter ---
class SimpleRateLimiter:
    """
    A thread-safe, counter-based rate limiter to prevent API quota exhaustion.
    Pauses execution for a specified duration once the maximum request limit is reached.
    """
    def __init__(self, max_requests: int, period: float):
        """
        Args:
            max_requests (int): The maximum number of requests allowed before pausing.
            period (float): The duration in seconds to pause when the limit is reached.
        """
        self.max_requests = max_requests
        self.period = period
        self.request_count = 0
        self._lock = threading.Lock()

    def wait(self):
        """
        Increments the request counter and blocks execution if the limit is reached.
        Resets the counter after the pause period completes.
        """
        should_sleep = False
        
        with self._lock:
            self.request_count += 1
            if self.request_count >= self.max_requests:
                should_sleep = True
                self.request_count = 0  # Reset counter
                
        if should_sleep:
            print(f"⏳ RPM limit reached ({self.max_requests} requests). Pausing for {self.period}s...")
            time.sleep(self.period)

    async def await_wait(self):
        """
        Asynchronous version of the wait method.
        Increments the request counter and asynchronously yields execution if the limit is reached.
        Resets the counter after the pause period completes.
        """
        should_sleep = False
        
        with self._lock:
            self.request_count += 1
            if self.request_count >= self.max_requests:
                should_sleep = True
                self.request_count = 0  # Reset counter
                
        if should_sleep:
            print(f"⏳ RPM limit reached ({self.max_requests} requests). Pausing for {self.period}s...")
            await asyncio.sleep(self.period)

# Initialize the global rate limiter
llm_rate_limiter = SimpleRateLimiter(settings.llm_rpm_limit, settings.rpm_time_window)


# --- Exponential Backoff Logic ---
retry_429 = retry(
    retry=retry_if_exception_type(Exception), 
    wait=wait_exponential(multiplier=settings.retry_base_seconds, max=settings.retry_max_seconds),
    stop=stop_after_attempt(settings.max_retry)
)

class ResilientGemini(GoogleGenAI):
    """
    A custom Google GenAI LLM wrapper that implements rate limiting,
    exponential backoff for failed requests, and detailed usage metrics logging.
    """
    @retry_429
    def chat(self, *args, **kwargs):
        """
        Executes a chat completion request with rate limiting and retry logic.
        Logs execution time, character count, and retry attempts upon success.
        """
        # Increment counter and enforce sleep period if ceiling is reached
        llm_rate_limiter.wait()
        
        start = time.time()
        retries = self.chat.retry.statistics.get('attempt_number', 1) - 1
        
        # Execute API call
        response = super().chat(*args, **kwargs)
        
        elapsed = time.time() - start
        chars = sum(len(str(m.content)) for m in args[0]) if args else 0
        
        print(f"\n========== GEMINI ==========\nModel:\n{self.model}\n\nOperation:\ntriplet extraction\n\nCharacters:\n{chars}\n\nElapsed:\n{elapsed:.1f} sec\n\nRetry:\n{retries}\n\nStatus:\nSUCCESS\n============================")
        return response

    @retry_429
    async def achat(self, *args, **kwargs):
        """
        Asynchronously executes a chat completion request with rate limiting and retry logic.
        """
        await llm_rate_limiter.await_wait()
        return await super().achat(*args, **kwargs)


class ResilientGeminiEmbedding(GoogleGenAIEmbedding):
    """
    A custom Google GenAI embedding wrapper that incorporates SQLite caching,
    batch processing, exponential backoff, and execution metrics.
    """
    @retry_429
    def _get_text_embeddings(self, texts):
        """
        Generates embeddings for a list of texts.
        Checks the local SQLite cache first to avoid redundant API calls.
        Processes uncached texts in batches with pauses to respect API limits.
        """
        start_time = time.time()
        uncached_texts = []
        uncached_indices = []
        results = [None] * len(texts)

        # Verify if text embedding exists in local cache
        for i, text in enumerate(texts):
            cached = get_cached_embedding(text)
            if cached:
                results[i] = cached
            else:
                uncached_texts.append(text)
                uncached_indices.append(i)

        # Group uncached texts into batches and process via API
        if uncached_texts:
            for i in range(0, len(uncached_texts), settings.embed_batch_size):
                batch = uncached_texts[i:i + settings.embed_batch_size]
                batch_embeddings = super()._get_text_embeddings(batch)
                
                for text, emb, orig_idx in zip(batch, batch_embeddings, uncached_indices[i:i + settings.embed_batch_size]):
                    set_cached_embedding(text, emb)
                    results[orig_idx] = emb
                    
                if i + settings.embed_batch_size < len(uncached_texts):
                    time.sleep(settings.embedding_batch_pause_seconds) 

        elapsed = time.time() - start_time
        total_chars = sum(len(t) for t in texts)
        
        print(f"\n========== EMBEDDING ==========\ntexts={len(texts)}\nchars={total_chars}\nelapsed={elapsed:.2f}s\n==============================")
        return results

def init_clients():
    """
    Initializes and configures the connection clients for Qdrant, Neo4j,
    and the custom resilient Google GenAI models.
    Updates the global LlamaIndex settings with the initialized LLM and embedding models.

    Returns:
        tuple: A tuple containing the initialized QdrantClient, AsyncQdrantClient,
               Neo4jPropertyGraphStore, ResilientGemini LLM, and ResilientGeminiEmbedding.
    """
    qdrant_client = QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)
    async_qdrant_client = AsyncQdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)
    neo4j_store = Neo4jPropertyGraphStore(
        username=settings.neo4j_username,
        password=settings.neo4j_password,
        url=settings.neo4j_url,
    )
    
    llm = ResilientGemini(
        model=settings.llm_model, 
        api_key=settings.gemini_api_key,
        temperature=settings.temperature
    )
    
    embed_model = ResilientGeminiEmbedding(
        model_name=settings.embed_model, 
        api_key=settings.gemini_api_key
    )

    LlamaSettings.llm = llm
    LlamaSettings.embed_model = embed_model
    
    return qdrant_client, async_qdrant_client, neo4j_store, llm, embed_model