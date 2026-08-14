from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
import os

class Settings(BaseSettings):
    # Qdrant
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    collection_name: str = "maud_contracts"

    # Gemini
    gemini_api_key: str = Field(validation_alias="GEMINI_API_KEY")
    llm_model: str = "gemini-3.1-flash-lite"
    embed_model: str = "gemini-embedding-2"

    # Neo4j
    neo4j_url: str = "bolt://localhost:7687"
    neo4j_username: str = "neo4j"
    neo4j_password: str = Field(validation_alias="NEO4J_PASSWORD")

    # Retry & Backoff
    max_retry: int = 12
    retry_base_seconds: float = 2.0
    retry_max_seconds: float = 120.0 

    request_timeout: float = 300.0

    # Batching Workload
    embed_batch_size: int = 1
    embedding_batch_pause_seconds: float = 90.0
    # LLM Settings
    temperature: float = 0.0

    # Rate Limiting
    llm_rpm_limit: int = 5
    rpm_time_window: float = 60.0

    # LLM-as-a-Judge Observability & QA
    gemini_judge_api_key: str | None = Field(default=None, validation_alias="GEMINI_JUDGE_API_KEY")
    llm_judge_model: str = Field(default="gemini-2.5-flash", validation_alias="GEMINI_JUDGE_MODEL")
    eval_log_file: str = "logs/eval_traces.jsonl"
    judge_rpm_limit: int = 5

    # Logging
    log_level: str = "INFO"

    # Directories for Checkpoints, Cache, and Logs
    checkpoint_dir: str = ".checkpoints"
    cache_dir: str = ".cache"
    log_dir: str = "logs"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

settings = Settings()

# Ensure persistence directories exist
os.makedirs(settings.checkpoint_dir, exist_ok=True)
os.makedirs(settings.cache_dir, exist_ok=True)
os.makedirs(settings.log_dir, exist_ok=True)