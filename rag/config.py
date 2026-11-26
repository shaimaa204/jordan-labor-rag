"""Central settings. Everything can be overridden from the .env file."""
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Settings:
    # Paths
    raw_dir: Path = ROOT / "data" / "raw"
    index_dir: Path = ROOT / "data" / "index"

    # Chunking
    max_chunk_chars: int = int(os.getenv("MAX_CHUNK_CHARS", 1500))
    chunk_overlap_chars: int = int(os.getenv("CHUNK_OVERLAP_CHARS", 200))

    # Embeddings (multilingual model that handles Arabic well)
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")

    # Optional cross-encoder reranker (slower, usually more accurate)
    reranker_model: str = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
    use_reranker: bool = os.getenv("USE_RERANKER", "false").lower() == "true"

    # Retrieval
    top_k: int = int(os.getenv("TOP_K", 5))
    rrf_k: int = 60  # standard constant for Reciprocal Rank Fusion
    # Rewrite dialect questions into formal legal Arabic before retrieval (1 extra LLM call).
    # Applied only to dialect questions: best config in eval (MRR 0.827, Hit@5 94.5%).
    query_rewrite: bool = os.getenv("QUERY_REWRITE", "true").lower() == "true"
    rewrite_dialect_only: bool = os.getenv("REWRITE_DIALECT_ONLY", "true").lower() == "true"
    rewrite_weight: float = float(os.getenv("REWRITE_WEIGHT", 1.0))  # rewritten vs original query
    dense_weight: float = float(os.getenv("DENSE_WEIGHT", 2.0))  # tune with eval/run_retrieval_eval.py

    # LLM: any OpenAI-compatible API (Groq by default, Gemini also works)
    llm_base_url: str = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
    llm_api_key: str = field(default_factory=lambda: os.getenv("LLM_API_KEY", ""))
    llm_model: str = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
    llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", 0.1))


settings = Settings()
