import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

# Synchronize Streamlit Secrets to os.environ if running on Streamlit Cloud
try:
    import streamlit as st
    if hasattr(st, "secrets"):
        for k, v in st.secrets.items():
            if isinstance(v, (str, int, float, bool)) and k not in os.environ:
                os.environ[k] = str(v)
except Exception:
    pass


@dataclass(frozen=True)
class Settings:
    database_url: str
    seed_database_url: str
    schema: str | None
    llm_provider: str
    llm_model: str
    temperature: float | None
    max_rows: int
    statement_timeout_ms: int
    max_retries: int
    pipeline_mode: str = "graph"  # "graph" (LangGraph) or "loop" (plain-Python baseline)
    rag_enabled: bool = True
    embedding_provider: str = "local"  # local | google_genai | openai
    embedding_model: str = ""
    rag_k_examples: int = 3
    rag_k_glossary: int = 2


def get_settings() -> Settings:
    db_url = os.getenv("DATABASE_URL", "sqlite:///shop.db")
    temp = os.getenv("LLM_TEMPERATURE")
    return Settings(
        database_url=db_url,
        seed_database_url=os.getenv("SEED_DATABASE_URL") or db_url,
        schema=os.getenv("DB_SCHEMA") or None,
        llm_provider=os.getenv("LLM_PROVIDER", "anthropic"),
        llm_model=os.getenv("LLM_MODEL", "claude-sonnet-5-5"),
        temperature=float(temp) if temp else None,
        max_rows=int(os.getenv("MAX_ROWS", "500")),
        statement_timeout_ms=int(os.getenv("STATEMENT_TIMEOUT_MS", "10000")),
        max_retries=int(os.getenv("MAX_RETRIES", "2")),
        pipeline_mode=os.getenv("PIPELINE_MODE", "graph"),
        rag_enabled=os.getenv("RAG_ENABLED", "true").lower() in ("1", "true", "yes", "on"),
        embedding_provider=os.getenv("EMBEDDING_PROVIDER", "local"),
        embedding_model=os.getenv("EMBEDDING_MODEL", ""),
        rag_k_examples=int(os.getenv("RAG_K_EXAMPLES", "3")),
        rag_k_glossary=int(os.getenv("RAG_K_GLOSSARY", "2")),
    )
