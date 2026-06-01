"""Typed configuration loaded from environment / .env."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    anthropic_api_key: str = ""
    openai_api_key: str = ""
    cohere_api_key: str = ""
    langsmith_api_key: str = ""

    generation_model: str = "claude-sonnet-4-6"
    embedding_model: str = "text-embedding-3-large"

    # paths
    raw_dir: Path = REPO_ROOT / "data" / "raw"
    processed_dir: Path = REPO_ROOT / "data" / "processed"
    chroma_dir: Path = REPO_ROOT / ".chroma"
    collection_name: str = "docintel"


settings = Settings()
