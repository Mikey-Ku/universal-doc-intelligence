"""Typed configuration loaded from environment / .env."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    # Anchored to the repository rather than the working directory. A bare
    # ".env" resolves against wherever the process was started, so launching
    # the API from a parent directory silently loaded no secrets at all and
    # then failed several layers down with an opaque 500 at query time. Every
    # path below was already derived from REPO_ROOT; this makes the file that
    # supplies the keys behave the same way.
    model_config = SettingsConfigDict(env_file=REPO_ROOT / ".env", extra="ignore")

    openai_api_key: str = ""
    cohere_api_key: str = ""
    langsmith_api_key: str = ""
    sec_user_agent: str = ""

    generation_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-large"
    judge_model: str = "gpt-4o-mini"  # LLM-as-judge for the eval harness

    # Which server answers the generation call. "openai" is the default and the
    # provider every published number was measured on. "ollama" points the same
    # OpenAI-compatible request at a local server, which is how an open-weight
    # model is put through this harness without changing the prompt, the
    # temperature, the retrieval, or the judge. Only the generator moves, so a
    # difference in the result is attributable to the generator.
    generation_provider: str = "openai"  # "openai" | "ollama"
    ollama_base_url: str = "http://localhost:11434/v1"

    # paths
    raw_dir: Path = REPO_ROOT / "data" / "raw"
    processed_dir: Path = REPO_ROOT / "data" / "processed"
    chroma_dir: Path = REPO_ROOT / ".chroma"
    collection_name: str = "docintel"


settings = Settings()
