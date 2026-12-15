"""Environment and LLM provider configuration loader."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _load_dotenv_file(env_path: Path) -> None:
    """Load simple KEY=VALUE lines from .env without overriding existing env vars."""
    if not env_path.is_file():
        return
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(dotenv_path=env_path, override=False)
        return
    except ImportError:
        pass

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass(frozen=True)
class LLMConfig:
    """Resolved LLM provider configuration."""

    provider: str
    base_url: str
    model: str
    api_key: str
    timeout_s: float = 60.0


def load_llm_config(project_root: Path | None = None) -> LLMConfig:
    """Load LLM configuration from environment variables and optional .env file."""
    root = project_root or Path(__file__).resolve().parent.parent
    _load_dotenv_file(root / ".env")

    provider = os.environ.get("LLM_PROVIDER", "openai_compatible").strip().lower()
    timeout_s = float(os.environ.get("LLM_TIMEOUT_SECONDS", "60"))

    if provider == "ollama":
        base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").strip().rstrip("/")
        model = os.environ.get("OLLAMA_MODEL", "llama3.1").strip()
        return LLMConfig(
            provider="ollama",
            base_url=base_url,
            model=model,
            api_key="",
            timeout_s=timeout_s,
        )

    if provider in {"openai", "openai_compatible", "openai-compatible"}:
        base_url = (
            os.environ.get("LLM_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or os.environ.get("OPENAI_API_BASE")
            or "https://api.openai.com/v1"
        ).strip().rstrip("/")
        model = (
            os.environ.get("LLM_MODEL")
            or os.environ.get("OPENAI_MODEL")
            or "gpt-4o-mini"
        ).strip()
        api_key = (
            os.environ.get("LLM_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or ""
        ).strip()
        return LLMConfig(
            provider="openai_compatible",
            base_url=base_url,
            model=model,
            api_key=api_key,
            timeout_s=timeout_s,
        )

    raise ValueError(
        f"Unsupported LLM_PROVIDER '{provider}'. Expected 'openai_compatible' or 'ollama'."
    )
