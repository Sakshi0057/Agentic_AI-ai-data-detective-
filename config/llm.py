"""LLM factory and configuration helper for AI Data Detective.

Supports:
- Google Gemini (`langchain_google_genai.ChatGoogleGenerativeAI`)
- Groq (`langchain_groq.ChatGroq`)
- Deterministic Demo Mode (`None` returned -> agents run rule + statistical logic)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Optional

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class LLMConfig:
    """Resolved runtime LLM settings."""

    provider: str
    model_name: str
    api_key: str
    temperature: float = 0.1


def _read_secret(key: str, default: str = "") -> str:
    """Read a secret from environment variables or Streamlit secrets if available."""
    val = os.getenv(key, "").strip()
    if val:
        return val
    try:
        import streamlit as st

        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return default


def resolve_llm_config(
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
    temperature: float = 0.1,
) -> LLMConfig:
    """Resolve provider, model name, and API key from arguments, env, or secrets."""
    chosen = (provider or _read_secret("LLM_PROVIDER", "demo")).lower()

    if chosen == "gemini":
        key = (api_key or _read_secret("GOOGLE_API_KEY")).strip()
        model = (model_name or _read_secret("GEMINI_MODEL", "gemini-2.5-flash")).strip()
        if not key:
            return LLMConfig(provider="demo", model_name="deterministic-engine", api_key="", temperature=0.0)
        return LLMConfig(provider="gemini", model_name=model, api_key=key, temperature=temperature)

    if chosen == "groq":
        key = (api_key or _read_secret("GROQ_API_KEY")).strip()
        model = (model_name or _read_secret("GROQ_MODEL", "llama-3.3-70b-versatile")).strip()
        if not key:
            return LLMConfig(provider="demo", model_name="deterministic-engine", api_key="", temperature=0.0)
        return LLMConfig(provider="groq", model_name=model, api_key=key, temperature=temperature)

    return LLMConfig(provider="demo", model_name="deterministic-engine", api_key="", temperature=0.0)


def get_llm(
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
    temperature: float = 0.1,
) -> tuple[Optional[Any], LLMConfig]:
    """Instantiate a LangChain chat model or return None for deterministic demo mode."""
    cfg = resolve_llm_config(provider=provider, api_key=api_key, model_name=model_name, temperature=temperature)

    if cfg.provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        llm = ChatGoogleGenerativeAI(
            model=cfg.model_name,
            google_api_key=cfg.api_key,
            temperature=cfg.temperature,
        )
        return llm, cfg

    if cfg.provider == "groq":
        from langchain_groq import ChatGroq

        llm = ChatGroq(
            model=cfg.model_name,
            groq_api_key=cfg.api_key,
            temperature=cfg.temperature,
        )
        return llm, cfg

    return None, cfg

