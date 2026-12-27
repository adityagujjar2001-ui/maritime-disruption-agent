"""Provider switch. Model names come from configuration because free tiers and model lists change."""
from __future__ import annotations

from typing import Any

from config.settings import get_secret

NEEDS = {"ollama": ["OLLAMA_MODEL"], "groq": ["GROQ_API_KEY", "GROQ_MODEL"], "gemini": ["GOOGLE_API_KEY", "GEMINI_MODEL"], "none": []}


class LLMNotConfigured(RuntimeError):
    pass


def provider_name() -> str:
    return (get_secret("LLM_PROVIDER", "none") or "none").lower()


def get_chat_model() -> Any:
    name = provider_name()
    if name not in NEEDS:
        raise LLMNotConfigured(f"LLM_PROVIDER={name!r} is not one of {sorted(NEEDS)}")
    if name == "none":
        raise LLMNotConfigured("No LLM is configured (LLM_PROVIDER=none)")
    missing = [k for k in NEEDS[name] if not get_secret(k)]
    if missing:
        raise LLMNotConfigured(f"{name}: set {', '.join(missing)}")
    if name == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=get_secret("OLLAMA_MODEL"), base_url=get_secret("OLLAMA_BASE_URL", "http://localhost:11434"),
                          temperature=0, num_ctx=int(get_secret("OLLAMA_NUM_CTX", "16384")))
    if name == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(model=get_secret("GROQ_MODEL"), api_key=get_secret("GROQ_API_KEY"), temperature=0)
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(model=get_secret("GEMINI_MODEL"), google_api_key=get_secret("GOOGLE_API_KEY"), temperature=0)
