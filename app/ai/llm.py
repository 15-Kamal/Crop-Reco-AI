"""LLM factory. Returns a LangChain chat model, or None when running offline.

Providers are imported lazily, so you only need the integration package you actually use.
Groq and Gemini are used through their OpenAI-compatible endpoints (langchain-openai), so no extra package is needed.
"""
from __future__ import annotations

import logging
from functools import lru_cache

from langchain_core.language_models.chat_models import BaseChatModel

from app.config import Settings, get_settings

log = logging.getLogger(__name__)

# provider -> (OpenAI-compatible base url, key attribute, model attribute)
COMPAT = {
    "groq": ("https://api.groq.com/openai/v1", "groq_api_key", "groq_model"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "gemini_api_key", "gemini_model"),
}


def resolve_provider(s: Settings) -> str:
    p = s.llm_provider.lower()
    if p != "auto":
        return p
    if s.anthropic_api_key:
        return "anthropic"
    if s.openai_api_key:
        return "openai"
    if s.groq_api_key:
        return "groq"
    if s.gemini_api_key:
        return "gemini"
    return "none"


def build_chat_model(s: Settings) -> BaseChatModel | None:
    provider = resolve_provider(s)
    if provider == "none":
        return None
    try:
        if provider == "anthropic":
            from langchain_anthropic import ChatAnthropic
            return ChatAnthropic(model=s.anthropic_model, api_key=s.anthropic_api_key,
                                 temperature=s.llm_temperature, max_tokens=1500)
        if provider == "openai":
            from langchain_openai import ChatOpenAI
            return ChatOpenAI(model=s.openai_model, api_key=s.openai_api_key,
                              temperature=s.llm_temperature)
        if provider in COMPAT:
            from langchain_openai import ChatOpenAI
            base, key_attr, model_attr = COMPAT[provider]
            key = getattr(s, key_attr)
            if not key:
                log.warning("LLM_PROVIDER=%s but no %s set -> offline mode", provider, key_attr.upper())
                return None
            return ChatOpenAI(model=getattr(s, model_attr), api_key=key, base_url=base,
                              temperature=s.llm_temperature)
        if provider == "ollama":
            from langchain_ollama import ChatOllama
            return ChatOllama(model=s.ollama_model, temperature=s.llm_temperature)
    except Exception as exc:
        log.warning("LLM provider '%s' unavailable (%s) -> offline mode", provider, exc)
        return None
    log.warning("Unknown LLM_PROVIDER '%s' -> offline mode", provider)
    return None


@lru_cache
def get_chat_model() -> BaseChatModel | None:
    return build_chat_model(get_settings())


def structured(llm: BaseChatModel, schema):
    """with_structured_output that also works on OpenAI-compatible providers (Groq/Gemini)."""
    if resolve_provider(get_settings()) in COMPAT:
        return llm.with_structured_output(schema, method="function_calling")
    return llm.with_structured_output(schema)


def llm_label() -> str:
    llm = get_chat_model()
    return "rule-based (offline)" if llm is None else f"llm:{resolve_provider(get_settings())}"
