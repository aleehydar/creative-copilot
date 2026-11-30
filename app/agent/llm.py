"""Chat-model factory. The provider is a setting so we are never stuck on one vendor's free tier."""
from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel

from ..config import get_settings


def get_chat_model() -> BaseChatModel:
    s = get_settings()
    if s.llm_provider == "gemini":
        if not s.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is not set. Copy .env.example to .env and add your key "
                               "(free key: https://aistudio.google.com/apikey).")
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=s.gemini_model,
            google_api_key=s.gemini_api_key,
            temperature=0,
            max_retries=6,   # free tier returns 429s under bursts; the SDK backs off and retries
            timeout=90,
        )
    if s.llm_provider == "openai_compatible":
        # Works for OpenAI, Groq, OpenRouter... anything that speaks the OpenAI API.
        if not s.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is not set for LLM_PROVIDER=openai_compatible.")
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as e:  # optional dependency
            raise RuntimeError("pip install langchain-openai to use LLM_PROVIDER=openai_compatible") from e
        return ChatOpenAI(model=s.openai_model, api_key=s.openai_api_key,
                          base_url=s.openai_base_url, temperature=0, max_retries=6)
    raise RuntimeError(f"Unknown LLM_PROVIDER={s.llm_provider!r} (use 'gemini' or 'openai_compatible').")
