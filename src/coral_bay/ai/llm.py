"""One function, several free cloud LLMs.

Groq, Google Gemini, OpenRouter and GitHub Models all accept the same OpenAI chat API,
so the only differences are the web address, the key and the model name.
Keys live in .env (never committed). Model names change often: override one with
e.g. GROQ_MODEL=... in .env instead of editing this file.
"""

import os

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)

load_dotenv()

# name: (base URL, environment variable holding the key, default model)
PROVIDERS = {
    "groq": (
        "https://api.groq.com/openai/v1",
        "GROQ_API_KEY",
        "llama-3.3-70b-versatile",
    ),
    "gemini": (
        "https://generativelanguage.googleapis.com/v1beta/openai/",
        "GEMINI_API_KEY",
        "gemini-2.5-flash",
    ),
    "openrouter": (
        "https://openrouter.ai/api/v1",
        "OPENROUTER_API_KEY",
        "openai/gpt-oss-120b:free",
    ),
    "github": (
        "https://models.github.ai/inference",
        "GITHUB_MODELS_TOKEN",
        "openai/gpt-4.1-mini",
    ),
}


def available_providers() -> list[str]:
    """Providers whose key is set in .env."""
    return [name for name, (_, key, _) in PROVIDERS.items() if os.environ.get(key)]


def model_for(provider: str) -> str:
    _, _, default_model = PROVIDERS[provider]
    return os.environ.get(f"{provider.upper()}_MODEL", default_model)


def fallback_models(provider: str) -> list[str]:
    """Models to try, in order: the main one, then any in e.g. GEMINI_FALLBACK_MODELS=a,b."""
    extra = os.environ.get(f"{provider.upper()}_FALLBACK_MODELS", "")
    return [model_for(provider)] + [m.strip() for m in extra.split(",") if m.strip()]


# Errors that mean "busy or down, try another model", not "your request is wrong"
BUSY_ERRORS = (InternalServerError, RateLimitError, APITimeoutError, APIConnectionError)


def complete(system: str, user: str, provider: str | None = None) -> str:
    """Send one system + user message and return the model's text reply.

    If a model is overloaded (503), rate-limited (429) or times out, the next
    fallback model is tried. Any other error (bad key, bad request) stops at once.
    """
    provider = provider or os.environ.get("LLM_PROVIDER", "groq")
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown provider {provider!r}; choose from {list(PROVIDERS)}")
    base_url, key_name, _ = PROVIDERS[provider]
    api_key = os.environ.get(key_name)
    if not api_key:
        raise RuntimeError(f"{key_name} is not set in .env")

    # One quick retry per model; the fallback list does the rest
    client = OpenAI(base_url=base_url, api_key=api_key, timeout=30, max_retries=1)
    models = fallback_models(provider)
    for i, model in enumerate(models):
        try:
            return _ask_model(client, provider, model, system, user)
        except BUSY_ERRORS as error:
            if i == len(models) - 1:
                raise
            print(f"  {model} busy ({type(error).__name__}); trying {models[i + 1]}")
    raise RuntimeError("no models configured")  # unreachable: the list always has one


def _ask_model(client: OpenAI, provider: str, model: str, system: str, user: str) -> str:
    raw = client.chat.completions.with_raw_response.create(
        model=model,
        temperature=0,  # same question, same SQL: makes testing possible
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    response = raw.parse()
    # A provider that replies with plain text instead of JSON is reporting a problem:
    # show what it said rather than crash on the missing .choices
    if isinstance(response, str):
        raise RuntimeError(
            f"{provider} replied with HTTP {raw.status_code} "
            f"({raw.headers.get('content-type')}), not an answer:\n{raw.text[:500]}"
        )
    return response.choices[0].message.content or ""
