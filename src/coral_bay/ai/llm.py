"""One function, several free cloud LLMs.

Groq, Google Gemini, OpenRouter and GitHub Models all accept the same OpenAI chat API,
so the only differences are the web address, the key and the model name.
Keys live in .env (never committed). Model names change often: override one with
e.g. GROQ_MODEL=... in .env instead of editing this file.
"""

import os

from dotenv import load_dotenv
from openai import OpenAI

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


def complete(system: str, user: str, provider: str | None = None) -> str:
    """Send one system + user message and return the model's text reply."""
    provider = provider or os.environ.get("LLM_PROVIDER", "groq")
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown provider {provider!r}; choose from {list(PROVIDERS)}")
    base_url, key_name, _ = PROVIDERS[provider]
    api_key = os.environ.get(key_name)
    if not api_key:
        raise RuntimeError(f"{key_name} is not set in .env")

    client = OpenAI(base_url=base_url, api_key=api_key, timeout=60, max_retries=2)
    raw = client.chat.completions.with_raw_response.create(
        model=model_for(provider),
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
