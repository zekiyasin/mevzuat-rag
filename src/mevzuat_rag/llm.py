"""Shared Claude client settings."""

from functools import lru_cache

import anthropic
from dotenv import load_dotenv

MODEL = "claude-opus-5-5"
# Server-side fallback: if the model's safety classifier declines a request (rare for
# legal Q&A, but a false positive should not become an error), the API re-runs it on
# a recommended fallback model inside the same call.
FALLBACK = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}


@lru_cache(maxsize=1)
def client() -> anthropic.Anthropic:
    load_dotenv()  # reads ANTHROPIC_API_KEY from .env (gitignored)
    return anthropic.Anthropic()


class RefusedError(RuntimeError):
    pass


def check_refusal(response) -> None:
    if response.stop_reason == "refusal":
        category = getattr(response.stop_details, "category", None)
        raise RefusedError(f"model declined the request (category: {category})")
