"""The only place that talks to a model: Ollama on a laptop, Groq when hosted."""

import json
import logging
import os
import time

from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama

log = logging.getLogger(__name__)

ATTEMPTS = 3
TIMEOUT_SECONDS = 60  # the first Ollama reply has to load the model


class ModelError(Exception):
    """The model could not be reached or did not return usable JSON."""


def get_model():
    if os.getenv("GROQ_API_KEY"):
        # ask_json does the retrying, so the client must not retry as well.
        return ChatGroq(
            model="openai/gpt-oss-20b",
            temperature=0,
            timeout=TIMEOUT_SECONDS,
            max_retries=0,
        ).bind(response_format={"type": "json_object"})
    return ChatOllama(
        model="qwen3.5:4b",
        temperature=0,
        reasoning=False,
        format="json",
        client_kwargs={"timeout": TIMEOUT_SECONDS},
    )


def ask_json(prompt: str) -> dict:
    for attempt in range(ATTEMPTS):
        if attempt:
            time.sleep(attempt)  # 1 second, then 2: helps with rate limits
        try:
            answer = json.loads(get_model().invoke(prompt).content)
        except Exception as error:  # each provider raises its own error types
            log.warning("Model attempt %d failed: %s", attempt + 1, error)
            continue
        if isinstance(answer, dict):
            return answer
        log.warning("Model attempt %d did not return a JSON object", attempt + 1)
    # The customer sees this text, so the provider's own error stays in the log.
    raise ModelError(f"The AI model is not available. Tried {ATTEMPTS} times.")
