"""The only place that talks to a model: Ollama on a laptop, Groq when hosted."""

import json
import os

from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama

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
    for _ in range(ATTEMPTS):
        try:
            answer = json.loads(get_model().invoke(prompt).content)
        except Exception as error:  # each provider raises its own error types
            problem = error
            continue
        if isinstance(answer, dict):
            return answer
        problem = "the reply was not a JSON object"
    raise ModelError(f"The AI model failed {ATTEMPTS} times: {problem}")
