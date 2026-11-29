"""The single LLM interface. Everything that talks to a language model goes
through generate(), so the model (or the whole provider) can be swapped here."""

import logging
import re

import ollama

import config

# qwen3 is a "thinking" model. With think=False Ollama skips the reasoning
# step, but strip an empty <think></think> block in case a model version
# still prints one.
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)

log = logging.getLogger(__name__)


def generate(messages: list[dict], model: str = config.LLM_MODEL) -> str:
    """Send chat messages ([{"role": "system"|"user", "content": ...}]) and
    return the model's reply as plain text.

    Temperature 0 and a fixed seed make the output repeatable, so evaluation
    runs can be reproduced.
    """
    response = ollama.chat(
        model=model,
        messages=messages,
        think=False,
        options={
            "temperature": config.LLM_TEMPERATURE,
            "seed": config.LLM_SEED,
            "num_ctx": config.LLM_NUM_CTX,
            "num_predict": config.LLM_MAX_TOKENS,
        },
    )
    if response.get("done_reason") == "length":   # hit LLM_MAX_TOKENS: answer is cut off
        log.warning("LLM reply cut off at %d tokens", config.LLM_MAX_TOKENS)
    return THINK_BLOCK_RE.sub("", response["message"]["content"]).strip()
