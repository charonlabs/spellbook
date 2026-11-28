"""Backend factory helpers."""

from __future__ import annotations

from spellbook.config import Provider, SpellbookConfig
from spellbook.server_clearing import server_tool_clearing_for

from .anthropic import AnthropicBackend
from .gemini import GeminiBackend
from .local import LocalBackend
from .model_backend import ModelBackend
from .openai import OpenAIBackend


def infer_provider_for_model(model: str) -> Provider:
    """Infer a provider from a model slug."""
    if model.startswith("claude-"):
        return "anthropic"
    if model.startswith("gpt-"):
        return "openai"
    if model.startswith(("gemini-", "models/gemini-")):
        return "gemini"
    raise ValueError(f"Could not infer provider for model slug: {model!r}")


def build_backend(config: SpellbookConfig) -> ModelBackend:
    """Construct the model backend for a Spellbook config."""
    match config.provider:
        case "anthropic":
            return AnthropicBackend(
                drop_mismatched_thinking=config.prefix_policy == "epoch",
                server_tool_clearing=server_tool_clearing_for(config),
            )
        case "openai":
            return OpenAIBackend()
        case "local":
            return LocalBackend(base_url=config.base_url)
        case "gemini":
            return GeminiBackend(base_url=config.base_url)
        case _:
            raise NotImplementedError(f"{config.provider} is not a supported provider.")
