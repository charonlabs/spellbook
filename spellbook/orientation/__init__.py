"""Core orientation prompt rendering.

The default template is model-independent; explicit ``auto`` selection uses
the existing model-specific templates. Templates accept literal, case-sensitive
placeholders: ``{model_orientation_line}`` is a complete identity line, while
``{model}`` and ``{model_name}`` remain display names for existing templates.
Unknown placeholders are preserved.
"""

from __future__ import annotations

import platform
from pathlib import Path

ORIENTATION_DIR = Path(__file__).resolve().parent
DEFAULT_ORIENTATION_FILENAME = "minimal.md"
DEFAULT_EPOCH_ORIENTATION_FILENAME = "minimal-epoch.md"
ORIENTATION_BY_MODEL_SLUG = {
    "claude-opus-4-7": "claude-4-7.md",
    "claude-opus-4-6": "claude-4-6.md",
    "claude-sonnet-4-6": "claude-4-6.md",
    "gpt-5.5": "gpt-5.5.md",
}
MODEL_ORIENTATION_LINES: dict[str, str] = {
    "claude-fable-5-1": "You are a Claude Mythos 5.1 entity.",
    "claude-fable-5-2": "You are a Claude Mythos 5.2 entity.",
}


def model_slug_to_name(slug: str) -> str:
    match slug:
        case "claude-opus-4-7":
            return "Claude Opus 4.7"
        case "claude-opus-4-6":
            return "Claude Opus 4.6"
        case "claude-sonnet-4-6":
            return "Claude Sonnet 4.6"
        case "gpt-5.5":
            return "GPT-5.5"
        case _:
            if slug.startswith("gpt-5.5"):
                return "GPT-5.5"
            parts = slug.split("-")
            if (
                len(parts) >= 4
                and parts[0] == "claude"
                and parts[2].isdigit()
                and parts[3].isdigit()
            ):
                return f"Claude {parts[1].title()} {parts[2]}.{parts[3]}"
            return slug


def model_slug_to_orientation_line(slug: str) -> str:
    """Return a complete identity line without changing the provider model slug."""

    return MODEL_ORIENTATION_LINES.get(
        slug, f"You are a {model_slug_to_name(slug)} entity."
    )


def orientation_filename_for_model(model: str) -> str:
    exact_match = ORIENTATION_DIR / f"{model}.md"
    if exact_match.is_file():
        return exact_match.name
    if model in ORIENTATION_BY_MODEL_SLUG:
        return ORIENTATION_BY_MODEL_SLUG[model]
    if model.startswith("claude-") and "-4-7" in model:
        return "claude-4-7.md"
    if model.startswith("claude-") and "-4-6" in model:
        return "claude-4-6.md"
    if model.startswith("gpt-5.5"):
        return "gpt-5.5.md"
    raise ValueError(f"No core orientation found for model slug: {model}")


def build_core_orientation(model: str, *, cwd: Path, user_name: str) -> str:
    return build_orientation_from_file(
        ORIENTATION_DIR / orientation_filename_for_model(model),
        model=model,
        cwd=cwd,
        user_name=user_name,
    )


def build_default_orientation(
    model: str, *, cwd: Path, user_name: str, prefix_policy: str | None = None
) -> str:
    """Render the general harness orientation for any model slug."""
    if prefix_policy == "epoch":
        return build_orientation_from_file(
            ORIENTATION_DIR / DEFAULT_EPOCH_ORIENTATION_FILENAME,
            model=model,
            cwd=cwd,
            user_name=user_name,
        )
    return build_orientation_from_file(
        ORIENTATION_DIR / DEFAULT_ORIENTATION_FILENAME,
        model=model,
        cwd=cwd,
        user_name=user_name,
    )


def build_orientation_from_file(
    orientation_path: Path,
    *,
    model: str,
    cwd: Path,
    user_name: str,
) -> str:
    """Render one orientation template with runtime identity placeholders."""

    template = orientation_path.read_text(encoding="utf-8")
    model_name = model_slug_to_name(model)
    replacements = {
        "{model_orientation_line}": model_slug_to_orientation_line(model),
        "{model_name}": model_name,
        "{model}": model_name,
        "{cwd}": str(cwd),
        "{is_git_repo}": str((cwd / ".git").exists()).lower(),
        "{platform}": platform.system().lower(),
        "{user_name}": user_name,
    }
    for placeholder, value in replacements.items():
        template = template.replace(placeholder, value)
    return template
