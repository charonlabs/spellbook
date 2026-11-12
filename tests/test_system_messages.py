from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

from anthropic import AsyncAnthropic
from pydantic import TypeAdapter
import pytest

from spellbook.backends.anthropic import (
    AnthropicBackend,
    _ir_blocks_to_message_params,
    supports_mid_conversation_system,
)
from spellbook.backends.local import ir_blocks_to_chat_messages
from spellbook.backends.openai import _ir_blocks_to_response_input_items
from spellbook.homunculus.common import render_context_block
from spellbook.ir_types import (
    IRAssistantTextBlock,
    IRBlock,
    IRSystemMessageBlock,
    IRToolCallBlock,
    IRToolResultBlock,
    IRToolTextBlock,
    IRUserTextBlock,
)

FOOTER = IRSystemMessageBlock(text="<spellbook>It is now 8 PM.</spellbook>")


def _loop() -> list[IRBlock]:
    return [
        IRUserTextBlock(text="q", origin="human"),
        IRToolCallBlock(call_id="c1", tool="Read", input={}),
        IRToolResultBlock(
            call_id="c1", tool="Read", content=[IRToolTextBlock(text="r")]
        ),
    ]


def _roles(messages: list[Any]) -> list[str]:
    return [m["role"] for m in messages]


@pytest.mark.parametrize(
    ("model", "supported"),
    [
        ("claude-opus-5-5", True),
        ("claude-opus-5", True),
        ("claude-opus-4-8", True),
        ("claude-fable-5-2", True),
        ("claude-mythos-5-1", True),
        ("claude-sonnet-5-5", False),
        ("claude-haiku-5-5", False),
        ("claude-sonnet-5", False),
        ("claude-opus-4-7", False),
        ("claude-sonnet-4-6", False),
    ],
)
def test_model_gate(model: str, supported: bool) -> None:
    assert supports_mid_conversation_system(model) is supported


def test_footer_after_tool_result_is_a_system_message_at_the_end() -> None:
    messages = _ir_blocks_to_message_params([*_loop(), FOOTER], system_messages=True)
    assert _roles(messages) == ["user", "assistant", "user", "system"]
    assert messages[-1]["content"] == FOOTER.text


def test_system_message_followed_by_assistant_turn_keeps_its_role() -> None:
    blocks = [*_loop(), FOOTER, IRAssistantTextBlock(text="done")]
    messages = _ir_blocks_to_message_params(blocks, system_messages=True)
    assert _roles(messages) == ["user", "assistant", "user", "system", "assistant"]


def test_system_message_followed_by_user_text_falls_back_to_user_text() -> None:
    inject = IRUserTextBlock(text="also this", origin="human")
    messages = _ir_blocks_to_message_params(
        [*_loop(), FOOTER, inject], system_messages=True
    )
    assert _roles(messages) == ["user", "assistant", "user"]
    texts = [
        p.get("text")
        for p in cast(list[Any], messages[-1]["content"])
        if p["type"] == "text"
    ]
    assert texts == [FOOTER.text, "also this"]


def test_system_message_after_assistant_falls_back_to_user_text() -> None:
    blocks: list[IRBlock] = [
        IRUserTextBlock(text="q", origin="human"),
        IRAssistantTextBlock(text="a"),
        FOOTER,
    ]
    messages = _ir_blocks_to_message_params(blocks, system_messages=True)
    assert _roles(messages) == ["user", "assistant", "user"]


def test_adjacent_system_messages_merge() -> None:
    second = IRSystemMessageBlock(text="second")
    messages = _ir_blocks_to_message_params(
        [*_loop(), FOOTER, second], system_messages=True
    )
    assert _roles(messages) == ["user", "assistant", "user", "system"]
    assert messages[-1]["content"] == f"{FOOTER.text}\n\nsecond"


def test_unsupported_models_get_classic_footer_text() -> None:
    messages = _ir_blocks_to_message_params([*_loop(), FOOTER], system_messages=False)
    assert _roles(messages) == ["user", "assistant", "user"]
    parts = cast(list[Any], messages[-1]["content"])
    assert [p["type"] for p in parts] == ["tool_result", "text"]
    assert parts[1]["text"] == FOOTER.text


@pytest.mark.parametrize(
    ("model", "last_role"),
    [("claude-opus-5-5", "system"), ("claude-sonnet-5-5", "user")],
)
def test_backend_applies_the_model_gate(model: str, last_role: str) -> None:
    backend = AnthropicBackend(client=cast(AsyncAnthropic, SimpleNamespace()))
    surface = backend.build_request_surface(
        model=model,
        system="s",
        blocks=[*_loop(), FOOTER],
        tools=[],
        max_output_tokens=1024,
        effort="high",
    )
    assert cast(list[Any], surface.messages)[-1]["role"] == last_role


def test_other_backends_render_classic_footer_text() -> None:
    openai_items = _ir_blocks_to_response_input_items(
        [IRUserTextBlock(text="q", origin="human"), FOOTER]
    )
    assert openai_items[-1]["content"][-1] == {
        "type": "input_text",
        "text": FOOTER.text,
    }
    local = ir_blocks_to_chat_messages(
        [IRUserTextBlock(text="q", origin="human"), FOOTER]
    )
    assert FOOTER.text in str(local[-1]["content"])


def test_system_message_block_round_trips_and_renders_for_awareness() -> None:
    adapter: TypeAdapter[Any] = TypeAdapter(IRBlock)
    assert adapter.validate_json(adapter.dump_json(FOOTER)) == FOOTER
    assert "**System:** &lt;spellbook&gt;It is now 8 PM." in render_context_block(
        FOOTER
    )
