"""Local count ledger: exact provider numbers, asked for once."""

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from anthropic import AsyncAnthropic

from spellbook.backends import anthropic as anthropic_backend
from spellbook.backends.anthropic import AnthropicBackend, AnthropicTokenCounter
from spellbook.ir_types import (
    IRAssistantTextBlock,
    IRBlock,
    IRImageBase64Source,
    IRImageBlock,
    IRThinkingBlock,
    IRToolCallBlock,
    IRToolResultBlock,
    IRToolTextBlock,
    IRUserTextBlock,
)
from spellbook.surface_builder import RequestSurfaceBuilder

MODEL = "claude-opus-4-6"


class _Wire:
    """Records every request the SDK puts on the wire."""

    def __init__(self, status: Callable[[int], int] = lambda _: 200) -> None:
        self.requests: list[httpx.Request] = []
        self._status = status

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        n = len(self.requests)
        if self._status(n) != 200:
            return httpx.Response(self._status(n), json={"error": {"message": "no"}})
        return httpx.Response(200, json={"input_tokens": 100 + n})

    def client(self) -> AsyncAnthropic:
        return AsyncAnthropic(
            api_key="test",
            max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(self.handle)),
        )


def _counter(
    wire: _Wire,
    projector: Callable[[Any], list[IRBlock]] | None = None,
) -> AnthropicTokenCounter:
    client = wire.client()
    builder = RequestSurfaceBuilder(
        model=MODEL,
        system_provider=lambda: "sys",
        tool_schemas=[
            {"name": "Bash", "description": "run", "input_schema": {"type": "object"}}
        ],
        backend=AnthropicBackend(client=client),
        block_projector=projector,
    )
    return AnthropicTokenCounter(client=client, model=MODEL, surface_builder=builder)


def _text(text: str) -> list[IRBlock]:
    return [IRUserTextBlock(text=text, origin="human")]


def _rich_blocks() -> list[IRBlock]:
    return [
        IRUserTextBlock(text="caf\u00e9 \U0001f525", origin="human"),
        IRImageBlock(
            source=IRImageBase64Source(media_type="image/png", data="aGk="),
            origin="human",
        ),
        IRThinkingBlock(text="hm", signature="sig"),
        IRAssistantTextBlock(text="ok"),
        IRToolCallBlock(
            call_id="toolu_1", tool="Bash", input={"command": "ls", "n": 1}
        ),
        IRToolResultBlock(
            call_id="toolu_1", tool="Bash", content=[IRToolTextBlock(text="out")]
        ),
    ]


@pytest.mark.asyncio
async def test_unchanged_content_is_counted_once() -> None:
    wire = _Wire()
    counter = _counter(wire)

    first = await counter.count_blocks(_text("same"))
    # Fresh block objects (new timestamps), same provider-facing content.
    again = await counter.count_blocks(_text("same"))
    other = await counter.count_blocks(_text("different"))

    assert (first, again, other) == (101, 101, 102)
    assert len(wire.requests) == 2


@pytest.mark.asyncio
async def test_projection_change_is_a_new_question() -> None:
    """The key is what the provider would see, not the canonical blocks."""
    wire = _Wire()
    suffix = {"text": ""}

    def project(blocks: Any) -> list[IRBlock]:
        return [b.model_copy(update={"text": b.text + suffix["text"]}) for b in blocks]

    counter = _counter(wire, project)
    assert await counter.count_blocks(_text("a")) == 101
    suffix["text"] = " (rendered differently)"
    assert await counter.count_blocks(_text("a")) == 102


@pytest.mark.asyncio
async def test_failed_count_is_not_remembered() -> None:
    wire = _Wire(status=lambda n: 500 if n == 1 else 200)
    counter = _counter(wire)

    assert await counter.count_blocks(_text("a")) is None
    assert await counter.count_blocks(_text("a")) == 102


@pytest.mark.asyncio
async def test_ledger_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(anthropic_backend, "_COUNT_LEDGER_MAX_ENTRIES", 2)
    wire = _Wire()
    counter = _counter(wire)
    for text in ("a", "b", "a", "c"):  # the "a" hit makes "b" the oldest
        await counter.count_blocks(_text(text))
    assert len(wire.requests) == 3
    await counter.count_blocks(_text("a"))
    assert len(wire.requests) == 3
    await counter.count_blocks(_text("b"))
    assert len(wire.requests) == 4


@pytest.mark.asyncio
async def test_count_requests_match_the_public_sdk_call() -> None:
    """Skipping the SDK transform must not change what the provider receives."""
    ours, sdk = _Wire(), _Wire()
    counter = _counter(ours)
    blocks = _rich_blocks()
    surface = counter._builder.build(blocks)  # noqa: SLF001 - same surface both ways
    await counter.count_blocks(blocks)
    await counter.count_surface(surface)

    sdk_messages: Any = sdk.client().messages
    sent = json.loads(ours.requests[0].content)
    await sdk_messages.count_tokens(messages=sent["messages"], model=MODEL)
    await sdk_messages.count_tokens(
        system=surface.system,
        tools=surface.tools,
        messages=surface.messages,
        model=MODEL,
        thinking=surface.thinking,
        output_config=surface.output_config,
    )

    assert len(ours.requests) == len(sdk.requests) == 2
    for mine, theirs in zip(ours.requests, sdk.requests, strict=True):
        assert mine.url == theirs.url
        assert json.loads(mine.content) == json.loads(theirs.content)
        assert dict(mine.headers) == {
            **theirs.headers,
            "content-length": mine.headers["content-length"],
        }
