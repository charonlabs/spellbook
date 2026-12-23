from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

from anthropic import AsyncAnthropic
import pytest

from spellbook.backends.anthropic import AnthropicBackend, AnthropicGenerationStream
from spellbook.backends.model_backend import RequestSurface
from spellbook.cancel_token import CancelToken
from spellbook.ir_types import (
    IRGeneration,
    IRRefusalBlock,
    IRStreamTextDeltaEvent,
    IRStreamTextEndEvent,
    IRStreamTextStartEvent,
    IRStreamThinkingDeltaEvent,
    IRStreamThinkingEndEvent,
    IRStreamThinkingStartEvent,
)


class _FakeAnthropicStreamContext:
    def __init__(self, events: list[object], final_message: object) -> None:
        self._events = events
        self._final_message = final_message

    async def __aenter__(self) -> "_FakeAnthropicStream":
        return _FakeAnthropicStream(self._events, self._final_message)

    async def __aexit__(self, *exc: Any) -> None:
        return None


class _FakeAnthropicStream:
    def __init__(self, events: list[object], final_message: object) -> None:
        self._events = events
        self._final_message = final_message
        self._idx = 0
        self.current_message_snapshot = final_message

    def __aiter__(self) -> "_FakeAnthropicStream":
        return self

    async def __anext__(self) -> object:
        if self._idx >= len(self._events):
            raise StopAsyncIteration
        event = self._events[self._idx]
        self._idx += 1
        return event

    async def get_final_message(self) -> object:
        return self._final_message


def _usage() -> object:
    return SimpleNamespace(
        input_tokens=10,
        output_tokens=5,
        cache_read_input_tokens=2,
        cache_creation_input_tokens=3,
    )


def _refusal_message(*, category: str = "cyber", explanation: str = "Nope.") -> object:
    return SimpleNamespace(
        content=[],
        stop_reason="refusal",
        stop_details=SimpleNamespace(
            type="refusal",
            category=category,
            explanation=explanation,
        ),
        usage=_usage(),
    )


def _block_start(kind: str) -> object:
    return SimpleNamespace(
        type="content_block_start",
        content_block=SimpleNamespace(type=kind),
    )


def _block_stop() -> object:
    return SimpleNamespace(type="content_block_stop")


def _text_delta(text: str) -> object:
    return SimpleNamespace(
        type="content_block_delta",
        delta=SimpleNamespace(type="text_delta", text=text),
    )


def _thinking_delta(text: str) -> object:
    return SimpleNamespace(
        type="content_block_delta",
        delta=SimpleNamespace(type="thinking_delta", thinking=text),
    )


def _tool_json_delta(text: str) -> object:
    return SimpleNamespace(
        type="content_block_delta",
        delta=SimpleNamespace(type="input_json_delta", partial_json=text),
    )


async def _drain_stream(stream: AnthropicGenerationStream) -> IRGeneration:
    async with stream:
        while True:
            try:
                await stream.__anext__()
            except StopAsyncIteration:
                break
        return await stream.get_final_response()


@pytest.mark.asyncio
async def test_anthropic_refusal_after_text_appends_refusal_debug_block() -> None:
    stream = AnthropicGenerationStream(
        cast(
            Any,
            _FakeAnthropicStreamContext(
                [
                    _block_start("text"),
                    _text_delta("I can explain the boundary, "),
                    _text_delta("but not that part."),
                    _block_stop(),
                ],
                _refusal_message(
                    category="reasoning_extraction",
                    explanation="The request asks for hidden reasoning.",
                ),
            ),
        ),
        model="claude-fable-5",
    )

    async with stream:
        assert isinstance(await stream.__anext__(), IRStreamTextStartEvent)
        delta = await stream.__anext__()
        assert isinstance(delta, IRStreamTextDeltaEvent)
        assert delta.text == "I can explain the boundary, "
        delta = await stream.__anext__()
        assert isinstance(delta, IRStreamTextDeltaEvent)
        assert delta.text == "but not that part."
        assert isinstance(await stream.__anext__(), IRStreamTextEndEvent)
        with pytest.raises(StopAsyncIteration):
            await stream.__anext__()
        final = await stream.get_final_response()

    assert final.stop_reason == "refusal"
    assert len(final.blocks) == 1
    block = final.blocks[0]
    assert isinstance(block, IRRefusalBlock)
    assert block.partial_text == "I can explain the boundary, but not that part."
    assert block.details is not None
    assert block.details.category == "reasoning_extraction"
    assert block.details.explanation == "The request asks for hidden reasoning."
    assert final.usage is not None
    assert final.usage.input_tokens == 10
    assert final.usage.cache_read_tokens == 2
    assert final.usage.cache_create_tokens == 3
    assert final.usage.output_tokens == 5


@pytest.mark.asyncio
async def test_anthropic_refusal_after_thinking_collapses_summary_to_text() -> None:
    stream = AnthropicGenerationStream(
        cast(
            Any,
            _FakeAnthropicStreamContext(
                [
                    _block_start("thinking"),
                    _thinking_delta("I considered whether this is allowed."),
                    _block_stop(),
                ],
                _refusal_message(explanation="Safety policy blocked the answer."),
            ),
        ),
        model="claude-fable-5",
    )

    async with stream:
        assert isinstance(await stream.__anext__(), IRStreamThinkingStartEvent)
        delta = await stream.__anext__()
        assert isinstance(delta, IRStreamThinkingDeltaEvent)
        assert delta.text == "I considered whether this is allowed."
        assert isinstance(await stream.__anext__(), IRStreamThinkingEndEvent)
        with pytest.raises(StopAsyncIteration):
            await stream.__anext__()
        final = await stream.get_final_response()

    assert final.stop_reason == "refusal"
    assert len(final.blocks) == 1
    block = final.blocks[0]
    assert isinstance(block, IRRefusalBlock)
    assert [(segment.kind, segment.text) for segment in block.segments] == [
        ("thinking_summary", "I considered whether this is allowed.")
    ]
    assert block.details is not None
    assert block.details.explanation == "Safety policy blocked the answer."


@pytest.mark.asyncio
async def test_anthropic_refusal_during_tool_call_records_partial_json_text() -> None:
    stream = AnthropicGenerationStream(
        cast(
            Any,
            _FakeAnthropicStreamContext(
                [
                    _block_start("tool_use"),
                    _tool_json_delta('{"path": "/tmp/se'),
                    _tool_json_delta('cret.txt", "mode": "'),
                ],
                _refusal_message(category="cyber", explanation="Tool call refused."),
            ),
        ),
        model="claude-fable-5",
    )

    final = await _drain_stream(stream)

    assert final.stop_reason == "refusal"
    assert len(final.blocks) == 1
    block = final.blocks[0]
    assert isinstance(block, IRRefusalBlock)
    assert [(segment.kind, segment.text) for segment in block.segments] == [
        ("partial_tool_call_json", '{"path": "/tmp/secret.txt", "mode": "')
    ]
    assert block.details is not None
    assert block.details.explanation == "Tool call refused."


class _FakeMessages:
    def __init__(self) -> None:
        self.stream_called = False
        self.post_calls: list[dict[str, Any]] = []

    def stream(self, **kwargs: Any) -> object:
        self.stream_called = True
        raise AssertionError("messages.stream should not be called")

    def _post(self, *args: Any, **kwargs: Any) -> object:
        self.post_calls.append({"args": args, "kwargs": kwargs})
        return _FakeAwaitable()


class _FakeAwaitable:
    def __await__(self) -> Any:
        if False:
            yield None
        return object()


class _FakeAnthropicClient:
    def __init__(self) -> None:
        self.messages = _FakeMessages()


def test_anthropic_stream_bypasses_typed_transform_helper() -> None:
    client = _FakeAnthropicClient()
    backend = AnthropicBackend(client=cast(AsyncAnthropic, client))
    surface = RequestSurface(
        model="claude-sonnet-4-6",
        system="system prompt",
        messages=[{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
        tools=[
            {
                "name": "ReadConstellation",
                "description": "Read a tiny note.",
                "input_schema": {
                    "type": "object",
                    "properties": {},
                    "required": [],
                },
            }
        ],
        thinking={"type": "adaptive", "display": "summarized"},
        output_config={"effort": "high"},
        cache_control={"type": "ephemeral", "ttl": "1h"},
        max_output_tokens=1024,
    )

    backend.stream(surface, CancelToken())

    assert client.messages.stream_called is False
    assert len(client.messages.post_calls) == 1
    call = client.messages.post_calls[0]
    assert call["args"] == ("/v1/messages",)
    body = call["kwargs"]["body"]
    assert body["model"] == "claude-sonnet-4-6"
    assert body["messages"] == surface.messages
    assert body["system"] == "system prompt"
    assert body["tools"] == surface.tools
    assert body["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert body["output_config"] == {"effort": "high"}
    assert body["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert body["stream"] is True
    assert call["kwargs"]["stream"] is True


# --- Unsigned thinking (turn interrupted mid-thinking) ---------------------


def _unsigned_thinking_messages(blocks: list[Any]) -> list[Any]:
    from spellbook.backends.anthropic import _ir_blocks_to_message_params

    return _ir_blocks_to_message_params(blocks)


def test_unsigned_thinking_is_skipped_and_neighbours_merge() -> None:
    from spellbook.ir_types import IRThinkingBlock, IRUserTextBlock

    messages = _unsigned_thinking_messages(
        [
            IRUserTextBlock(text="first", origin="human"),
            IRThinkingBlock(text="interrupted", signature=""),
            IRUserTextBlock(text="second", origin="human"),
        ]
    )

    assert messages == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "first"},
                {"type": "text", "text": "second"},
            ],
        }
    ]


def test_unsigned_thinking_dropped_but_assistant_text_kept() -> None:
    from spellbook.ir_types import (
        IRAssistantTextBlock,
        IRThinkingBlock,
        IRUserTextBlock,
    )

    messages = _unsigned_thinking_messages(
        [
            IRUserTextBlock(text="hi", origin="human"),
            IRThinkingBlock(text="partial", signature=""),
            IRAssistantTextBlock(text="partial answer"),
            IRUserTextBlock(text="again", origin="human"),
        ]
    )

    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert messages[1]["content"] == [{"type": "text", "text": "partial answer"}]


def test_signed_thinking_only_turn_is_sent_with_signature() -> None:
    from spellbook.ir_types import IRThinkingBlock, IRUserTextBlock

    messages = _unsigned_thinking_messages(
        [
            IRUserTextBlock(text="solve", origin="human"),
            IRThinkingBlock(text="hit max_tokens here", signature="sig-abc"),
            IRUserTextBlock(text="keep going", origin="human"),
        ]
    )

    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert messages[1]["content"] == [
        {"type": "thinking", "thinking": "hit max_tokens here", "signature": "sig-abc"}
    ]


def test_cancelled_snapshot_thinking_never_reaches_request_surface() -> None:
    """End to end through the backend: a partial (cancelled) generation's
    unsigned thinking stays in IR but is absent from the provider request."""
    from spellbook.ir_types import IRThinkingBlock, IRUserTextBlock

    backend = AnthropicBackend(client=cast(AsyncAnthropic, _FakeAnthropicClient()))
    surface = backend.build_request_surface(
        model="claude-sonnet-4-6",
        system="system",
        blocks=[
            IRUserTextBlock(text="think", origin="human"),
            IRThinkingBlock(text="half", signature=""),
            IRUserTextBlock(text="hello?", origin="human"),
        ],
        tools=[],
        max_output_tokens=1024,
        effort="high",
    )

    assert all(
        part["type"] != "thinking"
        for message in surface.messages
        for part in message["content"]
    )


# --- Signed-thinking observability (Step 0) --------------------------------


def _message_start(input_transformations: object = None) -> object:
    message = SimpleNamespace(usage=_usage())
    if input_transformations is not None:
        message.input_transformations = input_transformations
    return SimpleNamespace(type="message_start", message=message)


def _final_text_message() -> object:
    from anthropic.types import ParsedTextBlock

    return SimpleNamespace(
        content=[ParsedTextBlock(type="text", text="hi", citations=None)],
        stop_reason="end_turn",
        usage=_usage(),
    )


def test_request_surface_carries_thinking_binding_beta() -> None:
    from spellbook.backends.anthropic import THINKING_BINDING_BETA

    backend = AnthropicBackend(client=cast(AsyncAnthropic, _FakeAnthropicClient()))
    surface = backend.build_request_surface(
        model="claude-opus-5-5",
        system="s",
        blocks=[],
        tools=[],
        max_output_tokens=1024,
        effort="high",
    )
    assert surface.betas == (THINKING_BINDING_BETA,)
    # Observability only: no block_binding, so behaviour is unchanged.
    assert surface.thinking == {"type": "adaptive", "display": "summarized"}


def test_stream_sends_anthropic_beta_header() -> None:
    client = _FakeAnthropicClient()
    backend = AnthropicBackend(client=cast(AsyncAnthropic, client))
    surface = RequestSurface(
        model="claude-opus-5-5",
        messages=[{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
        betas=("thinking-binding-controls-2026-08-01", "context-management-2025-06-27"),
    )
    backend.stream(surface, CancelToken())
    headers = client.messages.post_calls[0]["kwargs"]["options"]["headers"]
    assert headers["anthropic-beta"] == (
        "thinking-binding-controls-2026-08-01,context-management-2025-06-27"
    )


def test_stream_omits_beta_header_when_surface_has_none() -> None:
    client = _FakeAnthropicClient()
    backend = AnthropicBackend(client=cast(AsyncAnthropic, client))
    surface = RequestSurface(
        model="claude-opus-5-5",
        messages=[{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
    )
    backend.stream(surface, CancelToken())
    headers = client.messages.post_calls[0]["kwargs"]["options"]["headers"]
    assert "anthropic-beta" not in headers


@pytest.mark.asyncio
async def test_input_transformations_are_captured_and_mismatch_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    events = [
        _message_start(
            [
                {
                    "type": "thinking_mismatch_allowed",
                    "path": "messages.1.content.0",
                    "reason": "prefix_binding_mismatch",
                },
                {
                    "type": "thinking_dropped",
                    "path": "messages.3.content.0",
                    "reason": "model_binding_mismatch",
                },
                {"path": "no-type-is-skipped"},
            ]
        ),
        _block_start("text"),
        _text_delta("hi"),
        _block_stop(),
    ]
    stream = AnthropicGenerationStream(
        cast(Any, _FakeAnthropicStreamContext(events, _final_text_message())),
        model="claude-opus-5-5",
    )
    with caplog.at_level("INFO", logger="spellbook.backends.anthropic"):
        generation = await _drain_stream(stream)

    assert [(t.type, t.path, t.reason) for t in generation.input_transformations] == [
        (
            "thinking_mismatch_allowed",
            "messages.1.content.0",
            "prefix_binding_mismatch",
        ),
        ("thinking_dropped", "messages.3.content.0", "model_binding_mismatch"),
    ]
    assert [t.is_prefix_mismatch for t in generation.input_transformations] == [
        True,
        False,
    ]
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1
    message = warnings[0].getMessage()
    assert "prefix_binding_mismatch count=1" in message
    assert "first_path=messages.1.content.0" in message


@pytest.mark.asyncio
async def test_message_delta_transformations_supersede_message_start() -> None:
    events = [
        _message_start(
            [
                {
                    "type": "thinking_dropped",
                    "path": "messages.1.content.0",
                    "reason": "x",
                }
            ]
        ),
        SimpleNamespace(
            type="message_delta",
            input_transformations=[
                {
                    "type": "thinking_dropped",
                    "path": "messages.5.content.0",
                    "reason": "y",
                }
            ],
        ),
    ]
    stream = AnthropicGenerationStream(
        cast(Any, _FakeAnthropicStreamContext(events, _final_text_message())),
        model="claude-opus-5-5",
    )
    generation = await _drain_stream(stream)
    assert [t.path for t in generation.input_transformations] == [
        "messages.5.content.0"
    ]


@pytest.mark.asyncio
async def test_no_transformations_means_empty_list() -> None:
    stream = AnthropicGenerationStream(
        cast(
            Any, _FakeAnthropicStreamContext([_message_start()], _final_text_message())
        ),
        model="claude-opus-5-5",
    )
    generation = await _drain_stream(stream)
    assert generation.input_transformations == []


# --- Thinking token attribution + counting without sending thinking (1a) ---


def _final_message_with_thinking(signatures: list[str], thinking_tokens: int | None):
    from anthropic.types import ParsedTextBlock, ThinkingBlock

    content: list[Any] = [
        ThinkingBlock(type="thinking", thinking=f"t{i}", signature=sig)
        for i, sig in enumerate(signatures)
    ]
    content.append(ParsedTextBlock(type="text", text="answer", citations=None))
    usage = SimpleNamespace(
        input_tokens=10,
        output_tokens=100,
        cache_read_input_tokens=0,
        cache_creation_input_tokens=0,
        output_tokens_details=None
        if thinking_tokens is None
        else {"thinking_tokens": thinking_tokens},
    )
    return SimpleNamespace(content=content, stop_reason="end_turn", usage=usage)


@pytest.mark.asyncio
async def test_single_thinking_block_gets_exact_thinking_tokens() -> None:
    from spellbook.ir_types import IRThinkingBlock

    final = _final_message_with_thinking(["sig-a" * 10], thinking_tokens=1647)
    stream = AnthropicGenerationStream(
        cast(Any, _FakeAnthropicStreamContext([], final)), model="claude-opus-5-5"
    )
    generation = await _drain_stream(stream)
    [thinking] = [b for b in generation.blocks if isinstance(b, IRThinkingBlock)]
    assert thinking.tokens == 1647


@pytest.mark.asyncio
async def test_several_thinking_blocks_split_by_signature_and_sum_exactly() -> None:
    from spellbook.ir_types import IRThinkingBlock

    final = _final_message_with_thinking(["a" * 300, "b" * 100], thinking_tokens=1001)
    stream = AnthropicGenerationStream(
        cast(Any, _FakeAnthropicStreamContext([], final)), model="claude-opus-5-5"
    )
    generation = await _drain_stream(stream)
    tokens = [b.tokens for b in generation.blocks if isinstance(b, IRThinkingBlock)]
    assert tokens == [750, 251]
    assert sum(t for t in tokens if t is not None) == 1001


@pytest.mark.asyncio
async def test_missing_thinking_usage_leaves_tokens_unknown() -> None:
    from spellbook.ir_types import IRThinkingBlock

    final = _final_message_with_thinking(["sig"], thinking_tokens=None)
    stream = AnthropicGenerationStream(
        cast(Any, _FakeAnthropicStreamContext([], final)), model="claude-opus-5-5"
    )
    generation = await _drain_stream(stream)
    [thinking] = [b for b in generation.blocks if isinstance(b, IRThinkingBlock)]
    assert thinking.tokens is None


class _CountingMessages:
    def __init__(self, tokens_per_message: int = 7) -> None:
        self.calls: list[dict[str, Any]] = []
        self._per = tokens_per_message

    async def _post(self, path: str, *, body: dict[str, Any], **_: Any) -> object:
        assert path == "/v1/messages/count_tokens"
        self.calls.append(body)
        return SimpleNamespace(input_tokens=self._per * len(body["messages"]))


def _counter(messages: _CountingMessages):
    from spellbook.backends.anthropic import AnthropicTokenCounter
    from spellbook.surface_builder import RequestSurfaceBuilder

    client = SimpleNamespace(messages=messages)
    backend = AnthropicBackend(client=cast(AsyncAnthropic, client))
    builder = RequestSurfaceBuilder(
        model="claude-opus-5-5",
        system_provider=lambda: "sys",
        tool_schemas=[],
        backend=backend,
    )
    return AnthropicTokenCounter(
        client=cast(AsyncAnthropic, client),
        model="claude-opus-5-5",
        surface_builder=builder,
    )


def _sent_types(call: dict[str, Any]) -> list[str]:
    return [
        part["type"]
        for message in call["messages"]
        for part in message["content"]
        if isinstance(part, dict)
    ]


@pytest.mark.asyncio
async def test_count_blocks_never_sends_thinking_with_known_tokens() -> None:
    from spellbook.ir_types import (
        IRAssistantTextBlock,
        IRThinkingBlock,
        IRUserTextBlock,
    )

    messages = _CountingMessages()
    counter = _counter(messages)
    blocks: list[Any] = [
        IRUserTextBlock(text="q", origin="human"),
        IRThinkingBlock(text="t", signature="sig", tokens=1647),
        IRAssistantTextBlock(text="a"),
    ]
    count = await counter.count_blocks(blocks)
    assert "thinking" not in _sent_types(messages.calls[0])
    assert count == 7 * 2 + 1647


@pytest.mark.asyncio
async def test_count_blocks_still_sends_thinking_with_unknown_tokens() -> None:
    from spellbook.ir_types import (
        IRAssistantTextBlock,
        IRThinkingBlock,
        IRUserTextBlock,
    )

    messages = _CountingMessages()
    counter = _counter(messages)
    blocks: list[Any] = [
        IRUserTextBlock(text="q", origin="human"),
        IRThinkingBlock(text="t", signature="sig"),
        IRAssistantTextBlock(text="a"),
    ]
    await counter.count_blocks(blocks)
    assert "thinking" in _sent_types(messages.calls[0])


@pytest.mark.asyncio
async def test_thinking_only_slice_is_counted_without_an_api_call() -> None:
    from spellbook.ir_types import IRThinkingBlock

    messages = _CountingMessages()
    counter = _counter(messages)
    block = IRThinkingBlock(text="t", signature="sig", tokens=321)
    assert await counter.count_blocks([block]) == 321
    assert await counter.count_block_content(block) == 321
    assert messages.calls == []


# --- Opaque provider blocks: redacted_thinking + unknown types (1b) ---------


def _sdk_block(value: dict[str, Any]) -> Any:
    """Build a content block the way the SDK does from wire JSON."""
    from anthropic._models import construct_type
    from anthropic.types import ContentBlock

    return construct_type(type_=cast(Any, ContentBlock), value=value)


def test_redacted_thinking_is_kept_verbatim_not_dropped() -> None:
    from anthropic.types import ThinkingBlock

    from spellbook.backends.anthropic import _normalize_content_blocks
    from spellbook.ir_types import IRProviderBlock

    content: list[Any] = [
        ThinkingBlock(type="thinking", thinking="t", signature="sig"),
        _sdk_block({"type": "redacted_thinking", "data": "ENCRYPTED"}),
    ]
    blocks, _ = _normalize_content_blocks(content)
    assert isinstance(blocks[1], IRProviderBlock)
    assert blocks[1].provider == "anthropic"
    assert blocks[1].kind == "redacted_thinking"
    assert blocks[1].raw == {"type": "redacted_thinking", "data": "ENCRYPTED"}


def test_unknown_block_type_is_kept_with_only_sent_fields(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from spellbook.backends.anthropic import _normalize_content_blocks
    from spellbook.ir_types import IRProviderBlock

    wire = {"type": "future_block", "payload": {"x": 1}}
    with caplog.at_level("WARNING", logger="spellbook.backends.anthropic"):
        blocks, _ = _normalize_content_blocks([_sdk_block(wire)])
    [block] = blocks
    assert isinstance(block, IRProviderBlock)
    assert block.raw == wire
    assert any("future_block" in r.getMessage() for r in caplog.records)


def test_partial_snapshot_keeps_redacted_thinking() -> None:
    from spellbook.backends.anthropic import _normalize_partial_content_blocks
    from spellbook.ir_types import IRProviderBlock

    blocks, _ = _normalize_partial_content_blocks(
        [_sdk_block({"type": "redacted_thinking", "data": "E"})]
    )
    assert [type(b) for b in blocks] == [IRProviderBlock]


def test_provider_block_projects_in_place_and_foreign_ones_are_skipped() -> None:
    from spellbook.backends.anthropic import _ir_blocks_to_message_params
    from spellbook.ir_types import (
        IRAssistantTextBlock,
        IRProviderBlock,
        IRThinkingBlock,
        IRUserTextBlock,
    )

    blocks: list[Any] = [
        IRUserTextBlock(text="q", origin="human"),
        IRThinkingBlock(text="t", signature="sig"),
        IRProviderBlock(
            provider="anthropic",
            kind="redacted_thinking",
            raw={"type": "redacted_thinking", "data": "E"},
        ),
        IRProviderBlock(provider="openai", kind="reasoning", raw={"type": "reasoning"}),
        IRAssistantTextBlock(text="a"),
    ]
    [user, assistant] = _ir_blocks_to_message_params(blocks)
    assert user["role"] == "user"
    assert [part["type"] for part in cast(list[Any], assistant["content"])] == [
        "thinking",
        "redacted_thinking",
        "text",
    ]
    assert cast(list[Any], assistant["content"])[1] == {
        "type": "redacted_thinking",
        "data": "E",
    }


def test_redacted_thinking_share_is_carved_out_of_thinking_tokens() -> None:
    from spellbook.backends.anthropic import _attribute_thinking_tokens
    from spellbook.ir_types import IRProviderBlock, IRThinkingBlock

    blocks: list[Any] = [
        IRThinkingBlock(text="t", signature="s" * 100),
        IRProviderBlock(
            provider="anthropic",
            kind="redacted_thinking",
            raw={"type": "redacted_thinking", "data": "d" * 100},
        ),
    ]
    stamped = _attribute_thinking_tokens(blocks, 1000)
    assert cast(IRThinkingBlock, stamped[0]).tokens == 500


def test_provider_block_round_trips_through_the_transcript_union() -> None:
    from pydantic import TypeAdapter

    from spellbook.homunculus.common import render_context_block
    from spellbook.ir_types import IRBlock, IRProviderBlock

    block = IRProviderBlock(
        provider="anthropic",
        kind="redacted_thinking",
        raw={"type": "redacted_thinking", "data": "E"},
    )
    adapter: TypeAdapter[Any] = TypeAdapter(IRBlock)
    assert adapter.validate_json(adapter.dump_json(block)) == block
    assert "redacted_thinking" in render_context_block(block)
