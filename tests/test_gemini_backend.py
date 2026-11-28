"""Tests for the Gemini (Generate Content API) backend."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import httpx
import pytest
from pydantic import BaseModel, Field

import spellbook.backends.gemini as gemini_mod
from spellbook.backends import build_backend, infer_provider_for_model
from spellbook.backends.gemini import (
    LOCAL_CALL_ID_PREFIX,
    SKIP_SIGNATURE_VALIDATOR,
    GeminiAPIError,
    GeminiBackend,
    GeminiConfigurationError,
    GeminiTokenCounter,
    gemini_tool_schema,
    ir_blocks_to_gemini_contents,
)
from spellbook.backends.model_backend import RequestSurface
from spellbook.cancel_token import CancelToken
from spellbook.config import SpellbookConfig
from spellbook.generator import _is_retryable_generation_error
from spellbook.ir_types import (
    IRAssistantTextBlock,
    IRBlock,
    IRImageBase64Source,
    IRImageBlock,
    IRProviderBlock,
    IRRefusalBlock,
    IRStreamTextDeltaEvent,
    IRStreamTextEndEvent,
    IRStreamTextStartEvent,
    IRStreamThinkingDeltaEvent,
    IRStreamThinkingEndEvent,
    IRStreamThinkingStartEvent,
    IRSystemMessageBlock,
    IRThinkingBlock,
    IRToolCallBlock,
    IRToolResultBlock,
    IRToolTextBlock,
    IRUserTextBlock,
)
from spellbook.serve import build_spellbook_config, load_entity_file

MODEL = "gemini-4-neon"
BASE = "https://generativelanguage.googleapis.com/v1beta"
STREAM_PATH = f"/v1beta/models/{MODEL}:streamGenerateContent"


@pytest.fixture(autouse=True)
def _clear_resolution_caches() -> None:
    gemini_mod._THINKING_RESOLUTION.clear()
    gemini_mod._OUTPUT_CAP_RESOLUTION.clear()


# --- fakes ---


def _sse(*payloads: dict[str, Any]) -> bytes:
    return "".join(f"data: {json.dumps(p)}\r\n\r\n" for p in payloads).encode()


def _chunk(
    *parts: dict[str, Any],
    finish: str | None = None,
    usage: dict[str, Any] | None = None,
    token: str | None = None,
) -> dict[str, Any]:
    candidate: dict[str, Any] = {"index": 0}
    if parts:
        candidate["content"] = {"role": "model", "parts": list(parts)}
    if finish:
        candidate["finishReason"] = finish
    if token:
        candidate["continuationToken"] = token
    payload: dict[str, Any] = {"candidates": [candidate]}
    if usage is not None:
        payload["usageMetadata"] = usage
    return payload


class _Server:
    """Scripted Gemini endpoint: records request bodies, replays responses."""

    def __init__(self, outcomes: list[httpx.Response]):
        self.outcomes = list(outcomes)
        self.requests: list[httpx.Request] = []

    @property
    def bodies(self) -> list[dict[str, Any]]:
        return [json.loads(r.content) for r in self.requests]

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.outcomes.pop(0)


def _ok(*payloads: dict[str, Any]) -> httpx.Response:
    return httpx.Response(
        200, content=_sse(*payloads), headers={"content-type": "text/event-stream"}
    )


def _error(code: int, message: str, **extra: Any) -> httpx.Response:
    return httpx.Response(
        code,
        json={"error": {"code": code, "message": message, **extra}},
    )


def _backend(server: _Server, **kwargs: Any) -> GeminiBackend:
    return GeminiBackend(
        api_key="test-key",
        http=httpx.AsyncClient(transport=httpx.MockTransport(server.handler)),
        **kwargs,
    )


def _surface(
    backend: GeminiBackend,
    blocks: list[IRBlock] | None = None,
    *,
    effort: str = "high",
    max_output_tokens: int = 1000,
    tools: list[dict[str, Any]] | None = None,
) -> RequestSurface:
    return backend.build_request_surface(
        model=MODEL,
        system="Be yourself.",
        blocks=blocks or [IRUserTextBlock(text="Hello", origin="human")],
        tools=tools or [],
        max_output_tokens=max_output_tokens,
        effort=effort,
    )


async def _run(backend: GeminiBackend, surface: RequestSurface) -> tuple[list, Any]:
    async with backend.stream(surface, CancelToken()) as stream:
        events = [event async for event in stream]
        generation = await stream.get_final_response()
    return events, generation


USAGE = {
    "promptTokenCount": 120,
    "candidatesTokenCount": 9,
    "thoughtsTokenCount": 40,
    "cachedContentTokenCount": 100,
    "totalTokenCount": 169,
}


# --- wiring ---


def test_provider_inference_and_factory(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "from-env")
    assert infer_provider_for_model("gemini-4-neon") == "gemini"
    backend = build_backend(
        SpellbookConfig(provider="gemini", model=MODEL, cwd=tmp_path)
    )
    assert isinstance(backend, GeminiBackend)
    assert backend.provider == "gemini"
    assert backend.api_key == "from-env"
    assert backend.base_url == BASE


def test_gemini_api_key_env_fallback(monkeypatch) -> None:
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "gem")
    assert GeminiBackend().api_key == "gem"


def test_entity_toml_selects_gemini(tmp_path: Path) -> None:
    toml = tmp_path / "entity.toml"
    toml.write_text('[entity]\nprovider = "gemini"\nmodel = "gemini-4-neon"\n')
    config = build_spellbook_config(load_entity_file(toml))
    assert config.provider == "gemini"
    assert config.model == "gemini-4-neon"

    inferred = tmp_path / "inferred.toml"
    inferred.write_text('[entity]\nmodel = "gemini-4-neon"\n')
    assert build_spellbook_config(load_entity_file(inferred)).provider == "gemini"


@pytest.mark.asyncio
async def test_missing_api_key_is_a_clear_error(monkeypatch) -> None:
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    backend = GeminiBackend(
        http=httpx.AsyncClient(
            transport=httpx.MockTransport(lambda r: httpx.Response(500))
        )
    )
    with pytest.raises(GeminiConfigurationError, match="GOOGLE_API_KEY"):
        await _run(backend, _surface(backend))


# --- IR -> contents ---


def test_conversation_projects_to_contents_with_signatures_in_place() -> None:
    blocks: list[IRBlock] = [
        IRUserTextBlock(text="Check the weather", origin="human"),
        IRThinkingBlock(text="I should call the tool."),
        IRThinkingBlock(signature="SIG_A"),
        IRToolCallBlock(call_id="srv-1", tool="weather", input={"city": "Paris"}),
        IRToolCallBlock(
            call_id=f"{LOCAL_CALL_ID_PREFIX}abc", tool="weather", input={"city": "Oslo"}
        ),
        IRToolResultBlock(
            call_id="srv-1", tool="weather", content=[IRToolTextBlock(text="sunny")]
        ),
        IRToolResultBlock(
            call_id=f"{LOCAL_CALL_ID_PREFIX}abc",
            tool="weather",
            content=[IRToolTextBlock(text="boom")],
            is_error=True,
        ),
        IRAssistantTextBlock(text="Paris is sunny."),
        IRThinkingBlock(signature="SIG_END"),
        IRSystemMessageBlock(text="[footer]"),
    ]
    contents = ir_blocks_to_gemini_contents(blocks, model=MODEL)
    assert contents == [
        {"role": "user", "parts": [{"text": "Check the weather"}]},
        {
            "role": "model",
            "parts": [
                {"text": "I should call the tool.", "thought": True},
                {
                    "functionCall": {
                        "name": "weather",
                        "args": {"city": "Paris"},
                        "id": "srv-1",
                    },
                    "thoughtSignature": "SIG_A",
                },
                {"functionCall": {"name": "weather", "args": {"city": "Oslo"}}},
            ],
        },
        {
            "role": "user",
            "parts": [
                {
                    "functionResponse": {
                        "name": "weather",
                        "response": {"output": "sunny"},
                        "id": "srv-1",
                    }
                },
                {
                    "functionResponse": {
                        "name": "weather",
                        "response": {"error": "boom"},
                    }
                },
            ],
        },
        {
            "role": "model",
            "parts": [
                {"text": "Paris is sunny."},
                {"text": "", "thoughtSignature": "SIG_END"},
            ],
        },
        {"role": "user", "parts": [{"text": "[footer]"}]},
    ]


def test_signed_thought_part_round_trips_its_own_signature() -> None:
    contents = ir_blocks_to_gemini_contents(
        [
            IRUserTextBlock(text="hi", origin="human"),
            IRThinkingBlock(text="musing", signature="SIG_T"),
            IRThinkingBlock(signature="SIG_X"),
            IRAssistantTextBlock(text="hello"),
        ]
    )
    assert contents[1]["parts"] == [
        {"text": "musing", "thought": True, "thoughtSignature": "SIG_T"},
        {"text": "hello", "thoughtSignature": "SIG_X"},
    ]


def test_unsigned_current_turn_calls_get_the_skip_sentinel_only() -> None:
    call = IRToolCallBlock(call_id="c1", tool="t", input={})
    result = IRToolResultBlock(
        call_id="c1", tool="t", content=[IRToolTextBlock(text="ok")]
    )
    call2 = IRToolCallBlock(call_id="c2", tool="t", input={})
    call3 = IRToolCallBlock(call_id="c3", tool="t", input={})
    contents = ir_blocks_to_gemini_contents(
        [
            IRUserTextBlock(text="old turn", origin="human"),
            call,
            result,
            IRAssistantTextBlock(text="done"),
            IRUserTextBlock(text="new turn", origin="human"),
            call2,
            call3,
            result.model_copy(update={"call_id": "c2"}),
            result.model_copy(update={"call_id": "c3"}),
        ]
    )
    old_call = contents[1]["parts"][0]
    assert "thoughtSignature" not in old_call  # previous turns aren't validated
    assert contents[4] == {"role": "user", "parts": [{"text": "new turn"}]}
    current = contents[5]["parts"]
    assert current[0]["thoughtSignature"] == SKIP_SIGNATURE_VALIDATOR
    assert "thoughtSignature" not in current[1]  # never copied across parallel calls


def test_tool_result_images_ride_in_function_response_parts() -> None:
    image = IRImageBlock(
        origin="tool",
        source=IRImageBase64Source(media_type="image/png", data="AAAA"),
    )
    result = IRToolResultBlock(call_id="c1", tool="look", content=[image])
    blocks: list[IRBlock] = [
        IRUserTextBlock(text="look", origin="human"),
        IRToolCallBlock(call_id="c1", tool="look", input={}),
        result,
    ]
    modern = ir_blocks_to_gemini_contents(blocks, model=MODEL)
    response = modern[2]["parts"][0]["functionResponse"]
    assert response["response"] == {"output": "[1 image(s) attached]"}
    assert response["parts"] == [
        {"inlineData": {"mimeType": "image/png", "data": "AAAA"}}
    ]

    legacy = ir_blocks_to_gemini_contents(blocks, model="gemini-2.5-pro")
    parts = legacy[2]["parts"]
    assert "parts" not in parts[0]["functionResponse"]
    assert parts[2] == {"inlineData": {"mimeType": "image/png", "data": "AAAA"}}


def test_gemini_provider_blocks_round_trip_and_foreign_ones_are_skipped() -> None:
    contents = ir_blocks_to_gemini_contents(
        [
            IRUserTextBlock(text="run code", origin="human"),
            IRProviderBlock(
                provider="gemini",
                kind="executableCode",
                raw={"executableCode": {"language": "PYTHON", "code": "1+1"}},
            ),
            IRProviderBlock(
                provider="anthropic", kind="redacted_thinking", raw={"data": "x"}
            ),
        ]
    )
    assert contents[1]["parts"] == [
        {"executableCode": {"language": "PYTHON", "code": "1+1"}}
    ]


def test_request_body_shape() -> None:
    backend = GeminiBackend(api_key="k")
    surface = _surface(backend, tools=[{"name": "t", "description": "d"}])
    body = gemini_mod.gemini_request_body(
        surface, thinking_config={"thinkingLevel": "high", "includeThoughts": True}
    )
    assert body == {
        "contents": [{"role": "user", "parts": [{"text": "Hello"}]}],
        "generationConfig": {
            "maxOutputTokens": 1000,
            "thinkingConfig": {"thinkingLevel": "high", "includeThoughts": True},
        },
        "systemInstruction": {"parts": [{"text": "Be yourself."}]},
        "tools": [{"functionDeclarations": [{"name": "t", "description": "d"}]}],
    }


class _Inner(BaseModel):
    flag: bool


class _Input(BaseModel):
    """Do a thing."""

    path: str = Field(description="Where")
    limit: int | None = None
    inner: _Inner | None = None


def test_tool_schema_is_a_function_declaration_with_json_schema() -> None:
    schema = gemini_tool_schema("DoThing", _Input)
    assert schema["name"] == "DoThing"
    assert schema["description"] == "Do a thing."
    params = schema["parametersJsonSchema"]
    assert params["type"] == "object"
    assert params["required"] == ["path"]
    assert params["properties"]["path"] == {"type": "string", "description": "Where"}
    assert params["properties"]["limit"] == {"type": "integer"}
    assert params["properties"]["inner"] == {"$ref": "#/$defs/_Inner"}
    assert params["$defs"]["_Inner"]["properties"]["flag"] == {"type": "boolean"}
    json.dumps(schema)


# --- streaming ---


@pytest.mark.asyncio
async def test_stream_thoughts_text_and_trailing_signature() -> None:
    server = _Server(
        [
            _ok(
                _chunk({"text": "Thinking about ", "thought": True}),
                _chunk({"text": "a greeting.", "thought": True}),
                _chunk({"text": "Hello"}),
                _chunk({"text": " there!"}),
                _chunk(
                    {"text": "", "thoughtSignature": "SIG_END"},
                    finish="STOP",
                    usage=USAGE,
                ),
            )
        ]
    )
    backend = _backend(server)
    events, generation = await _run(backend, _surface(backend))

    assert [type(e) for e in events] == [
        IRStreamThinkingStartEvent,
        IRStreamThinkingDeltaEvent,
        IRStreamThinkingDeltaEvent,
        IRStreamThinkingEndEvent,
        IRStreamTextStartEvent,
        IRStreamTextDeltaEvent,
        IRStreamTextDeltaEvent,
        IRStreamTextEndEvent,
    ]
    assert [
        (type(b).__name__, getattr(b, "text", None)) for b in generation.blocks
    ] == [
        ("IRThinkingBlock", "Thinking about a greeting."),
        ("IRAssistantTextBlock", "Hello there!"),
        ("IRThinkingBlock", ""),
    ]
    assert generation.blocks[2].signature == "SIG_END"
    assert generation.stop_reason == "end_turn"
    assert generation.usage is not None
    assert generation.usage.input_tokens == 20
    assert generation.usage.cache_read_tokens == 100
    assert generation.usage.output_tokens == 49

    request = server.requests[0]
    assert request.url.path == STREAM_PATH
    assert request.url.params["alt"] == "sse"
    assert request.headers["x-goog-api-key"] == "test-key"
    assert server.bodies[0]["generationConfig"]["thinkingConfig"] == {
        "thinkingLevel": "high",
        "includeThoughts": True,
    }


@pytest.mark.asyncio
async def test_parallel_function_calls_parse_and_replay_exactly() -> None:
    fc1 = {
        "functionCall": {"name": "weather", "args": {"city": "Paris"}, "id": "id-1"},
        "thoughtSignature": "SIG_A",
    }
    fc2 = {
        "functionCall": {"name": "weather", "args": {"city": "London"}, "id": "id-2"}
    }
    server = _Server(
        [
            _ok(
                _chunk({"text": "Two cities.", "thought": True}),
                _chunk(fc1, fc2, finish="STOP"),
            )
        ]
    )
    backend = _backend(server)
    _, generation = await _run(backend, _surface(backend))

    assert generation.stop_reason == "tool_use"
    calls = generation.tool_calls
    assert [(c.call_id, c.input["city"]) for c in calls] == [
        ("id-1", "Paris"),
        ("id-2", "London"),
    ]

    replay = ir_blocks_to_gemini_contents(
        [IRUserTextBlock(text="Hello", origin="human"), *generation.blocks], model=MODEL
    )
    assert replay[1]["parts"] == [
        {"text": "Two cities.", "thought": True},
        fc1,
        fc2,
    ]


@pytest.mark.asyncio
async def test_function_call_without_id_gets_a_local_id_never_sent_back() -> None:
    server = _Server(
        [
            _ok(
                _chunk(
                    {"functionCall": {"name": "ping"}, "thoughtSignature": "S"},
                    finish="STOP",
                )
            )
        ]
    )
    backend = _backend(server)
    _, generation = await _run(backend, _surface(backend))
    call = generation.tool_calls[0]
    assert call.call_id.startswith(LOCAL_CALL_ID_PREFIX)
    assert call.input == {}
    replay = ir_blocks_to_gemini_contents(
        [
            IRUserTextBlock(text="Hello", origin="human"),
            *generation.blocks,
            IRToolResultBlock(
                call_id=call.call_id,
                tool="ping",
                content=[IRToolTextBlock(text="pong")],
            ),
        ]
    )
    assert replay[1]["parts"] == [
        {"functionCall": {"name": "ping", "args": {}}, "thoughtSignature": "S"}
    ]
    assert replay[2]["parts"] == [
        {"functionResponse": {"name": "ping", "response": {"output": "pong"}}}
    ]


@pytest.mark.asyncio
async def test_signed_text_part_puts_signature_before_the_text() -> None:
    server = _Server(
        [_ok(_chunk({"text": "Answer.", "thoughtSignature": "SIG"}, finish="STOP"))]
    )
    backend = _backend(server)
    _, generation = await _run(backend, _surface(backend))
    assert isinstance(generation.blocks[0], IRThinkingBlock)
    assert generation.blocks[0].signature == "SIG"
    assert generation.blocks[1] == IRAssistantTextBlock(
        text="Answer.", time=generation.blocks[1].time
    )
    replay = ir_blocks_to_gemini_contents(generation.blocks)
    assert replay == [
        {"role": "model", "parts": [{"text": "Answer.", "thoughtSignature": "SIG"}]}
    ]


@pytest.mark.asyncio
async def test_long_decode_continues_across_hops() -> None:
    hop1_usage = {
        "promptTokenCount": 1000,
        "candidatesTokenCount": 10,
        "thoughtsTokenCount": 65526,
    }
    hop2_usage = {
        "promptTokenCount": 66536,
        "candidatesTokenCount": 500,
        "thoughtsTokenCount": 0,
    }
    server = _Server(
        [
            _ok(
                _chunk({"text": "deep thought", "thought": True}),
                _chunk(
                    {"text": "Part one, "},
                    finish="CONTINUATION",
                    token="TOK1",
                    usage=hop1_usage,
                ),
            ),
            _ok(_chunk({"text": "part two."}, finish="STOP", usage=hop2_usage)),
        ]
    )
    backend = _backend(server)
    events, generation = await _run(
        backend, _surface(backend, max_output_tokens=128_000)
    )

    assert [b.text for b in generation.blocks] == [
        "deep thought",
        "Part one, part two.",
    ]
    assert sum(isinstance(e, IRStreamTextStartEvent) for e in events) == 1
    assert generation.stop_reason == "end_turn"
    first, second = server.bodies
    assert "continuationToken" not in first
    assert second == {**first, "continuationToken": "TOK1"}
    assert first["generationConfig"]["maxOutputTokens"] == 128_000
    assert generation.usage is not None
    assert generation.usage.total_input_tokens == 1000  # the context, counted once
    assert generation.usage.output_tokens == 65536 + 500


@pytest.mark.asyncio
async def test_max_tokens_and_malformed_call_stop_reasons() -> None:
    server = _Server(
        [
            _ok(_chunk({"text": "cut"}, finish="MAX_TOKENS")),
            _ok(_chunk(finish="MALFORMED_FUNCTION_CALL")),
        ]
    )
    backend = _backend(server)
    _, cut = await _run(backend, _surface(backend))
    _, malformed = await _run(backend, _surface(backend))
    assert cut.stop_reason == "max_tokens"
    assert malformed.stop_reason == "error"


@pytest.mark.asyncio
async def test_safety_finish_becomes_a_refusal_block() -> None:
    server = _Server(
        [
            _ok(
                _chunk({"text": "Hmm.", "thought": True}),
                _chunk({"text": "I can"}),
                _chunk(finish="SAFETY"),
            ),
            _ok({"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}}),
        ]
    )
    backend = _backend(server)
    _, generation = await _run(backend, _surface(backend))
    assert generation.stop_reason == "refusal"
    [refusal] = generation.blocks
    assert isinstance(refusal, IRRefusalBlock)
    assert [(s.kind, s.text) for s in refusal.segments] == [
        ("thinking_summary", "Hmm."),
        ("text", "I can"),
    ]
    assert refusal.details is not None
    assert refusal.details.provider == "gemini"
    assert refusal.details.category == "SAFETY"

    _, blocked = await _run(backend, _surface(backend))
    assert blocked.stop_reason == "refusal"
    assert blocked.blocks[0].details.detail_type == "prompt_blocked"


@pytest.mark.asyncio
async def test_partial_snapshot_keeps_text_and_drops_tool_calls() -> None:
    server = _Server(
        [
            _ok(
                _chunk({"text": "Let me look."}),
                _chunk(
                    {"functionCall": {"name": "t", "args": {}}, "thoughtSignature": "S"}
                ),
                _chunk({"text": "More"}),
            )
        ]
    )
    backend = _backend(server)
    async with backend.stream(_surface(backend), CancelToken()) as stream:
        seen = []
        async for event in stream:
            seen.append(event)
            if isinstance(event, IRStreamTextDeltaEvent) and event.text == "More":
                break
        snapshot = stream.get_current_response(stop_reason="cancelled")
    assert [type(b).__name__ for b in snapshot.blocks] == [
        "IRAssistantTextBlock",
        "IRAssistantTextBlock",
    ]
    assert snapshot.stop_reason == "cancelled"


@pytest.mark.asyncio
async def test_mid_stream_error_object_raises() -> None:
    server = _Server(
        [
            _ok(
                _chunk({"text": "a"}),
                {
                    "error": {
                        "code": 503,
                        "message": "overloaded",
                        "status": "UNAVAILABLE",
                    }
                },
            )
        ]
    )
    backend = _backend(server)
    with pytest.raises(GeminiAPIError) as info:
        await _run(backend, _surface(backend))
    assert info.value.status_code == 503
    assert _is_retryable_generation_error(info.value)


# --- request fallbacks and errors ---


@pytest.mark.asyncio
async def test_rejected_thinking_level_falls_back_and_is_remembered() -> None:
    server = _Server(
        [
            _error(400, "Thinking level XHIGH is not supported for this model."),
            _ok(_chunk({"text": "hi"}, finish="STOP")),
            _ok(_chunk({"text": "hi"}, finish="STOP")),
        ]
    )
    backend = _backend(server)
    await _run(backend, _surface(backend, effort="max"))
    await _run(backend, _surface(backend, effort="max"))
    levels = [
        b["generationConfig"]["thinkingConfig"].get("thinkingLevel")
        for b in server.bodies
    ]
    assert levels == ["xhigh", "high", "high"]


@pytest.mark.asyncio
async def test_thinking_config_dropped_when_model_has_no_thinking() -> None:
    server = _Server(
        [
            _error(400, "Thinking level is not supported for this model."),
            _error(400, "include_thoughts is only supported when thinking is enabled."),
            _ok(_chunk({"text": "hi"}, finish="STOP")),
        ]
    )
    backend = _backend(server)
    _, generation = await _run(backend, _surface(backend, effort="medium"))
    assert generation.stop_reason == "end_turn"
    assert "thinkingConfig" not in server.bodies[-1]["generationConfig"]


@pytest.mark.asyncio
async def test_rejected_output_cap_is_clamped_to_one_hop() -> None:
    server = _Server(
        [
            _error(
                400, "The requested max_output_tokens 128000 exceeds the limit 65536."
            ),
            _ok(_chunk({"text": "hi"}, finish="STOP")),
        ]
    )
    backend = _backend(server)
    await _run(backend, _surface(backend, max_output_tokens=128_000))
    caps = [b["generationConfig"]["maxOutputTokens"] for b in server.bodies]
    assert caps == [128_000, 65_536]


@pytest.mark.asyncio
async def test_rate_limit_waits_retry_delay_then_retries() -> None:
    slept: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)

    server = _Server(
        [
            _error(
                429,
                "Resource exhausted",
                status="RESOURCE_EXHAUSTED",
                details=[
                    {
                        "@type": "type.googleapis.com/google.rpc.RetryInfo",
                        "retryDelay": "7s",
                    }
                ],
            ),
            _ok(_chunk({"text": "hi"}, finish="STOP")),
        ]
    )
    backend = _backend(server, sleep=fake_sleep)
    _, generation = await _run(backend, _surface(backend))
    assert slept == [7.0]
    assert generation.blocks[0].text == "hi"


@pytest.mark.asyncio
async def test_signature_errors_are_not_swallowed_and_not_retryable() -> None:
    server = _Server(
        [
            _error(
                400,
                "Function call `t` in the 2. content block is missing a `thought_signature`.",
            )
        ]
    )
    backend = _backend(server)
    with pytest.raises(GeminiAPIError) as info:
        await _run(backend, _surface(backend))
    assert info.value.status_code == 400
    assert len(server.requests) == 1
    assert not _is_retryable_generation_error(info.value)


@pytest.mark.asyncio
async def test_server_errors_are_retryable_for_the_generator() -> None:
    server = _Server([_error(500, "internal"), _error(503, "unavailable")])
    backend = _backend(server)
    for _ in range(2):
        with pytest.raises(GeminiAPIError) as info:
            await _run(backend, _surface(backend))
        assert _is_retryable_generation_error(info.value)


# --- token counting ---


def _counter(handler: Callable[[httpx.Request], httpx.Response]) -> GeminiTokenCounter:
    backend = GeminiBackend(
        api_key="k", http=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )

    class _Builder:
        def project_blocks(self, blocks: list[IRBlock]) -> list[IRBlock]:
            return blocks

        def build(self, *, blocks: list[IRBlock]) -> RequestSurface:
            return _surface(backend, blocks, tools=[{"name": "t", "description": "d"}])

    return GeminiTokenCounter(backend=backend, model=MODEL, surface_builder=_Builder())  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_token_counter_sends_full_generate_content_request() -> None:
    seen: list[tuple[str, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append((request.url.path, body))
        return httpx.Response(200, json={"totalTokens": 42})

    counter = _counter(handler)
    assert await counter.count_frame() == 42
    path, body = seen[0]
    assert path == f"/v1beta/models/{MODEL}:countTokens"
    request = body["generateContentRequest"]
    assert request["model"] == f"models/{MODEL}"
    assert request["systemInstruction"] == {"parts": [{"text": "Be yourself."}]}
    assert request["tools"] == [
        {"functionDeclarations": [{"name": "t", "description": "d"}]}
    ]
    assert request["contents"] == [{"role": "user", "parts": [{"text": "."}]}]

    assert (
        await counter.count_block_content(
            IRToolCallBlock(call_id="c", tool="t", input={"a": 1})
        )
        == 42
    )
    _, body = seen[1]
    assert [c["role"] for c in body["generateContentRequest"]["contents"]] == [
        "user",
        "model",
        "user",
    ]


@pytest.mark.asyncio
async def test_token_counter_returns_none_on_failure() -> None:
    counter = _counter(lambda request: _error(400, "bad"))
    assert (
        await counter.count_blocks([IRUserTextBlock(text="x", origin="human")]) is None
    )
