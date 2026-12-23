"""Anthropic model backend for Spellbook.

Implements the ``ModelBackend`` protocol for Anthropic's Messages API.
Handles streaming, content block normalization, usage extraction,
and request token counting.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field, replace
import hashlib
import json
import logging
import re
from collections.abc import Mapping
from typing import Any, Literal, Sequence, cast

from anthropic import NOT_GIVEN, AsyncAnthropic, AsyncStream
from anthropic._base_client import make_request_options
from anthropic._types import NotGiven
from anthropic.lib.streaming import AsyncMessageStreamManager
from anthropic.types import (
    Base64ImageSourceParam,
    ImageBlockParam,
    Message,
    MessageParam,
    MessageTokensCount,
    ParsedContentBlock,
    ParsedMessage,
    ParsedTextBlock,
    RawMessageStreamEvent,
    TextBlockParam,
    ThinkingBlock,
    ThinkingBlockParam,
    ToolResultBlockParam,
    ToolUseBlock,
    ToolUseBlockParam,
    URLImageSourceParam,
    Usage,
)
from pydantic import BaseModel

from spellbook.config import SpellbookConfig
from spellbook.surface_builder import RequestSurfaceBuilder

from ..cancel_token import CancelToken
from .model_backend import ProviderRecovery
from ..server_clearing import CONTEXT_MANAGEMENT_BETA, ServerToolClearing
from ..ir_types import (
    IRAssistantTextBlock,
    IRContextEdit,
    IRBlock,
    IRGeneration,
    IRImageBase64Source,
    IRImageBlobSource,
    IRImageBlock,
    IRImageURLSource,
    IRInputTransformation,
    IRRefusalBlock,
    IRRefusalDetails,
    IRRefusalSegment,
    IRStreamEvent,
    IRStreamTextDeltaEvent,
    IRStreamTextEndEvent,
    IRStreamTextStartEvent,
    IRStreamThinkingDeltaEvent,
    IRStreamThinkingEndEvent,
    IRStreamThinkingStartEvent,
    IRProviderBlock,
    IRSystemMessageBlock,
    IRThinkingBlock,
    IRToolCallBlock,
    IRToolResultBlock,
    IRToolTextBlock,
    IRUsage,
    IRUserTextBlock,
    StopReason,
)
from ..tools.common import TOOL_DESCS_DIR
from ..tools.registry import ToolRegistry
from .model_backend import GenerationStream, ModelBackend, RequestSurface, TokenCounter

logger = logging.getLogger(__name__)

# Adds ``input_transformations`` to every response: which thinking blocks the
# API dropped or let through despite a failed prefix check. Sent without
# ``thinking.block_binding`` this changes nothing about what the model reads —
# it is pure observability (see docs/signed-thinking-v2-investigation.md).
THINKING_BINDING_BETA = "thinking-binding-controls-2026-08-01"

PROVIDER = "anthropic"

# Sticky recovery: once the API has rejected a thinking block because the
# conversation before it changed, every later request carries the same block
# (it is in the transcript), so the fix must persist with the session.
DROP_MISMATCHED_THINKING = "thinking_prefix_mismatch_drop_block"
_PREFIX_MISMATCH_MARKER = "bound to a different conversation"
# A transient, content-free 400 seen on the request where server-side clearing
# injects its warning (P3: 4 of 9 at that point, 0 of ~30 elsewhere; the same
# request passes on retry). Matched exactly so real validation errors still fail.
_OPAQUE_INVALID_REQUEST = "Invalid request data"
_OPAQUE_RETRY_DELAY_SECONDS = 1.0

# Models that take role:"system" messages mid-conversation and honour them
# after tool results. Sonnet 5 has no support; Sonnet/Haiku 5.5 may treat a
# system message after a tool result as injection, so they keep user text.
_MID_CONVERSATION_SYSTEM = re.compile(r"^claude-(fable-5|mythos-5|opus-4-8|opus-5)")


def supports_mid_conversation_system(model: str) -> bool:
    return _MID_CONVERSATION_SYSTEM.match(model) is not None


REDACTED_THINKING = "redacted_thinking"


@dataclass
class _RefusalDebugSegment:
    kind: Literal["text", "thinking", "tool_json"]
    parts: list[str] = field(default_factory=list)

    def append(self, text: str) -> None:
        self.parts.append(text)


class AnthropicGenerationStream(GenerationStream):
    """Wraps Anthropic's streaming response into normalized StreamEvents."""

    def __init__(self, stream_ctx: AsyncMessageStreamManager[NotGiven], model: str):
        self._stream_ctx = stream_ctx
        self._model = model
        self._stream = None
        self._response: ParsedMessage[NotGiven] | None = None
        self._exhausted = False
        self._in_thinking = False
        self._in_text = False
        self._active_refusal_debug: _RefusalDebugSegment | None = None
        self._refusal_debug_segments: list[_RefusalDebugSegment] = []
        self._input_transformations: list[IRInputTransformation] = []
        self._context_edits: list[IRContextEdit] = []

    async def __aenter__(self) -> "AnthropicGenerationStream":
        logger.info("anthropic.stream_context_enter model=%s", self._model)
        self._stream = await self._stream_ctx.__aenter__()
        logger.info("anthropic.stream_context_entered model=%s", self._model)
        return self

    async def __aexit__(self, *exc: Any) -> None:
        logger.info(
            "anthropic.stream_context_exit model=%s exc_type=%s",
            self._model,
            type(exc[0]).__name__ if exc and exc[0] is not None else None,
        )
        return await self._stream_ctx.__aexit__(*exc)

    def __aiter__(self) -> "AnthropicGenerationStream":
        return self

    async def __anext__(self) -> IRStreamEvent:
        if self._exhausted or self._stream is None:
            raise StopAsyncIteration

        async for event in self._stream:
            normalized = self._normalize_event(event)
            if normalized is not None:
                return normalized

        # Stream exhausted — grab the final message
        self._response = await self._stream.get_final_message()
        self._exhausted = True
        raise StopAsyncIteration

    async def get_final_response(self) -> IRGeneration:
        """Return the complete response after iteration."""
        if not self._exhausted:
            async for _ in self:
                pass

        if self._response is None:
            raise ValueError("somehow _response is None?")

        if self._response.stop_reason == "refusal":
            return IRGeneration(
                model=self._model,
                blocks=[self._build_refusal_block(self._response)],
                stop_reason="refusal",
                usage=_normalize_usage(self._response.usage),
                input_transformations=list(self._input_transformations),
                context_edits=list(self._context_edits),
            )

        blocks, has_tool_use = _normalize_content_blocks(
            self._response.content,
            thinking_tokens=_usage_thinking_tokens(self._response.usage),
        )
        usage = _normalize_usage(self._response.usage)
        stop_reason = self._response.stop_reason
        if stop_reason is None:
            if has_tool_use:
                stop_reason = "tool_use"
            else:
                stop_reason = "unspecified"
        return IRGeneration(
            model=self._model,
            blocks=blocks,
            stop_reason=stop_reason,
            usage=usage,
            input_transformations=list(self._input_transformations),
            context_edits=list(self._context_edits),
        )

    def get_current_response(self, *, stop_reason: StopReason) -> IRGeneration:
        if self._stream is None:
            return IRGeneration(
                model=self._model,
                blocks=[],
                stop_reason=stop_reason,
                usage=None,
            )

        try:
            snapshot = self._stream.current_message_snapshot
        except AssertionError:
            return IRGeneration(
                model=self._model,
                blocks=[],
                stop_reason=stop_reason,
                usage=None,
            )

        blocks, _ = _normalize_partial_content_blocks(snapshot.content)
        return IRGeneration(
            model=self._model,
            blocks=blocks,
            stop_reason=stop_reason,
            usage=_normalize_usage(snapshot.usage),
            input_transformations=list(self._input_transformations),
            context_edits=list(self._context_edits),
        )

    def _normalize_event(self, event: Any) -> IRStreamEvent | None:  # noqa: ANN401
        if event.type == "message_start":
            self._observe_input_transformations(getattr(event, "message", None))
            return None
        if event.type == "message_delta":
            # After a mid-stream server-side fallback the final delta carries
            # the serving model's transformations; they supersede the start's.
            if getattr(event, "input_transformations", None) is not None:
                self._input_transformations = []
                self._observe_input_transformations(event)
            edits = _parse_context_edits(getattr(event, "context_management", None))
            if edits:
                self._context_edits = edits
            return None
        if event.type == "content_block_start":
            if event.content_block.type == "thinking":
                self._in_thinking = True
                self._start_refusal_debug_segment("thinking")
                return IRStreamThinkingStartEvent()
            elif event.content_block.type == "text":
                self._in_text = True
                self._start_refusal_debug_segment("text")
                return IRStreamTextStartEvent()
            elif event.content_block.type == "tool_use":
                self._start_refusal_debug_segment("tool_json")
        elif event.type == "content_block_delta":
            if event.delta.type == "thinking_delta":
                self._append_refusal_debug("thinking", event.delta.thinking)
                return IRStreamThinkingDeltaEvent(text=event.delta.thinking)
            elif event.delta.type == "text_delta":
                self._append_refusal_debug("text", event.delta.text)
                return IRStreamTextDeltaEvent(text=event.delta.text)
            elif event.delta.type == "input_json_delta":
                self._append_refusal_debug("tool_json", event.delta.partial_json)
        elif event.type == "content_block_stop":
            if self._in_thinking:
                self._in_thinking = False
                self._active_refusal_debug = None
                return IRStreamThinkingEndEvent()
            elif self._in_text:
                self._in_text = False
                self._active_refusal_debug = None
                return IRStreamTextEndEvent()
            else:
                self._active_refusal_debug = None
        return None

    def _observe_input_transformations(self, carrier: object) -> None:
        raw = getattr(carrier, "input_transformations", None) if carrier else None
        parsed = _parse_input_transformations(raw)
        if not parsed:
            return
        self._input_transformations.extend(parsed)
        # One line per response: after a legacy prefix edit every later thinking
        # block mismatches on every request, so per-block lines would flood.
        mismatches = [item for item in parsed if item.is_prefix_mismatch]
        if mismatches:
            logger.warning(
                "anthropic.input_transformation model=%s prefix_binding_mismatch "
                "count=%s first_path=%s types=%s",
                self._model,
                len(mismatches),
                mismatches[0].path,
                sorted({item.type for item in mismatches}),
            )
        others = [item for item in parsed if not item.is_prefix_mismatch]
        if others:
            logger.info(
                "anthropic.input_transformation model=%s count=%s reasons=%s",
                self._model,
                len(others),
                sorted({str(item.reason) for item in others}),
            )

    def _start_refusal_debug_segment(
        self, kind: Literal["text", "thinking", "tool_json"]
    ) -> _RefusalDebugSegment:
        segment = _RefusalDebugSegment(kind=kind)
        self._refusal_debug_segments.append(segment)
        self._active_refusal_debug = segment
        return segment

    def _append_refusal_debug(
        self, kind: Literal["text", "thinking", "tool_json"], text: str
    ) -> None:
        segment = self._active_refusal_debug
        if segment is None or segment.kind != kind:
            segment = self._start_refusal_debug_segment(kind)
        segment.append(text)

    def _build_refusal_block(self, response: ParsedMessage[NotGiven]) -> IRRefusalBlock:
        segments: list[IRRefusalSegment] = []
        for segment in self._refusal_debug_segments:
            text = "".join(segment.parts)
            if not text:
                continue
            if segment.kind == "text":
                segments.append(IRRefusalSegment(kind="text", text=text))
            elif segment.kind == "thinking":
                segments.append(IRRefusalSegment(kind="thinking_summary", text=text))
            else:
                segments.append(
                    IRRefusalSegment(kind="partial_tool_call_json", text=text)
                )

        stop_details = getattr(response, "stop_details", None)
        details = IRRefusalDetails(
            provider="anthropic",
            detail_type=_details_string(stop_details, "type"),
            category=_details_string(stop_details, "category"),
            explanation=_details_string(stop_details, "explanation"),
        )
        return IRRefusalBlock(segments=segments, details=details)


_COUNT_LEDGER_MAX_ENTRIES = 4096


class AnthropicTokenCounter(TokenCounter):
    """TokenCounter implementation for Anthropic models.

    Counts are exact provider numbers, remembered locally. The ledger is keyed
    on a digest of the whole request body, so a hit is the provider's own answer
    to the same question: no estimate, no tolerance. Sleep pricing re-asks about
    every collapsed block each round above the soft threshold, and almost none
    of them have changed since the last round.

    Failures are never remembered; the next caller asks again.
    """

    def __init__(
        self,
        *,
        client: AsyncAnthropic,
        model: str,
        surface_builder: RequestSurfaceBuilder,
    ):
        self._client = client
        self._model = model
        self._builder = surface_builder
        self._ledger: OrderedDict[bytes, int] = OrderedDict()

    async def _count(self, body: dict[str, Any]) -> int:
        """Exact provider count for ``body``, asked at most once while remembered."""
        key = hashlib.sha256(json.dumps(body).encode()).digest()
        known = self._ledger.get(key)
        if known is not None:
            self._ledger.move_to_end(key)
            return known
        # Bypasses the SDK's typed request transform, which recursively walks the
        # whole body on the event loop. Ours is already plain JSON; see
        # ``AnthropicBackend._stream_without_transform``.
        count = await self._client.messages._post(
            "/v1/messages/count_tokens",
            body=body,
            options=make_request_options(),
            cast_to=MessageTokensCount,
        )
        self._ledger[key] = count.input_tokens
        if len(self._ledger) > _COUNT_LEDGER_MAX_ENTRIES:
            self._ledger.popitem(last=False)
        return count.input_tokens

    async def count_block_content(self, block: IRBlock) -> int | None:
        """Best-effort token count for one block's content.

        The block is sometimes wrapped in a minimal valid message structure (e.g.
        `.`-padded surrounding messages for blocks that can't stand alone) so the
        count_tokens API accepts it. The returned count therefore includes small
        envelope overhead (~5-10 tokens) that wouldn't exist in a combined request.

        For precise sums, prefer count_blocks on the full sequence. For individual
        block analysis (auto-TTL decisions, retroactive preview), the slight
        overestimate is negligible.
        """
        blocks: list[IRBlock] = []
        match block:
            case IRToolCallBlock():
                blocks.append(IRUserTextBlock(text=".", origin="human"))
                blocks.append(block)
                blocks.append(
                    IRToolResultBlock(
                        call_id=block.call_id,
                        tool=block.tool,
                        content=[IRToolTextBlock(text=".")],
                    )
                )
            case IRToolResultBlock():
                for cb in block.content:
                    match cb:
                        case IRToolTextBlock():
                            blocks.append(IRUserTextBlock(text=cb.text, origin="human"))
                        case IRImageBlock():
                            blocks.append(cb)
            case IRAssistantTextBlock():
                blocks.append(IRUserTextBlock(text=block.text, origin="human"))
            case IRThinkingBlock() if block.tokens is not None:
                return block.tokens
            case IRThinkingBlock() | IRProviderBlock():
                blocks.append(IRUserTextBlock(text=".", origin="human"))
                blocks.append(block)
                blocks.append(IRAssistantTextBlock(text=".", origin="model"))
            case _:
                blocks.append(block)
        return await self.count_blocks(blocks)

    async def count_blocks(self, blocks: list[IRBlock]) -> int | None:
        sendable, known_thinking = _split_known_thinking(
            self._builder.project_blocks(blocks)
        )
        if not sendable:
            return known_thinking
        msgs = _ir_blocks_to_message_params(sendable)
        if not msgs:
            # Nothing left to count once thinking is set aside — e.g. a run of
            # interrupted, unsigned thinking that never reaches the provider.
            return known_thinking
        try:
            count = await self._count({"messages": msgs, "model": self._model})
            return count + known_thinking
        except Exception as e:
            print(f"WARNING: Error when token counting blocks: {e}")
            return None

    async def count_frame(self) -> int | None:
        surface = self._builder.build(
            blocks=[IRUserTextBlock(text=".", origin="human")]
        )
        count = await self.count_surface(surface)
        if count is None:
            print("WARNING: Error when token counting frame, printed above")
        return count

    async def count_surface(self, surface: RequestSurface) -> int | None:
        try:
            return await self._count(
                {
                    "system": surface.system,
                    "tools": surface.tools,
                    "messages": surface.messages,
                    "model": self._model,
                    "thinking": surface.thinking,
                    "output_config": surface.output_config,
                }
            )
        except Exception as e:
            print(f"WARNING: Error when token counting surface: {e}")
            return None


class AnthropicBackend(ModelBackend):
    """ModelBackend implementation for Anthropic's Messages API."""

    def __init__(
        self,
        *,
        client: AsyncAnthropic | None = None,
        drop_mismatched_thinking: bool = False,
        server_tool_clearing: ServerToolClearing | None = None,
    ):
        self.client = client or AsyncAnthropic()
        self._server_tool_clearing = server_tool_clearing
        self._sticky_recoveries: set[str] = set()
        # Epoch sessions strip pre-epoch thinking deterministically; drop_block
        # is the safety net for an edit nobody planned (logged as a mismatch).
        if drop_mismatched_thinking:
            self._sticky_recoveries.add(DROP_MISMATCHED_THINKING)

    @property
    def provider(self) -> str:
        return "anthropic"

    def build_request_surface(
        self,
        *,
        model: str,
        system: str | list[dict[str, Any]],
        blocks: Sequence[IRBlock],
        tools: list[dict[str, Any]],
        max_output_tokens: int,
        effort: str,
        cache_breakpoint_before: int | None = None,
    ) -> RequestSurface:
        if model == "claude-opus-4-7" and effort == "high":
            effort = "xhigh"
        betas: tuple[str, ...] = (THINKING_BINDING_BETA,)
        context_management: dict[str, Any] | None = None
        clearing_frontier: int | None = None
        clearing = self._server_tool_clearing
        if clearing is not None:
            betas = (*betas, CONTEXT_MANAGEMENT_BETA)
            tool_uses = len(clearing.counted_calls(blocks))
            context_management = {"edits": [clearing.edit(tool_uses)]}
            clearing_frontier = clearing.frontier_index(blocks)
        return RequestSurface(
            model=model,
            system=system,
            tools=tools,
            # SDK param types stop here: inward, a surface is plain JSON dicts.
            messages=cast(
                list[dict[str, Any]],
                _ir_blocks_to_message_params(
                    blocks,
                    system_messages=supports_mid_conversation_system(model),
                    cache_breakpoint_before=cache_breakpoint_before,
                    # Park a breakpoint on the first uncleared tool_use: a chunk
                    # event then rewrites only what follows it (P3).
                    frontier_breakpoint_at=clearing_frontier,
                ),
            ),
            thinking=self._thinking_config(),
            output_config={"effort": effort},
            cache_control={"type": "ephemeral", "ttl": "1h"},
            max_output_tokens=max_output_tokens,
            betas=betas,
            context_management=context_management,
        )

    def _thinking_config(self) -> dict[str, Any]:
        thinking: dict[str, Any] = {"type": "adaptive", "display": "summarized"}
        if DROP_MISMATCHED_THINKING in self._sticky_recoveries:
            thinking["block_binding"] = {"prefix_mismatch_behavior": "drop_block"}
        return thinking

    def recover_from_error(
        self, surface: RequestSurface, exc: BaseException
    ) -> ProviderRecovery | None:
        """Recover from the signed-thinking prefix rejection.

        A 400 saying a thinking block "is bound to a different conversation"
        means the conversation before that block changed since it was made.
        Without ``drop_block`` the session would fail on every request from
        here on. Only adaptive thinking accepts ``block_binding``."""
        if getattr(exc, "status_code", None) != 400:
            return None
        message = _api_error_message(exc)
        if message.strip() == _OPAQUE_INVALID_REQUEST:
            return ProviderRecovery(
                surface=surface,
                reason="opaque_invalid_request",
                retry_after_seconds=_OPAQUE_RETRY_DELAY_SECONDS,
            )
        if _PREFIX_MISMATCH_MARKER not in message:
            return None
        thinking = dict(surface.thinking or {})
        if thinking.get("type") != "adaptive":
            return None
        binding = thinking.get("block_binding")
        if isinstance(binding, Mapping) and (
            binding.get("prefix_mismatch_behavior") == "drop_block"
        ):
            return None
        thinking["block_binding"] = {"prefix_mismatch_behavior": "drop_block"}
        self._sticky_recoveries.add(DROP_MISMATCHED_THINKING)
        return ProviderRecovery(
            surface=replace(
                surface,
                thinking=thinking,
                betas=tuple(dict.fromkeys((*surface.betas, THINKING_BINDING_BETA))),
            ),
            reason="thinking_prefix_mismatch",
            sticky_key=DROP_MISMATCHED_THINKING,
            disclosure=(
                "Some of your earlier reasoning traces could no longer be used: "
                "part of the conversation before them had changed since you "
                "wrote them, so the API refused them. They are now set aside "
                "whenever that happens, so you can keep going. Your words, tool "
                "calls and memory are all intact."
            ),
        )

    def restore_recoveries(self, sticky_keys: Sequence[str]) -> None:
        self._sticky_recoveries.update(
            key for key in sticky_keys if key == DROP_MISMATCHED_THINKING
        )

    def stream(
        self, surface: RequestSurface, cancel_token: CancelToken
    ) -> AnthropicGenerationStream:
        """Start a streaming generation."""
        kwargs: dict[str, Any] = {
            "model": surface.model,
            "messages": surface.messages,
            "max_tokens": surface.max_output_tokens,
        }
        if surface.system is not None:
            kwargs["system"] = surface.system
        if surface.tools:
            kwargs["tools"] = surface.tools
        if surface.thinking is not None:
            kwargs["thinking"] = surface.thinking
        if surface.output_config is not None:
            kwargs["output_config"] = surface.output_config
        if surface.cache_control is not None:
            kwargs["cache_control"] = surface.cache_control

        first_role = _message_role(surface.messages[0]) if surface.messages else None
        last_role = _message_role(surface.messages[-1]) if surface.messages else None
        logger.info(
            "anthropic.stream_create model=%s messages=%s first_role=%s last_role=%s tools=%s max_tokens=%s system=%s thinking=%s output_config=%s cache_control=%s",
            surface.model,
            len(surface.messages),
            first_role,
            last_role,
            len(surface.tools),
            surface.max_output_tokens,
            surface.system is not None,
            surface.thinking is not None,
            surface.output_config is not None,
            surface.cache_control is not None,
        )
        if surface.context_management is not None:
            kwargs["context_management"] = surface.context_management
        stream_ctx = self._stream_without_transform(kwargs, betas=surface.betas)
        return AnthropicGenerationStream(stream_ctx, model=surface.model)

    def _stream_without_transform(
        self, kwargs: dict[str, Any], *, betas: Sequence[str] = ()
    ) -> AsyncMessageStreamManager[NotGiven]:
        """Create a message stream without the SDK's typed request transform.

        The public `messages.stream(**kwargs)` helper runs `maybe_transform` over
        the full request body before opening the stream. That path has segfaulted
        in Python's typing machinery for large Spellbook requests, so this keeps
        the SDK's HTTP/streaming machinery but sends our already-normalized plain
        JSON body directly to the lower-level client.
        """
        body = {**kwargs, "stream": True}
        extra_headers = {
            "X-Stainless-Helper-Method": "stream",
            "X-Stainless-Stream-Helper": "messages",
        }
        if betas:
            extra_headers["anthropic-beta"] = ",".join(dict.fromkeys(betas))
        request = self.client.messages._post(
            "/v1/messages",
            body=body,
            options=make_request_options(extra_headers=extra_headers),
            cast_to=Message,
            stream=True,
            stream_cls=AsyncStream[RawMessageStreamEvent],
        )
        return AsyncMessageStreamManager(request, output_format=NOT_GIVEN)

    def build_tool_schemas(
        self,
        registry: ToolRegistry,
    ) -> list[dict[str, Any]]:
        """Generate provider-specific tool schemas from the registry."""
        return [
            _anthropic_tool_schema(tool.name, tool.input_model)
            for tool in registry.tools
        ]

    def build_token_counter(
        self, config: SpellbookConfig, surface_builder: RequestSurfaceBuilder
    ) -> AnthropicTokenCounter:
        return AnthropicTokenCounter(
            client=self.client, model=config.model, surface_builder=surface_builder
        )


# --- Helpers ---


def _normalize_content_blocks(
    content: list[ParsedContentBlock[NotGiven]],
    *,
    thinking_tokens: int | None = None,
) -> tuple[list[IRBlock], bool]:
    """Normalize Anthropic SDK content blocks to plain dicts.
    Also tells you whether or not there were any tools calls for convenience.

    ``thinking_tokens`` (the response's reported thinking usage) is attributed
    to its thinking blocks so later token counts never need to send them."""
    if content is None:
        return [], False
    blocks = []
    has_tool_use = False
    for block in content:
        match block:
            case ParsedTextBlock():
                blocks.append(IRAssistantTextBlock(text=block.text))
            case ThinkingBlock():
                blocks.append(
                    IRThinkingBlock(text=block.thinking, signature=block.signature)
                )
            case ToolUseBlock():
                blocks.append(
                    IRToolCallBlock(
                        call_id=block.id, tool=block.name, input=block.input
                    )
                )
                has_tool_use = True
            case _:
                provider_block = _provider_block(block)
                if provider_block is not None:
                    blocks.append(provider_block)

    return _attribute_thinking_tokens(blocks, thinking_tokens), has_tool_use


def _attribute_thinking_tokens(
    blocks: list[IRBlock], thinking_tokens: int | None
) -> list[IRBlock]:
    """Stamp each signed thinking block with its share of the response's
    thinking tokens. One block (the common case) gets the exact total; several
    split it by signature length, which tracks encrypted thinking size. The
    shares always sum to the reported total."""
    if thinking_tokens is None or thinking_tokens < 0:
        return blocks
    signed = [
        i
        for i, block in enumerate(blocks)
        if isinstance(block, IRThinkingBlock) and block.signature
    ]
    if not signed:
        return blocks
    weights = [len(cast(IRThinkingBlock, blocks[i]).signature) for i in signed]
    # Redacted thinking shares the reported total but has no tokens field (it
    # is still sent when counting), so its share is carved out, not assigned.
    redacted_weight = sum(
        len(str(block.raw.get("data", "")))
        for block in blocks
        if isinstance(block, IRProviderBlock) and block.kind == REDACTED_THINKING
    )
    total_weight = sum(weights) + redacted_weight
    assigned_total = thinking_tokens * sum(weights) // total_weight
    stamped = list(blocks)
    remaining = assigned_total
    for position, (index, weight) in enumerate(zip(signed, weights, strict=True)):
        if position == len(signed) - 1:
            share = remaining
        else:
            share = thinking_tokens * weight // total_weight
        remaining -= share
        stamped[index] = cast(IRThinkingBlock, blocks[index]).model_copy(
            update={"tokens": share}
        )
    return stamped


def _provider_block(block: object) -> IRProviderBlock | None:
    """Wrap an Anthropic content block Spellbook doesn't model. Dumps only the
    fields the provider actually sent, so it round-trips byte-for-byte in value
    (an added ``null`` would change the prefix or be rejected)."""
    if hasattr(block, "model_dump"):
        raw = cast(BaseModel, block).model_dump(mode="json", exclude_unset=True)
    elif isinstance(block, Mapping):
        raw = dict(cast(Mapping[str, Any], block))
    else:
        return None
    kind = raw.get("type")
    if not isinstance(kind, str):
        return None
    if kind != REDACTED_THINKING:
        logger.warning("anthropic.unmodeled_content_block kind=%s kept_verbatim", kind)
    return IRProviderBlock(provider=PROVIDER, kind=kind, raw=raw)


def _split_known_thinking(blocks: Sequence[IRBlock]) -> tuple[list[IRBlock], int]:
    """Set aside thinking blocks whose token cost is already known.

    Signed thinking only passes the provider's prefix check inside the exact
    prefix that produced it; a count request (a slice, or a prefix rendered at
    different fidelity) never reproduces that, and enforcing models reject it.
    Known blocks are summed locally instead. Unknown ones (older transcripts)
    are still sent, which works where enforcement is lenient."""
    sendable: list[IRBlock] = []
    known = 0
    for block in blocks:
        if isinstance(block, IRThinkingBlock) and block.tokens is not None:
            known += block.tokens
            continue
        sendable.append(block)
    return sendable, known


def _usage_thinking_tokens(usage: object) -> int | None:
    details = getattr(usage, "output_tokens_details", None)
    value = _details_value(details, "thinking_tokens") if details else None
    return value if isinstance(value, int) else None


def _normalize_partial_content_blocks(
    content: list[ParsedContentBlock[NotGiven]],
) -> tuple[list[IRBlock], bool]:
    """Normalize Anthropic SDK content blocks to plain dicts.
    Truncates tool use calls that might be invalid JSON."""
    if content is None:
        return [], False
    blocks = []
    has_tool_use = False
    for block in content:
        match block:
            case ParsedTextBlock():
                blocks.append(IRAssistantTextBlock(text=block.text))
            case ThinkingBlock():
                blocks.append(
                    IRThinkingBlock(text=block.thinking, signature=block.signature)
                )
            case ToolUseBlock():
                pass
            case _ if getattr(block, "type", None) == REDACTED_THINKING:
                # Arrives whole in content_block_start, so a cancelled snapshot
                # holds it complete; keeping it keeps the thinking chain intact.
                provider_block = _provider_block(block)
                if provider_block is not None:
                    blocks.append(provider_block)

    return blocks, has_tool_use


def _parse_context_edits(raw: object) -> list[IRContextEdit]:
    """Parse ``context_management.applied_edits`` leniently (telemetry)."""
    edits = _details_value(raw, "applied_edits") if raw is not None else None
    if not isinstance(edits, Sequence) or isinstance(edits, (str, bytes)):
        return []
    parsed: list[IRContextEdit] = []
    for entry in edits:
        kind = _details_value(entry, "type")
        if kind is None:
            continue

        def _int(key: str, entry: object = entry) -> int | None:
            value = _details_value(entry, key)
            return value if isinstance(value, int) else None

        parsed.append(
            IRContextEdit(
                type=str(kind),
                cleared_tool_uses=_int("cleared_tool_uses"),
                cleared_thinking_turns=_int("cleared_thinking_turns"),
                cleared_input_tokens=_int("cleared_input_tokens"),
            )
        )
    return parsed


def _parse_input_transformations(raw: object) -> list[IRInputTransformation]:
    """Parse ``input_transformations`` leniently: entries we can't read are
    skipped, never fatal — this is telemetry, and the provider documents that
    new types and reasons will appear."""
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return []
    parsed: list[IRInputTransformation] = []
    for entry in raw:
        kind = _details_value(entry, "type")
        if kind is None:
            continue
        path = _details_value(entry, "path")
        reason = _details_value(entry, "reason")
        parsed.append(
            IRInputTransformation(
                type=str(kind),
                path=None if path is None else str(path),
                reason=None if reason is None else str(reason),
            )
        )
    return parsed


def _api_error_message(exc: BaseException) -> str:
    body = getattr(exc, "body", None)
    if isinstance(body, Mapping):
        error = cast(Mapping[str, object], body).get("error")
        if isinstance(error, Mapping):
            message = cast(Mapping[str, object], error).get("message")
            if isinstance(message, str):
                return message
    return str(exc)


def _details_value(details: object, key: str) -> object:
    if details is None:
        return None
    if isinstance(details, Mapping):
        return cast(Mapping[str, object], details).get(key)
    return getattr(details, key, None)


def _details_string(details: object, key: str) -> str | None:
    value = _details_value(details, key)
    return None if value is None else str(value)


def _parse_image_block(block: IRImageBlock) -> ImageBlockParam:
    match block.source:
        case IRImageBase64Source():
            source = Base64ImageSourceParam(
                type="base64",
                media_type=block.source.media_type,  # type: ignore
                data=block.source.data,
            )
        case IRImageURLSource():
            source = URLImageSourceParam(type="url", url=block.source.url)
        case IRImageBlobSource():
            raise ValueError(
                "Blob image sources must be hydrated before provider rendering."
            )
    return ImageBlockParam(source=source, type="image")


# Explicit breakpoint on the end of a prefix shared across requests (e.g. the
# parent context every quantum fork continues). Cache entries are written only
# at breakpoints, and the automatic top-level breakpoint sits on the last block
# — which differs per fork — so without this each fork writes the whole prefix.
# 1h: a fan-out batch can outlast 5 minutes between request starts. 1h entries
# must precede 5m ones; the automatic breakpoint is also 1h.
SHARED_PREFIX_CACHE_CONTROL: dict[str, str] = {"type": "ephemeral", "ttl": "1h"}


def _shared_prefix_marker(
    blocks: Sequence[IRBlock], cache_breakpoint_before: int | None
) -> IRBlock | None:
    """The last block before the boundary that can carry ``cache_control``.

    Thinking blocks cannot, unsigned thinking is never sent, and empty text is
    rejected by the API, so walk back to the nearest text/tool/image block."""
    if cache_breakpoint_before is None:
        return None
    for block in reversed(blocks[: max(0, cache_breakpoint_before)]):
        match block:
            case IRUserTextBlock() | IRAssistantTextBlock() if block.text:
                return block
            case IRToolCallBlock() | IRToolResultBlock() | IRImageBlock():
                return block
    return None


def _ir_blocks_to_message_params(
    blocks: Sequence[IRBlock],
    *,
    cache_breakpoint_before: int | None = None,
    frontier_breakpoint_at: int | None = None,
    system_messages: bool = False,
) -> list[MessageParam]:
    messages: list[MessageParam] = []
    markers = [
        marker
        for marker in (
            _shared_prefix_marker(blocks, cache_breakpoint_before),
            None
            if frontier_breakpoint_at is None
            else _shared_prefix_marker(blocks, frontier_breakpoint_at + 1),
        )
        if marker is not None
    ]
    pending_marks = {id(marker) for marker in markers}

    def _mark(block: IRBlock, param: Any) -> Any:  # noqa: ANN401 - TypedDict params
        if id(block) in pending_marks:
            param["cache_control"] = dict(SHARED_PREFIX_CACHE_CONTROL)
            pending_marks.discard(id(block))
        return param

    buffer: list[IRBlock] = []
    last_role: Literal["assistant", "user"] | None = None

    def _flush(
        buffer: list[IRBlock], last_role: Literal["assistant", "user"] | None
    ) -> None:
        if last_role is None or len(buffer) == 0:
            return
        msg_content = []
        if last_role == "user":
            for b in buffer:
                match b:
                    case IRUserTextBlock():
                        msg_content.append(
                            _mark(b, TextBlockParam(text=b.text, type="text"))
                        )
                    case IRImageBlock():
                        msg_content.append(_mark(b, _parse_image_block(b)))
                    case IRToolResultBlock():
                        content_blocks = []
                        for cb in b.content:
                            match cb:
                                case IRToolTextBlock():
                                    content_blocks.append(
                                        TextBlockParam(text=cb.text, type="text")
                                    )
                                case IRImageBlock():
                                    content_blocks.append(_parse_image_block(cb))
                        msg_content.append(
                            _mark(
                                b,
                                ToolResultBlockParam(
                                    tool_use_id=b.call_id,
                                    type="tool_result",
                                    content=content_blocks,
                                    is_error=b.is_error,
                                ),
                            )
                        )
                    case _:
                        raise ValueError(
                            f"FOUND BLOCK IN THE WRONG TURN!!! Block of type {type(b)} on {last_role}'s turn!"
                        )
        elif last_role == "assistant":
            for b in buffer:
                match b:
                    case IRAssistantTextBlock():
                        msg_content.append(
                            _mark(b, TextBlockParam(text=b.text, type="text"))
                        )
                    case IRThinkingBlock():
                        msg_content.append(
                            ThinkingBlockParam(
                                signature=b.signature, thinking=b.text, type="thinking"
                            )
                        )
                    case IRProviderBlock():
                        msg_content.append(cast(Any, dict(b.raw)))
                    case IRToolCallBlock():
                        msg_content.append(
                            _mark(
                                b,
                                ToolUseBlockParam(
                                    id=b.call_id,
                                    input=b.input,
                                    name=b.tool,
                                    type="tool_use",
                                ),
                            )
                        )
                    case _:
                        raise ValueError(
                            f"FOUND BLOCK IN THE WRONG TURN!!! Block of type {type(b)} on {last_role}'s turn!"
                        )
        messages.append(MessageParam(role=last_role, content=msg_content))
        buffer.clear()

    for index, block in enumerate(blocks):
        if isinstance(block, IRSystemMessageBlock):
            if (
                system_messages
                and last_role == "user"
                and _next_role(blocks, index + 1) in (None, "assistant")
            ):
                # Allowed placement: after a user turn, before the model's.
                # Adjacent harness messages merge into one.
                _flush(buffer, last_role)
                previous = messages[-1] if messages else None
                if previous is not None and previous["role"] == "system":
                    previous["content"] = f"{previous['content']}\n\n{block.text}"
                else:
                    messages.append(
                        cast(MessageParam, {"role": "system", "content": block.text})
                    )
                continue
            # Anywhere else (or on models without support) it is a classic
            # footer. This fallback only ever re-renders a block no assistant
            # output followed, so no signed thinking is bound after it.
            block = IRUserTextBlock(text=block.text, origin="system")
        if isinstance(block, IRThinkingBlock) and not block.signature:
            # A turn interrupted mid-thinking leaves a thinking block with no
            # signature. Anthropic rejects unsigned thinking (400 "Invalid
            # `signature` in `thinking` block") and, since the block is in the
            # transcript, would reject every later request too. Skip it here,
            # at the provider projection; the transcript keeps it unchanged.
            # Neighbouring blocks then merge as if it were never sent.
            continue
        if isinstance(block, IRProviderBlock) and block.provider != PROVIDER:
            # Another provider's native content (e.g. after a model switch)
            # means nothing here; skip it like any unreadable block.
            continue
        match block:
            case IRUserTextBlock():
                if last_role == "assistant":
                    _flush(buffer, last_role)
                buffer.append(block)
                last_role = "user"
            case IRAssistantTextBlock():
                if last_role == "user":
                    _flush(buffer, last_role)
                buffer.append(block)
                last_role = "assistant"
            case IRImageBlock():
                if last_role == "assistant":
                    _flush(buffer, last_role)
                buffer.append(block)
                last_role = "user"
            case IRThinkingBlock() | IRProviderBlock():
                if last_role == "user":
                    _flush(buffer, last_role)
                buffer.append(block)
                last_role = "assistant"
            case IRToolCallBlock():
                if last_role == "user":
                    _flush(buffer, last_role)
                buffer.append(block)
                last_role = "assistant"
            case IRToolResultBlock():
                if last_role == "assistant":
                    _flush(buffer, last_role)
                buffer.append(block)
                last_role = "user"

    _flush(buffer, last_role)
    return messages


def _next_role(blocks: Sequence[IRBlock], start: int) -> str | None:
    """Role of the next block that will actually be sent (None at the end)."""
    for block in blocks[start:]:
        match block:
            case IRSystemMessageBlock():
                continue
            case IRThinkingBlock() if not block.signature:
                continue
            case IRProviderBlock() if block.provider != PROVIDER:
                continue
            case IRUserTextBlock() | IRImageBlock() | IRToolResultBlock():
                return "user"
            case _:
                return "assistant"
    return None


def _message_role(message: object) -> str | None:
    if not isinstance(message, Mapping):
        return None
    role = cast(Mapping[str, object], message).get("role")
    return role if isinstance(role, str) else None


def _normalize_usage(usage: Usage) -> IRUsage:
    """Normalize an Anthropic usage object to UsageStats."""
    if usage is None:
        return IRUsage()
    return IRUsage(
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cache_read_tokens=usage.cache_read_input_tokens or 0,
        cache_create_tokens=usage.cache_creation_input_tokens or 0,
    )


def _clean_property(prop: dict) -> dict:
    """Strip Pydantic noise from a JSON Schema property to match the CC contract.

    - Removes `title` and `default`
    - Collapses `anyOf: [{type: X}, {type: null}]` → `{type: X}`
    """
    cleaned = {k: v for k, v in prop.items() if k not in ("title", "default")}

    # Pydantic v2 represents Optional[T] as anyOf: [{type: T}, {type: null}].
    # The Anthropic API just wants {type: T} — nullability is implied by the
    # field not being in `required`.
    if "anyOf" in cleaned:
        non_null = [s for s in cleaned["anyOf"] if s != {"type": "null"}]
        if len(non_null) == 1:
            cleaned.pop("anyOf")
            cleaned.update(non_null[0])

    return cleaned


def _anthropic_tool_schema(name: str, model: type[BaseModel]) -> dict[str, Any]:
    """Convert a Pydantic model into an Anthropic API tool definition.

    Loads the tool description from prompts/tools/{name}.md.
    Falls back to the model's docstring if the file doesn't exist.
    """
    desc_path = TOOL_DESCS_DIR / f"{name}.md"
    if desc_path.exists():
        description = desc_path.read_text().strip()
    else:
        description = (model.__doc__ or "").strip()

    schema = model.model_json_schema()

    return {
        "name": name,
        "description": description,
        "input_schema": {
            "type": "object",
            "properties": {
                k: _clean_property(v) for k, v in schema.get("properties", {}).items()
            },
            "required": schema.get("required", []),
        },
    }
