"""Gemini model backend for Spellbook.

Implements the ``ModelBackend`` protocol over the Gemini API's **Generate
Content** endpoints (``models/{model}:streamGenerateContent`` and
``models/{model}:countTokens``) with an AI Studio API key (``GOOGLE_API_KEY``,
or ``GEMINI_API_KEY``). Raw REST over httpx: the wire format is plain JSON, and
thought signatures stay the exact base64 strings the API returned.

Mapping summary (IR <-> Gemini ``contents``):

- ``IRUserTextBlock`` / ``IRImageBlock``  -> ``role: "user"`` text / inlineData parts
- ``IRThinkingBlock`` (with text)          <-> ``{"text", "thought": true}`` part
- ``IRThinkingBlock`` (signature only)     <-> the ``thoughtSignature`` of the next
  model part (a text or functionCall part), or a standalone empty-text part
- ``IRAssistantTextBlock``                 <-> ``{"text"}`` part on a ``role: "model"`` turn
- ``IRToolCallBlock``                      <-> ``{"functionCall"}`` part
- ``IRToolResultBlock``                    -> ``{"functionResponse"}`` part on a user turn
- ``IRProviderBlock(provider="gemini")``   <-> any other model part, kept verbatim

Thought signatures. Gemini attaches ``thoughtSignature`` to *content parts*,
not to a thinking block: to the first ``functionCall`` of each step, to a text
part, or to a trailing empty text part at the end of a stream. Gemini 3+
rejects a request whose current-turn function calls are missing their
signatures, and newer models restore earlier thoughts from them. So every
signature becomes an ``IRThinkingBlock`` placed immediately before the content
it was attached to (or *is* the thinking block, for a signed thought part), and
rendering puts it back on that same part. A current-turn function call that has
no signature at all (history from another model, thinking dropped upstream)
gets Google's documented ``skip_thought_signature_validator`` sentinel rather
than a hard 400.

Long decode. Gemini 4 models cap one streamed request at 65,536 output tokens.
When ``max_output_tokens`` is higher, the API stops a hop with
``finishReason: CONTINUATION`` plus a ``continuationToken``; this stream resends
the identical request with the token and keeps streaming, so the entity sees
one generation. Usage reports the context once (the first hop's prompt) and the
output of every hop.

Request-shape fallbacks (remembered per model for the process): a rejected
``thinkingLevel`` steps down an alias ladder and finally falls back to the
model default; a rejected ``maxOutputTokens`` above 65,536 is clamped.
"""

# ruff: noqa: ANN401

from __future__ import annotations

import asyncio
import json
import logging
import mimetypes
import os
from collections import deque
from collections.abc import AsyncIterator, Sequence
from contextlib import suppress
from typing import Any
from uuid import uuid4

import httpx
from pydantic import BaseModel

from spellbook.config import SpellbookConfig
from spellbook.surface_builder import RequestSurfaceBuilder

from ..cancel_token import CancelToken
from ..ir_types import (
    system_messages_as_user_text,
    IRAssistantTextBlock,
    IRBlock,
    IRGeneration,
    IRImageBase64Source,
    IRImageBlobSource,
    IRImageBlock,
    IRImageURLSource,
    IRProviderBlock,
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
from .openai import _clean_schema_property, _translate_system_to_instructions

logger = logging.getLogger(__name__)

PROVIDER = "gemini"
DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
API_KEY_ENV_VARS = ("GOOGLE_API_KEY", "GEMINI_API_KEY")

# Google's documented escape hatch for a functionCall part that has no
# signature of its own (e.g. history written by another model).
SKIP_SIGNATURE_VALIDATOR = "skip_thought_signature_validator"

# Call ids Spellbook minted because the API didn't send one. They are never sent
# back as ``functionCall.id`` / ``functionResponse.id``: the API matches calls
# and responses by name and order when ids are absent.
LOCAL_CALL_ID_PREFIX = "spellbook_call_"

# Per-request output cap on Gemini 4 streams; beyond it, long decode continues.
SINGLE_HOP_OUTPUT_LIMIT = 65_536
MAX_CONTINUATION_HOPS = 32

RATE_LIMIT_ATTEMPTS = 3
RATE_LIMIT_MAX_DELAY_SECONDS = 30.0

# Finish reasons that mean the provider withheld output.
_REFUSAL_FINISH_REASONS = frozenset(
    {
        "SAFETY",
        "RECITATION",
        "BLOCKLIST",
        "PROHIBITED_CONTENT",
        "SPII",
        "IMAGE_SAFETY",
        "IMAGE_PROHIBITED_CONTENT",
        "IMAGE_RECITATION",
    }
)
# Finish reasons where the model's output was unusable.
_ERROR_FINISH_REASONS = frozenset(
    {
        "MALFORMED_FUNCTION_CALL",
        "UNEXPECTED_TOOL_CALL",
        "TOO_MANY_TOOL_CALLS",
        "MALFORMED_RESPONSE",
        "NO_IMAGE",
    }
)

# Spellbook effort -> Gemini thinkingLevel ladder, tried in order when a model
# rejects a level (Neon rejects ``minimal``; Gemini 3 and Carbon cap at
# ``high``). After the ladder: the model's default level, then no thinking
# config at all (models without thinking).
_THINKING_LADDERS: dict[str, tuple[str, ...]] = {
    "max": ("xhigh", "high"),
    "xhigh": ("xhigh", "high"),
    "high": ("high",),
    "medium": ("medium",),
    "low": ("low",),
    "minimal": ("minimal", "low"),
    "none": ("minimal", "low"),
}

# (base_url, model, effort) -> index into the thinking candidates that worked.
_THINKING_RESOLUTION: dict[tuple[str, str, str], int] = {}
# (base_url, model) -> maxOutputTokens cap the API accepted after a rejection.
_OUTPUT_CAP_RESOLUTION: dict[tuple[str, str], int] = {}


# --- Errors ---
#
# The Generator classifies retryable errors by exception class *name* (the
# provider SDKs' ``APIStatusError`` / ``APIConnectionError``), so the Gemini
# errors carry those names in their MRO.


class APIStatusError(Exception):
    """An HTTP error status from the Gemini API."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int,
        body: Any = None,
        status: str | None = None,
        error_type: str | None = None,
    ):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.body = body
        self.status = status
        self.type = error_type


class GeminiAPIError(APIStatusError):
    """Gemini API error (non-2xx response, or an error object mid-stream)."""


class APIConnectionError(Exception):
    """The Gemini API could not be reached."""


class GeminiConnectionError(APIConnectionError):
    """Transport failure talking to the Gemini API."""


class GeminiConfigurationError(RuntimeError):
    """The backend can't make requests (e.g. no API key)."""


def _status_error(status_code: int, payload: Any, fallback: str = "") -> GeminiAPIError:
    error = payload.get("error") if isinstance(payload, dict) else None
    if not isinstance(error, dict):
        error = {}
    message = str(error.get("message") or fallback or f"HTTP {status_code}")
    status = error.get("status")
    code = error.get("code")
    if isinstance(code, int) and status_code == 200:
        status_code = code  # an error object delivered inside a 200 stream
    # 503 UNAVAILABLE / 504 DEADLINE_EXCEEDED are transient: let the Generator
    # retry them the way it retries Anthropic's overloaded errors.
    error_type = "overloaded_error" if status_code in (503, 504) else None
    if status_code == 500:
        error_type = "api_error"
    return GeminiAPIError(
        f"Gemini API error {status_code}"
        + (f" {status}" if status else "")
        + f": {message}",
        status_code=status_code,
        body=payload,
        status=str(status) if status else None,
        error_type=error_type,
    )


# --- Streaming ---


class GeminiGenerationStream(GenerationStream):
    """Normalize a ``streamGenerateContent`` SSE stream into IR stream events.

    Request-shape fallbacks and rate-limit waits happen while opening the
    stream (``__aenter__``), before any token is produced. Long-decode
    continuation hops are opened transparently mid-iteration.
    """

    def __init__(
        self,
        backend: "GeminiBackend",
        surface: RequestSurface,
        cancel_token: CancelToken | None = None,
    ):
        self._backend = backend
        self._surface = surface
        self._model = surface.model
        self._cancel_token = cancel_token
        self._body: dict[str, Any] = {}
        self._response: httpx.Response | None = None
        self._events: AsyncIterator[dict[str, Any]] | None = None
        self._exhausted = False
        self._pending: deque[IRStreamEvent] = deque()

        self._blocks: list[IRBlock] = []
        self._phase: str | None = None  # "thinking" | "text" | None
        self._parts: list[str] = []

        self._finish_reason: str | None = None
        self._finish_message: str | None = None
        self._continuation_token: str | None = None
        self._block_reason: str | None = None
        self._block_message: str | None = None
        self._hops = 0
        self._hop_usage: dict[str, Any] | None = None
        self._completed_hop_usages: list[dict[str, Any]] = []

    async def __aenter__(self) -> "GeminiGenerationStream":
        opened = await self._backend._open_stream(self._surface, self._cancel_token)
        if opened is None:  # cancelled while waiting out a rate limit
            self._exhausted = True
            return self
        self._body, self._response = opened
        self._events = _iter_sse_payloads(self._response)
        self._hops = 1
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self._close_response()

    def __aiter__(self) -> "GeminiGenerationStream":
        return self

    async def __anext__(self) -> IRStreamEvent:
        while True:
            if self._pending:
                return self._pending.popleft()
            if self._exhausted or self._events is None:
                raise StopAsyncIteration
            try:
                payload = await self._events.__anext__()
            except StopAsyncIteration:
                await self._end_hop()
                continue
            except httpx.TimeoutException:
                raise
            except httpx.TransportError as exc:
                raise GeminiConnectionError(
                    f"Gemini stream interrupted: {exc}"
                ) from exc
            self._consume_payload(payload)

    async def get_final_response(self) -> IRGeneration:
        if not self._exhausted:
            async for _ in self:
                pass
        usage = self._usage()
        if self._is_refusal():
            return IRGeneration(
                model=self._model,
                blocks=[self._refusal_block()],
                stop_reason="refusal",
                usage=usage,
            )
        return IRGeneration(
            model=self._model,
            blocks=list(self._blocks),
            stop_reason=self._stop_reason(),
            usage=usage,
        )

    def get_current_response(self, *, stop_reason: StopReason) -> IRGeneration:
        """Snapshot of what has streamed so far.

        In-flight thinking/text is included. Tool calls are omitted (with the
        signatures that ride on them): a cancelled round never executes them,
        and a dangling ``functionCall`` would break the next request.
        """
        blocks = list(self._blocks)
        if self._phase is not None:
            block = self._phase_block()
            if block is not None:
                blocks.append(block)
        kept: list[IRBlock] = []
        for index, block in enumerate(blocks):
            if isinstance(block, IRToolCallBlock):
                continue
            if _is_signature_only(block) and isinstance(
                blocks[index + 1] if index + 1 < len(blocks) else None,
                IRToolCallBlock,
            ):
                continue
            kept.append(block)
        return IRGeneration(
            model=self._model,
            blocks=kept,
            stop_reason=stop_reason,
            usage=self._usage(),
        )

    # -- hops --

    async def _end_hop(self) -> None:
        if self._hop_usage is not None:
            self._completed_hop_usages.append(self._hop_usage)
            self._hop_usage = None
        await self._close_response()
        if (
            self._finish_reason == "CONTINUATION"
            and self._continuation_token
            and self._hops < MAX_CONTINUATION_HOPS
        ):
            token = self._continuation_token
            self._continuation_token = None
            self._finish_reason = None
            body = {**self._body, "continuationToken": token}
            logger.info(
                "gemini.long_decode_continue model=%s hop=%s",
                self._model,
                self._hops + 1,
            )
            self._response = await self._backend._post_stream(self._model, body)
            self._events = _iter_sse_payloads(self._response)
            self._hops += 1
            return
        if self._finish_reason == "CONTINUATION":
            logger.warning(
                "gemini.long_decode_stopped model=%s hops=%s token=%s",
                self._model,
                self._hops,
                bool(self._continuation_token),
            )
        self._close_phase()
        self._exhausted = True

    async def _close_response(self) -> None:
        events, self._events = self._events, None
        if events is not None:
            aclose = getattr(events, "aclose", None)
            if aclose is not None:
                with suppress(Exception):
                    await aclose()
        response, self._response = self._response, None
        if response is not None:
            with suppress(Exception):
                await response.aclose()

    # -- payload handling --

    def _consume_payload(self, payload: dict[str, Any]) -> None:
        if "error" in payload:
            raise _status_error(200, payload)

        usage = payload.get("usageMetadata")
        if isinstance(usage, dict):
            self._hop_usage = usage

        feedback = payload.get("promptFeedback")
        if isinstance(feedback, dict) and feedback.get("blockReason"):
            self._block_reason = str(feedback["blockReason"])
            self._block_message = feedback.get("blockReasonMessage")

        candidates = payload.get("candidates") or []
        candidate = next(
            (
                c
                for c in candidates
                if isinstance(c, dict) and (c.get("index") or 0) == 0
            ),
            None,
        )
        if candidate is None:
            token = payload.get("continuationToken")
            if token:
                self._continuation_token = str(token)
            return

        content = candidate.get("content")
        if isinstance(content, dict):
            for part in content.get("parts") or []:
                if isinstance(part, dict):
                    self._on_part(part)

        token = candidate.get("continuationToken") or payload.get("continuationToken")
        if token:
            self._continuation_token = str(token)
        finish_reason = candidate.get("finishReason")
        if finish_reason:
            self._finish_reason = str(finish_reason)
            message = candidate.get("finishMessage")
            if message:
                self._finish_message = str(message)

    def _on_part(self, part: dict[str, Any]) -> None:
        signature = part.get("thoughtSignature") or ""
        if not isinstance(signature, str):
            signature = str(signature)

        if "functionCall" in part:
            self._close_phase()
            if signature:
                self._blocks.append(IRThinkingBlock(signature=signature))
            self._blocks.append(_tool_call_block(part["functionCall"]))
            return

        if "text" in part:
            text = str(part.get("text") or "")
            if part.get("thought"):
                self._on_text_like("thinking", text)
                if signature:
                    # The signature belongs to this thought part: seal it here.
                    if self._phase == "thinking":
                        self._close_phase(signature=signature)
                    else:
                        self._blocks.append(IRThinkingBlock(signature=signature))
                return
            if signature:
                self._close_phase()
                self._blocks.append(IRThinkingBlock(signature=signature))
            self._on_text_like("text", text)
            return

        # Anything else the model produced (executable code, inline media, ...):
        # keep it verbatim so it round-trips, signature and all.
        self._close_phase()
        kind = next((key for key in part if key != "thoughtSignature"), "unknown")
        logger.warning("gemini.unmodeled_part kind=%s kept_verbatim", kind)
        self._blocks.append(
            IRProviderBlock(provider=PROVIDER, kind=kind, raw=dict(part))
        )

    def _on_text_like(self, phase: str, delta: str) -> None:
        if not delta:
            return
        if self._phase != phase:
            # Don't open a block for pure whitespace (e.g. a "\n" between
            # thoughts and the answer).
            if not delta.strip():
                return
            self._close_phase()
            self._phase = phase
            self._parts = []
            self._pending.append(
                IRStreamThinkingStartEvent()
                if phase == "thinking"
                else IRStreamTextStartEvent()
            )
            delta = delta.lstrip()
        self._parts.append(delta)
        self._pending.append(
            IRStreamThinkingDeltaEvent(text=delta)
            if phase == "thinking"
            else IRStreamTextDeltaEvent(text=delta)
        )

    def _phase_block(self, signature: str = "") -> IRBlock | None:
        text = "".join(self._parts).strip()
        if self._phase == "thinking":
            if text or signature:
                return IRThinkingBlock(text=text, signature=signature)
            return None
        if self._phase == "text" and text:
            return IRAssistantTextBlock(text=text)
        return None

    def _close_phase(self, *, signature: str = "") -> None:
        if self._phase is not None:
            block = self._phase_block(signature)
            if block is not None:
                self._blocks.append(block)
            self._pending.append(
                IRStreamThinkingEndEvent()
                if self._phase == "thinking"
                else IRStreamTextEndEvent()
            )
        self._phase = None
        self._parts = []

    # -- results --

    def _is_refusal(self) -> bool:
        return (
            self._block_reason is not None
            or self._finish_reason in _REFUSAL_FINISH_REASONS
        )

    def _refusal_block(self) -> IRRefusalBlock:
        segments: list[IRRefusalSegment] = []
        for block in self._blocks:
            match block:
                case IRThinkingBlock() if block.text:
                    segments.append(
                        IRRefusalSegment(kind="thinking_summary", text=block.text)
                    )
                case IRAssistantTextBlock():
                    segments.append(IRRefusalSegment(kind="text", text=block.text))
                case IRToolCallBlock():
                    segments.append(
                        IRRefusalSegment(
                            kind="partial_tool_call_json",
                            text=json.dumps(
                                {"name": block.tool, "args": block.input},
                                ensure_ascii=False,
                            ),
                        )
                    )
        if self._block_reason is not None:
            details = IRRefusalDetails(
                provider=PROVIDER,
                detail_type="prompt_blocked",
                category=self._block_reason,
                explanation=self._block_message,
            )
        else:
            details = IRRefusalDetails(
                provider=PROVIDER,
                detail_type="finish_reason",
                category=self._finish_reason,
                explanation=self._finish_message,
            )
        return IRRefusalBlock(segments=segments, details=details)

    def _stop_reason(self) -> StopReason:
        if any(isinstance(block, IRToolCallBlock) for block in self._blocks):
            return "tool_use"
        reason = self._finish_reason
        if reason == "STOP":
            return "end_turn"
        if reason in ("MAX_TOKENS", "CONTINUATION"):
            return "max_tokens"
        if reason in _ERROR_FINISH_REASONS:
            logger.warning(
                "gemini.finish_error model=%s reason=%s message=%s",
                self._model,
                reason,
                self._finish_message,
            )
            return "error"
        return "unspecified"

    def _usage(self) -> IRUsage | None:
        hops = list(self._completed_hop_usages)
        if self._hop_usage is not None:
            hops.append(self._hop_usage)
        if not hops:
            return None
        return _normalize_usage(hops)


# --- Token counting ---


class GeminiTokenCounter(TokenCounter):
    """Token counting via ``models/{model}:countTokens``.

    The full ``generateContentRequest`` (system instruction, tools, contents)
    is sent so counts include the frame. Failures return ``None``.
    """

    def __init__(
        self,
        *,
        backend: "GeminiBackend",
        model: str,
        surface_builder: RequestSurfaceBuilder,
    ):
        self._backend = backend
        self._model = model
        self._builder = surface_builder

    async def count_block_content(self, block: IRBlock) -> int | None:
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
                for content_block in block.content:
                    match content_block:
                        case IRToolTextBlock():
                            blocks.append(
                                IRUserTextBlock(text=content_block.text, origin="human")
                            )
                        case IRImageBlock():
                            blocks.append(content_block)
            case IRAssistantTextBlock():
                blocks.append(IRUserTextBlock(text=block.text, origin="human"))
            case IRThinkingBlock() | IRProviderBlock():
                blocks.append(IRUserTextBlock(text=".", origin="human"))
                blocks.append(block)
                blocks.append(IRAssistantTextBlock(text=".", origin="model"))
            case _:
                blocks.append(block)
        return await self.count_blocks(blocks)

    async def count_blocks(self, blocks: list[IRBlock]) -> int | None:
        surface = RequestSurface(
            model=self._model,
            messages=ir_blocks_to_gemini_contents(
                self._builder.project_blocks(blocks), model=self._model
            ),
        )
        return await self.count_surface(surface)

    async def count_frame(self) -> int | None:
        surface = self._builder.build(
            blocks=[IRUserTextBlock(text=".", origin="human")]
        )
        return await self.count_surface(surface)

    async def count_surface(self, surface: RequestSurface) -> int | None:
        if not surface.messages and not surface.system and not surface.tools:
            return 0
        try:
            return await self._backend._count_tokens(surface)
        except Exception as exc:  # noqa: BLE001 - measurement failure is None
            logger.warning(
                "gemini.token_count_failed model=%s error=%s", surface.model, exc
            )
            return None


# --- Backend ---


class GeminiBackend(ModelBackend):
    """ModelBackend for Gemini models via the Generate Content API (AI Studio keys)."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        http: httpx.AsyncClient | None = None,
        sleep: Any = asyncio.sleep,
    ):
        self.api_key = api_key or _api_key_from_env()
        self.base_url = (base_url or DEFAULT_GEMINI_BASE_URL).strip().rstrip("/")
        self._http = http or httpx.AsyncClient(
            # Hard prompts can think for many minutes; one hop may stay open ~20.
            timeout=httpx.Timeout(connect=15.0, read=1200.0, write=120.0, pool=30.0)
        )
        self._sleep = sleep

    @property
    def provider(self) -> str:
        return PROVIDER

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
        del cache_breakpoint_before  # Gemini 4 caches implicitly; nothing to steer
        return RequestSurface(
            model=model,
            system=_translate_system_to_instructions(system),
            tools=tools,
            messages=ir_blocks_to_gemini_contents(blocks, model=model),
            thinking={"effort": effort} if effort else None,
            max_output_tokens=max_output_tokens,
        )

    def stream(
        self, surface: RequestSurface, cancel_token: CancelToken
    ) -> GeminiGenerationStream:
        return GeminiGenerationStream(self, surface, cancel_token)

    def build_tool_schemas(self, registry: ToolRegistry) -> list[dict[str, Any]]:
        return [
            gemini_tool_schema(tool.name, tool.input_model) for tool in registry.tools
        ]

    def build_token_counter(
        self, config: SpellbookConfig, surface_builder: RequestSurfaceBuilder
    ) -> GeminiTokenCounter:
        return GeminiTokenCounter(
            backend=self, model=config.model, surface_builder=surface_builder
        )

    # -- HTTP --

    def _headers(self) -> dict[str, str]:
        if not self.api_key:
            raise GeminiConfigurationError(
                "No Gemini API key: set GOOGLE_API_KEY (or GEMINI_API_KEY), e.g. "
                "in ~/.chorus/.env."
            )
        return {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}

    def _model_url(self, model: str, method: str) -> str:
        name = (
            model
            if model.startswith(("models/", "tunedModels/"))
            else f"models/{model}"
        )
        return f"{self.base_url}/{name}:{method}"

    async def _post_stream(self, model: str, body: dict[str, Any]) -> httpx.Response:
        request = self._http.build_request(
            "POST",
            self._model_url(model, "streamGenerateContent"),
            params={"alt": "sse"},
            headers=self._headers(),
            content=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        )
        try:
            response = await self._http.send(request, stream=True)
        except httpx.TimeoutException:
            raise
        except httpx.TransportError as exc:
            raise GeminiConnectionError(f"Could not reach Gemini API: {exc}") from exc
        if response.status_code >= 400:
            raw = await response.aread()
            await response.aclose()
            raise _status_error(
                response.status_code,
                _json_or_none(raw),
                raw.decode("utf-8", "replace")[:500],
            )
        return response

    async def _count_tokens(self, surface: RequestSurface) -> int:
        request: dict[str, Any] = {
            "model": surface.model
            if surface.model.startswith("models/")
            else f"models/{surface.model}",
            "contents": list(surface.messages),
        }
        system = _translate_system_to_instructions(surface.system)
        if system:
            request["systemInstruction"] = {"parts": [{"text": system}]}
        if surface.tools:
            request["tools"] = [{"functionDeclarations": list(surface.tools)}]
        try:
            response = await self._http.post(
                self._model_url(surface.model, "countTokens"),
                headers=self._headers(),
                content=json.dumps(
                    {"generateContentRequest": request}, ensure_ascii=False
                ).encode("utf-8"),
            )
        except httpx.TimeoutException:
            raise
        except httpx.TransportError as exc:
            raise GeminiConnectionError(f"Could not reach Gemini API: {exc}") from exc
        payload = _json_or_none(response.content)
        if response.status_code >= 400:
            raise _status_error(response.status_code, payload, response.text[:500])
        if not isinstance(payload, dict) or "totalTokens" not in payload:
            raise ValueError(f"countTokens returned no totalTokens: {payload!r}")
        return int(payload["totalTokens"])

    # -- opening with fallbacks --

    async def _open_stream(
        self, surface: RequestSurface, cancel_token: CancelToken | None
    ) -> tuple[dict[str, Any], httpx.Response] | None:
        """Open a stream, adapting the request shape to what the model accepts.

        Returns the body that was accepted (continuation hops resend it) and
        the streaming response, or ``None`` if cancelled during a rate-limit
        wait."""
        effort = str((surface.thinking or {}).get("effort") or "")
        thinking_candidates = _thinking_candidates(effort)
        resolution_key = (self.base_url, surface.model, effort)
        thinking_index = _THINKING_RESOLUTION.get(resolution_key, 0)
        cap_key = (self.base_url, surface.model)
        max_output = surface.max_output_tokens
        if cap_key in _OUTPUT_CAP_RESOLUTION:
            max_output = min(max_output, _OUTPUT_CAP_RESOLUTION[cap_key])
        rate_limited = 0

        while True:
            body = gemini_request_body(
                surface,
                thinking_config=thinking_candidates[thinking_index],
                max_output_tokens=max_output,
            )
            try:
                response = await self._post_stream(surface.model, body)
            except GeminiAPIError as exc:
                if exc.status_code == 429 and rate_limited + 1 < RATE_LIMIT_ATTEMPTS:
                    rate_limited += 1
                    delay = _retry_delay_seconds(exc, rate_limited)
                    logger.warning(
                        "gemini.rate_limited model=%s attempt=%s delay=%.1f",
                        surface.model,
                        rate_limited,
                        delay,
                    )
                    if await self._sleep_or_cancel(delay, cancel_token):
                        return None
                    continue
                if exc.status_code == 400 and _is_thinking_rejection(exc):
                    if thinking_index + 1 < len(thinking_candidates):
                        logger.warning(
                            "gemini.thinking_config_rejected model=%s tried=%s error=%s",
                            surface.model,
                            thinking_candidates[thinking_index],
                            exc.message,
                        )
                        thinking_index += 1
                        continue
                if (
                    exc.status_code == 400
                    and max_output > SINGLE_HOP_OUTPUT_LIMIT
                    and _is_output_limit_rejection(exc)
                ):
                    logger.warning(
                        "gemini.max_output_tokens_rejected model=%s requested=%s clamped=%s",
                        surface.model,
                        max_output,
                        SINGLE_HOP_OUTPUT_LIMIT,
                    )
                    max_output = SINGLE_HOP_OUTPUT_LIMIT
                    _OUTPUT_CAP_RESOLUTION[cap_key] = SINGLE_HOP_OUTPUT_LIMIT
                    continue
                raise
            if _THINKING_RESOLUTION.get(resolution_key, 0) != thinking_index:
                logger.warning(
                    "gemini.thinking_config_resolved model=%s effort=%s using=%s",
                    surface.model,
                    effort,
                    thinking_candidates[thinking_index],
                )
            _THINKING_RESOLUTION[resolution_key] = thinking_index
            return body, response

    async def _sleep_or_cancel(
        self, delay: float, cancel_token: CancelToken | None
    ) -> bool:
        if cancel_token is None:
            await self._sleep(delay)
            return False
        if cancel_token.cancelled:
            return True
        sleeper = asyncio.ensure_future(self._sleep(delay))
        cancelled = asyncio.ensure_future(cancel_token.wait_cancelled())
        done, pending = await asyncio.wait(
            {sleeper, cancelled}, return_when=asyncio.FIRST_COMPLETED
        )
        for task in pending:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        return cancelled in done


# --- Request helpers ---


def gemini_request_body(
    surface: RequestSurface,
    *,
    thinking_config: dict[str, Any] | None,
    max_output_tokens: int | None = None,
) -> dict[str, Any]:
    """The ``GenerateContentRequest`` JSON for a surface."""
    generation_config: dict[str, Any] = {
        "maxOutputTokens": max_output_tokens or surface.max_output_tokens,
    }
    if thinking_config is not None:
        generation_config["thinkingConfig"] = dict(thinking_config)
    body: dict[str, Any] = {
        "contents": list(surface.messages),
        "generationConfig": generation_config,
    }
    system = _translate_system_to_instructions(surface.system)
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    if surface.tools:
        body["tools"] = [{"functionDeclarations": list(surface.tools)}]
    return body


def _thinking_candidates(effort: str) -> list[dict[str, Any] | None]:
    levels = _THINKING_LADDERS.get(effort.lower(), ()) if effort else ()
    candidates: list[dict[str, Any] | None] = [
        {"thinkingLevel": level, "includeThoughts": True} for level in levels
    ]
    candidates.append({"includeThoughts": True})  # model default level
    candidates.append(None)  # no thinking config at all
    return candidates


def ir_blocks_to_gemini_contents(
    blocks: Sequence[IRBlock], *, model: str = ""
) -> list[dict[str, Any]]:
    """Project IR blocks onto Gemini ``contents`` (system instruction excluded)."""
    blocks = system_messages_as_user_text(blocks)
    inline_tool_images = _supports_multimodal_function_responses(model)
    contents: list[dict[str, Any]] = []
    role: str | None = None
    parts: list[dict[str, Any]] = []
    pending_signature: str | None = None

    def flush() -> None:
        nonlocal role, parts, pending_signature
        if pending_signature is not None:
            # A signature with no later part this turn (e.g. the trailing empty
            # part of a stream) goes back the way it came.
            parts.append({"text": "", "thoughtSignature": pending_signature})
            pending_signature = None
        if parts and role is not None:
            contents.append({"role": role, "parts": parts})
        role = None
        parts = []

    def switch(new_role: str) -> None:
        nonlocal role
        if role != new_role:
            flush()
            role = new_role

    def model_part(part: dict[str, Any]) -> None:
        nonlocal pending_signature
        switch("model")
        if pending_signature is not None:
            if "thoughtSignature" not in part:
                part["thoughtSignature"] = pending_signature
            else:
                parts.append({"text": "", "thoughtSignature": pending_signature})
            pending_signature = None
        parts.append(part)

    for block in blocks:
        match block:
            case IRUserTextBlock():
                switch("user")
                parts.append({"text": block.text})
            case IRImageBlock():
                switch("user")
                parts.append(_image_part(block))
            case IRThinkingBlock():
                if block.text:
                    part: dict[str, Any] = {"text": block.text, "thought": True}
                    if block.signature:
                        part["thoughtSignature"] = block.signature
                    model_part(part)
                elif block.signature:
                    switch("model")
                    if pending_signature is not None:
                        parts.append(
                            {"text": "", "thoughtSignature": pending_signature}
                        )
                    pending_signature = block.signature
            case IRAssistantTextBlock():
                model_part({"text": block.text})
            case IRToolCallBlock():
                call: dict[str, Any] = {"name": block.tool, "args": dict(block.input)}
                if not block.call_id.startswith(LOCAL_CALL_ID_PREFIX):
                    call["id"] = block.call_id
                model_part({"functionCall": call})
            case IRProviderBlock() if block.provider == PROVIDER:
                model_part(dict(block.raw))
            case IRToolResultBlock():
                switch("user")
                response_part, extra_parts = _function_response_part(
                    block, inline_images=inline_tool_images
                )
                parts.append(response_part)
                parts.extend(extra_parts)
            case _:
                # Refusals are rendered upstream; other providers' opaque
                # blocks mean nothing to Gemini.
                pass

    flush()
    _sign_unsigned_current_turn_calls(contents)
    return contents


def _sign_unsigned_current_turn_calls(contents: list[dict[str, Any]]) -> None:
    """Give each current-turn step whose function calls carry no signature the
    documented skip sentinel, so a gap in history isn't a hard 400.

    The current turn starts after the last user content holding anything other
    than function responses."""
    start = 0
    for index, content in enumerate(contents):
        if content.get("role") == "user" and any(
            "functionResponse" not in part for part in content.get("parts", [])
        ):
            start = index + 1
    for content in contents[start:]:
        if content.get("role") != "model":
            continue
        calls = [part for part in content["parts"] if "functionCall" in part]
        if calls and not any("thoughtSignature" in part for part in calls):
            calls[0]["thoughtSignature"] = SKIP_SIGNATURE_VALIDATOR


def _function_response_part(
    block: IRToolResultBlock, *, inline_images: bool
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    texts: list[str] = []
    images: list[dict[str, Any]] = []
    for content_block in block.content:
        match content_block:
            case IRToolTextBlock():
                texts.append(content_block.text)
            case IRImageBlock():
                images.append(_image_part(content_block))
    text = "".join(texts)
    if not text and images:
        text = f"[{len(images)} image(s) attached]"
    function_response: dict[str, Any] = {
        "name": block.tool,
        "response": {"error": text} if block.is_error else {"output": text},
    }
    if not block.call_id.startswith(LOCAL_CALL_ID_PREFIX):
        function_response["id"] = block.call_id
    extra: list[dict[str, Any]] = []
    if images:
        if inline_images:
            # Gemini 3+: multimodal function responses.
            function_response["parts"] = images
        else:
            extra.append({"text": f"[Image output from tool call {block.call_id}]"})
            extra.extend(images)
    return {"functionResponse": function_response}, extra


def _supports_multimodal_function_responses(model: str) -> bool:
    """Gemini 3 and later accept images inside ``functionResponse.parts``;
    older models get them as user parts after the response."""
    name = model.removeprefix("models/")
    return not name.startswith(("gemini-1", "gemini-2"))


def _image_part(block: IRImageBlock) -> dict[str, Any]:
    match block.source:
        case IRImageBase64Source():
            return {
                "inlineData": {
                    "mimeType": block.source.media_type,
                    "data": block.source.data,
                }
            }
        case IRImageURLSource():
            mime_type = mimetypes.guess_type(block.source.url)[0] or "image/jpeg"
            return {"fileData": {"mimeType": mime_type, "fileUri": block.source.url}}
        case IRImageBlobSource():
            raise ValueError(
                "Blob image sources must be hydrated before provider rendering."
            )


def gemini_tool_schema(name: str, model: type[BaseModel]) -> dict[str, Any]:
    """A Gemini ``FunctionDeclaration`` with a JSON Schema for parameters."""
    desc_path = TOOL_DESCS_DIR / f"{name}.md"
    if desc_path.exists():
        description = desc_path.read_text().strip()
    else:
        description = (model.__doc__ or "").strip()

    schema = model.model_json_schema()
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            key: _clean_schema_property(value)
            for key, value in schema.get("properties", {}).items()
        },
    }
    required = schema.get("required")
    if required:
        parameters["required"] = list(required)
    defs = schema.get("$defs")
    if defs:
        parameters["$defs"] = _clean_schema_property(defs)
    return {
        "name": name,
        "description": description,
        "parametersJsonSchema": parameters,
    }


def _is_thinking_rejection(exc: GeminiAPIError) -> bool:
    text = _error_text(exc)
    return "thinking" in text or "include_thoughts" in text or "includethoughts" in text


def _is_output_limit_rejection(exc: GeminiAPIError) -> bool:
    text = _error_text(exc)
    return (
        "max_output_tokens" in text
        or "maxoutputtokens" in text
        or "output token" in text
    )


def _error_text(exc: GeminiAPIError) -> str:
    try:
        body = json.dumps(exc.body) if exc.body is not None else ""
    except (TypeError, ValueError):
        body = str(exc.body)
    return f"{exc.message} {body}".lower()


def _retry_delay_seconds(exc: GeminiAPIError, attempt: int) -> float:
    """Honor the API's ``RetryInfo.retryDelay`` (e.g. ``"12s"``), else back off."""
    delay = float(2**attempt)
    error = exc.body.get("error") if isinstance(exc.body, dict) else None
    details = error.get("details") if isinstance(error, dict) else None
    for detail in details or []:
        if isinstance(detail, dict) and "retryDelay" in detail:
            raw = str(detail["retryDelay"]).strip().removesuffix("s")
            with suppress(ValueError):
                delay = float(raw)
    return max(0.0, min(delay, RATE_LIMIT_MAX_DELAY_SECONDS))


# --- Response helpers ---


async def _iter_sse_payloads(response: httpx.Response) -> AsyncIterator[dict[str, Any]]:
    """Yield the JSON payload of each server-sent event."""
    data_lines: list[str] = []
    async for line in response.aiter_lines():
        if not line.strip():
            if data_lines:
                payload = _parse_event_data(data_lines)
                data_lines = []
                if payload is not None:
                    yield payload
            continue
        if line.startswith(":"):
            continue
        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
    if data_lines:
        payload = _parse_event_data(data_lines)
        if payload is not None:
            yield payload


def _parse_event_data(lines: list[str]) -> dict[str, Any] | None:
    raw = "\n".join(lines).strip()
    if not raw or raw == "[DONE]":
        return None
    payload = json.loads(raw)
    return payload if isinstance(payload, dict) else None


def _json_or_none(raw: bytes) -> Any:
    try:
        return json.loads(raw)
    except (ValueError, TypeError):
        return None


def _is_signature_only(block: IRBlock) -> bool:
    return (
        isinstance(block, IRThinkingBlock) and not block.text and bool(block.signature)
    )


def _tool_call_block(function_call: Any) -> IRToolCallBlock:
    if not isinstance(function_call, dict):
        function_call = {}
    args = function_call.get("args")
    if args is None:
        tool_input: dict[str, Any] = {}
    elif isinstance(args, dict):
        tool_input = args
    else:
        tool_input = {"_non_object_arguments": args}
    call_id = function_call.get("id")
    return IRToolCallBlock(
        call_id=str(call_id)
        if call_id
        else f"{LOCAL_CALL_ID_PREFIX}{uuid4().hex[:24]}",
        tool=str(function_call.get("name") or ""),
        input=tool_input,
    )


def _normalize_usage(hops: Sequence[dict[str, Any]]) -> IRUsage:
    """Fold per-hop ``usageMetadata`` into one IRUsage.

    Each long-decode hop re-reads everything generated before it, so summing
    prompt counts would report a context far larger than the real one. Input
    is the first hop's prompt (``initialPromptTokenCount`` when given); output
    is every hop's visible + thinking tokens."""
    first = hops[0]
    prompt = int(
        first.get("initialPromptTokenCount") or first.get("promptTokenCount") or 0
    )
    cached = min(int(first.get("cachedContentTokenCount") or 0), prompt)
    output = sum(
        int(hop.get("candidatesTokenCount") or 0)
        + int(hop.get("thoughtsTokenCount") or 0)
        for hop in hops
    )
    return IRUsage(
        input_tokens=prompt - cached,
        output_tokens=output,
        cache_read_tokens=cached,
        cache_create_tokens=0,
    )


def _api_key_from_env() -> str | None:
    for name in API_KEY_ENV_VARS:
        value = os.environ.get(name)
        if value:
            return value
    return None
