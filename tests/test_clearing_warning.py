from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

from anthropic import AsyncAnthropic
import pytest

from spellbook.backends.anthropic import AnthropicBackend
from spellbook.backends.model_backend import ModelBackend, RequestSurface
from spellbook.cancel_token import CancelToken
from spellbook.config import SpellbookConfig
from spellbook.generator import Generator
from spellbook.ir_types import (
    IRAssistantTextBlock,
    IRExecution,
    IRGeneration,
    IRToolCallBlock,
    IRToolResultBlock,
    IRToolTextBlock,
    IRUserTextBlock,
)
from spellbook.round_lifecycle import RoundLifecycle
from spellbook.server_clearing import ServerToolClearing
from spellbook.surface_builder import RequestSurfaceBuilder
from tests.test_prefix_epoch import _homunculus, _pending_footer_text, _rehydrated
from tests.test_provider_recovery import _APIStatusError, _Stream
from tests.test_server_clearing import _rounds

P3_QUOTE = (
    "All but the 7 most recent function calls and results will be cleared from "
    "your context soon. Make sure to write down any information you might need to "
    "remember for the future before that happens, ONLY if you have not done so "
    "already"
)


def test_expected_warning_matches_the_probe_quote_verbatim() -> None:
    assert ServerToolClearing().expected_warning() == P3_QUOTE


async def _execute_round(tmp_path: Path, rounds_before: int):
    blocks = _rounds(rounds_before)
    pending_call = IRToolCallBlock(call_id="cnext", tool="Read", input={})
    homunculus, _ = _homunculus(tmp_path)
    homunculus._server_tool_clearing = ServerToolClearing()
    await homunculus.rehydrate(_rehydrated(tmp_path, [*blocks, pending_call]))
    homunculus.start_epochs()
    await homunculus.integrate_execution(
        IRExecution(
            blocks=[
                IRToolResultBlock(
                    call_id="cnext", tool="Read", content=[IRToolTextBlock(text="r")]
                )
            ]
        )
    )
    return homunculus


@pytest.mark.asyncio
async def test_note_rides_with_the_request_that_carries_the_warning(
    tmp_path: Path,
) -> None:
    homunculus = await _execute_round(tmp_path, rounds_before=19)  # next request: M=20
    text = _pending_footer_text(homunculus, "server_clearing_warning")
    assert text is not None
    assert P3_QUOTE in text
    assert "needn't act" in text


@pytest.mark.asyncio
async def test_no_note_one_request_early(tmp_path: Path) -> None:
    homunculus = await _execute_round(tmp_path, rounds_before=18)  # next request: M=19
    assert _pending_footer_text(homunculus, "server_clearing_warning") is None


# --- opaque 400 retry --------------------------------------------------------------


def _surface() -> RequestSurface:
    return RequestSurface(model="claude-opus-5-5", thinking={"type": "adaptive"})


def test_opaque_invalid_request_gets_one_delayed_retry() -> None:
    backend = AnthropicBackend(client=cast(AsyncAnthropic, SimpleNamespace()))
    surface = _surface()
    recovery = backend.recover_from_error(
        surface, _APIStatusError(400, "Invalid request data")
    )
    assert recovery is not None
    assert recovery.surface is surface
    assert recovery.sticky_key is None and recovery.disclosure is None
    assert recovery.retry_after_seconds == 1.0
    assert (
        backend.recover_from_error(
            surface, _APIStatusError(400, "Invalid request data: tools.0")
        )
        is None
    )


class _Backend:
    def __init__(self, outcomes: list[Any]) -> None:
        self._outcomes = outcomes
        self._inner = AnthropicBackend(client=cast(AsyncAnthropic, SimpleNamespace()))

    def build_request_surface(self, **kwargs: Any) -> RequestSurface:
        return _surface()

    def stream(self, surface: RequestSurface, cancel_token: CancelToken) -> _Stream:
        return _Stream(self._outcomes.pop(0))

    def recover_from_error(self, surface, exc):
        return self._inner.recover_from_error(surface, exc)


@pytest.mark.asyncio
async def test_generator_waits_then_retries_the_opaque_400(tmp_path: Path) -> None:
    ok = IRGeneration(
        model="m",
        blocks=[IRAssistantTextBlock(text="ok")],
        stop_reason="end_turn",
        usage=None,
    )
    backend = _Backend([_APIStatusError(400, "Invalid request data"), ok])
    slept: list[float] = []

    async def _sleep(delay: float) -> None:
        slept.append(delay)

    generator = Generator(
        backend=cast(ModelBackend, backend),
        config=SpellbookConfig(cwd=tmp_path, model="m"),
        surface_builder=RequestSurfaceBuilder(
            model="m",
            system_provider=lambda: "s",
            tool_schemas=[],
            backend=cast(ModelBackend, backend),
        ),
        sleep=_sleep,
    )
    result = await generator.run(
        [IRUserTextBlock(text="hi", origin="human")], CancelToken(), RoundLifecycle()
    )
    assert result.stop_reason == "end_turn"
    assert slept == [1.0]
