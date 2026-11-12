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
from spellbook.ir_types import IRAssistantTextBlock, IRGeneration, IRUserTextBlock
from spellbook.round_lifecycle import RoundLifecycle
from spellbook.server_clearing import ServerToolClearing
from spellbook.surface_builder import RequestSurfaceBuilder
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


# --- never send the warning request -----------------------------------------------


def _trigger_keep(edit: dict[str, Any]) -> tuple[int, int]:
    return edit["trigger"]["value"], edit["keep"]["value"]


def test_edit_shifts_by_one_only_at_the_warning_state() -> None:
    clearing = ServerToolClearing()  # T=20, K=8
    assert _trigger_keep(clearing.edit(19)) == (20, 8)
    assert _trigger_keep(clearing.edit(20)) == (21, 9)  # uncleared 20 == T
    assert _trigger_keep(clearing.edit(21)) == (20, 8)
    assert _trigger_keep(clearing.edit(33)) == (21, 9)  # next cycle: 33 - 13 == T
    assert _trigger_keep(clearing.edit()) == (20, 8)


@pytest.mark.parametrize(("trigger", "keep"), [(20, 8), (12, 8), (30, 3), (5, 4)])
def test_shift_clears_the_identical_set_and_never_warns(
    trigger: int, keep: int
) -> None:
    clearing = ServerToolClearing(trigger=trigger, keep=keep)
    shifted = ServerToolClearing(trigger=trigger + 1, keep=keep + 1)
    warning_states = [m for m in range(0, 400) if clearing.warns(m)]
    assert warning_states  # every cycle passes through one
    for m in warning_states:
        assert shifted.cleared_count(m) == clearing.cleared_count(m)
        assert not shifted.warns(m)


def test_backend_shifts_the_warning_request_without_moving_the_frontier() -> None:
    backend = AnthropicBackend(
        client=cast(AsyncAnthropic, SimpleNamespace()),
        server_tool_clearing=ServerToolClearing(),
    )

    def surface(rounds: int) -> RequestSurface:
        return backend.build_request_surface(
            model="claude-opus-5-5",
            system="s",
            blocks=_rounds(rounds),
            tools=[],
            max_output_tokens=1024,
            effort="high",
        )

    at_warning = cast(dict[str, Any], surface(33).context_management)["edits"][0]
    before = cast(dict[str, Any], surface(32).context_management)["edits"][0]
    assert _trigger_keep(at_warning) == (21, 9)
    assert _trigger_keep(before) == (20, 8)
    # Same cleared set => same parked breakpoint (on c013) both times.
    for rounds in (32, 33):
        marked = [
            part["id"]
            for message in cast(list[Any], surface(rounds).messages)
            for part in message["content"]
            if isinstance(part, dict)
            and part.get("type") == "tool_use"
            and "cache_control" in part
        ]
        assert marked == ["c013"]


# --- opaque 400 retry (defense in depth) ---------------------------------------------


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
