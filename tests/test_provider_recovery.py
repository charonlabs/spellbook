from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

from anthropic import AsyncAnthropic
import pytest

from spellbook.backends.anthropic import (
    DROP_MISMATCHED_THINKING,
    THINKING_BINDING_BETA,
    AnthropicBackend,
)
from spellbook.backends.model_backend import (
    ModelBackend,
    ProviderRecovery,
    RequestSurface,
    sticky_recovery_keys,
)
from spellbook.cancel_token import CancelToken
from spellbook.config import SpellbookConfig
from spellbook.generator import Generator
from spellbook.ir_types import (
    IRAssistantTextBlock,
    IRGeneration,
    IRRuntimeConfigRecord,
    IRUserTextBlock,
)
from spellbook.round_lifecycle import RoundLifecycle
from spellbook.session_manager import SessionManager
from spellbook.surface_builder import RequestSurfaceBuilder

MISMATCH = (
    "messages.1.content.0: Invalid `signature` in `thinking` block. The block is "
    "bound to a different conversation. Remove the block, or set "
    '`thinking.block_binding.prefix_mismatch_behavior` to "drop_block".'
)


class _APIStatusError(Exception):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body = {"error": {"type": "invalid_request_error", "message": message}}
        self.request_id = "req_test"


_APIStatusError.__name__ = "APIStatusError"


def _backend() -> AnthropicBackend:
    return AnthropicBackend(client=cast(AsyncAnthropic, SimpleNamespace()))


def _surface(backend: AnthropicBackend) -> RequestSurface:
    return backend.build_request_surface(
        model="claude-mythos-5-2",
        system="s",
        blocks=[IRUserTextBlock(text="hi", origin="human")],
        tools=[],
        max_output_tokens=1024,
        effort="high",
    )


# --- Anthropic recovery rules ----------------------------------------------


def test_prefix_mismatch_400_recovers_with_drop_block_and_sticks() -> None:
    backend = _backend()
    surface = _surface(backend)
    assert "block_binding" not in (surface.thinking or {})

    recovery = backend.recover_from_error(surface, _APIStatusError(400, MISMATCH))
    assert recovery is not None
    assert recovery.sticky_key == DROP_MISMATCHED_THINKING
    assert recovery.surface.thinking == {
        "type": "adaptive",
        "display": "summarized",
        "block_binding": {"prefix_mismatch_behavior": "drop_block"},
    }
    assert THINKING_BINDING_BETA in recovery.surface.betas
    assert recovery.disclosure and "reasoning traces" in recovery.disclosure
    # Every later request carries the fix too.
    later = _surface(backend)
    assert later.thinking is not None
    assert later.thinking["block_binding"] == {"prefix_mismatch_behavior": "drop_block"}


@pytest.mark.parametrize(
    "exc",
    [
        _APIStatusError(400, "messages: something else entirely"),
        _APIStatusError(500, MISMATCH),
        ValueError(MISMATCH),
    ],
)
def test_unrelated_errors_get_no_recovery(exc: BaseException) -> None:
    backend = _backend()
    assert backend.recover_from_error(_surface(backend), exc) is None


def test_no_recovery_when_already_dropping_or_not_adaptive() -> None:
    backend = _backend()
    surface = _surface(backend)
    dropping = RequestSurface(
        model=surface.model,
        thinking={
            "type": "adaptive",
            "block_binding": {"prefix_mismatch_behavior": "drop_block"},
        },
    )
    enabled = RequestSurface(model=surface.model, thinking={"type": "enabled"})
    err = _APIStatusError(400, MISMATCH)
    assert backend.recover_from_error(dropping, err) is None
    assert backend.recover_from_error(enabled, err) is None


def test_restore_recoveries_reapplies_known_keys_only() -> None:
    backend = _backend()
    backend.restore_recoveries(["some_other_key"])
    assert "block_binding" not in (_surface(backend).thinking or {})
    backend.restore_recoveries([DROP_MISMATCHED_THINKING])
    assert (_surface(backend).thinking or {})["block_binding"] == {
        "prefix_mismatch_behavior": "drop_block"
    }


def test_sticky_recovery_keys_latest_value_wins() -> None:
    def rec(namespace: Any, updates: dict[str, Any]) -> IRRuntimeConfigRecord:
        return IRRuntimeConfigRecord(
            session_id="s",
            namespace=namespace,
            updates=updates,
            effective=updates,
            source="runtime",
            turn=0,
            turn_id="",
        )

    records = [
        rec("provider_recovery", {"a": True, "b": True}),
        rec("hearth", {"a": False}),
        rec("provider_recovery", {"b": False}),
    ]
    assert sticky_recovery_keys(records) == ["a"]


# --- generator one-shot retry ------------------------------------------------


class _Stream:
    def __init__(self, outcome: IRGeneration | BaseException) -> None:
        self._outcome = outcome

    async def __aenter__(self) -> "_Stream":
        if isinstance(self._outcome, BaseException):
            raise self._outcome
        return self

    async def __aexit__(self, *exc: Any) -> None:
        return None

    def __aiter__(self) -> "_Stream":
        return self

    async def __anext__(self) -> Any:
        raise StopAsyncIteration

    async def get_final_response(self) -> IRGeneration:
        assert isinstance(self._outcome, IRGeneration)
        return self._outcome


class _RecoveringBackend:
    def __init__(self, outcomes: list[IRGeneration | BaseException]) -> None:
        self._outcomes = outcomes
        self.streamed: list[RequestSurface] = []

    def build_request_surface(self, **kwargs: Any) -> RequestSurface:
        return RequestSurface(model=kwargs["model"], thinking={"type": "adaptive"})

    def stream(self, surface: RequestSurface, cancel_token: CancelToken) -> _Stream:
        self.streamed.append(surface)
        return _Stream(self._outcomes.pop(0))

    def recover_from_error(
        self, surface: RequestSurface, exc: BaseException
    ) -> ProviderRecovery | None:
        if getattr(exc, "status_code", None) != 400:
            return None
        return ProviderRecovery(
            surface=RequestSurface(model=surface.model, thinking={"type": "recovered"}),
            reason="test",
            sticky_key="k",
        )


def _ok() -> IRGeneration:
    return IRGeneration(
        model="m",
        blocks=[IRAssistantTextBlock(text="ok")],
        stop_reason="end_turn",
        usage=None,
    )


def _generator(
    tmp_path: Path, backend: _RecoveringBackend, seen: list[Any]
) -> Generator:
    config = SpellbookConfig(cwd=tmp_path, model="m")
    builder = RequestSurfaceBuilder(
        model="m",
        system_provider=lambda: "s",
        tool_schemas=[],
        backend=cast(ModelBackend, backend),
    )
    return Generator(
        backend=cast(ModelBackend, backend),
        config=config,
        surface_builder=builder,
        on_recovery=seen.append,
    )


@pytest.mark.asyncio
async def test_generator_retries_once_with_recovered_surface(tmp_path: Path) -> None:
    backend = _RecoveringBackend([_APIStatusError(400, MISMATCH), _ok()])
    seen: list[Any] = []
    result = await _generator(tmp_path, backend, seen).run(
        [IRUserTextBlock(text="hi", origin="human")], CancelToken(), RoundLifecycle()
    )
    assert result.stop_reason == "end_turn"
    assert [s.thinking for s in backend.streamed] == [
        {"type": "adaptive"},
        {"type": "recovered"},
    ]
    assert [r.sticky_key for r in seen] == ["k"]


@pytest.mark.asyncio
async def test_generator_does_not_recover_twice(tmp_path: Path) -> None:
    backend = _RecoveringBackend(
        [_APIStatusError(400, MISMATCH), _APIStatusError(400, MISMATCH)]
    )
    seen: list[Any] = []
    with pytest.raises(_APIStatusError):
        await _generator(tmp_path, backend, seen).run(
            [IRUserTextBlock(text="hi", origin="human")],
            CancelToken(),
            RoundLifecycle(),
        )
    assert len(backend.streamed) == 2
    assert len(seen) == 1


# --- session: persist, disclose, restore -------------------------------------


class _FakeTokenCounter:
    async def count_block_content(self, block):
        return 1

    async def count_blocks(self, blocks):
        return len(blocks)

    async def count_frame(self):
        return 1

    async def count_surface(self, surface):
        return 1


class _SessionBackend:
    def __init__(self) -> None:
        self.restored: list[list[str]] = []

    def build_tool_schemas(self, registry):
        return []

    def build_token_counter(self, config, surface_builder):
        return _FakeTokenCounter()

    def restore_recoveries(self, keys):
        self.restored.append(list(keys))


@pytest.mark.asyncio
async def test_session_persists_discloses_and_restores_sticky_recovery(
    tmp_path: Path, monkeypatch
) -> None:
    transcript = tmp_path / "t.jsonl"
    first = _SessionBackend()
    monkeypatch.setattr("spellbook.session_manager.build_backend", lambda c: first)
    manager = await SessionManager.build(
        transcript_path=transcript,
        config=SpellbookConfig(model="claude-mythos-5-2", cwd=tmp_path),
    )
    assert first.restored == [[]]

    on_recovery = manager.generator._on_recovery
    assert on_recovery is not None
    on_recovery(
        ProviderRecovery(
            surface=RequestSurface(model="m"),
            reason="thinking_prefix_mismatch",
            sticky_key=DROP_MISMATCHED_THINKING,
            disclosure="told",
        )
    )
    pending = manager.homunculus._footer_c._pending
    assert pending["provider_recovery:thinking_prefix_mismatch"].text == "told"
    rows = [json.loads(line) for line in transcript.read_text().splitlines() if line]
    [record] = [r for r in rows if r.get("namespace") == "provider_recovery"]
    assert record["updates"] == {DROP_MISMATCHED_THINKING: True}
    assert record["source"] == "runtime"

    second = _SessionBackend()
    monkeypatch.setattr("spellbook.session_manager.build_backend", lambda c: second)
    await SessionManager.build(transcript_path=transcript)
    assert second.restored == [[DROP_MISMATCHED_THINKING]]
