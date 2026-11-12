from __future__ import annotations

import asyncio
import functools
import json
import queue
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import pytest

from spellbook import spelltrace
from spellbook.backends.model_backend import ModelBackend, RequestSurface
from spellbook.cancel_token import CancelToken
from spellbook.config import SpellbookConfig
from spellbook.generator import Generator
from spellbook.ir_types import (
    IRAssistantTextBlock,
    IRBlock,
    IRGeneration,
    IRStreamEvent,
    IRStreamTextDeltaEvent,
    IRToolCallBlock,
    IRUsage,
    IRUserTextBlock,
    StopReason,
)
from spellbook.round_lifecycle import RoundLifecycle
from spellbook.session_manager import SessionManager
from spellbook.surface_builder import RequestSurfaceBuilder
from spellbook.spelltrace import (
    CallTracer,
    TraceIdentity,
    TraceLineage,
    TraceWriter,
    build_call_tracer,
    decode_request,
)


class _Stream:
    def __init__(self, items: list[IRStreamEvent | BaseException], final: IRGeneration):
        self._items = list(items)
        self._final = final

    async def __aenter__(self) -> _Stream:
        return self

    async def __aexit__(self, *exc: Any) -> None:
        return None

    def __aiter__(self) -> _Stream:
        return self

    async def __anext__(self) -> IRStreamEvent:
        if not self._items:
            raise StopAsyncIteration
        item = self._items.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    async def get_final_response(self) -> IRGeneration:
        return self._final

    def get_current_response(self, *, stop_reason: StopReason) -> IRGeneration:
        return self._final.model_copy(update={"stop_reason": stop_reason})


class _Backend:
    provider = "fake"

    def __init__(self, streams: list[_Stream]) -> None:
        self._streams = list(streams)

    def build_request_surface(
        self,
        *,
        model: str,
        system: str | list[dict[str, Any]],
        blocks: Sequence[IRBlock],
        tools: list[dict[str, Any]],
        max_output_tokens: int,
        effort: str,
    ) -> RequestSurface:
        return RequestSurface(
            model=model,
            system=system,
            tools=tools,
            messages=[
                {"role": "user", "content": [{"type": "text", "text": "héllo ✨"}]}
            ],
            thinking={"type": "adaptive"},
            output_config={"effort": effort},
            max_output_tokens=max_output_tokens,
        )

    def stream(self, surface: RequestSurface, cancel_token: CancelToken) -> _Stream:
        return self._streams.pop(0)


class _Retryable(Exception):
    """Looks like an Anthropic overloaded error to the retry classifier."""

    status_code = 529
    type = "overloaded_error"


_Retryable.__name__ = "APIStatusError"


def _generation(stop_reason: StopReason = "tool_use") -> IRGeneration:
    return IRGeneration(
        model="claude-test",
        blocks=[
            IRAssistantTextBlock(text="ok"),
            IRToolCallBlock(call_id="c1", tool="Read", input={}),
        ],
        stop_reason=stop_reason,
        usage=IRUsage(
            input_tokens=11,
            output_tokens=7,
            cache_read_tokens=900,
            cache_create_tokens=40,
        ),
    )


def _identity(**overrides: Any) -> TraceIdentity:
    values: dict[str, Any] = {
        "entity": "wanderer",
        "session_id": "main_abc",
        "session_type": "main",
        "provider": "anthropic",
    }
    values.update(overrides)
    return TraceIdentity(**values)


def _generator(
    tmp_path: Path, backend: _Backend, tracer: CallTracer | None
) -> Generator:
    config = SpellbookConfig(cwd=tmp_path, model="claude-test", system_prompt="sys")
    builder = RequestSurfaceBuilder(
        model=config.model,
        system_provider=lambda: config.system_prompt,
        tool_schemas=[{"name": "Read"}],
        backend=cast(ModelBackend, backend),
        max_output_tokens=2048,
        effort="high",
    )

    async def _no_sleep(_delay: float) -> None:
        return None

    return Generator(
        backend=cast(ModelBackend, backend),
        config=config,
        surface_builder=builder,
        retry_jitter_seconds=lambda _d: 0.0,
        sleep=_no_sleep,
        tracer=tracer,
    )


def _rows(db: Path) -> list[sqlite3.Row]:
    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    try:
        return conn.execute("SELECT * FROM trace_calls ORDER BY id").fetchall()
    finally:
        conn.close()


@pytest.fixture
def writer(tmp_path: Path):
    w = TraceWriter(tmp_path / "pool" / "trace.db")
    yield w
    w.close()


def test_disabled_by_default_builds_nothing(tmp_path: Path) -> None:
    tracer = build_call_tracer(
        session_id="s",
        session_type="main",
        provider="anthropic",
        entity_name="e",
        transcript_path=tmp_path / "t.jsonl",
        fork_type=None,
        lineage=None,
        env={},
    )
    assert tracer is None
    assert not spelltrace.tracing_enabled({"SPELLTRACE": "0"})
    assert spelltrace.tracing_enabled({"SPELLTRACE": "1"})


def test_pool_path_env_override(tmp_path: Path) -> None:
    assert spelltrace.pool_path({}) == spelltrace.DEFAULT_POOL_PATH
    assert spelltrace.pool_path({"SPELLTRACE_DB": str(tmp_path / "x.db")}) == (
        tmp_path / "x.db"
    )


def test_fork_inherits_entity_and_parent_from_lineage(tmp_path: Path) -> None:
    db = tmp_path / "fork.db"
    tracer = build_call_tracer(
        session_id="quantum_x",
        session_type="quantum",
        provider="anthropic",
        entity_name=None,
        transcript_path=tmp_path / "forks" / "quantum_x" / "transcript.jsonl",
        fork_type="quantum",
        lineage=TraceLineage(entity="wanderer", session_id="main_abc"),
        env={"SPELLTRACE": "1", "SPELLTRACE_DB": str(db)},
    )
    assert tracer is not None
    assert tracer.identity.entity == "wanderer"
    assert tracer.identity.parent_session_id == "main_abc"
    assert tracer.identity.is_fork
    tracer.writer.close()


@pytest.mark.asyncio
async def test_generator_records_full_request_and_response(
    tmp_path: Path, writer: TraceWriter
) -> None:
    turn = {"idx": 4}
    tracer = CallTracer(
        identity=_identity(), writer=writer, turn_idx=lambda: turn["idx"]
    )
    backend = _Backend([_Stream([IRStreamTextDeltaEvent(text="o")], _generation())])
    gen = _generator(tmp_path, backend, tracer)

    result = await gen.run(
        [IRUserTextBlock(text="hi", origin="human")], CancelToken(), RoundLifecycle()
    )
    writer.flush()

    assert result.stop_reason == "tool_use"
    [row] = _rows(writer.path)
    assert row["entity"] == "wanderer"
    assert row["session_id"] == "main_abc"
    assert row["is_fork"] == 0
    assert row["seq"] == 1
    assert row["turn_idx"] == 4
    assert row["attempt"] == 1
    assert row["status"] == "ok"
    assert row["stop_reason"] == "tool_use"
    assert (row["input_tokens"], row["output_tokens"]) == (11, 7)
    assert (row["cache_read_tokens"], row["cache_write_tokens"]) == (900, 40)
    assert row["latency_ms"] >= 0
    assert row["first_event_ms"] is not None
    assert row["message_count"] == 1
    assert row["tool_count"] == 1

    request = decode_request(row["request_encoding"], row["request_blob"])
    assert request["system"] == "sys"
    assert request["tools"] == [{"name": "Read"}]
    assert request["messages"][0]["content"][0]["text"] == "héllo ✨"
    assert request["output_config"] == {"effort": "high"}
    assert request["max_output_tokens"] == 2048
    assert row["request_bytes"] == len(json.dumps(request, ensure_ascii=False).encode())

    meta = json.loads(row["response_meta"])
    assert meta["block_kinds"] == {"assistant_text": 1, "tool_call": 1}
    assert meta["tool_calls"] == ["Read"]


@pytest.mark.asyncio
async def test_each_retry_attempt_is_its_own_row(
    tmp_path: Path, writer: TraceWriter
) -> None:
    tracer = CallTracer(identity=_identity(), writer=writer)
    backend = _Backend(
        [
            _Stream([_Retryable("overloaded")], _generation()),
            _Stream([], _generation("end_turn")),
        ]
    )
    gen = _generator(tmp_path, backend, tracer)

    await gen.run(
        [IRUserTextBlock(text="hi", origin="human")], CancelToken(), RoundLifecycle()
    )
    writer.flush()

    first, second = _rows(writer.path)
    assert (first["attempt"], first["status"]) == (1, "error")
    assert "overloaded" in first["error"]
    assert json.loads(first["response_meta"])["status_code"] == 529
    assert (second["attempt"], second["status"], second["stop_reason"]) == (
        2,
        "ok",
        "end_turn",
    )
    assert (first["seq"], second["seq"]) == (1, 2)


@pytest.mark.asyncio
async def test_task_cancellation_closes_row_as_cancelled(
    tmp_path: Path, writer: TraceWriter
) -> None:
    tracer = CallTracer(identity=_identity(), writer=writer)
    backend = _Backend([_Stream([asyncio.CancelledError()], _generation())])
    gen = _generator(tmp_path, backend, tracer)

    with pytest.raises(asyncio.CancelledError):
        await gen.run(
            [IRUserTextBlock(text="hi", origin="human")],
            CancelToken(),
            RoundLifecycle(),
        )
    writer.flush()

    [row] = _rows(writer.path)
    assert row["status"] == "cancelled"


def test_seq_continues_across_writers_for_same_session(tmp_path: Path) -> None:
    db = tmp_path / "seq.db"
    surface = RequestSurface(model="m", messages=[])
    for _ in range(2):
        w = TraceWriter(db)
        CallTracer(identity=_identity(), writer=w).begin(surface, attempt=1)
        CallTracer(identity=_identity(session_id="other"), writer=w).begin(
            surface, attempt=1
        )
        w.close()
    by_session: dict[str, list[int]] = {}
    for row in _rows(db):
        by_session.setdefault(row["session_id"], []).append(row["seq"])
    assert by_session == {"main_abc": [1, 2], "other": [1, 2]}


def test_full_queue_drops_instead_of_blocking(tmp_path: Path) -> None:
    w = TraceWriter(tmp_path / "full.db")
    live_queue = w._queue  # noqa: SLF001
    # A full queue the writer thread isn't draining: submit must not block.
    stuck: queue.Queue[Any] = queue.Queue(maxsize=1)
    stuck.put_nowait(None)
    w._queue = stuck  # noqa: SLF001
    try:
        tracer = CallTracer(identity=_identity(), writer=w)
        call = tracer.begin(RequestSurface(model="m"), attempt=1)
        call.finish(_generation())
        assert w.dropped == 2
    finally:
        w._queue = live_queue  # noqa: SLF001
        w.close()
    assert not w.path.exists()  # dropped records never touched the pool


@pytest.mark.asyncio
async def test_session_manager_wires_tracer_only_when_enabled(
    tmp_path: Path, monkeypatch
) -> None:
    class _Dummy:
        def build_tool_schemas(self, registry: Any) -> list[dict[str, Any]]:  # noqa: ANN401
            return []

        def build_token_counter(self, config: Any, surface_builder: Any) -> Any:  # noqa: ANN401
            return object()

    monkeypatch.setattr(
        "spellbook.session_manager.build_backend", lambda config: _Dummy()
    )
    config = SpellbookConfig(
        model="claude-sonnet-4-6", cwd=tmp_path, chorus_entity_name="wanderer"
    )

    monkeypatch.delenv("SPELLTRACE", raising=False)
    off = await SessionManager.build(
        transcript_path=tmp_path / "off.jsonl", config=config
    )
    assert off.generator._tracer is None  # noqa: SLF001

    monkeypatch.setenv("SPELLTRACE", "1")
    monkeypatch.setenv("SPELLTRACE_DB", str(tmp_path / "wired.db"))
    on = await SessionManager.build(
        transcript_path=tmp_path / "on.jsonl", config=config
    )
    tracer = on.generator._tracer  # noqa: SLF001
    assert tracer is not None
    assert tracer.identity.entity == "wanderer"
    assert tracer.identity.session_id == on.session_id
    assert not tracer.identity.is_fork

    fork_builder = on.homunculus._fork_runner._build_session  # noqa: SLF001
    assert isinstance(fork_builder, functools.partial)
    assert fork_builder.keywords["trace_lineage"] == TraceLineage(
        entity="wanderer", session_id=on.session_id
    )
    tracer.writer.close()


def test_entity_falls_back_to_session_directory(tmp_path: Path) -> None:
    env = {"SPELLTRACE": "1", "SPELLTRACE_DB": str(tmp_path / "e.db")}
    tracer = build_call_tracer(
        session_id="s",
        session_type="main",
        provider="anthropic",
        entity_name=None,
        transcript_path=Path("/x/sessions/meta-claude/transcript.jsonl"),
        fork_type=None,
        lineage=None,
        env=env,
    )
    assert tracer is not None
    assert tracer.identity.entity == "meta-claude"
    tracer.writer.close()


@pytest.mark.asyncio
async def test_input_transformations_land_in_response_meta(
    tmp_path: Path, writer: TraceWriter
) -> None:
    from spellbook.ir_types import IRInputTransformation

    tracer = CallTracer(identity=_identity(), writer=writer, turn_idx=lambda: 1)
    final = _generation().model_copy(
        update={
            "input_transformations": [
                IRInputTransformation(
                    type="thinking_mismatch_allowed",
                    path="messages.1.content.0",
                    reason="prefix_binding_mismatch",
                )
            ]
        }
    )
    backend = _Backend([_Stream([IRStreamTextDeltaEvent(text="o")], final)])
    gen = _generator(tmp_path, backend, tracer)
    await gen.run(
        [IRUserTextBlock(text="hi", origin="human")], CancelToken(), RoundLifecycle()
    )
    writer.flush()

    [row] = _rows(writer.path)
    meta = json.loads(row["response_meta"])
    assert meta["input_transformations"] == [
        {
            "type": "thinking_mismatch_allowed",
            "path": "messages.1.content.0",
            "reason": "prefix_binding_mismatch",
        }
    ]
    assert json.loads(row["request_meta"])["betas"] == []


@pytest.mark.asyncio
async def test_clean_response_meta_has_no_transformations_key(
    tmp_path: Path, writer: TraceWriter
) -> None:
    tracer = CallTracer(identity=_identity(), writer=writer, turn_idx=lambda: 1)
    backend = _Backend([_Stream([IRStreamTextDeltaEvent(text="o")], _generation())])
    gen = _generator(tmp_path, backend, tracer)
    await gen.run(
        [IRUserTextBlock(text="hi", origin="human")], CancelToken(), RoundLifecycle()
    )
    writer.flush()
    [row] = _rows(writer.path)
    assert "input_transformations" not in json.loads(row["response_meta"])
