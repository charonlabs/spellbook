"""SpellTrace: a wire trace of every outbound model request.

Observational only. When ``SPELLTRACE=1`` is set, every API call the
``Generator`` makes is recorded to a shared SQLite pool — the full request
surface (system, tools, messages exactly as handed to the provider, request
knobs) plus, once the call returns, its usage, stop reason and latency. A
separate consumer (the SpellTrace web UI) drains the pool and diffs turns.

Contract with the entity: invisible. No transcript records, no tool surface,
no context cost. Contract with the loop: never block. The loop thread only
does a ``put_nowait`` onto a bounded queue; JSON encoding, compression and
SQLite I/O happen on one daemon writer thread per process. If the writer
falls behind, records are dropped (and counted) rather than stalling a turn.
When tracing is off, nothing here is constructed: no thread, no file.

Pool schema (``PRAGMA user_version`` = ``SCHEMA_VERSION``), one table:

``trace_calls`` — one row per API attempt (retries are separate rows).
  Spellbook INSERTs at request time and UPDATEs the ``response_*`` /
  ``completed_*`` columns of the same row when the call ends. Consumers own
  ``consumed_at`` and pruning; Spellbook never reads or deletes rows.

``request_blob`` is zlib-compressed UTF-8 JSON (``request_encoding`` =
``"zlib+json"``) of::

    {"model", "system", "tools", "messages", "thinking",
     "output_config", "cache_control", "max_output_tokens"}

i.e. the ``RequestSurface`` the backend streams from. For Anthropic that is
the request body verbatim; OpenAI/local backends only rename fields
(``instructions``/``input``, system-as-first-message) on the way out.
"""

from __future__ import annotations

import asyncio
import atexit
import hashlib
import json
import logging
import os
import queue
import sqlite3
import threading
import time
import zlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable
from uuid import uuid4

if TYPE_CHECKING:
    from .backends.model_backend import RequestSurface
    from .ir_types import IRGeneration

logger = logging.getLogger(__name__)

SPELLTRACE_ENV = "SPELLTRACE"
SPELLTRACE_DB_ENV = "SPELLTRACE_DB"
DEFAULT_POOL_PATH = Path.home() / ".spellbook" / "spelltrace.db"
SCHEMA_VERSION = 1
REQUEST_ENCODING = "zlib+json"

_QUEUE_MAX = 512
_TRUTHY = {"1", "true", "yes", "on"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS trace_calls (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    call_id             TEXT NOT NULL UNIQUE,
    entity              TEXT NOT NULL,
    session_id          TEXT NOT NULL,
    session_type        TEXT NOT NULL,
    is_fork             INTEGER NOT NULL,
    fork_type           TEXT,
    parent_session_id   TEXT,
    transcript_path     TEXT,
    pid                 INTEGER NOT NULL,
    seq                 INTEGER NOT NULL,
    turn_idx            INTEGER,
    attempt             INTEGER NOT NULL,
    provider            TEXT NOT NULL,
    model               TEXT NOT NULL,
    max_output_tokens   INTEGER,
    request_meta        TEXT NOT NULL,
    message_count       INTEGER NOT NULL,
    tool_count          INTEGER NOT NULL,
    system_sha256       TEXT,
    tools_sha256        TEXT,
    request_bytes       INTEGER NOT NULL,
    request_encoding    TEXT NOT NULL,
    request_blob        BLOB NOT NULL,
    started_at          TEXT NOT NULL,
    started_at_unix     REAL NOT NULL,
    completed_at        TEXT,
    completed_at_unix   REAL,
    latency_ms          REAL,
    first_event_ms      REAL,
    status              TEXT NOT NULL DEFAULT 'pending',
    stop_reason         TEXT,
    input_tokens        INTEGER,
    output_tokens       INTEGER,
    cache_read_tokens   INTEGER,
    cache_write_tokens  INTEGER,
    response_meta       TEXT,
    error               TEXT,
    consumed_at         REAL
);
CREATE INDEX IF NOT EXISTS trace_calls_session ON trace_calls(session_id, id);
CREATE INDEX IF NOT EXISTS trace_calls_entity ON trace_calls(entity, id);
CREATE INDEX IF NOT EXISTS trace_calls_consumed ON trace_calls(consumed_at);
"""


def tracing_enabled(env: dict[str, str] | None = None) -> bool:
    source = os.environ if env is None else env
    return source.get(SPELLTRACE_ENV, "").strip().lower() in _TRUTHY


def pool_path(env: dict[str, str] | None = None) -> Path:
    source = os.environ if env is None else env
    raw = source.get(SPELLTRACE_DB_ENV, "").strip()
    return Path(raw).expanduser() if raw else DEFAULT_POOL_PATH


def open_pool(path: Path) -> sqlite3.Connection:
    """Open (creating if needed) a pool database with the shared schema."""
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=10.0, isolation_level=None)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA busy_timeout=10000")
    conn.executescript(SCHEMA)
    conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
    return conn


@dataclass(frozen=True, slots=True)
class TraceLineage:
    """What a fork needs to know about the session that spawned it."""

    entity: str
    session_id: str


@dataclass(frozen=True, slots=True)
class TraceIdentity:
    entity: str
    session_id: str
    session_type: str
    provider: str
    fork_type: str | None = None
    parent_session_id: str | None = None
    transcript_path: str | None = None

    @property
    def is_fork(self) -> bool:
        return self.fork_type is not None

    @property
    def lineage(self) -> TraceLineage:
        return TraceLineage(entity=self.entity, session_id=self.session_id)


@dataclass(slots=True)
class _Insert:
    call_id: str
    identity: TraceIdentity
    turn_idx: int | None
    attempt: int
    surface: RequestSurface
    started_at: datetime
    started_at_unix: float


@dataclass(slots=True)
class _Complete:
    call_id: str
    session_id: str
    completed_at: datetime
    completed_at_unix: float
    latency_ms: float
    first_event_ms: float | None
    status: str
    stop_reason: str | None = None
    usage: dict[str, int] | None = None
    response_meta: dict[str, Any] | None = None
    error: str | None = None


class TraceWriter:
    """Process-wide background writer. One per pool path."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.dropped = 0
        self._queue: queue.Queue[_Insert | _Complete | None] = queue.Queue(
            maxsize=_QUEUE_MAX
        )
        # call_ids whose INSERT was dropped; their completion is dropped too.
        self._dropped_calls: set[str] = set()
        self._seq: dict[str, int] = {}
        self._thread = threading.Thread(
            target=self._run, name="spelltrace-writer", daemon=True
        )
        self._thread.start()
        atexit.register(self.close)

    def submit(self, item: _Insert | _Complete) -> bool:
        try:
            self._queue.put_nowait(item)
            return True
        except queue.Full:
            self.dropped += 1
            if isinstance(item, _Insert):
                self._dropped_calls.add(item.call_id)
            if self.dropped == 1 or self.dropped % 100 == 0:
                logger.warning(
                    "spelltrace.queue_full dropped=%s path=%s", self.dropped, self.path
                )
            return False

    def flush(self, timeout: float = 5.0) -> None:
        """Block until everything queued so far is written (tests, shutdown)."""
        deadline = time.monotonic() + timeout
        while self._queue.unfinished_tasks and time.monotonic() < deadline:
            time.sleep(0.005)

    def close(self, timeout: float = 5.0) -> None:
        if not self._thread.is_alive():
            return
        self.flush(timeout)
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            return
        self._thread.join(timeout)

    # --- writer thread ---

    def _run(self) -> None:
        conn: sqlite3.Connection | None = None
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                if conn is None:
                    conn = open_pool(self.path)
                if isinstance(item, _Insert):
                    self._write_insert(conn, item)
                elif item.call_id in self._dropped_calls:
                    self._dropped_calls.discard(item.call_id)
                else:
                    self._write_complete(conn, item)
            except Exception:
                logger.exception("spelltrace.write_failed path=%s", self.path)
            finally:
                self._queue.task_done()

    def _next_seq(self, conn: sqlite3.Connection, session_id: str) -> int:
        current = self._seq.get(session_id)
        if current is None:
            row = conn.execute(
                "SELECT MAX(seq) FROM trace_calls WHERE session_id = ?", (session_id,)
            ).fetchone()
            current = row[0] if row and row[0] is not None else 0
        current += 1
        self._seq[session_id] = current
        return current

    def _write_insert(self, conn: sqlite3.Connection, item: _Insert) -> None:
        surface = item.surface
        identity = item.identity
        request = {
            "model": surface.model,
            "system": surface.system,
            "tools": surface.tools,
            "messages": surface.messages,
            "thinking": surface.thinking,
            "output_config": surface.output_config,
            "cache_control": surface.cache_control,
            "max_output_tokens": surface.max_output_tokens,
            **(
                {"context_management": surface.context_management}
                if surface.context_management is not None
                else {}
            ),
        }
        raw = _dumps(request).encode("utf-8")
        request_meta = {
            "thinking": surface.thinking,
            "output_config": surface.output_config,
            "cache_control": surface.cache_control,
            "betas": list(surface.betas),
            "context_management": surface.context_management,
            "max_output_tokens": surface.max_output_tokens,
        }
        conn.execute(
            """
            INSERT INTO trace_calls (
                call_id, entity, session_id, session_type, is_fork, fork_type,
                parent_session_id, transcript_path, pid, seq, turn_idx, attempt,
                provider, model, max_output_tokens, request_meta, message_count,
                tool_count, system_sha256, tools_sha256, request_bytes,
                request_encoding, request_blob, started_at, started_at_unix
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                item.call_id,
                identity.entity,
                identity.session_id,
                identity.session_type,
                int(identity.is_fork),
                identity.fork_type,
                identity.parent_session_id,
                identity.transcript_path,
                os.getpid(),
                self._next_seq(conn, identity.session_id),
                item.turn_idx,
                item.attempt,
                identity.provider,
                surface.model,
                surface.max_output_tokens,
                _dumps(request_meta),
                len(surface.messages),
                len(surface.tools),
                _sha256(surface.system) if surface.system is not None else None,
                _sha256(surface.tools),
                len(raw),
                REQUEST_ENCODING,
                zlib.compress(raw, 6),
                item.started_at.isoformat(),
                item.started_at_unix,
            ),
        )

    def _write_complete(self, conn: sqlite3.Connection, item: _Complete) -> None:
        usage = item.usage or {}
        conn.execute(
            """
            UPDATE trace_calls SET
                completed_at = ?, completed_at_unix = ?, latency_ms = ?,
                first_event_ms = ?, status = ?, stop_reason = ?,
                input_tokens = ?, output_tokens = ?, cache_read_tokens = ?,
                cache_write_tokens = ?, response_meta = ?, error = ?
            WHERE call_id = ?
            """,
            (
                item.completed_at.isoformat(),
                item.completed_at_unix,
                item.latency_ms,
                item.first_event_ms,
                item.status,
                item.stop_reason,
                usage.get("input_tokens"),
                usage.get("output_tokens"),
                usage.get("cache_read_tokens"),
                usage.get("cache_write_tokens"),
                _dumps(item.response_meta) if item.response_meta is not None else None,
                item.error,
                item.call_id,
            ),
        )


_writers: dict[Path, TraceWriter] = {}
_writers_lock = threading.Lock()


def _writer_for(path: Path) -> TraceWriter:
    resolved = path.expanduser().resolve()
    with _writers_lock:
        writer = _writers.get(resolved)
        if writer is None:
            writer = TraceWriter(resolved)
            _writers[resolved] = writer
            logger.info("spelltrace.enabled path=%s", resolved)
        return writer


@dataclass(slots=True)
class TraceCall:
    """Handle for one in-flight API attempt."""

    _tracer: CallTracer
    call_id: str
    _started_mono: float
    _first_event_mono: float | None = None
    _finished: bool = field(default=False)

    def mark_first_event(self) -> None:
        if self._first_event_mono is None:
            self._first_event_mono = time.monotonic()

    def finish(self, generation: IRGeneration) -> None:
        try:
            self._finish(generation)
        except Exception:
            logger.exception("spelltrace.finish_failed call_id=%s", self.call_id)

    def fail(self, exc: BaseException) -> None:
        try:
            self._fail(exc)
        except Exception:
            logger.exception("spelltrace.fail_failed call_id=%s", self.call_id)

    def _finish(self, generation: IRGeneration) -> None:
        usage = generation.usage
        kinds: dict[str, int] = {}
        for block in generation.blocks:
            kind = str(getattr(block, "type", type(block).__name__))
            kinds[kind] = kinds.get(kind, 0) + 1
        self._complete(
            status="cancelled" if generation.stop_reason == "cancelled" else "ok",
            stop_reason=generation.stop_reason,
            usage=None
            if usage is None
            else {
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "cache_read_tokens": usage.cache_read_tokens,
                "cache_write_tokens": usage.cache_create_tokens,
            },
            response_meta={
                "model": generation.model,
                "block_kinds": kinds,
                "tool_calls": [call.tool for call in generation.tool_calls],
                **(
                    {
                        "input_transformations": [
                            item.model_dump(exclude_none=True)
                            for item in generation.input_transformations
                        ]
                    }
                    if generation.input_transformations
                    else {}
                ),
                **(
                    {
                        "context_edits": [
                            item.model_dump(exclude_none=True)
                            for item in generation.context_edits
                        ]
                    }
                    if generation.context_edits
                    else {}
                ),
            },
        )

    def _fail(self, exc: BaseException) -> None:
        self._complete(
            status="cancelled" if isinstance(exc, asyncio.CancelledError) else "error",
            error=f"{type(exc).__name__}: {exc}"[:4000],
            response_meta={
                "status_code": getattr(exc, "status_code", None),
                "request_id": getattr(exc, "request_id", None),
            },
        )

    def _complete(
        self,
        *,
        status: str,
        stop_reason: str | None = None,
        usage: dict[str, int] | None = None,
        response_meta: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        if self._finished:
            return
        self._finished = True
        now_mono = time.monotonic()
        self._tracer.writer.submit(
            _Complete(
                call_id=self.call_id,
                session_id=self._tracer.identity.session_id,
                completed_at=datetime.now(timezone.utc),
                completed_at_unix=time.time(),
                latency_ms=(now_mono - self._started_mono) * 1000.0,
                first_event_ms=None
                if self._first_event_mono is None
                else (self._first_event_mono - self._started_mono) * 1000.0,
                status=status,
                stop_reason=stop_reason,
                usage=usage,
                response_meta=response_meta,
                error=error,
            )
        )


class CallTracer:
    """Per-session tracer handed to the ``Generator``."""

    def __init__(
        self,
        *,
        identity: TraceIdentity,
        writer: TraceWriter,
        turn_idx: Callable[[], int | None] | None = None,
    ) -> None:
        self.identity = identity
        self.writer = writer
        self._turn_idx = turn_idx

    def begin(self, surface: RequestSurface, *, attempt: int) -> TraceCall:
        call_id = uuid4().hex
        turn_idx: int | None = None
        if self._turn_idx is not None:
            try:
                turn_idx = self._turn_idx()
            except Exception:
                turn_idx = None
        try:
            self.writer.submit(
                _Insert(
                    call_id=call_id,
                    identity=self.identity,
                    turn_idx=turn_idx,
                    attempt=attempt,
                    surface=surface,
                    started_at=datetime.now(timezone.utc),
                    started_at_unix=time.time(),
                )
            )
        except Exception:
            logger.exception(
                "spelltrace.begin_failed session=%s", self.identity.session_id
            )
        return TraceCall(_tracer=self, call_id=call_id, _started_mono=time.monotonic())


def build_call_tracer(
    *,
    session_id: str,
    session_type: str,
    provider: str,
    entity_name: str | None,
    transcript_path: Path,
    fork_type: str | None,
    lineage: TraceLineage | None,
    turn_idx: Callable[[], int | None] | None = None,
    env: dict[str, str] | None = None,
) -> CallTracer | None:
    """Return a tracer for this session, or ``None`` when tracing is off."""
    if not tracing_enabled(env):
        return None
    entity = (
        entity_name
        or (lineage.entity if lineage is not None else None)
        or entity_from_transcript_path(str(transcript_path))
    )
    identity = TraceIdentity(
        entity=entity,
        session_id=session_id,
        session_type=session_type,
        provider=provider,
        fork_type=fork_type,
        parent_session_id=lineage.session_id if lineage is not None else None,
        transcript_path=str(transcript_path),
    )
    return CallTracer(
        identity=identity, writer=_writer_for(pool_path(env)), turn_idx=turn_idx
    )


def entity_from_transcript_path(transcript_path: str) -> str:
    """Best entity name a path offers when no Chorus name is configured.

    App-server layout is ``…/sessions/<entity>/transcript.jsonl`` with forks
    under ``…/<entity>/forks/…``; otherwise the file stem is all we have."""
    path = Path(transcript_path)
    parts = path.parts
    if "forks" in parts:
        idx = len(parts) - 1 - parts[::-1].index("forks")
        if idx > 0:
            return parts[idx - 1]
    return path.parent.name if path.stem == "transcript" else path.stem


def decode_request(encoding: str, blob: bytes) -> dict[str, Any]:
    """Consumer helper: inflate a ``request_blob``."""
    if encoding != REQUEST_ENCODING:
        raise ValueError(f"Unknown spelltrace request encoding: {encoding!r}")
    return json.loads(zlib.decompress(blob).decode("utf-8"))


def _dumps(value: Any) -> str:  # noqa: ANN401 - arbitrary JSON-ish payloads
    return json.dumps(value, ensure_ascii=False, default=_json_default)


def _json_default(value: Any) -> Any:  # noqa: ANN401
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        return dump(mode="json")
    if isinstance(value, bytes):
        return f"<{len(value)} bytes>"
    return str(value)


def _sha256(value: Any) -> str:  # noqa: ANN401
    return hashlib.sha256(_dumps(value).encode("utf-8")).hexdigest()
