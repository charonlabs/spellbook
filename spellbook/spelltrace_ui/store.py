"""SpellTrace consumer state: drain the pool into a content-addressed store.

The pool (``trace_calls`` in ``spelltrace.db``) is Spellbook's: it INSERTs
and UPDATEs, we read, mark ``consumed_at``, and prune. Our own state lives
in a separate SQLite file:

- ``blobs``   content-addressed zlib JSON — every message, system prompt and
              tool list is stored once, keyed by ``content_hash``. A call's
              message array is itself a blob: the list of message hashes.
- ``calls``   one row per traced API attempt: pool metadata + hash refs +
              a precomputed diff summary against the previous call in the
              same session (for the table's event chips).
- ``meta``    the ingest cursor.

Consecutive turns share almost every message, so state grows with *new*
content, not with context size — and full views survive pool pruning.
Diffs are computed on demand from hash lists, so any two calls compare.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
import zlib
from collections import OrderedDict
from pathlib import Path
from typing import Any

from spellbook.spelltrace import decode_request, entity_from_transcript_path, open_pool

from .semantic import (
    FULL_PREVIEW_CHARS,
    composition,
    content_hash,
    diff_messages,
    diff_meta,
    diff_tools,
    message_view,
    system_text,
    text_diff,
    tool_name_index,
)

logger = logging.getLogger(__name__)

DEFAULT_STATE_PATH = Path.home() / ".spellbook" / "spelltrace_ui.db"
STATE_SCHEMA_VERSION = 1
INGEST_BATCH = 16

# Pool columns copied verbatim into state.calls.
_META_COLUMNS = (
    "call_id",
    "entity",
    "session_id",
    "session_type",
    "is_fork",
    "fork_type",
    "parent_session_id",
    "transcript_path",
    "pid",
    "seq",
    "turn_idx",
    "attempt",
    "provider",
    "model",
    "max_output_tokens",
    "request_meta",
    "message_count",
    "tool_count",
    "request_bytes",
    "started_at",
    "started_at_unix",
)
_RESPONSE_COLUMNS = (
    "completed_at",
    "completed_at_unix",
    "latency_ms",
    "first_event_ms",
    "status",
    "stop_reason",
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "response_meta",
    "error",
)

STATE_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS blobs (hash TEXT PRIMARY KEY, data BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS calls (
    pool_id             INTEGER NOT NULL UNIQUE,
    call_id             TEXT PRIMARY KEY,
    entity              TEXT NOT NULL,
    display_entity      TEXT NOT NULL,
    session_id          TEXT NOT NULL,
    session_type        TEXT NOT NULL,
    is_fork             INTEGER NOT NULL,
    fork_type           TEXT,
    parent_session_id   TEXT,
    transcript_path     TEXT,
    pid                 INTEGER,
    seq                 INTEGER,
    turn_idx            INTEGER,
    attempt             INTEGER,
    provider            TEXT,
    model               TEXT,
    max_output_tokens   INTEGER,
    request_meta        TEXT,
    message_count       INTEGER,
    tool_count          INTEGER,
    request_bytes       INTEGER,
    started_at          TEXT,
    started_at_unix     REAL,
    completed_at        TEXT,
    completed_at_unix   REAL,
    latency_ms          REAL,
    first_event_ms      REAL,
    status              TEXT,
    stop_reason         TEXT,
    input_tokens        INTEGER,
    output_tokens       INTEGER,
    cache_read_tokens   INTEGER,
    cache_write_tokens  INTEGER,
    response_meta       TEXT,
    error               TEXT,
    system_hash         TEXT,
    tools_hash          TEXT,
    messages_hash       TEXT NOT NULL,
    prev_call_id        TEXT,
    diff_summary        TEXT
);
CREATE INDEX IF NOT EXISTS calls_session ON calls(session_id, pool_id);
CREATE INDEX IF NOT EXISTS calls_status ON calls(status);
"""


def _pack(value: Any) -> bytes:  # noqa: ANN401
    return zlib.compress(
        json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), 6
    )


def _unpack(data: bytes) -> Any:  # noqa: ANN401
    return json.loads(zlib.decompress(data).decode("utf-8"))


def derive_entity(entity: str, transcript_path: str | None) -> str:
    """Readable entity name for rows written before an entity name existed.

    Spellbook falls back to the transcript stem, which for app-server
    sessions is the unhelpful ``transcript``; the directory knows better:
    ``…/sessions/<entity>/transcript.jsonl`` and ``…/<entity>/forks/…``."""
    if entity and entity != "transcript":
        return entity
    if not transcript_path:
        return entity or "?"
    return entity_from_transcript_path(transcript_path)


class TraceStore:
    def __init__(self, *, state_path: Path, pool_path: Path) -> None:
        self.state_path = state_path
        self.pool_path = pool_path
        self.last_ingest_at: float | None = None
        self.last_error: str | None = None
        self._ingest_lock = threading.Lock()
        self._blob_cache: OrderedDict[str, Any] = OrderedDict()
        self._blob_cache_lock = threading.Lock()
        state_path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.executescript(STATE_SCHEMA)
            conn.execute(f"PRAGMA user_version={STATE_SCHEMA_VERSION}")

    # --- connections --------------------------------------------------------

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.state_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=15000")
        return conn

    def _pool(self) -> sqlite3.Connection | None:
        if not self.pool_path.exists():
            return None
        conn = open_pool(self.pool_path)
        conn.row_factory = sqlite3.Row
        return conn

    # --- blobs --------------------------------------------------------------

    def _put_blob(self, conn: sqlite3.Connection, value: Any) -> str:  # noqa: ANN401
        h = content_hash(value)
        conn.execute(
            "INSERT OR IGNORE INTO blobs(hash, data) VALUES (?, ?)", (h, _pack(value))
        )
        return h

    def blob(self, h: str, conn: sqlite3.Connection | None = None) -> Any:  # noqa: ANN401
        with self._blob_cache_lock:
            if h in self._blob_cache:
                self._blob_cache.move_to_end(h)
                return self._blob_cache[h]
        own = conn is None
        c = conn or self.connect()
        try:
            row = c.execute("SELECT data FROM blobs WHERE hash = ?", (h,)).fetchone()
        finally:
            if own:
                c.close()
        if row is None:
            raise KeyError(h)
        value = _unpack(row["data"])
        with self._blob_cache_lock:
            self._blob_cache[h] = value
            while len(self._blob_cache) > 4096:
                self._blob_cache.popitem(last=False)
        return value

    def blobs(self, hashes: list[str], conn: sqlite3.Connection) -> dict[str, Any]:
        out: dict[str, Any] = {}
        missing: list[str] = []
        with self._blob_cache_lock:
            for h in hashes:
                if h in self._blob_cache:
                    out[h] = self._blob_cache[h]
                else:
                    missing.append(h)
        unique = list(dict.fromkeys(missing))
        for start in range(0, len(unique), 800):
            chunk = unique[start : start + 800]
            marks = ",".join("?" * len(chunk))
            for row in conn.execute(
                f"SELECT hash, data FROM blobs WHERE hash IN ({marks})", chunk
            ):
                out[row["hash"]] = _unpack(row["data"])
        return out

    # --- ingest -------------------------------------------------------------

    def _cursor(self, conn: sqlite3.Connection) -> int:
        row = conn.execute("SELECT value FROM meta WHERE key = 'cursor'").fetchone()
        return int(row["value"]) if row else 0

    def ingest(self) -> int:
        """Drain new pool rows and settle pending ones. Returns rows ingested."""
        with self._ingest_lock:
            pool = self._pool()
            if pool is None:
                return 0
            try:
                with self.connect() as state:
                    total = 0
                    while True:
                        n = self._ingest_batch(pool, state)
                        total += n
                        if n < INGEST_BATCH:
                            break
                    self._settle_pending(pool, state)
                self.last_ingest_at = time.time()
                self.last_error = None
                return total
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                logger.exception("spelltrace_ui.ingest_failed")
                return 0
            finally:
                pool.close()

    def _ingest_batch(self, pool: sqlite3.Connection, state: sqlite3.Connection) -> int:
        cursor = self._cursor(state)
        rows = pool.execute(
            "SELECT * FROM trace_calls WHERE id > ? ORDER BY id LIMIT ?",
            (cursor, INGEST_BATCH),
        ).fetchall()
        consumed: list[str] = []
        for row in rows:
            self._ingest_row(state, row)
            if row["status"] != "pending":
                consumed.append(row["call_id"])
            cursor = row["id"]
        state.execute(
            "INSERT INTO meta(key, value) VALUES ('cursor', ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (str(cursor),),
        )
        state.commit()
        self._mark_consumed(pool, consumed)
        return len(rows)

    def _ingest_row(self, state: sqlite3.Connection, row: sqlite3.Row) -> None:
        if state.execute(
            "SELECT 1 FROM calls WHERE call_id = ?", (row["call_id"],)
        ).fetchone():
            return
        request = decode_request(row["request_encoding"], row["request_blob"])
        messages = request.get("messages") or []
        message_hashes = [self._put_blob(state, m) for m in messages]
        messages_hash = self._put_blob(state, message_hashes)
        system_hash = self._put_blob(state, request.get("system"))
        tools_hash = self._put_blob(state, request.get("tools") or [])

        prev = state.execute(
            "SELECT call_id, messages_hash, system_hash, tools_hash, request_meta, model "
            "FROM calls WHERE session_id = ? ORDER BY pool_id DESC LIMIT 1",
            (row["session_id"],),
        ).fetchone()
        summary: dict[str, Any] | None = None
        if prev is not None:
            prev_hashes = self.blob(prev["messages_hash"], state)
            try:
                d = diff_messages(
                    prev_hashes, message_hashes, lambda h: self.blob(h, state)
                )
                summary = {
                    **d["stats"],
                    "common_prefix": d["common_prefix"],
                    "prev_count": d["prev_count"],
                    "system_changed": prev["system_hash"] != system_hash,
                    "tools_changed": prev["tools_hash"] != tools_hash,
                    "meta_changed": bool(
                        diff_meta(
                            {
                                "model": prev["model"],
                                **json.loads(prev["request_meta"] or "{}"),
                            },
                            {"model": row["model"], **json.loads(row["request_meta"])},
                        )
                    ),
                }
            except Exception as exc:  # never let one odd row wedge ingest
                logger.exception("spelltrace_ui.diff_summary_failed")
                summary = {"error": str(exc)}

        display_entity = derive_entity(row["entity"], row["transcript_path"])
        if row["parent_session_id"] and row["entity"] == "transcript":
            parent = state.execute(
                "SELECT display_entity FROM calls WHERE session_id = ? LIMIT 1",
                (row["parent_session_id"],),
            ).fetchone()
            if parent is not None:
                display_entity = parent["display_entity"]

        cols = [*_META_COLUMNS, *_RESPONSE_COLUMNS]
        values = [row[c] for c in cols]
        extra = {
            "pool_id": row["id"],
            "display_entity": display_entity,
            "system_hash": system_hash,
            "tools_hash": tools_hash,
            "messages_hash": messages_hash,
            "prev_call_id": prev["call_id"] if prev is not None else None,
            "diff_summary": json.dumps(summary) if summary is not None else None,
        }
        all_cols = [*cols, *extra]
        state.execute(
            f"INSERT INTO calls ({', '.join(all_cols)}) VALUES ({', '.join('?' * len(all_cols))})",
            [*values, *extra.values()],
        )

    def _settle_pending(
        self, pool: sqlite3.Connection, state: sqlite3.Connection
    ) -> None:
        pending = [
            r["call_id"]
            for r in state.execute("SELECT call_id FROM calls WHERE status = 'pending'")
        ]
        if not pending:
            return
        settled: list[str] = []
        for start in range(0, len(pending), 500):
            chunk = pending[start : start + 500]
            marks = ",".join("?" * len(chunk))
            for row in pool.execute(
                f"SELECT call_id, {', '.join(_RESPONSE_COLUMNS)} FROM trace_calls "
                f"WHERE call_id IN ({marks}) AND status != 'pending'",
                chunk,
            ):
                state.execute(
                    f"UPDATE calls SET {', '.join(f'{c} = ?' for c in _RESPONSE_COLUMNS)} "
                    "WHERE call_id = ?",
                    [*(row[c] for c in _RESPONSE_COLUMNS), row["call_id"]],
                )
                settled.append(row["call_id"])
        state.commit()
        self._mark_consumed(pool, settled)

    def _mark_consumed(self, pool: sqlite3.Connection, call_ids: list[str]) -> None:
        if not call_ids:
            return
        now = time.time()
        for start in range(0, len(call_ids), 500):
            chunk = call_ids[start : start + 500]
            marks = ",".join("?" * len(chunk))
            pool.execute(
                f"UPDATE trace_calls SET consumed_at = ? "
                f"WHERE call_id IN ({marks}) AND consumed_at IS NULL",
                [now, *chunk],
            )

    def prune_pool(self, older_than_seconds: float) -> int:
        """Delete consumed pool rows older than the retention window.

        Keeps each session's newest row so Spellbook's per-session ``seq``
        (seeded from the pool's MAX on writer start) never restarts."""
        pool = self._pool()
        if pool is None:
            return 0
        try:
            cur = pool.execute(
                "DELETE FROM trace_calls WHERE consumed_at IS NOT NULL "
                "AND consumed_at < ? AND id NOT IN "
                "(SELECT MAX(id) FROM trace_calls GROUP BY session_id)",
                (time.time() - older_than_seconds,),
            )
            return cur.rowcount
        finally:
            pool.close()

    # --- queries ------------------------------------------------------------

    def status(self) -> dict[str, Any]:
        with self.connect() as conn:
            calls = conn.execute("SELECT COUNT(*) n FROM calls").fetchone()["n"]
            blobs = conn.execute("SELECT COUNT(*) n FROM blobs").fetchone()["n"]
            cursor = self._cursor(conn)
        pool_rows = pool_unconsumed = None
        pool = self._pool()
        if pool is not None:
            try:
                r = pool.execute(
                    "SELECT COUNT(*) n, SUM(consumed_at IS NULL) u FROM trace_calls"
                ).fetchone()
                pool_rows, pool_unconsumed = r["n"], r["u"] or 0
            finally:
                pool.close()
        return {
            "pool_path": str(self.pool_path),
            "pool_exists": self.pool_path.exists(),
            "state_path": str(self.state_path),
            "calls": calls,
            "blobs": blobs,
            "cursor": cursor,
            "pool_rows": pool_rows,
            "pool_unconsumed": pool_unconsumed,
            "state_bytes": self.state_path.stat().st_size
            if self.state_path.exists()
            else 0,
            "last_ingest_at": self.last_ingest_at,
            "last_error": self.last_error,
        }

    def sessions(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT session_id, display_entity, session_type, is_fork, fork_type,
                       parent_session_id, model, transcript_path,
                       COUNT(*) calls, MIN(started_at_unix) first_at,
                       MAX(started_at_unix) last_at,
                       SUM(status = 'pending') pending,
                       SUM(status = 'error') errors
                FROM calls GROUP BY session_id ORDER BY last_at DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def calls(self, session_id: str, limit: int = 1000) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM calls WHERE session_id = ? ORDER BY pool_id DESC LIMIT ?",
                (session_id, limit),
            ).fetchall()
        return [self._call_dict(r) for r in rows]

    def call(
        self, call_id: str, conn: sqlite3.Connection | None = None
    ) -> dict[str, Any]:
        own = conn is None
        c = conn or self.connect()
        try:
            row = c.execute(
                "SELECT * FROM calls WHERE call_id = ?", (call_id,)
            ).fetchone()
        finally:
            if own:
                c.close()
        if row is None:
            raise KeyError(call_id)
        return self._call_dict(row)

    @staticmethod
    def _call_dict(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        for key in ("request_meta", "response_meta", "diff_summary"):
            if d.get(key):
                d[key] = json.loads(d[key])
        return d

    def diff(self, call_id: str, against: str | None = None) -> dict[str, Any]:
        with self.connect() as conn:
            cur = self.call(call_id, conn)
            base_id = against or cur["prev_call_id"]
            if base_id is None:
                return {"call": _brief(cur), "base": None, "first": True}
            base = self.call(base_id, conn)
            messages = diff_messages(
                self.blob(base["messages_hash"], conn),
                self.blob(cur["messages_hash"], conn),
                lambda h: self.blob(h, conn),
            )
            system = None
            if base["system_hash"] != cur["system_hash"]:
                system = text_diff(
                    system_text(self.blob(base["system_hash"], conn)),
                    system_text(self.blob(cur["system_hash"], conn)),
                )
            tools = None
            if base["tools_hash"] != cur["tools_hash"]:
                tools = diff_tools(
                    self.blob(base["tools_hash"], conn),
                    self.blob(cur["tools_hash"], conn),
                )
            meta = diff_meta(
                {"model": base["model"], **(base["request_meta"] or {})},
                {"model": cur["model"], **(cur["request_meta"] or {})},
            )
        identical = (
            not messages["hunks"] and system is None and tools is None and not meta
        )
        return {
            "call": _brief(cur),
            "base": _brief(base),
            "first": False,
            "identical": identical,
            "system": system,
            "tools": tools,
            "meta": meta,
            "messages": messages,
            "cache_break": _cache_break(system, tools, messages),
        }

    def full(self, call_id: str, query: str | None = None) -> dict[str, Any]:
        with self.connect() as conn:
            cur = self.call(call_id, conn)
            hashes: list[str] = self.blob(cur["messages_hash"], conn)
            loaded = self.blobs(hashes, conn)
            messages = [loaded[h] for h in hashes]
            system = self.blob(cur["system_hash"], conn)
            tools = self.blob(cur["tools_hash"], conn)
        names = tool_name_index(messages)
        views = [
            message_view(
                m,
                index=i,
                tool_names=names,
                preview_chars=FULL_PREVIEW_CHARS,
                message_hash=hashes[i],
            )
            for i, m in enumerate(messages)
        ]
        comp = composition(views)
        sys_text = system_text(system)
        tools_chars = len(json.dumps(tools, ensure_ascii=False))
        matches: list[int] | None = None
        if query:
            q = query.lower()
            matches = [
                i
                for i, m in enumerate(messages)
                if q in json.dumps(m, ensure_ascii=False).lower()
            ]
        return {
            "call": _brief(cur),
            "system": {
                "hash": cur["system_hash"],
                "chars": len(sys_text),
                "text": sys_text,
            },
            "tools": [
                {
                    "name": t.get("name") or (t.get("function") or {}).get("name"),
                    "chars": len(json.dumps(t, ensure_ascii=False)),
                    "schema": t,
                }
                for t in tools
                if isinstance(t, dict)
            ],
            "composition": {"system": len(sys_text), "tools": tools_chars, **comp},
            "messages": views,
            "matches": matches,
        }

    def message(self, h: str) -> dict[str, Any]:
        """Full-text view of one stored message (no truncation)."""
        msg = self.blob(h)
        return message_view(
            msg,
            index=None,
            tool_names=tool_name_index([msg]),
            preview_chars=10**9,
            message_hash=h,
        )

    def raw_request(self, call_id: str) -> dict[str, Any]:
        with self.connect() as conn:
            cur = self.call(call_id, conn)
            hashes: list[str] = self.blob(cur["messages_hash"], conn)
            loaded = self.blobs(hashes, conn)
            return {
                "model": cur["model"],
                "system": self.blob(cur["system_hash"], conn),
                "tools": self.blob(cur["tools_hash"], conn),
                "messages": [loaded[h] for h in hashes],
                **(cur["request_meta"] or {}),
            }


def _brief(call: dict[str, Any]) -> dict[str, Any]:
    return {
        k: call.get(k)
        for k in (
            "call_id",
            "seq",
            "turn_idx",
            "attempt",
            "started_at",
            "message_count",
        )
    }


def _cache_break(
    system: dict[str, Any] | None,
    tools: dict[str, Any] | None,
    messages: dict[str, Any],
) -> dict[str, Any]:
    """Where the provider's prompt-cache prefix stops matching.

    Anthropic orders the prefix tools → system → messages, so a change in
    tools or system invalidates everything after it."""
    if tools is not None:
        return {"at": "tools", "message": None}
    if system is not None:
        return {"at": "system", "message": None}
    prefix = messages["common_prefix"]
    if prefix >= messages["prev_count"]:
        return {"at": "none", "message": prefix}
    return {"at": "messages", "message": prefix}
