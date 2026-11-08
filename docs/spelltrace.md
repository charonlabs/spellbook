# SpellTrace — see the wire

SpellTrace records every outbound model request Spellbook makes, diffs each one against the previous call, and shows the result in a web UI. Use it to watch what actually happens to context: TTL collapses, block compaction, footer churn, system/tool changes, and where the prompt cache breaks.

It's observational only. The entity can't see it: no transcript records, no tool surface, no context cost.

## Run it

```bash
# 1. producer: any Spellbook process (app server, CLI) with tracing on
SPELLTRACE=1 uv run python scripts/server.py ...        # pool: ~/.spellbook/spelltrace.db
SPELLTRACE=1 SPELLTRACE_DB=/path/pool.db ...            # custom pool path

# 2. consumer: the UI (can start/stop any time; it catches up)
uv run python -m spellbook.spelltrace_ui                # http://localhost:8790
uv run python -m spellbook.spelltrace_ui --port 8790 --pool PATH --state PATH \
    --prune-after-hours 48 | --no-prune
```

## Shape

```
Spellbook process(es)                     SpellTrace (spellbook/spelltrace_ui)
─────────────────────                     ─────────────────────────────────────
Generator.run ── CallTracer.begin ─┐      ingest loop (1s)
  (per API attempt)                │        new rows   → state.calls + blobs
   … stream …                      ▼        pending    → settle when complete
Generator ── TraceCall.finish ─► queue ─► writer thread ─► pool: trace_calls
                                 (bounded,   (JSON+zlib,     ▲ consumed_at, prune
                                  drop on    SQLite WAL)     │
                                  full)                      └── SpellTrace marks/prunes
```

- **Producer** (`spellbook/spelltrace.py`): hooks `Generator.run`, which every main-session and fork call goes through. Each API attempt becomes one row (retries and cancellations get their own), carrying the full `RequestSurface` (system, tools, messages exactly as given to the backend, request knobs), then usage, stop reason, latency and TTFT. The loop thread only enqueues (~50µs); encoding and I/O run on a per-process daemon thread. With `SPELLTRACE` unset, nothing is constructed.
- **Pool** (`trace_calls`, one table, `PRAGMA user_version=1`): Spellbook INSERTs and then UPDATEs the response columns. The consumer owns `consumed_at` and pruning. Pruning always keeps each session's newest row, so the producer's per-session `seq` never restarts.
- **Consumer state** (`~/.spellbook/spelltrace_ui.db`): content-addressed. Every message, system prompt and tool list is stored once, keyed by hash, and a call is just a list of message hashes. Consecutive turns share almost every message, so storage grows with *new* content, and full views survive pool pruning.
- **Diffs** are computed on demand from hash lists (milliseconds), so any two calls can be compared. A small summary is precomputed at ingest for the table's event chips.

## What the diff understands

Message arrays are aligned by content hash. Changed regions are then paired by structure (role plus first-block identity), so an edited message reads as *modified*, not removed-then-added.

| Event | Recognised by |
|---|---|
| TTL collapse | a `tool_result` whose content became a `… Full output saved to …` stub |
| compaction / expansion | messages replaced by (or restored from) `<spellbook-memory mode="summary">` |
| footer ± / ~ | `<spellbook>…</spellbook>` text blocks |
| dream chapter, conduit | `source="dream_chapter"`, `<chorus-conduit …>` |
| cache marker | a block differing only in `cache_control` |
| system / tools / knobs | hash change → line diff / per-tool diff / key diff |

**Cache break**: Anthropic's cache prefix runs tools → system → messages. The diff reports the first point that changed (tools, system, or message #N), which explains every cache miss in the table.

## Known limits

- Composition counts a dream chapter's *header* as `dream`. The chapter prose sits in the following assistant messages, and nothing in the wire marks where a chapter ends.
- Rows from before an entity name was resolvable show `entity="transcript"`. The UI derives the name from the transcript path (`…/sessions/<entity>/…`), and new rows do the same at the source.
