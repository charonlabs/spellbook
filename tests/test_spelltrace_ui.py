from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from spellbook.backends.model_backend import RequestSurface
from spellbook.ir_types import IRAssistantTextBlock, IRGeneration, IRUsage
from spellbook.spelltrace import CallTracer, TraceIdentity, TraceWriter
from spellbook.spelltrace_ui.semantic import (
    classify_block,
    content_hash,
    diff_messages,
    diff_tools,
)
from spellbook.spelltrace_ui.server import create_app
from spellbook.spelltrace_ui.store import TraceStore, derive_entity

# --- fixtures: provider-shaped messages ---------------------------------------


def user(text: str, *extra: dict[str, Any]) -> dict[str, Any]:
    return {"role": "user", "content": [{"type": "text", "text": text}, *extra]}


def assistant(text: str, *extra: dict[str, Any]) -> dict[str, Any]:
    return {"role": "assistant", "content": [{"type": "text", "text": text}, *extra]}


def tool_use(use_id: str, name: str = "Read") -> dict[str, Any]:
    return {
        "type": "tool_use",
        "id": use_id,
        "name": name,
        "input": {"file_path": "x.md"},
    }


def tool_result(use_id: str, text: str) -> dict[str, Any]:
    return {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": use_id,
                "content": [{"type": "text", "text": text}],
                "is_error": False,
            }
        ],
    }


def footer(text: str) -> dict[str, Any]:
    return {"type": "text", "text": f"<spellbook>\n{text}\n</spellbook>"}


def summary(idx: int, headline: str) -> dict[str, Any]:
    return user(
        f'<spellbook-memory block_idx="{idx}" mode="summary" turns="10-20">\n'
        f"# {headline}\n\nWhat happened.\n</spellbook-memory>"
    )


STUB = "[Read: x.md - lines 1-400 of 400. Full output saved to tool-outputs/t1.txt]"


def _diff(old: list[Any], new: list[Any]) -> dict[str, Any]:
    store = {content_hash(m): m for m in old + new}
    return diff_messages(
        [content_hash(m) for m in old],
        [content_hash(m) for m in new],
        store.__getitem__,
    )


# --- semantic ---------------------------------------------------------------


def test_classify_vocabulary() -> None:
    assert classify_block(footer("[context: 1K]"), {})["kind"] == "footer"
    mem = classify_block(summary(7, "Day 1")["content"][0], {})
    assert (mem["kind"], mem["block_idx"], mem["mode"]) == ("memory", "7", "summary")
    assert "Day 1" in mem["label"]
    dream = classify_block(
        {
            "type": "text",
            "text": '<spellbook-memory source="dream_chapter" fidelity="narrative">\n'
            '</spellbook-memory>\n<!-- dream_chapter="03" block_pair="4-5" -->',
        },
        {},
    )
    assert dream["kind"] == "dream" and "03" in dream["label"]
    conduit = classify_block(
        {"type": "text", "text": '<chorus-conduit source="meta">\nhi'}, {}
    )
    assert conduit["label"] == "conduit from meta"
    res = classify_block(tool_result("t1", STUB)["content"][0], {"t1": "Read"})
    assert res["collapsed"] and res["tool"] == "Read"


def test_pure_append() -> None:
    base = [user("hi"), assistant("hello")]
    d = _diff(base, [*base, user("more"), assistant("sure")])
    assert d["common_prefix"] == 2
    assert d["stats"]["added"] == 2
    assert [e["type"] for h in d["hunks"] for e in h["events"]] == ["added", "added"]


def test_ttl_collapse_is_a_modification_with_tool_name() -> None:
    before = [
        user("read it"),
        assistant("ok", tool_use("t1")),
        tool_result("t1", "line\n" * 400),
        assistant("done"),
    ]
    after = [*before[:2], tool_result("t1", STUB), before[3], user("next")]
    d = _diff(before, after)
    assert d["common_prefix"] == 2
    assert d["stats"]["ttl_collapsed"] == 1
    assert d["stats"]["added"] == 1
    mod = next(e for h in d["hunks"] for e in h["events"] if e["type"] == "modified")
    [change] = mod["changes"]
    assert change["type"] == "ttl_collapse"
    assert change["tool"] == "Read"  # resolved from the preceding message
    assert change["old_chars"] > change["new_chars"]
    assert mod["prev_hash"] == content_hash(before[2])


def test_footer_added_removed_changed() -> None:
    a = [user("q", footer("[context: 1K]")), assistant("a")]
    b = [user("q"), assistant("a", footer("[idle 5m]"))]
    d = _diff(a, b)
    assert d["stats"]["footers_removed"] == 1
    assert d["stats"]["footers_added"] == 1
    c = [user("q", footer("[context: 2K]")), assistant("a")]
    d2 = _diff(a, c)
    assert d2["stats"]["footers_changed"] == 1


def test_compaction_groups_removed_messages_under_summary() -> None:
    raw = [
        user(f"turn {i}") if i % 2 == 0 else assistant(f"reply {i}") for i in range(6)
    ]
    head = [user("start")]
    tail = [user("latest")]
    d = _diff(head + raw + tail, head + [summary(3, "Six turns")] + tail)
    events = [e for h in d["hunks"] for e in h["events"]]
    assert [e["type"] for e in events] == ["compaction"]
    comp = events[0]
    assert comp["blocks"][0]["block_idx"] == "3"
    assert len(comp["removed"]) == 6 and len(comp["added"]) == 1
    assert d["stats"]["compactions"] == 1
    # and the reverse is an expansion
    back = _diff(head + [summary(3, "Six turns")] + tail, head + raw + tail)
    assert back["stats"]["expansions"] == 1


def test_cache_marker_only_change() -> None:
    plain = {"type": "text", "text": "context"}
    marked = {**plain, "cache_control": {"type": "ephemeral"}}
    d = _diff(
        [user("a"), {"role": "user", "content": [plain]}],
        [user("a"), {"role": "user", "content": [marked]}],
    )
    mod = d["hunks"][0]["events"][0]
    assert [c["type"] for c in mod["changes"]] == ["cache_marker"]


def test_block_text_edit_has_line_diff() -> None:
    d = _diff([assistant("one\ntwo\nthree")], [assistant("one\nTWO\nthree")])
    change = d["hunks"][0]["events"][0]["changes"][0]
    assert change["type"] == "block_modified"
    assert "-two" in change["diff"]["lines"] and "+TWO" in change["diff"]["lines"]


def test_diff_tools() -> None:
    a = [{"name": "Read", "input_schema": {"type": "object"}}, {"name": "Bash"}]
    b = [{"name": "Read", "input_schema": {"type": "object", "x": 1}}, {"name": "Show"}]
    d = diff_tools(a, b)
    assert d["added"] == ["Show"] and d["removed"] == ["Bash"]
    assert d["changed"][0]["name"] == "Read"


def test_derive_entity() -> None:
    assert derive_entity("wanderer", "/x/sessions/meta/transcript.jsonl") == "wanderer"
    assert derive_entity("transcript", "/x/sessions/meta/transcript.jsonl") == "meta"
    assert (
        derive_entity("transcript", "/x/sessions/meta/forks/detector_1.jsonl") == "meta"
    )
    assert (
        derive_entity("transcript", "/x/sessions/meta/forks/quantum_1/transcript.jsonl")
        == "meta"
    )


# --- store ------------------------------------------------------------------


def _surface(
    messages: list[Any], system: str = "sys", tools: Any = None
) -> RequestSurface:  # noqa: ANN401
    return RequestSurface(
        model="claude-test",
        system=system,
        tools=tools if tools is not None else [{"name": "Read"}],
        messages=messages,
        output_config={"effort": "high"},
    )


def _gen() -> IRGeneration:
    return IRGeneration(
        model="claude-test",
        blocks=[IRAssistantTextBlock(text="ok")],
        stop_reason="end_turn",
        usage=IRUsage(
            input_tokens=3,
            output_tokens=5,
            cache_read_tokens=100,
            cache_create_tokens=7,
        ),
    )


def _identity(session_id: str = "main_1", **kw: Any) -> TraceIdentity:  # noqa: ANN401
    return TraceIdentity(
        entity=kw.pop("entity", "transcript"),
        session_id=session_id,
        session_type=kw.pop("session_type", "main"),
        provider="anthropic",
        transcript_path=kw.pop("transcript_path", "/s/sessions/meta/transcript.jsonl"),
        **kw,
    )


@pytest.fixture
def pool(tmp_path: Path):
    writer = TraceWriter(tmp_path / "pool.db")
    yield writer
    writer.close()


def _store(tmp_path: Path, pool: TraceWriter) -> TraceStore:
    return TraceStore(state_path=tmp_path / "state.db", pool_path=pool.path)


def test_ingest_dedupes_settles_and_marks_consumed(
    tmp_path: Path, pool: TraceWriter
) -> None:
    tracer = CallTracer(identity=_identity(), writer=pool)
    convo = [user("hi"), assistant("hello")]
    first = tracer.begin(_surface(convo), attempt=1)
    first.finish(_gen())
    second = tracer.begin(_surface([*convo, user("more")]), attempt=1)  # still pending
    pool.flush()

    store = _store(tmp_path, pool)
    assert store.ingest() == 2
    calls = store.calls("main_1")
    assert [c["seq"] for c in calls] == [2, 1]
    assert calls[0]["status"] == "pending"
    assert calls[0]["diff_summary"]["added"] == 1
    assert calls[1]["cache_read_tokens"] == 100
    assert calls[1]["display_entity"] == "meta"
    # 3 unique messages + 2 hash lists + system + tools
    assert store.status()["blobs"] == 7

    conn = sqlite3.connect(pool.path)
    consumed = dict(
        conn.execute("SELECT seq, consumed_at IS NOT NULL FROM trace_calls")
    )
    assert consumed == {1: 1, 2: 0}

    second.finish(_gen())
    pool.flush()
    assert store.ingest() == 0
    assert store.calls("main_1")[0]["status"] == "ok"
    consumed = dict(
        conn.execute("SELECT seq, consumed_at IS NOT NULL FROM trace_calls")
    )
    assert consumed == {1: 1, 2: 1}
    conn.close()


def test_diff_full_and_raw_request(tmp_path: Path, pool: TraceWriter) -> None:
    tracer = CallTracer(identity=_identity(), writer=pool)
    convo = [user("q"), assistant("a", tool_use("t1")), tool_result("t1", "x\n" * 300)]
    tracer.begin(_surface(convo), attempt=1).finish(_gen())
    collapsed = [*convo[:2], tool_result("t1", STUB), assistant("next")]
    tracer.begin(_surface(collapsed, system="sys v2"), attempt=1).finish(_gen())
    pool.flush()
    store = _store(tmp_path, pool)
    store.ingest()
    newest, oldest = store.calls("main_1")

    assert newest["diff_summary"]["ttl_collapsed"] == 1
    assert newest["diff_summary"]["system_changed"] is True
    d = store.diff(newest["call_id"])
    assert d["cache_break"] == {"at": "system", "message": None}
    assert d["system"]["lines"]
    assert d["messages"]["stats"]["ttl_collapsed"] == 1
    assert store.diff(oldest["call_id"])["first"] is True

    full = store.full(newest["call_id"], query="next")
    assert len(full["messages"]) == 4
    assert full["matches"] == [3]
    assert full["composition"]["system"] == len("sys v2")
    assert full["messages"][2]["parts"][0]["collapsed"] is True

    raw = store.raw_request(newest["call_id"])
    assert raw["messages"] == collapsed and raw["system"] == "sys v2"
    assert raw["output_config"] == {"effort": "high"}


def test_fork_display_entity_follows_parent(tmp_path: Path, pool: TraceWriter) -> None:
    CallTracer(identity=_identity("main_1", entity="wanderer"), writer=pool).begin(
        _surface([user("a")]), attempt=1
    )
    CallTracer(
        identity=_identity(
            "detector_1",
            session_type="block_detector",
            fork_type="block_detector",
            parent_session_id="main_1",
            transcript_path="/elsewhere/forks/detector_1.jsonl",
        ),
        writer=pool,
    ).begin(_surface([user("b")]), attempt=1)
    pool.flush()
    store = _store(tmp_path, pool)
    store.ingest()
    by_id = {s["session_id"]: s for s in store.sessions()}
    assert by_id["detector_1"]["display_entity"] == "wanderer"
    assert by_id["detector_1"]["parent_session_id"] == "main_1"


def test_prune_keeps_newest_row_per_session(tmp_path: Path, pool: TraceWriter) -> None:
    tracer = CallTracer(identity=_identity(), writer=pool)
    for i in range(3):
        tracer.begin(_surface([user(str(i))]), attempt=1).finish(_gen())
    pool.flush()
    store = _store(tmp_path, pool)
    store.ingest()
    assert store.prune_pool(older_than_seconds=3600) == 0  # too recent
    time.sleep(0.01)
    assert store.prune_pool(older_than_seconds=0) == 2
    conn = sqlite3.connect(pool.path)
    assert [r[0] for r in conn.execute("SELECT seq FROM trace_calls")] == [3]
    conn.close()
    # state keeps everything, full views intact after pruning
    assert len(store.calls("main_1")) == 3
    assert store.full(store.calls("main_1")[-1]["call_id"])["messages"]


def test_ingest_without_pool_is_a_noop(tmp_path: Path) -> None:
    store = TraceStore(state_path=tmp_path / "s.db", pool_path=tmp_path / "missing.db")
    assert store.ingest() == 0
    assert store.status()["pool_exists"] is False
    assert not (tmp_path / "missing.db").exists()


def test_api_roundtrip(tmp_path: Path, pool: TraceWriter) -> None:
    tracer = CallTracer(identity=_identity(), writer=pool)
    tracer.begin(_surface([user("a")]), attempt=1).finish(_gen())
    tracer.begin(_surface([user("a"), assistant("b")]), attempt=1).finish(_gen())
    pool.flush()
    store = _store(tmp_path, pool)
    store.ingest()
    client = TestClient(create_app(store, prune_after_hours=None))

    assert client.get("/").status_code == 200
    assert client.get("/static/app.js").status_code == 200
    [session] = client.get("/api/sessions").json()
    calls = client.get(f"/api/sessions/{session['session_id']}/calls").json()
    cid = calls[0]["call_id"]
    diff = client.get(f"/api/calls/{cid}/diff").json()
    assert diff["messages"]["stats"]["added"] == 1
    assert diff["cache_break"]["at"] == "none"
    full = client.get(f"/api/calls/{cid}/full").json()
    h = full["messages"][1]["hash"]
    assert client.get(f"/api/message/{h}").json()["parts"][0]["preview"] == "b"
    assert client.get(f"/api/blob/{h}").json() == assistant("b")
    assert client.get(f"/api/calls/{cid}/request").json()["messages"][1] == assistant(
        "b"
    )
    assert client.get("/api/calls/nope/diff").status_code == 404


def test_single_message_compaction_is_not_mistaken_for_an_edit() -> None:
    d = _diff(
        [user("start"), user("one turn"), user("end")],
        [user("start"), summary(9, "One"), user("end")],
    )
    assert [e["type"] for h in d["hunks"] for e in h["events"]] == ["compaction"]


def test_edited_message_pairs_in_place() -> None:
    d = _diff(
        [user("a"), assistant("first draft"), user("z")],
        [user("a"), assistant("second draft"), user("z")],
    )
    [event] = [e for h in d["hunks"] for e in h["events"]]
    assert event["type"] == "modified"
