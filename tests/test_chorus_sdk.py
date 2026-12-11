"""chorus_sdk: fire-and-forget entity orchestration against a mock MiniChorus."""

from __future__ import annotations

import asyncio
import inspect
import json
import pydoc
import socket
import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlsplit

import pytest

import spellbook.chorus_sdk as chorus_sdk
from spellbook.chorus_sdk import (
    ChorusEntityNotFoundError,
    ChorusError,
    ChorusTimeoutError,
    Delivery,
    EntityHandle,
    EntityStatus,
    LastMessage,
    Pending,
    SendResult,
    dismiss,
    entities,
    last,
    rest,
    send,
    status,
    summon,
)
from spellbook.chorus_sdk import client as sdk_client
from spellbook.tools.python import PythonRuntime


# --- mock MiniChorus ------------------------------------------------------


@dataclass
class Req:
    method: str
    path: str
    query: dict[str, str]
    body: Any
    at: float


Reply = tuple[int, Any]  # (status, JSON-able payload | raw bytes)


def _now() -> str:
    return datetime.now(UTC).isoformat()


class MockChorus:
    """A real HTTP server speaking just enough of MiniChorus' API."""

    def __init__(self) -> None:
        self.requests: list[Req] = []
        self.handlers: dict[tuple[str, str], Callable[[Req], Reply]] = {}
        self.known: set[str] = {"fable"}
        self.observations: dict[tuple[str, str], Any] = {}
        self.bytes_sent = 0
        self.status_rows: list[dict[str, Any]] = []
        mock = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

            def do_GET(self) -> None:
                self._handle("GET")

            def do_POST(self) -> None:
                self._handle("POST")

            def _handle(self, method: str) -> None:
                split = urlsplit(self.path)
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                req = Req(
                    method=method,
                    path=split.path,
                    query=dict(parse_qsl(split.query)),
                    body=json.loads(raw) if raw else None,
                    at=time.monotonic(),
                )
                mock.requests.append(req)
                code, payload = mock.route(req)
                data = (
                    payload
                    if isinstance(payload, bytes)
                    else json.dumps(payload).encode()
                )
                try:
                    self.send_response(code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    for start in range(0, len(data), 1 << 20):
                        self.wfile.write(data[start : start + (1 << 20)])
                        mock.bytes_sent += min(1 << 20, len(data) - start)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(
            target=self.server.serve_forever, args=(0.05,), daemon=True
        )

    @property
    def url(self) -> str:
        host, port = self.server.server_address[:2]
        return f"http://{host}:{port}"

    def route(self, req: Req) -> Reply:
        custom = self.handlers.get((req.method, req.path))
        if custom is not None:
            return custom(req)
        parts = req.path.strip("/").split("/")
        if req.method == "POST" and req.path == "/summon":
            self.known.add(req.body["name"])
            return 200, {"name": req.body["name"], "url": "http://127.0.0.1:9123"}
        if req.method == "GET" and req.path == "/entities":
            return 200, [{"name": n, "lifecycle": "online"} for n in sorted(self.known)]
        if req.method == "GET" and req.path == "/status":
            return 200, {
                "total": 0,
                "live": 0,
                "offline": 0,
                "entities": self.status_rows,
            }
        if len(parts) == 3 and parts[0] == "entities":
            name, verb = parts[1], parts[2]
            if name not in self.known:
                return 404, {"detail": f"No entity named {name!r}"}
            if verb == "send":
                return 200, {
                    "entity_name": name,
                    "entity_url": "http://127.0.0.1:9123",
                    "delivered": True,
                    "action": "started_turn",
                    "source": req.body["source"],
                }
            if verb in {"dismiss", "rest"}:
                return 200, {"name": name, "lifecycle": "stopped"}
            if verb == "last":
                kind = req.query.get("kind", "assistant_text")
                value = self.observations.get((name, kind))
                return 200, value(req) if callable(value) else value
        return 404, {"detail": "Not Found"}

    def of(self, method: str, path: str) -> list[Req]:
        return [r for r in self.requests if r.method == method and r.path == path]


@pytest.fixture
def chorus(monkeypatch: pytest.MonkeyPatch) -> Iterator[MockChorus]:
    mock = MockChorus()
    mock.thread.start()
    monkeypatch.setenv("CHORUS_URL", mock.url)
    monkeypatch.setenv("CHORUS_SESSION", "meta")
    monkeypatch.delenv("MINICHORUS_SERVER_URL", raising=False)
    monkeypatch.setattr(sdk_client, "_poll_interval", lambda elapsed: 0.02)
    yield mock
    mock.server.shutdown()
    mock.server.server_close()


def _slow(seconds: float, reply: Reply) -> Callable[[Req], Reply]:
    def handler(req: Req) -> Reply:
        time.sleep(seconds)
        return reply

    return handler


def _turn_ended(at: str, payload_bytes: int = 0) -> dict[str, Any]:
    return {
        "id": "obs_1",
        "entity_name": "fable",
        "kind": "turn_ended",
        "time": at,
        "observed_at": at,
        "external_id": "turn_1",
        "payload": {"blocks": "x" * payload_bytes},
    }


# --- fire-and-forget send -------------------------------------------------


@pytest.mark.asyncio
async def test_send_returns_immediately_and_delivers_in_background(
    chorus: MockChorus,
) -> None:
    send_reply = {"delivered": True, "action": "started_turn", "source": "meta"}
    chorus.handlers[("POST", "/entities/fable/send")] = _slow(0.5, (200, send_reply))

    started = time.monotonic()
    pending = send("fable", "implement the auth module")
    assert time.monotonic() - started < 0.1  # dispatched, not delivered
    assert isinstance(pending, Pending)
    assert not pending.done()

    delivery = await pending
    assert delivery == Delivery(
        target="fable", delivered=True, action="started_turn", source="meta"
    )
    (req,) = chorus.of("POST", "/entities/fable/send")
    assert req.body == {
        "content": "implement the auth module",
        "source": "meta",
        "clear": False,
    }


@pytest.mark.asyncio
async def test_sends_to_one_entity_arrive_in_call_order(chorus: MockChorus) -> None:
    delays = iter([0.3, 0.0, 0.0])

    def handler(req: Req) -> Reply:
        time.sleep(next(delays))
        return 200, {"delivered": True, "action": "started_turn", "source": "meta"}

    chorus.handlers[("POST", "/entities/fable/send")] = handler
    first = send("fable", "one")
    second = send("fable", "two")
    third = send(EntityHandle("fable"), "three")
    for pending in (first, second, third):
        await pending
    contents = [r.body["content"] for r in chorus.of("POST", "/entities/fable/send")]
    assert contents == ["one", "two", "three"]


@pytest.mark.asyncio
async def test_unawaited_failure_is_printed(
    chorus: MockChorus, capsys: pytest.CaptureFixture[str]
) -> None:
    send("ghost", "hello?")  # fire-and-forget at an entity that doesn't exist
    for _ in range(100):
        await asyncio.sleep(0.02)
        if "failed" in capsys.readouterr().err:
            break
    else:  # pragma: no cover
        pytest.fail("the unobserved failure was never reported")


@pytest.mark.asyncio
async def test_awaited_failure_raises_and_is_not_also_printed(
    chorus: MockChorus, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(ChorusEntityNotFoundError):
        await send("ghost", "hello?")
    await asyncio.sleep(0.05)
    assert "[chorus_sdk]" not in capsys.readouterr().err


# --- send(wait=True) ------------------------------------------------------


@pytest.mark.asyncio
async def test_wait_polls_turn_ended_until_after_send_then_reads_last_once(
    chorus: MockChorus,
) -> None:
    # Naive UTC, exactly as MiniChorus serves stamps read back from SQLite.
    def naive(at: datetime) -> str:
        return at.replace(tzinfo=None).isoformat()

    stale = naive(datetime.now(UTC) - timedelta(hours=1))
    polls_after_send = 0

    def turn_ended(req: Req) -> Any:
        nonlocal polls_after_send
        if chorus.of("POST", "/entities/fable/send"):
            polls_after_send += 1
            if polls_after_send >= 3:  # running, running, then idle
                return _turn_ended(naive(datetime.now(UTC)))
        return _turn_ended(stale)

    chorus.observations[("fable", "turn_ended")] = turn_ended
    chorus.observations[("fable", "assistant_text")] = lambda req: {
        "text": "found a blocker in the session seam",
        "time": naive(datetime.now(UTC)),
    }

    result = await send("fable", "investigate the auth seams", wait=True)

    assert isinstance(result, SendResult)
    assert result.text == "found a blocker in the session seam"
    assert result.action == "started_turn"
    kinds = [r.query.get("kind") for r in chorus.of("GET", "/entities/fable/last")]
    assert kinds == ["turn_ended", "turn_ended", "turn_ended", "assistant_text"]


@pytest.mark.asyncio
async def test_wait_reads_only_the_head_of_a_huge_turn_ended(
    chorus: MockChorus,
) -> None:
    huge = 32 * 1024 * 1024
    chorus.observations[("fable", "turn_ended")] = lambda req: _turn_ended(
        (datetime.now(UTC) + timedelta(seconds=1)).isoformat(), payload_bytes=huge
    )
    chorus.observations[("fable", "assistant_text")] = lambda req: {
        "text": "done",
        "time": _now(),
    }
    result = await send("fable", "go", wait=True)
    assert result.text == "done"
    await asyncio.sleep(0.2)  # let the server thread notice the hang-up
    assert chorus.bytes_sent < huge  # the payload was never downloaded


@pytest.mark.asyncio
async def test_wait_times_out_when_the_turn_never_ends(chorus: MockChorus) -> None:
    chorus.observations[("fable", "turn_ended")] = None  # never finished a turn
    with pytest.raises(ChorusTimeoutError) as info:
        await send("fable", "go", wait=True, timeout=0.2)
    assert isinstance(info.value, ChorusError)
    assert "last('fable')" in str(info.value)
    assert (
        not chorus.of("GET", "/entities/fable/last")[-1]
        .query.get("kind", "")
        .startswith("assistant")
    )


@pytest.mark.asyncio
async def test_wait_turn_without_text_gives_empty_reply(chorus: MockChorus) -> None:
    old = (datetime.now(UTC) - timedelta(minutes=5)).isoformat()
    chorus.observations[("fable", "turn_ended")] = lambda req: _turn_ended(
        (datetime.now(UTC) + timedelta(seconds=1)).isoformat()
    )
    chorus.observations[("fable", "assistant_text")] = {"text": "old news", "time": old}
    result = await send("fable", "just run the tests", wait=True)
    assert result.text == ""


def test_poll_interval_follows_the_schedule() -> None:
    assert sdk_client._poll_interval(0) == 2.0
    assert sdk_client._poll_interval(29.9) == 2.0
    assert sdk_client._poll_interval(30) == 5.0
    assert sdk_client._poll_interval(119) == 5.0
    assert sdk_client._poll_interval(120) == 10.0
    assert sdk_client._poll_interval(3600) == 10.0


def test_top_level_field_scanner_handles_truncation_and_nesting() -> None:
    scan = sdk_client._top_level_field
    full = json.dumps({"id": "x", "payload": {"time": "nested"}, "time": "top"})
    assert scan(full, "time") == (True, "top")  # not fooled by the nested key
    assert scan(full[:30], "time") == (False, None)  # truncated: need more
    assert scan('{"id": "x", "ti', "time") == (False, None)
    assert scan("null", "time") == (True, None)
    assert scan('{"id": "x"}', "time") == (True, None)


# --- summon and handles ---------------------------------------------------


@pytest.mark.asyncio
async def test_summon_returns_handle_at_once_and_sends_wait_for_it(
    chorus: MockChorus, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "wanderer.toml").write_text("")
    monkeypatch.setattr(sdk_client, "CONFIGS_DIR", tmp_path)
    reply = (200, {"name": "builder", "url": "http://127.0.0.1:9555"})
    chorus.handlers[("POST", "/summon")] = _slow(0.3, reply)
    chorus.known.add("builder")

    started = time.monotonic()
    builder = summon("builder", spellbook_config="wanderer.toml", cwd="/tmp/work")
    sent = send(builder, "build it")
    assert time.monotonic() - started < 0.1
    assert isinstance(builder, EntityHandle) and builder.url is None
    assert not builder.ready

    await sent
    summon_req = chorus.of("POST", "/summon")[0]
    send_req = chorus.of("POST", "/entities/builder/send")[0]
    assert send_req.at > summon_req.at  # held until the summon landed
    assert summon_req.body == {
        "name": "builder",
        "role": "entity",
        "parent_name": "meta",  # $CHORUS_SESSION: replies route home
        "spellbook_config": str(tmp_path / "wanderer.toml"),
        "cwd": "/tmp/work",
    }
    assert (await builder) is builder
    assert builder.ready and builder.url == "http://127.0.0.1:9555"
    assert builder.port == 9555


def test_summon_missing_config_fails_fast_with_choices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "wanderer.toml").write_text("")
    monkeypatch.setattr(sdk_client, "CONFIGS_DIR", tmp_path)
    with pytest.raises(ChorusError, match="wanderer.toml"):
        summon("builder", config="wandrer")


@pytest.mark.asyncio
async def test_failed_summon_fails_the_handles_sends(chorus: MockChorus) -> None:
    chorus.handlers[("POST", "/summon")] = lambda req: (409, {"detail": "port busy"})
    builder = summon("builder")
    with pytest.raises(ChorusError, match="never came online.*port busy"):
        await send(builder, "build it")
    with pytest.raises(ChorusError, match="port busy") as info:
        await builder
    assert info.value.status == 409
    assert not chorus.of("POST", "/entities/builder/send")


@pytest.mark.asyncio
async def test_handle_from_name_matches_summoned_handle(chorus: MockChorus) -> None:
    by_name = EntityHandle("fable")
    assert str(by_name) == "fable" and by_name.ready
    assert (await by_name) is by_name  # nothing to wait for
    await send(by_name, "via handle")
    await send("fable", "via string")
    contents = [r.body["content"] for r in chorus.of("POST", "/entities/fable/send")]
    assert contents == ["via handle", "via string"]
    summoned = await summon("scout")
    assert summoned == EntityHandle("scout", url="http://127.0.0.1:9123", port=9123)


# --- dismiss / rest -------------------------------------------------------


@pytest.mark.asyncio
async def test_dismiss_and_rest_queue_behind_earlier_sends(chorus: MockChorus) -> None:
    send_reply = (200, {"delivered": True, "action": "started_turn", "source": "meta"})
    chorus.handlers[("POST", "/entities/fable/send")] = _slow(0.2, send_reply)
    send("fable", "thank you")
    rested = rest("fable")
    dismissed = dismiss(EntityHandle("fable"), reason="shipped")
    assert await rested is None
    assert await dismissed is None
    order = [r.path.rsplit("/", 1)[-1] for r in chorus.requests]
    assert order == ["send", "rest", "dismiss"]
    assert chorus.of("POST", "/entities/fable/dismiss")[0].body == {"reason": "shipped"}
    assert chorus.of("POST", "/entities/fable/rest")[0].body == {}


# --- queries --------------------------------------------------------------


@pytest.mark.asyncio
async def test_status_maps_rows_and_scopes_to_session(chorus: MockChorus) -> None:
    chorus.status_rows = [
        {
            "name": "fable",
            "role": "familiar",
            "lifecycle": "online",
            "live": True,
            "model": "fable-5",
            "state": "running",
            "context_tokens": 250_000,
            "max_tokens": 1_000_000,
        },
        {"name": "old", "lifecycle": "stopped", "live": False, "model": "opus"},
    ]
    fleet = await status()
    assert fleet == [
        EntityStatus(
            name="fable",
            state="running",
            model="fable-5",
            context_pct=25.0,
            role="familiar",
            lifecycle="online",
            live=True,
        ),
        EntityStatus(name="old", state="stopped", model="opus", lifecycle="stopped"),
    ]
    assert chorus.of("GET", "/status")[0].query == {"scope": "meta"}
    await status(whole_fleet=True, include_resting=True)
    assert chorus.of("GET", "/status")[1].query == {"include_resting": "true"}


@pytest.mark.asyncio
async def test_entities_and_last(chorus: MockChorus) -> None:
    chorus.known.add("scout")
    assert await entities() == ["fable", "scout"]
    assert await last("fable") is None  # never spoke
    chorus.observations[("fable", "assistant_text")] = {
        "text": "hello",
        "time": "2026-12-01T10:00:00+00:00",
    }
    assert await last(EntityHandle("fable")) == LastMessage(
        text="hello", timestamp="2026-12-01T10:00:00+00:00"
    )


@pytest.mark.asyncio
async def test_unknown_entity_raises_not_found(chorus: MockChorus) -> None:
    with pytest.raises(ChorusEntityNotFoundError) as info:
        await last("ghost")
    assert info.value.status == 404
    assert "ghost" in info.value.message


@pytest.mark.asyncio
async def test_unreachable_minichorus_raises_chorus_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    monkeypatch.setenv("CHORUS_URL", f"http://127.0.0.1:{port}")
    with pytest.raises(ChorusError, match="could not reach MiniChorus") as info:
        await status()
    assert info.value.status is None


@pytest.mark.asyncio
async def test_unawaited_query_explains_itself(chorus: MockChorus) -> None:
    fleet = status()
    with pytest.raises(TypeError, match=r"await status\(\)"):
        for _ in fleet:  # type: ignore[attr-defined]
            pass
    await fleet
    delivery = await send("fable", "hi")
    with pytest.raises(AttributeError, match="wait=True"):
        delivery.text  # noqa: B018


# --- configuration --------------------------------------------------------


@pytest.mark.asyncio
async def test_env_vars_choose_url_and_source(
    chorus: MockChorus, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert sdk_client.chorus_url() == chorus.url
    await send("fable", "a")
    monkeypatch.delenv("CHORUS_SESSION")
    await send("fable", "b")
    await send("fable", "c", source="ryan")
    sources = [r.body["source"] for r in chorus.of("POST", "/entities/fable/send")]
    assert sources == ["meta", "chorus_sdk", "ryan"]

    monkeypatch.delenv("CHORUS_URL")
    assert sdk_client.chorus_url() == "http://127.0.0.1:8766"
    monkeypatch.setenv("CHORUS_URL", "http://example.test:1234/")
    assert sdk_client.chorus_url() == "http://example.test:1234"


def test_without_an_event_loop_calls_block_and_return_values(
    chorus: MockChorus,
) -> None:
    assert isinstance(send("fable", "hi"), Delivery)
    assert status() == []
    assert entities() == ["fable"]
    handle = summon("scout")
    assert handle.url == "http://127.0.0.1:9123" and handle.ready


# --- the Python tool ------------------------------------------------------


@pytest.mark.asyncio
async def test_python_tool_program_orchestrates_via_chorus_sdk(
    chorus: MockChorus, tmp_path: Path
) -> None:
    runtime = PythonRuntime(output_root=tmp_path, flush_delay=0.01)
    inbox: list[str] = []

    async def deliver(content: str, metadata: dict[str, Any]) -> None:
        inbox.append(content)

    runtime.bind_delivery(deliver)
    try:
        runtime.run(
            "from chorus_sdk import send, status, EntityHandle\n"
            "import chorus_sdk.models\n"
            "assert chorus_sdk.models.EntityHandle is EntityHandle\n"
            "send('fable', 'hello from python')\n"
            "send('ghost', 'anyone?')\n"
            "print('dispatched')\n"
            "fleet = await status()\n"
            "print(f'fleet={fleet}')\n"
        )
        await runtime.join()
        for _ in range(100):  # the ghost's failure lands after completion
            if any("failed" in text for text in inbox):
                break
            await asyncio.sleep(0.02)
    finally:
        await runtime.close()

    assert "chorus_sdk" in sys.modules
    assert sys.modules["chorus_sdk"] is chorus_sdk
    assert any(text == "[Python] dispatched" for text in inbox), inbox
    assert any("fleet=[]" in text for text in inbox), inbox
    assert any("[chorus_sdk] send('ghost', ...) failed" in t for t in inbox), inbox
    (req,) = chorus.of("POST", "/entities/fable/send")
    assert req.body["content"] == "hello from python"


# --- docs are the API -----------------------------------------------------


def test_every_public_name_is_documented() -> None:
    module_doc = chorus_sdk.__doc__ or ""
    for word in ("fire-and-forget", "wait=True", "CHORUS_URL", "CHORUS_SESSION"):
        assert word.lower() in module_doc.lower()
    for name in chorus_sdk.__all__:
        obj = getattr(chorus_sdk, name)
        doc = inspect.getdoc(obj)
        assert doc and len(doc) > 40, f"{name} needs a real docstring"
        if inspect.isfunction(obj) and name in {
            "summon",
            "send",
            "dismiss",
            "rest",
            "status",
            "entities",
            "last",
        }:
            assert "Returns:" in doc and "Example:" in doc, name
            params = [p for p in inspect.signature(obj).parameters if p != "self"]
            if params:
                assert "Parameters:" in doc, name
                for param in params:
                    assert param in doc, f"{name}() doesn't document {param!r}"
    assert "wait=True" in (send.__doc__ or "")
    rendered = pydoc.plain(pydoc.render_doc(chorus_sdk))
    assert "summon(" in rendered and "FIRE-AND-FORGET" in rendered
