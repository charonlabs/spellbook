"""The orchestration calls: summon, send, dismiss, rest, status, entities, last.

Every call is *dual-mode*:

* **Inside a running event loop** (the Python tool, any ``async def``): the
  call starts as a background task and returns at once — a ``Pending`` for
  most calls, an ``EntityHandle`` for ``summon()``. Never blocking matters
  here: Python-tool programs share the entity's own event loop, so a
  synchronous HTTP call would freeze the entity (and ``status()``, which
  MiniChorus answers by probing every entity including the caller, would
  deadlock against itself).
* **With no running loop** (a plain script or REPL): the call runs to
  completion and returns its value directly.

Calls aimed at the same entity are delivered in the order they were made, and
calls aimed at a just-summoned entity wait for it to come online first.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import weakref
from collections.abc import Callable, Coroutine
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, TypeVar, cast, overload
from urllib.parse import quote, urlsplit

import httpx

from spellbook.chorus_sdk.errors import (
    ChorusEntityNotFoundError,
    ChorusError,
    ChorusTimeoutError,
)
from spellbook.chorus_sdk.models import (
    Delivery,
    EntityHandle,
    EntityStatus,
    LastMessage,
    Pending,
    SendResult,
)

T = TypeVar("T")

CHORUS_URL_ENV = "CHORUS_URL"
CHORUS_SESSION_ENV = "CHORUS_SESSION"
MINICHORUS_SERVER_URL_ENV = "MINICHORUS_SERVER_URL"
DEFAULT_CHORUS_URL = "http://127.0.0.1:8766"
DEFAULT_SOURCE = "chorus_sdk"
CONFIGS_DIR = Path.home() / "code" / "spellbook" / "configs"
"""Where a bare ``spellbook_config`` name like ``"wanderer.toml"`` is looked up."""

DEFAULT_WAIT_TIMEOUT = 30 * 60.0
REQUEST_TIMEOUT = httpx.Timeout(60.0, connect=10.0)
# MiniChorus answers /summon only once the new entity is healthy.
SUMMON_TIMEOUT = httpx.Timeout(300.0, connect=10.0)
# (elapsed-below, interval) pairs, then POLL_FINAL_INTERVAL: 2s for the first
# 30s, 5s until two minutes, 10s after that.
POLL_SCHEDULE: tuple[tuple[float, float], ...] = ((30.0, 2.0), (120.0, 5.0))
POLL_FINAL_INTERVAL = 10.0
MAX_POLL_TRANSPORT_FAILURES = 5
# A turn_ended observation carries the whole turn. Its top-level ``time`` comes
# early in the body, so the poller reads only this much before giving up on the
# cheap path and parsing the full document.
TURN_ENDED_PREFIX_BYTES = 64 * 1024

Target = EntityHandle | str


# --- configuration --------------------------------------------------------


def chorus_url() -> str:
    """The MiniChorus base URL this SDK talks to.

    ``$CHORUS_URL``, else ``$MINICHORUS_SERVER_URL``, else
    ``http://127.0.0.1:8766``. Read on every call, so changing the environment
    mid-session takes effect immediately.
    """

    for env in (CHORUS_URL_ENV, MINICHORUS_SERVER_URL_ENV):
        value = os.environ.get(env, "").strip()
        if value:
            return value.rstrip("/")
    return DEFAULT_CHORUS_URL


def session_name() -> str | None:
    """This entity's own name (``$CHORUS_SESSION``), or ``None`` outside Chorus."""

    value = os.environ.get(CHORUS_SESSION_ENV, "").strip()
    return value or None


def _resolve_config(value: str | os.PathLike[str] | None) -> str | None:
    if value is None:
        return None
    raw = os.fspath(value).strip()
    if not raw:
        return None
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = CONFIGS_DIR / path
    if not path.suffix:
        path = path.with_suffix(".toml")
    if not path.is_file():
        available = (
            sorted(p.name for p in CONFIGS_DIR.glob("*.toml"))
            if CONFIGS_DIR.is_dir()
            else []
        )
        hint = (
            f" Available in {CONFIGS_DIR}: {', '.join(available)}." if available else ""
        )
        raise ChorusError(f"Spellbook config not found: {path}.{hint}")
    return str(path)


def _name_of(target: Target) -> str:
    name = target.name if isinstance(target, EntityHandle) else target
    if not isinstance(name, str) or not name.strip():
        raise ChorusError(
            f"Target must be an EntityHandle or a non-empty entity name, got {target!r}."
        )
    return name.strip()


# --- HTTP -----------------------------------------------------------------


def _client(timeout: httpx.Timeout = REQUEST_TIMEOUT) -> httpx.AsyncClient:
    return httpx.AsyncClient(base_url=chorus_url(), timeout=timeout)


def _entity_path(name: str, verb: str) -> str:
    return f"/entities/{quote(name, safe='')}/{verb}"


def _transport_error(exc: httpx.HTTPError) -> ChorusError:
    detail = str(exc) or type(exc).__name__
    return ChorusError(f"could not reach MiniChorus at {chorus_url()}: {detail}")


def _raise_for_status(response: httpx.Response, entity: str | None) -> None:
    if response.status_code < 400:
        return
    detail: str
    try:
        body = response.json()
    except ValueError:
        body = None
    if isinstance(body, dict) and body.get("detail") is not None:
        raw = body["detail"]
        detail = raw if isinstance(raw, str) else json.dumps(raw)
    else:
        detail = " ".join(response.text.split())[:500] or response.reason_phrase
    if response.status_code == 404:
        if entity is not None and not isinstance(body, dict):
            detail = f"No entity named {entity!r}"
        raise ChorusEntityNotFoundError(detail, status=404)
    raise ChorusError(detail, status=response.status_code)


async def _request(
    method: str,
    path: str,
    *,
    entity: str | None = None,
    json_body: dict[str, Any] | None = None,
    params: dict[str, str] | None = None,
    timeout: httpx.Timeout = REQUEST_TIMEOUT,
    client: httpx.AsyncClient | None = None,
) -> Any:  # noqa: ANN401 — decoded JSON
    try:
        if client is not None:
            response = await client.request(method, path, json=json_body, params=params)
        else:
            async with _client(timeout) as fresh:
                response = await fresh.request(
                    method, path, json=json_body, params=params
                )
    except httpx.HTTPError as exc:
        raise _transport_error(exc) from exc
    _raise_for_status(response, entity)
    if not response.content:
        return None
    try:
        return response.json()
    except ValueError as exc:
        raise ChorusError(
            f"MiniChorus returned invalid JSON for {method} {path}",
            status=response.status_code,
        ) from exc


# --- dual-mode dispatch ---------------------------------------------------

# Strong references: the event loop only holds tasks weakly, and a
# fire-and-forget call is one nobody else holds either.
_inflight: set[asyncio.Task[Any]] = set()
# Per loop, per entity name: the completion future of the newest queued call.
_lanes: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop, dict[str, asyncio.Future[None]]
] = weakref.WeakKeyDictionary()


class _Lane:
    """One call's place in its target's delivery order."""

    def __init__(self, name: str) -> None:
        loop = asyncio.get_running_loop()
        lanes = _lanes.setdefault(loop, {})
        self._lanes = lanes
        self._name = name
        self._previous = lanes.get(name)
        self._mine: asyncio.Future[None] = loop.create_future()
        lanes[name] = self._mine

    async def wait_turn(self) -> None:
        if self._previous is not None and not self._previous.done():
            # asyncio.wait never cancels what it waits on.
            await asyncio.wait({self._previous})

    def release(self) -> None:
        if not self._mine.done():
            self._mine.set_result(None)
        if self._lanes.get(self._name) is self._mine:
            del self._lanes[self._name]


def _running_loop() -> asyncio.AbstractEventLoop | None:
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None


def _spawn(label: str, coro: Coroutine[Any, Any, T]) -> Pending[T]:
    task = asyncio.get_running_loop().create_task(coro, name=f"chorus_sdk {label}")
    _inflight.add(task)
    task.add_done_callback(_inflight.discard)
    return Pending(task, label=label)


def _dispatch(
    label: str,
    factory: Callable[[_Lane | None], Coroutine[Any, Any, T]],
    *,
    lane_for: str | None = None,
) -> Pending[T]:
    """Start the call in the background; with no running loop, just run it.

    The declared type is the Python-tool case. Without a loop the caller gets
    the value itself (documented on every public function).
    """
    if _running_loop() is None:
        return cast(Pending[T], asyncio.run(factory(None)))
    lane = _Lane(lane_for) if lane_for is not None else None
    return _spawn(label, factory(lane))


async def _until_online(target: Target) -> None:
    """Wait for a handle's summon; a summon failure becomes this call's error."""

    if not isinstance(target, EntityHandle) or target._ready is None:
        return
    pending = target._ready
    pending._observe()  # this call reports the failure; don't report it twice
    try:
        await pending
    except asyncio.CancelledError:
        if pending.done():  # the summon was cancelled, not this call
            raise ChorusError(f"summon of {target.name!r} was cancelled") from None
        raise
    except Exception as exc:
        raise ChorusError(
            f"{target.name!r} never came online (summon failed: {exc})"
        ) from exc


# --- summon ---------------------------------------------------------------


def summon(
    name: str,
    spellbook_config: str | os.PathLike[str] | None = None,
    cwd: str | os.PathLike[str] | None = None,
    *,
    config: str | os.PathLike[str] | None = None,
    role: str = "entity",
    parent: str | None = None,
    model: str | None = None,
) -> EntityHandle:
    """Summon a new entity and return a handle to it — without waiting for it.

    The summon runs in the background (an entity takes a while to boot). You
    can use the handle straight away: ``send()``, ``dismiss()`` and ``rest()``
    on it queue until the entity is online, then deliver in order.

    You become the new entity's parent (``$CHORUS_SESSION``), so its
    turn-ended notices route back to you as conduits — that is how its replies
    reach you when you fire-and-forget.

    Parameters:
        name (str): Name for the new entity. Must be unused in MiniChorus.
        spellbook_config (str | PathLike | None): Spellbook TOML config. A bare
            name like ``"wanderer.toml"`` (or just ``"wanderer"``) is looked up
            in ``~/code/spellbook/configs/``; absolute and ``~`` paths are used
            as given. Checked immediately: a missing file raises ``ChorusError``
            listing the configs that do exist.
        cwd (str | PathLike | None): Working directory for the entity.
        config (str | PathLike | None): Alias for ``spellbook_config``.
        role (str): Topology role: ``"entity"`` (default, persistent) or a
            bounded-work role — ``"builder"``, ``"reviewer"``,
            ``"investigator"``, ``"reader"``. Only bounded-work roles can be
            ``rest()``-ed.
        parent (str | None): Parent entity; defaults to you
            (``$CHORUS_SESSION``).
        model (str | None): Model override; normally the config decides.

    Returns:
        EntityHandle: ``.name`` at once; ``.url`` and ``.port`` once the
        summon lands. ``await`` the handle to wait for that (it raises the
        summon's error if it failed). In a plain script with no event loop,
        ``summon()`` blocks until the entity is online.

    Example:
        builder = summon("auth-builder", spellbook_config="wanderer.toml",
                         cwd="~/code/spellbook", role="builder")
        send(builder, "Implement the auth module from docs/auth-design.md.")
        print("builder dispatched")   # → arrives as a conduit; you're free

    If the summon fails and nothing awaited it, the error is printed (so it
    reaches you as a conduit), and later calls on the handle fail with it.
    """

    if config is not None and spellbook_config is not None:
        raise TypeError("Pass spellbook_config or its alias config, not both.")
    entity_name = _name_of(name)
    body: dict[str, Any] = {"name": entity_name, "role": role}
    resolved_parent = parent if parent is not None else session_name()
    if resolved_parent and resolved_parent != entity_name:
        body["parent_name"] = resolved_parent
    resolved_config = _resolve_config(
        spellbook_config if spellbook_config is not None else config
    )
    if resolved_config is not None:
        body["spellbook_config"] = resolved_config
    if cwd is not None:
        body["cwd"] = str(Path(os.fspath(cwd)).expanduser())
    if model is not None:
        body["model"] = model

    handle = EntityHandle(entity_name)

    async def run(lane: _Lane | None) -> EntityHandle:
        try:
            if lane is not None:
                await lane.wait_turn()
            data = await _request(
                "POST", "/summon", json_body=body, timeout=SUMMON_TIMEOUT
            )
            url = data.get("url") if isinstance(data, dict) else None
            handle.url = url
            handle.port = urlsplit(url).port if url else None
            return handle
        finally:
            if lane is not None:
                lane.release()

    if _running_loop() is None:
        return asyncio.run(run(None))
    handle._ready = _spawn(f"summon({entity_name!r})", run(_Lane(entity_name)))
    return handle


# --- send -----------------------------------------------------------------


@overload
def send(
    target: Target,
    message: str,
    *,
    wait: Literal[False] = False,
    timeout: float = ...,
    source: str | None = ...,
    clear: bool = ...,
) -> Pending[Delivery]: ...


@overload
def send(
    target: Target,
    message: str,
    *,
    wait: Literal[True],
    timeout: float = ...,
    source: str | None = ...,
    clear: bool = ...,
) -> Pending[SendResult]: ...


def send(
    target: Target,
    message: str,
    *,
    wait: bool = False,
    timeout: float = DEFAULT_WAIT_TIMEOUT,
    source: str | None = None,
    clear: bool = False,
) -> Pending[Delivery | SendResult]:
    """Send a message to an entity. Fire-and-forget by default.

    By default this returns immediately: the message is delivered in the
    background and the entity's reply comes back to you through normal
    conduit routing (for entities you summoned — you are their parent). Your
    program and your turn both move on.

    Parameters:
        target (EntityHandle | str): Who to send to — a handle or a name.
        message (str): The message text.
        wait (bool): ``False`` (default): fire-and-forget. ``True``: the
            *program* (never you) waits for the entity to finish the turn your
            message started, and the call resolves to its reply. Must be
            awaited: ``reply = await send(x, msg, wait=True)``.
        timeout (float): Seconds ``wait=True`` waits before raising
            ``ChorusTimeoutError`` (default 1800 = 30 minutes). The message is
            still delivered and the entity keeps working either way.
        source (str | None): Sender name shown to the entity; defaults to
            ``$CHORUS_SESSION`` (you).
        clear (bool): Mark the message as clearance for the entity to rest.

    Returns:
        Inside the Python tool, a ``Pending`` you may ignore. Awaited, it
        gives a ``Delivery`` receipt (``wait=False``) or a ``SendResult`` with
        ``.text`` and ``.timestamp`` (``wait=True``). With no event loop, the
        ``Delivery``/``SendResult`` itself.

    Example:
        send(builder, "implement the auth module from the design doc")
        send(builder, "also make sure the tests pass")   # delivered second
        print("builder dispatched")

    ``wait=True`` is the escape hatch for when the next step depends on the
    answer:

        findings = await send(scout, "investigate the auth seams", wait=True)
        if "blocker" in findings.text:
            send(scout, "fix the blocker")

    Caveats for ``wait=True``: it polls MiniChorus (every 2s, then 5s, then
    10s) for the entity's next ``turn_ended`` after your send, then reads its
    last assistant text once. If the entity was mid-turn when your message
    arrived (``SendResult.action`` starts with ``"queued"``), the turn that
    ends first may be the one it was already in, and the text is from that
    turn. ``.text`` is ``""`` when the turn ended without saying anything.
    """

    name = _name_of(target)
    if not isinstance(message, str) or not message.strip():
        raise ChorusError("send() needs a non-empty message string.")
    if wait and timeout <= 0:
        raise ChorusError("send(..., wait=True) needs a positive timeout.")
    sender = source or session_name() or DEFAULT_SOURCE
    body = {"content": message, "source": sender, "clear": clear}

    async def run(lane: _Lane | None) -> Delivery | SendResult:
        try:
            if lane is not None:
                await lane.wait_turn()
            await _until_online(target)
            sent_at = datetime.now(UTC)
            data = await _request(
                "POST", _entity_path(name, "send"), entity=name, json_body=body
            )
        finally:
            if lane is not None:
                lane.release()  # later sends need not wait for our reply
        data = data if isinstance(data, dict) else {}
        delivery = Delivery(
            target=name,
            delivered=bool(data.get("delivered", True)),
            action=str(data.get("action", "")),
            source=str(data.get("source", sender)),
        )
        if not wait:
            return delivery
        if not delivery.delivered:
            raise ChorusError(
                f"{name!r} did not accept the message; no reply to wait for."
            )
        return await _await_reply(name, sent_at, timeout, delivery.action)

    return _dispatch(f"send({name!r}, ...)", run, lane_for=name)


def _poll_interval(elapsed: float) -> float:
    for below, interval in POLL_SCHEDULE:
        if elapsed < below:
            return interval
    return POLL_FINAL_INTERVAL


async def _await_reply(
    name: str, sent_at: datetime, timeout: float, action: str
) -> SendResult:
    started = time.monotonic()
    deadline = started + timeout
    transport_failures = 0
    async with _client() as client:
        while True:
            try:
                ended = await _latest_turn_end(client, name)
                transport_failures = 0
            except httpx.HTTPError as exc:
                # MiniChorus restarting mid-wait shouldn't end a 30-minute
                # wait; a MiniChorus that stays gone should.
                transport_failures += 1
                if transport_failures >= MAX_POLL_TRANSPORT_FAILURES:
                    raise _transport_error(exc) from exc
                ended = None
            if ended is not None and ended > sent_at:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ChorusTimeoutError(
                    f"{name!r} had not finished its turn after {timeout:g}s. "
                    f"It is still working; read its reply later with last({name!r})."
                )
            await asyncio.sleep(
                min(_poll_interval(time.monotonic() - started), remaining)
            )
        data = await _request(
            "GET",
            _entity_path(name, "last"),
            entity=name,
            params={"kind": "assistant_text"},
            client=client,
        )
    if not isinstance(data, dict):
        return SendResult(text="", timestamp=ended.isoformat(), action=action)
    said_at = _parse_time(data.get("time"))
    if said_at is not None and said_at < sent_at:
        # The turn ended without speaking; that text is from an earlier turn.
        return SendResult(text="", timestamp=ended.isoformat(), action=action)
    return SendResult(
        text=data.get("text") or "",
        timestamp=str(data.get("time") or ended.isoformat()),
        action=action,
    )


async def _latest_turn_end(client: httpx.AsyncClient, name: str) -> datetime | None:
    """``.time`` of the entity's newest turn_ended observation, read cheaply.

    The observation's payload holds the whole turn and can be huge; only the
    leading bytes are read, up to the top-level ``time``, then the connection
    is dropped. The full body is parsed only if ``time`` isn't up front.
    """

    async with client.stream(
        "GET", _entity_path(name, "last"), params={"kind": "turn_ended"}
    ) as response:
        if response.status_code >= 400:
            await response.aread()
            _raise_for_status(response, name)
        buffer = bytearray()
        found, value = False, None
        async for chunk in response.aiter_bytes():
            buffer += chunk
            if len(buffer) <= TURN_ENDED_PREFIX_BYTES:
                found, value = _top_level_field(
                    buffer.decode("utf-8", errors="ignore"), "time"
                )
                if found:
                    break
    if not found:
        try:
            document = json.loads(buffer) if buffer.strip() else None
        except ValueError as exc:
            raise ChorusError(
                f"MiniChorus returned invalid JSON for {name!r}'s last turn"
            ) from exc
        value = document.get("time") if isinstance(document, dict) else None
    return _parse_time(value)


_DECODER = json.JSONDecoder()
_WHITESPACE = " \t\n\r"


def _skip_ws(text: str, index: int) -> int:
    while index < len(text) and text[index] in _WHITESPACE:
        index += 1
    return index


def _top_level_field(text: str, key: str) -> tuple[bool, Any]:
    """Look up a top-level key in a possibly truncated JSON object.

    Returns ``(True, value)`` when found, ``(True, None)`` when the document
    is ``null`` or the object closes without the key, and ``(False, None)``
    when more text is needed (truncation, or anything this cheap path can't
    judge — the caller's full parse has the final word).
    """

    index = _skip_ws(text, 0)
    if index >= len(text):
        return False, None
    if text[index] != "{":
        return (True, None) if text.startswith("null", index) else (False, None)
    index += 1
    while True:
        index = _skip_ws(text, index)
        if index >= len(text):
            return False, None
        if text[index] == "}":
            return True, None
        if text[index] == ",":
            index += 1
            continue
        try:
            found_key, index = _DECODER.raw_decode(text, index)
            index = _skip_ws(text, index)
            if index >= len(text) or text[index] != ":":
                return False, None
            value, index = _DECODER.raw_decode(text, _skip_ws(text, index + 1))
        except json.JSONDecodeError:
            return False, None
        if found_key == key:
            return True, value


def _parse_time(value: object) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    # MiniChorus stamps UTC; a naive stamp is UTC too.
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


# --- dismiss / rest -------------------------------------------------------


def dismiss(target: Target, reason: str | None = None) -> Pending[None]:
    """Dismiss an entity: stop it for good. Fire-and-forget.

    Queued behind any earlier ``send()`` to the same entity, so a parting
    message lands before the dismissal.

    Parameters:
        target (EntityHandle | str): Who to dismiss.
        reason (str | None): Why — recorded by MiniChorus.

    Returns:
        Inside the Python tool, a ``Pending`` you may ignore (awaited, it
        resolves to ``None`` once MiniChorus confirms). With no event loop,
        ``None`` after the dismissal.

    Example:
        send(builder, "Thank you — that was excellent work.")
        dismiss(builder, reason="auth module shipped")
    """

    name = _name_of(target)
    body = {"reason": reason}

    async def run(lane: _Lane | None) -> None:
        try:
            if lane is not None:
                await lane.wait_turn()
            await _until_online(target)
            await _request(
                "POST", _entity_path(name, "dismiss"), entity=name, json_body=body
            )
        finally:
            if lane is not None:
                lane.release()

    return _dispatch(f"dismiss({name!r})", run, lane_for=name)


def rest(target: Target) -> Pending[None]:
    """Bring an entity to rest: stop it, keeping its state for later. Fire-and-forget.

    Only bounded-work roles (``builder``, ``reviewer``, ``investigator``,
    ``reader``) can rest; MiniChorus refuses persistent ones (HTTP 403, raised
    as ``ChorusError``). Queued behind earlier calls to the same entity.

    Parameters:
        target (EntityHandle | str): Who to rest.

    Returns:
        Inside the Python tool, a ``Pending`` you may ignore (awaited, it
        resolves to ``None`` once MiniChorus confirms). With no event loop,
        ``None`` after the entity is at rest.

    Example:
        send(reviewer, "Review accepted — thank you.", clear=True)
        rest(reviewer)
    """

    name = _name_of(target)

    async def run(lane: _Lane | None) -> None:
        try:
            if lane is not None:
                await lane.wait_turn()
            await _until_online(target)
            await _request(
                "POST", _entity_path(name, "rest"), entity=name, json_body={}
            )
        finally:
            if lane is not None:
                lane.release()

    return _dispatch(f"rest({name!r})", run, lane_for=name)


# --- queries --------------------------------------------------------------


def status(
    *, include_resting: bool = False, whole_fleet: bool = False
) -> Pending[list[EntityStatus]]:
    """Fleet status: who is running, idle, or stopped, and how full they are.

    Like ``chorus status``: scoped to your slice of the topology (your parent,
    you, your descendants) when ``$CHORUS_SESSION`` is set.

    Parameters:
        include_resting (bool): Include resting entities (hidden by default).
        whole_fleet (bool): Every entity, ignoring topology scope.

    Returns:
        list[EntityStatus]: each with ``.name``, ``.state``, ``.model``,
        ``.context_pct`` (and ``.role``, ``.lifecycle``, ``.live``). Inside
        the Python tool this is a query — ``await`` it.

    Example:
        for e in await status():
            print(f"{e.name}: {e.state} context={e.context_pct}%")
    """

    params: dict[str, str] = {}
    if include_resting:
        params["include_resting"] = "true"
    scope = None if whole_fleet else session_name()
    if scope is not None:
        params["scope"] = scope

    async def run(_lane: _Lane | None) -> list[EntityStatus]:
        data = await _request("GET", "/status", params=params)
        rows = data.get("entities", []) if isinstance(data, dict) else []
        return [_entity_status(row) for row in rows if isinstance(row, dict)]

    return _dispatch("status()", run)


def _entity_status(row: dict[str, Any]) -> EntityStatus:
    live = bool(row.get("live"))
    lifecycle = row.get("lifecycle")
    state = row.get("state") if live else None
    context_tokens = row.get("context_tokens")
    max_tokens = row.get("max_tokens")
    context_pct = None
    if isinstance(context_tokens, int | float) and isinstance(max_tokens, int | float):
        if max_tokens > 0:
            context_pct = round(100.0 * context_tokens / max_tokens, 1)
    return EntityStatus(
        name=str(row.get("name", "")),
        state=str(state or (lifecycle if lifecycle != "online" else None) or "offline"),
        model=row.get("model"),
        context_pct=context_pct,
        role=row.get("role"),
        lifecycle=lifecycle,
        live=live,
    )


def entities() -> Pending[list[str]]:
    """The names of every entity MiniChorus knows, in any lifecycle.

    Returns:
        list[str]. Inside the Python tool this is a query — ``await`` it.

    Example:
        names = await entities()
        if "auth-builder" not in names:
            builder = summon("auth-builder", spellbook_config="wanderer.toml")
            send(builder, "start on the auth module")
    """

    async def run(_lane: _Lane | None) -> list[str]:
        data = await _request("GET", "/entities")
        rows = data if isinstance(data, list) else []
        return [
            str(row["name"]) for row in rows if isinstance(row, dict) and "name" in row
        ]

    return _dispatch("entities()", run)


def last(target: Target) -> Pending[LastMessage | None]:
    """An entity's most recent message (its last assistant text).

    Handy for checking on an entity you fire-and-forgot to, or for reading a
    reply after a ``send(..., wait=True)`` timed out.

    Parameters:
        target (EntityHandle | str): Whose last message to read.

    Returns:
        LastMessage | None: ``.text`` and ``.timestamp``; ``None`` if it has
        never said anything. Inside the Python tool this is a query —
        ``await`` it.

    Example:
        msg = await last("auth-builder")
        if msg is not None:
            print(f"builder last said ({msg.timestamp}): {msg.text[:200]}")
    """

    name = _name_of(target)

    async def run(_lane: _Lane | None) -> LastMessage | None:
        await _until_online(target)
        data = await _request(
            "GET",
            _entity_path(name, "last"),
            entity=name,
            params={"kind": "assistant_text"},
        )
        if not isinstance(data, dict):
            return None
        return LastMessage(
            text=data.get("text") or "", timestamp=str(data.get("time", ""))
        )

    return _dispatch(f"last({name!r})", run)
