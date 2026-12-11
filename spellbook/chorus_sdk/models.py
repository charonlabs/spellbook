"""The values ``chorus_sdk`` hands back: handles, results, and pending calls."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Generator
from dataclasses import dataclass, field
from typing import Any, Generic, NoReturn, TypeVar

T_co = TypeVar("T_co", covariant=True)


@dataclass
class EntityHandle:
    """A reference to an entity, by name.

    ``summon()`` returns one. For an entity that already exists, make your own:
    ``EntityHandle("fable")``. Every function that takes a target accepts a
    handle or a bare name string interchangeably.

    A handle from ``summon()`` inside the Python tool is returned *before* the
    entity has finished booting. You don't need to wait: ``send()``,
    ``dismiss()`` and ``rest()`` on the handle hold their delivery until the
    summon completes. To wait explicitly (e.g. to read ``.url``), ``await`` it:

        builder = await summon("builder", spellbook_config="wanderer.toml")
        print(builder.url)

    Attributes:
        name: The entity's name in MiniChorus.
        url: Its HTTP base URL, once known (filled in when the summon lands).
        port: Its port, once known.
    """

    name: str
    url: str | None = None
    port: int | None = None
    _ready: Pending[Any] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __str__(self) -> str:
        return self.name

    @property
    def ready(self) -> bool:
        """True once the entity is online (always True for a hand-made handle)."""

        return self._ready is None or (
            self._ready.done() and self._ready.exception() is None
        )

    def __await__(self) -> Generator[Any, None, EntityHandle]:
        """``await handle`` waits for its summon to finish; returns the handle."""

        if self._ready is not None:
            yield from self._ready.__await__()
        return self


@dataclass(frozen=True)
class SendResult:
    """The entity's reply to a ``send(..., wait=True)``.

    Attributes:
        text: The last assistant text the entity produced in the turn your
            message started. Empty if that turn produced no text.
        timestamp: ISO-8601 time MiniChorus recorded that text.
        action: What the entity did on receipt: ``"started_turn"``, or
            ``"queued_as_message"`` / ``"queued_as_context"`` if it was busy —
            in which case the reply may belong to the turn it was already in.
    """

    text: str
    timestamp: str
    action: str | None = None

    def __str__(self) -> str:
        return self.text


@dataclass(frozen=True)
class EntityStatus:
    """One row of ``status()``.

    Attributes:
        name: Entity name.
        state: ``"idle"``, ``"running"``, ``"dreaming"`` or ``"suspended"`` for
            a live entity; otherwise its lifecycle (``"stopped"``,
            ``"resting"``, ``"failed"``, ``"summoning"``) or ``"offline"``.
        model: The model it runs, if known.
        context_pct: How full its context window is, 0-100, if known.
        role: Its role in the topology (``"builder"``, ``"entity"``, ...).
        lifecycle: MiniChorus lifecycle (``"online"``, ``"stopped"``, ...).
        live: Whether its server answered the health probe.
    """

    name: str
    state: str
    model: str | None = None
    context_pct: float | None = None
    role: str | None = None
    lifecycle: str | None = None
    live: bool = False


@dataclass(frozen=True)
class LastMessage:
    """An entity's most recent assistant text, from ``last()``.

    Attributes:
        text: What it said.
        timestamp: ISO-8601 time MiniChorus recorded it.
    """

    text: str
    timestamp: str

    def __str__(self) -> str:
        return self.text


@dataclass(frozen=True)
class Delivery:
    """Receipt for a fire-and-forget ``send()`` — proof of delivery, not a reply.

    Attributes:
        target: Who it went to.
        delivered: Whether the entity's server accepted the message.
        action: What the entity did with it: ``"started_turn"`` (it was idle
            and began working), ``"queued_as_message"`` / ``"queued_as_context"``
            (it was busy; your message waits for its current turn).
        source: The source name the message was sent under.

    The reply arrives later through normal conduit routing. To get the reply
    *in code*, use ``await send(target, message, wait=True)`` instead.
    """

    target: str
    delivered: bool
    action: str
    source: str

    def __getattr__(self, name: str) -> NoReturn:
        if name in {"text", "timestamp"}:
            raise AttributeError(
                f"Delivery has no .{name}: send() without wait=True only delivers "
                "the message; the reply comes back as a conduit. For the reply in "
                "code, write `await send(target, message, wait=True)`."
            )
        raise AttributeError(f"'Delivery' object has no attribute {name!r}")


class Pending(Generic[T_co]):
    """A chorus call already running in the background.

    Inside the Python tool every ``chorus_sdk`` call starts at once and returns
    one of these without blocking. Then either:

    * ignore it — fire-and-forget. If it fails and nobody awaited it, the
      error is printed (and so arrives as a conduit);
    * ``await`` it — wait for the call's result, and get its exceptions raised
      right there.

        send(builder, "go")                    # fire-and-forget
        fleet = await status()                 # need the value: await it
    """

    __slots__ = ("_label", "_task", "_awaited", "__weakref__")

    def __init__(self, task: asyncio.Task[T_co], *, label: str) -> None:
        self._task = task
        self._label = label
        self._awaited = False
        task.add_done_callback(self._report_unobserved_failure)

    def __await__(self) -> Generator[Any, None, T_co]:
        self._awaited = True
        return (yield from self._task.__await__())

    def done(self) -> bool:
        """True once the call has finished (successfully or not)."""

        return self._task.done()

    def result(self) -> T_co:
        """The call's result if it has finished; raises its exception if it failed.

        Raises ``asyncio.InvalidStateError`` while it is still running —
        ``await`` it instead.
        """

        self._awaited = True
        return self._task.result()

    def exception(self) -> BaseException | None:
        """The call's exception if it finished with one, else ``None``."""

        if not self._task.done() or self._task.cancelled():
            return None
        return self._task.exception()

    def cancel(self) -> bool:
        """Stop the background call (a delivered message stays delivered)."""

        return self._task.cancel()

    def _observe(self) -> None:
        """Mark as consumed by another chorus call (that call reports failures)."""

        self._awaited = True

    def _report_unobserved_failure(self, task: asyncio.Task[Any]) -> None:
        # Runs in the context it was registered from: inside a Python-tool
        # program, stderr there is that program's conduit.
        if task.cancelled():
            return
        exc = task.exception()  # also marks the exception retrieved
        if exc is not None and not self._awaited:
            print(f"[chorus_sdk] {self._label} failed: {exc}", file=sys.stderr)

    def __repr__(self) -> str:
        if not self._task.done():
            state = "running"
        elif self._task.cancelled():
            state = "cancelled"
        elif self._task.exception() is not None:
            state = f"failed: {self._task.exception()!r}"
        else:
            state = f"done: {self._task.result()!r}"
        return f"<Pending {self._label} ({state})>"

    # Using a result without awaiting it is the classic slip; say so plainly.

    def _not_awaited(self) -> NoReturn:
        raise TypeError(
            f"{self._label} is still a pending background call. "
            f"Write `await {self._label}` to get its value."
        )

    def __iter__(self) -> NoReturn:
        self._not_awaited()

    def __len__(self) -> NoReturn:
        self._not_awaited()

    def __getitem__(self, key: object) -> NoReturn:
        self._not_awaited()

    def __getattr__(self, name: str) -> NoReturn:
        if name.startswith("_"):
            raise AttributeError(name)
        raise AttributeError(
            f"{self._label} is still a pending background call, so it has no "
            f".{name}. Write `(await {self._label}).{name}`."
        )
